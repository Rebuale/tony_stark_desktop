import ctypes
import math
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Collegamenti tra i 21 punti, come nello schema
CONNESSIONI = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # pollice
    (0, 5), (5, 6), (6, 7), (7, 8),           # indice
    (5, 9), (9, 10), (10, 11), (11, 12),      # medio
    (9, 13), (13, 14), (14, 15), (15, 16),    # anulare
    (13, 17), (17, 18), (18, 19), (19, 20),   # mignolo
    (0, 17),                                  # base del palmo
]
PUNTE = {4, 8, 12, 16, 20}

# Colori in formato BGR
BLU = (232, 115, 26)
BLU_SCURO = (168, 77, 23)
BIANCO = (255, 255, 255)
TOLLERANZA_PINCH = 0.40
TOLLERANZA_PINCH_RILASCIO = 0.4
RAPPORTO_DITA_PUGNO = 0.9
TEMPO_PUGNO = 0.8
ZONA_MORTA_CURSORE = 1.0
TEMPO_RISPOSTA_CURSORE = 0.12
VELOCITA_MASSIMA_CURSORE = 1600

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()
LARGHEZZA_SCHERMO = user32.GetSystemMetrics(0)
ALTEZZA_SCHERMO = user32.GetSystemMetrics(1)


def distanza(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def scala_mano(landmarks):
    return distanza(landmarks[0], landmarks[9])


def pinch_destro(landmarks, scala, tolleranza=TOLLERANZA_PINCH):
    return max(
        distanza(landmarks[4], landmarks[8]),
        distanza(landmarks[4], landmarks[12]),
        distanza(landmarks[8], landmarks[12]),
    ) <= scala * tolleranza


def pinch_sinistro(landmarks, scala, tolleranza=TOLLERANZA_PINCH):
    return distanza(landmarks[4], landmarks[8]) <= scala * tolleranza


def pugno(landmarks):
    dita = ((8, 6), (12, 10), (16, 14), (20, 18))
    return all(
        distanza(landmarks[punta], landmarks[0])
        < distanza(landmarks[snodo], landmarks[0]) * RAPPORTO_DITA_PUGNO
        for punta, snodo in dita
    )


class ControlloreCursore:
    def __init__(self):
        self.posizione = None
        self.ultimo_aggiornamento = None

    def reset(self):
        self.posizione = None
        self.ultimo_aggiornamento = None

    def aggiorna(self, x, y):
        adesso = time.monotonic()
        if self.posizione is None:
            self.posizione = (float(x), float(y))
        else:
            dt = min(max(adesso - self.ultimo_aggiornamento, 0.0), 0.05)
            guadagno = 1 - math.exp(-dt / TEMPO_RISPOSTA_CURSORE)
            spostamento_massimo = VELOCITA_MASSIMA_CURSORE * dt
            posizione_filtrata = []
            for corrente, obiettivo in zip(self.posizione, (x, y)):
                errore = obiettivo - corrente
                if abs(errore) > ZONA_MORTA_CURSORE:
                    spostamento = guadagno * errore
                    spostamento = math.copysign(
                        min(abs(spostamento), spostamento_massimo),
                        spostamento,
                    )
                    corrente += spostamento
                posizione_filtrata.append(corrente)
            self.posizione = tuple(posizione_filtrata)

        self.ultimo_aggiornamento = adesso
        return tuple(round(coordinata) for coordinata in self.posizione)


class CalibrazioneCursore:
    def __init__(self):
        self.larghezza = None
        self.altezza = None
        self.bounds = None
        self.angolo_trascinato = None

    def inizializza(self, larghezza, altezza):
        if self.bounds is not None:
            return
        larghezza_area = int(larghezza * 0.7)
        altezza_area = int(altezza * 0.7)
        sinistra = (larghezza - larghezza_area) // 2
        alto = (altezza - altezza_area) // 2
        self.larghezza = larghezza
        self.altezza = altezza
        self.bounds = (
            sinistra,
            alto,
            sinistra + larghezza_area,
            alto + altezza_area,
        )

    def angoli(self):
        sinistra, alto, destra, basso = self.bounds
        return (
            (sinistra, alto),
            (destra, alto),
            (sinistra, basso),
            (destra, basso),
        )

    def inizia_trascinamento(self, x, y):
        for indice, (cx, cy) in enumerate(self.angoli()):
            if math.hypot(x - cx, y - cy) <= 16:
                self.angolo_trascinato = indice
                return

    def trascina(self, x, y):
        if self.angolo_trascinato is None:
            return

        sinistra, alto, destra, basso = self.bounds
        ancoraggi = ((destra, basso), (sinistra, basso),
                     (destra, alto), (sinistra, alto))
        ax, ay = ancoraggi[self.angolo_trascinato]
        verso_x = -1 if self.angolo_trascinato in (0, 2) else 1
        verso_y = -1 if self.angolo_trascinato in (0, 1) else 1
        spazio_x = ax if verso_x < 0 else self.larghezza - ax
        spazio_y = ay if verso_y < 0 else self.altezza - ay
        larghezza = min(max(abs(x - ax), 40), spazio_x)
        altezza = min(max(abs(y - ay), 40), spazio_y)
        cx = ax + verso_x * larghezza
        cy = ay + verso_y * altezza

        if self.angolo_trascinato in (0, 2):
            sinistra = cx
        else:
            destra = cx
        if self.angolo_trascinato in (0, 1):
            alto = cy
        else:
            basso = cy
        self.bounds = (sinistra, alto, destra, basso)

    def disegna(self, frame):
        sinistra, alto, destra, basso = self.bounds
        cv2.rectangle(frame, (sinistra, alto), (destra, basso), BLU, 2, cv2.LINE_AA)
        for x, y in self.angoli():
            cv2.circle(frame, (x, y), 9, BIANCO, -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 9, BLU_SCURO, 2, cv2.LINE_AA)


def muovi_cursore(landmarks, controllore, calibrazione):
    sinistra, alto, destra, basso = calibrazione.bounds
    ampiezza = max(destra - sinistra, 1)
    altezza = max(basso - alto, 1)
    x_norm = (landmarks[0].x * calibrazione.larghezza - sinistra) / ampiezza
    y_norm = (landmarks[0].y * calibrazione.altezza - alto) / altezza
    x = min(max(int(x_norm * LARGHEZZA_SCHERMO), 0), LARGHEZZA_SCHERMO - 1)
    y = min(max(int(y_norm * ALTEZZA_SCHERMO), 0), ALTEZZA_SCHERMO - 1)
    x, y = controllore.aggiorna(x, y)
    if not user32.SetCursorPos(x, y):
        raise ctypes.WinError()


def tasto_mouse(pulsante, premuto):
    eventi = {
        "sinistro": (0x0002, 0x0004),
        "destro": (0x0008, 0x0010),
    }
    down, up = eventi[pulsante]
    user32.mouse_event(down if premuto else up, 0, 0, 0, 0)


def chiudi_finestra_attiva():
    user32.keybd_event(0x12, 0, 0, 0)  # ALT down
    user32.keybd_event(0x73, 0, 0, 0)  # F4 down
    user32.keybd_event(0x73, 0, 2, 0)  # F4 up
    user32.keybd_event(0x12, 0, 2, 0)  # ALT up


def disegna_mano(frame, landmarks, mostra_numeri=True):
    h, w = frame.shape[:2]
    punti = [(int(p.x * w), int(p.y * h)) for p in landmarks]

    for a, b in CONNESSIONI:
        cv2.line(frame, punti[a], punti[b], BLU, 3, cv2.LINE_AA)

    raggio = 11 if mostra_numeri else 5
    for i, (x, y) in enumerate(punti):
        pieno = i == 0 or i in PUNTE
        colore = BLU_SCURO if i == 0 else BLU if i in PUNTE else BIANCO
        cv2.circle(frame, (x, y), raggio, colore, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), raggio, BLU, 2 if mostra_numeri else 1, cv2.LINE_AA)

        if mostra_numeri:
            testo = str(i)
            (tw, th), _ = cv2.getTextSize(testo, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(frame, testo, (x - tw // 2, y + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        BIANCO if pieno else BLU_SCURO, 1, cv2.LINE_AA)


options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
)

with vision.HandLandmarker.create_from_options(options) as detector:
    cap = cv2.VideoCapture(0)
    stato = {
        "mostra_numeri": True,
        "sinistro_premuto": False,
        "destro_premuto": False,
        "pugno": False,
        "pugno_da": None,
        "pugno_eseguito": False,
        "gesto": "Nessun gesto",
    }
    controllore_cursore = ControlloreCursore()
    calibrazione = CalibrazioneCursore()

    def gestisci_click(evento, x, y, flags, _param):
        if evento == cv2.EVENT_LBUTTONDOWN:
            if 10 <= x <= 190 and 10 <= y <= 50:
                stato["mostra_numeri"] = not stato["mostra_numeri"]
            elif 200 <= x <= 370 and 10 <= y <= 50:
                stato["calibrazione_attiva"] = not stato["calibrazione_attiva"]
            elif stato["calibrazione_attiva"]:
                calibrazione.inizia_trascinamento(x, y)
        elif evento == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            if stato["calibrazione_attiva"]:
                calibrazione.trascina(x, y)
        elif evento == cv2.EVENT_LBUTTONUP:
            calibrazione.angolo_trascinato = None

    stato["calibrazione_attiva"] = False
    cv2.namedWindow("Mani")
    cv2.setMouseCallback("Mani", gestisci_click)
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            calibrazione.inizializza(frame.shape[1], frame.shape[0])
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mani = detector.detect(img).hand_landmarks

            if stato["calibrazione_attiva"]:
                controllore_cursore.reset()
                if stato["sinistro_premuto"]:
                    tasto_mouse("sinistro", False)
                    stato["sinistro_premuto"] = False
                stato["destro_premuto"] = False
                stato["pugno"] = False
                stato["pugno_da"] = None
                stato["pugno_eseguito"] = False
                stato["gesto"] = "Trascina gli angoli per calibrare"
            elif mani:
                mano = mani[0]
                muovi_cursore(mano, controllore_cursore, calibrazione)
                scala = scala_mano(mano)
                if scala > 0:
                    chiusa = pugno(mano)
                    destro = pinch_destro(
                        mano,
                        scala,
                        TOLLERANZA_PINCH_RILASCIO
                        if stato["destro_premuto"] else TOLLERANZA_PINCH,
                    ) and not chiusa
                    sinistro = pinch_sinistro(
                        mano,
                        scala,
                        TOLLERANZA_PINCH_RILASCIO
                        if stato["sinistro_premuto"] else TOLLERANZA_PINCH,
                    ) and not destro and not chiusa

                    if destro and not stato["destro_premuto"]:
                        tasto_mouse("destro", True)
                        tasto_mouse("destro", False)
                    stato["destro_premuto"] = destro

                    if sinistro != stato["sinistro_premuto"]:
                        tasto_mouse("sinistro", sinistro)
                        stato["sinistro_premuto"] = sinistro

                    if chiusa:
                        if stato["pugno_da"] is None:
                            stato["pugno_da"] = time.monotonic()
                        elif (not stato["pugno_eseguito"]
                              and time.monotonic() - stato["pugno_da"] >= TEMPO_PUGNO):
                            chiudi_finestra_attiva()
                            stato["pugno_eseguito"] = True
                    else:
                        stato["pugno_da"] = None
                        stato["pugno_eseguito"] = False
                    stato["pugno"] = chiusa
                    stato["gesto"] = (
                        "Pugno: mantieni 1s" if chiusa and not stato["pugno_eseguito"]
                        else "Pugno" if chiusa
                        else "Click destro" if destro
                        else "Click sinistro" if sinistro
                        else "Mano aperta"
                    )
                else:
                    controllore_cursore.reset()
                    if stato["sinistro_premuto"]:
                        tasto_mouse("sinistro", False)
                        stato["sinistro_premuto"] = False
                    stato["destro_premuto"] = False
                    stato["pugno"] = False
                    stato["pugno_da"] = None
                    stato["pugno_eseguito"] = False
                    stato["gesto"] = "Mano non rilevata"
            else:
                controllore_cursore.reset()
                if stato["sinistro_premuto"]:
                    tasto_mouse("sinistro", False)
                    stato["sinistro_premuto"] = False
                stato["destro_premuto"] = False
                stato["pugno"] = False
                stato["pugno_da"] = None
                stato["pugno_eseguito"] = False
                stato["gesto"] = "Mano non rilevata"

            for mano in mani:
                disegna_mano(frame, mano, stato["mostra_numeri"])

            etichetta = "Nascondi numeri" if stato["mostra_numeri"] else "Mostra numeri"
            cv2.rectangle(frame, (10, 10), (190, 50), BLU_SCURO, -1)
            cv2.putText(frame, etichetta, (20, 37), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, BIANCO, 1, cv2.LINE_AA)
            etichetta_calibrazione = (
                "Termina calibrazione" if stato["calibrazione_attiva"] else "Calibra cursore"
            )
            cv2.rectangle(frame, (200, 10), (370, 50), BLU_SCURO, -1)
            cv2.putText(frame, etichetta_calibrazione, (207, 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, BIANCO, 1, cv2.LINE_AA)
            if stato["calibrazione_attiva"]:
                calibrazione.disegna(frame)
            cv2.putText(frame, stato["gesto"], (10, 78), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, BLU_SCURO, 2, cv2.LINE_AA)
            cv2.imshow("Mani", frame)
            if cv2.waitKey(1) == 27:  # ESC per uscire
                break
    finally:
        if stato["sinistro_premuto"]:
            tasto_mouse("sinistro", False)
        cap.release()
        cv2.destroyAllWindows()