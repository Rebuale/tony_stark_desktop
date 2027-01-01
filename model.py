import ctypes
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Collegamenti tra i 21 punti, come nello schema
CONNESSIONI = (
    (0, 1), (1, 2), (2, 3), (3, 4),           # pollice
    (0, 5), (5, 6), (6, 7), (7, 8),           # indice
    (5, 9), (9, 10), (10, 11), (11, 12),      # medio
    (9, 13), (13, 14), (14, 15), (15, 16),    # anulare
    (13, 17), (17, 18), (18, 19), (19, 20),   # mignolo
    (0, 17),                                  # base del palmo
)
PUNTE = {4, 8, 12, 16, 20}

# Colori in formato BGR
BLU = (232, 115, 26)
BLU_SCURO = (168, 77, 23)
BIANCO = (255, 255, 255)

TOLLERANZA_PINCH = 0.30
TOLLERANZA_PINCH_RILASCIO = 0.40  # più alta della pressione: evita click a raffica
RAPPORTO_DITA_PUGNO = 0.9
TEMPO_PUGNO = 0.8
TEMPO_CLICK_DESTRO = 0.2
TEMPO_TRASCINAMENTO_SINISTRO = 0.2
PIXEL_PER_SCATTO_SCROLL = 20
ZONA_MORTA_CURSORE = 2
TEMPO_RISPOSTA_CURSORE = 0.12
VELOCITA_MASSIMA_CURSORE = 2500
SW_MINIMIZE = 6

LARGHEZZA_CAMERA, ALTEZZA_CAMERA = 640, 480
MODELLO = Path(__file__).with_name("hand_landmarker.task")

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()
ORIGINE_SCHERMO_X = user32.GetSystemMetrics(76)
ORIGINE_SCHERMO_Y = user32.GetSystemMetrics(77)
LARGHEZZA_SCHERMO = user32.GetSystemMetrics(78)
ALTEZZA_SCHERMO = user32.GetSystemMetrics(79)


def pinch_destro(p, soglia):
    return max(
        math.dist(p[4], p[8]),
        math.dist(p[4], p[12]),
        math.dist(p[8], p[12]),
    ) <= soglia


def pinch_sinistro(p, soglia):
    return math.dist(p[4], p[8]) <= soglia


def pugno(p):
    return all(
        math.dist(p[punta], p[0]) < math.dist(p[snodo], p[0]) * RAPPORTO_DITA_PUGNO
        for punta, snodo in ((8, 6), (12, 10), (16, 14), (20, 18))
    )


class ControlloreCursore:
    def __init__(self):
        self.reset()

    def reset(self):
        self.posizione = None
        self.ultimo_aggiornamento = None

    def aggiorna(self, x, y):
        adesso = time.perf_counter()
        if self.posizione is None:
            self.posizione = (float(x), float(y))
        else:
            dt = min(adesso - self.ultimo_aggiornamento, 0.05)
            guadagno = 1 - math.exp(-dt / TEMPO_RISPOSTA_CURSORE)
            cx, cy = self.posizione
            dx, dy = x - cx, y - cy
            distanza = math.hypot(dx, dy)
            if distanza > ZONA_MORTA_CURSORE:
                # Limite sul vettore: la velocità è uguale in tutte le direzioni
                fattore = min(guadagno, VELOCITA_MASSIMA_CURSORE * dt / distanza)
                self.posizione = (cx + dx * fattore, cy + dy * fattore)

        self.ultimo_aggiornamento = adesso
        return round(self.posizione[0]), round(self.posizione[1])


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
        self.bounds = (sinistra, alto,
                       sinistra + larghezza_area, alto + altezza_area)

    def angoli(self):
        sinistra, alto, destra, basso = self.bounds
        return ((sinistra, alto), (destra, alto),
                (sinistra, basso), (destra, basso))

    def inizia_trascinamento(self, x, y):
        for indice, (cx, cy) in enumerate(self.angoli()):
            if math.hypot(x - cx, y - cy) <= 16:
                self.angolo_trascinato = indice
                return

    def trascina(self, x, y):
        if self.angolo_trascinato is None:
            return

        sinistra, alto, destra, basso = self.bounds
        a_sinistra = self.angolo_trascinato in (0, 2)
        in_alto = self.angolo_trascinato in (0, 1)
        # L'angolo opposto resta fermo
        ax = destra if a_sinistra else sinistra
        ay = basso if in_alto else alto
        larghezza = min(max(abs(x - ax), 40), ax if a_sinistra else self.larghezza - ax)
        altezza = min(max(abs(y - ay), 40), ay if in_alto else self.altezza - ay)

        if a_sinistra:
            sinistra = ax - larghezza
        else:
            destra = ax + larghezza
        if in_alto:
            alto = ay - altezza
        else:
            basso = ay + altezza
        self.bounds = (sinistra, alto, destra, basso)

    def disegna(self, frame):
        sinistra, alto, destra, basso = self.bounds
        cv2.rectangle(frame, (sinistra, alto), (destra, basso), BLU, 2, cv2.LINE_AA)
        for punto in self.angoli():
            cv2.circle(frame, punto, 9, BIANCO, -1, cv2.LINE_AA)
            cv2.circle(frame, punto, 9, BLU_SCURO, 2, cv2.LINE_AA)


def muovi_cursore(landmarks, controllore, calibrazione):
    sinistra, alto, destra, basso = calibrazione.bounds
    x_norm = (landmarks[0].x * calibrazione.larghezza - sinistra) / max(destra - sinistra, 1)
    y_norm = (landmarks[0].y * calibrazione.altezza - alto) / max(basso - alto, 1)
    x = ORIGINE_SCHERMO_X + min(
        max(int(x_norm * LARGHEZZA_SCHERMO), 0), LARGHEZZA_SCHERMO - 1)
    y = ORIGINE_SCHERMO_Y + min(
        max(int(y_norm * ALTEZZA_SCHERMO), 0), ALTEZZA_SCHERMO - 1)
    # Se Windows rifiuta lo spostamento (es. schermata di blocco) non si esce
    user32.SetCursorPos(*controllore.aggiorna(x, y))


def tasto_mouse(pulsante, premuto):
    down, up = {"sinistro": (0x0002, 0x0004), "destro": (0x0008, 0x0010)}[pulsante]
    user32.mouse_event(down if premuto else up, 0, 0, 0, 0)


def scroll_mouse(delta):
    user32.mouse_event(0x0800, 0, 0, delta, 0)


def chiudi_finestra_attiva():
    for tasto, flag in ((0x12, 0), (0x73, 0), (0x73, 2), (0x12, 2)):  # ALT+F4
        user32.keybd_event(tasto, 0, flag, 0)


def minimizza_finestra_attiva():
    user32.ShowWindow(user32.GetForegroundWindow(), SW_MINIMIZE)


class ControlloreGesti:
    def __init__(self):
        self.sinistro_premuto = False
        self.sinistro_mouse_premuto = False
        self.rilascia("Nessun gesto")

    def rilascia(self, gesto):
        """Rilascia il mouse e azzera lo stato dei gesti."""
        if self.sinistro_mouse_premuto:
            tasto_mouse("sinistro", False)
        self.sinistro_premuto = False
        self.sinistro_mouse_premuto = False
        self.sinistro_da = None
        self.destro_premuto = False
        self.destro_da = None
        self.scroll_destro = False
        self.ultimo_y_scroll = None
        self.accumulo_scroll = 0
        self.blocca_sinistro = False
        self.pugno_da = None
        self.pugno_eseguito = False
        self.gesto = gesto

    def aggiorna(self, p, scala):
        chiusa = pugno(p)
        premi = scala * TOLLERANZA_PINCH
        molla = scala * TOLLERANZA_PINCH_RILASCIO

        destro = not chiusa and pinch_destro(p, molla if self.destro_premuto else premi)
        # Dopo un click destro, il sinistro aspetta che indice e pollice si separino
        if destro:
            self.blocca_sinistro = True
        elif not pinch_sinistro(p, molla):
            self.blocca_sinistro = False
        sinistro = (
            not chiusa and not destro and not self.blocca_sinistro
            and pinch_sinistro(p, molla if self.sinistro_premuto else premi)
        )

        adesso = time.monotonic()
        y_scroll = p[0][1] * ALTEZZA_CAMERA
        if destro and not self.destro_premuto:
            self.destro_da = adesso
            self.ultimo_y_scroll = y_scroll
            self.accumulo_scroll = 0
        elif destro:
            if adesso - self.destro_da >= TEMPO_CLICK_DESTRO:
                self.scroll_destro = True
            if self.scroll_destro:
                self.accumulo_scroll += y_scroll - self.ultimo_y_scroll
                scatti = int(self.accumulo_scroll / PIXEL_PER_SCATTO_SCROLL)
                if scatti:
                    scroll_mouse(scatti * 120)
                    self.accumulo_scroll -= scatti * PIXEL_PER_SCATTO_SCROLL
            self.ultimo_y_scroll = y_scroll
        elif self.destro_premuto:
            if adesso - self.destro_da < TEMPO_CLICK_DESTRO and not self.scroll_destro:
                tasto_mouse("destro", True)
                tasto_mouse("destro", False)
            self.destro_da = None
            self.scroll_destro = False
            self.ultimo_y_scroll = None
            self.accumulo_scroll = 0
        self.destro_premuto = destro

        if sinistro and not self.sinistro_premuto:
            self.sinistro_da = adesso
        if sinistro:
            if (not self.sinistro_mouse_premuto
                    and adesso - self.sinistro_da >= TEMPO_TRASCINAMENTO_SINISTRO):
                tasto_mouse("sinistro", True)
                self.sinistro_mouse_premuto = True
        elif self.sinistro_premuto:
            if self.sinistro_mouse_premuto:
                tasto_mouse("sinistro", False)
                self.sinistro_mouse_premuto = False
            else:
                tasto_mouse("sinistro", True)
                tasto_mouse("sinistro", False)
            self.sinistro_da = None
        self.sinistro_premuto = sinistro

        if chiusa:
            if self.pugno_da is None:
                self.pugno_da = adesso
            elif not self.pugno_eseguito and adesso - self.pugno_da >= TEMPO_PUGNO:
                chiudi_finestra_attiva()
                self.pugno_eseguito = True
            self.gesto = "Pugno" if self.pugno_eseguito else "Pugno: mantieni"
        else:
            if self.pugno_da is not None and not self.pugno_eseguito:
                if adesso - self.pugno_da < TEMPO_PUGNO:
                    minimizza_finestra_attiva()
                else:
                    chiudi_finestra_attiva()
            self.pugno_da = None
            self.pugno_eseguito = False
            self.gesto = ("Scroll" if destro and self.scroll_destro
                          else "Click destro" if destro
                          else "Click sinistro" if sinistro
                          else "Mano aperta")


def disegna_mano(frame, landmarks, mostra_numeri=True):
    h, w = frame.shape[:2]
    punti = [(int(p.x * w), int(p.y * h)) for p in landmarks]

    for a, b in CONNESSIONI:
        cv2.line(frame, punti[a], punti[b], BLU, 3, cv2.LINE_AA)

    raggio = 11 if mostra_numeri else 5
    for i, (x, y) in enumerate(punti):
        colore = BLU_SCURO if i == 0 else BLU if i in PUNTE else BIANCO
        cv2.circle(frame, (x, y), raggio, colore, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), raggio, BLU, 2 if mostra_numeri else 1, cv2.LINE_AA)

        if mostra_numeri:
            testo = str(i)
            (tw, th), _ = cv2.getTextSize(testo, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(frame, testo, (x - tw // 2, y + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        BIANCO if colore != BIANCO else BLU_SCURO, 1, cv2.LINE_AA)


def disegna_pulsante(frame, x1, x2, testo, dimensione):
    cv2.rectangle(frame, (x1, 10), (x2, 50), BLU_SCURO, -1)
    cv2.putText(frame, testo, (x1 + 8, 37), cv2.FONT_HERSHEY_SIMPLEX,
                dimensione, BIANCO, 1, cv2.LINE_AA)


def apri_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGHEZZA_CAMERA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTEZZA_CAMERA)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # meno fotogrammi vecchi in coda
    if not cap.isOpened():
        raise RuntimeError("Impossibile aprire la webcam")
    return cap


def main():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODELLO)),
        running_mode=vision.RunningMode.VIDEO,  # segue la mano tra i fotogrammi
        num_hands=1,
    )
    cursore = ControlloreCursore()
    calibrazione = CalibrazioneCursore()
    gesti = ControlloreGesti()
    interfaccia = {"mostra_numeri": True, "calibrazione_attiva": False}

    def gestisci_click(evento, x, y, flags, _param):
        if evento == cv2.EVENT_LBUTTONDOWN:
            if 10 <= x <= 190 and 10 <= y <= 50:
                interfaccia["mostra_numeri"] = not interfaccia["mostra_numeri"]
            elif 200 <= x <= 370 and 10 <= y <= 50:
                interfaccia["calibrazione_attiva"] = not interfaccia["calibrazione_attiva"]
            elif interfaccia["calibrazione_attiva"]:
                calibrazione.inizia_trascinamento(x, y)
        elif evento == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            if interfaccia["calibrazione_attiva"]:
                calibrazione.trascina(x, y)
        elif evento == cv2.EVENT_LBUTTONUP:
            calibrazione.angolo_trascinato = None

    with vision.HandLandmarker.create_from_options(options) as detector:
        cap = apri_camera()
        cv2.namedWindow("Mani")
        cv2.setMouseCallback("Mani", gestisci_click)
        timestamp_ms = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                calibrazione.inizializza(w, h)
                img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                # La modalità VIDEO richiede tempi sempre crescenti
                timestamp_ms = max(timestamp_ms + 1, int(time.monotonic() * 1000))
                mani = detector.detect_for_video(img, timestamp_ms).hand_landmarks
                mano = mani[0] if mani else None

                punti, scala = None, 0
                if mano:
                    # Corregge le proporzioni: x e y nella stessa unità
                    punti = [(p.x * w / h, p.y) for p in mano]
                    scala = math.dist(punti[0], punti[9])

                if interfaccia["calibrazione_attiva"]:
                    cursore.reset()
                    gesti.rilascia("Trascina gli angoli per calibrare")
                elif scala > 0:
                    muovi_cursore(mano, cursore, calibrazione)
                    gesti.aggiorna(punti, scala)
                else:
                    cursore.reset()
                    gesti.rilascia("Mano non rilevata")

                if mano:
                    disegna_mano(frame, mano, interfaccia["mostra_numeri"])

                disegna_pulsante(
                    frame, 10, 190,
                    "Nascondi numeri" if interfaccia["mostra_numeri"] else "Mostra numeri",
                    0.55)
                disegna_pulsante(
                    frame, 200, 370,
                    "Termina calibrazione" if interfaccia["calibrazione_attiva"]
                    else "Calibra cursore",
                    0.48)
                if interfaccia["calibrazione_attiva"]:
                    calibrazione.disegna(frame)
                cv2.putText(frame, gesti.gesto, (10, 78), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, BLU_SCURO, 2, cv2.LINE_AA)
                cv2.imshow("Mani", frame)
                if cv2.waitKey(1) == 27:  # ESC per uscire
                    break
        finally:
            gesti.rilascia("Uscita")
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()