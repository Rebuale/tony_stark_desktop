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


def disegna_mano(frame, landmarks):
    h, w = frame.shape[:2]
    punti = [(int(p.x * w), int(p.y * h)) for p in landmarks]

    for a, b in CONNESSIONI:
        cv2.line(frame, punti[a], punti[b], BLU, 3, cv2.LINE_AA)

    for i, (x, y) in enumerate(punti):
        pieno = i == 0 or i in PUNTE
        colore = BLU_SCURO if i == 0 else BLU if i in PUNTE else BIANCO
        cv2.circle(frame, (x, y), 11, colore, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 11, BLU, 2, cv2.LINE_AA)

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
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for mano in detector.detect(img).hand_landmarks:
            disegna_mano(frame, mano)

        cv2.imshow("Mani", frame)
        if cv2.waitKey(1) == 27:  # ESC per uscire
            break

    cap.release()
    cv2.destroyAllWindows()