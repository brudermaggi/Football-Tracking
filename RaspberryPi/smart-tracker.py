import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import socket
import pickle
import csv
import time
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

# ==================== KONFIGURATION ====================
ESP32_IP = "192.168.4.1"      
ESP32_PORT = 4210             

MODEL="runs/detect/Yolo26n/weights/best.pt"

WEBCAM_INDEX = 0              
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# !!! ZURÜCK AUF BALL: COCO-ID für "sports ball" ist 32 !!!
# 0 = Ball
# 1 = Player
# 2 = Referee
TARGET_CLASS_ID = 1
PLAYER_CLASS_ID = 1           # Klasse für Spieler (Jersey-Farben-Extraktion)

KP = 0.02                     
INVERT_PAN = True            
INVERT_TILT = False           

PICKLE_FILENAME = "tracking_data.pkl"
CSV_FILENAME = "camera_movement.csv"

# Maximal erlaubte Frames, die das Ziel unsichtbar sein darf, bevor die ID gelöscht wird
MAX_LOST_FRAMES = 20          

pan_angle = 90.0
tilt_angle = 90.0
# =======================================================

# ── Jersey-Farben-Extraktion ──────────────────────────────────────────────────
# Cache: track_id -> BGR-Farbliste  (K-Means läuft nur einmal pro Spieler-ID)
jersey_cache: dict = {}

def get_jersey_color(frame: np.ndarray, bbox: list, track_id: int) -> list:
    """
    Dominante Trikotfarbe per K-Means (k=2) auf der oberen Bbox-Hälfte.
    Ergebnis wird unter track_id gecacht, sodass K-Means nur einmal pro
    Spieler-Sitzung läuft.
    Gibt BGR-Liste [B, G, R] zurück.
    """
    if track_id in jersey_cache:
        return jersey_cache[track_id]

    x1 = max(0, int(bbox[0])); y1 = max(0, int(bbox[1]))
    x2 = int(bbox[2]);          y2 = int(bbox[3])
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return [128, 128, 128]

    # Obere Hälfte = Trikot (nicht Hose/Boden)
    top = crop[: crop.shape[0] // 2, :]
    if top.size == 0:
        top = crop

    # Auf kleines Thumbnail skalieren → deutlich schneller auf dem Pi
    thumb = cv2.resize(top, (20, 10), interpolation=cv2.INTER_AREA)
    px = thumb.reshape(-1, 3).astype(np.float32)

    km = KMeans(n_clusters=2, n_init=1, random_state=0).fit(px)
    lbl = km.labels_.reshape(10, 20)

    # Ecken-Voting: Hintergrundcluster bestimmen
    corners = [lbl[0, 0], lbl[0, -1], lbl[-1, 0], lbl[-1, -1]]
    bg_cluster = max(set(corners), key=corners.count)
    fg_cluster = 1 - bg_cluster

    color = km.cluster_centers_[fg_cluster].tolist()  # BGR
    jersey_cache[track_id] = color
    return color
# ─────────────────────────────────────────────────────────────────────────────

# Variablen für das SORT/ByteTrack ID-Locking
tracked_id = None
lost_frame_counter = 0

tracking_history = []  
csv_movement_data = [] 
frame_counter = 0

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
model = YOLO(MODEL)
cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("[FEHLER] Kamera konnte nicht geöffnet werden.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

CENTER_X = FRAME_WIDTH // 2
CENTER_Y = FRAME_HEIGHT // 2

print("[INFO] SORT-Tracking aktiv. Daten werden im Hintergrund gesammelt...")
print("[INFO] Drücke 'q' im Videofenster zum Beenden und Speichern.\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_counter += 1
        
        # !!! NEU: model.track() statt model() aktiviert den SORT/ByteTrack Algorithmus !!!
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        annotated_frame = results[0].plot()
        
        ball_detected = False
        target_box = None
        current_target_id = None
        error_x, error_y = 0, 0
        conf = 0.0
        bbox = [0, 0, 0, 0]

        # Prüfen, ob Objekte vom Tracker erfasst wurden
        if results[0].boxes is not None and results[0].boxes.id is not None:
            
            # Schauen, ob unser aktuell gelocktes Ziel noch im Bild ist
            if tracked_id is not None:
                for box in results[0].boxes:
                    box_id = int(box.id[0])
                    cls_id = int(box.cls[0])
                    if box_id == tracked_id and cls_id == TARGET_CLASS_ID:
                        target_box = box
                        ball_detected = True
                        break
            
            # Wenn kein Ziel gelockt ist ODER das gelockte Ziel verloren ging: Such neuen Ball
            if not ball_detected:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == TARGET_CLASS_ID:
                        target_box = box
                        tracked_id = int(box.id[0]) # Lock auf diese neue ID setzen
                        ball_detected = True
                        lost_frame_counter = 0
                        print(f"[LOCK] Neues Ziel fixiert: Ball #{tracked_id}")
                        break

        # Logik für den Fall, dass das gelockte Ziel in diesem Frame fehlt
        if ball_detected:
            lost_frame_counter = 0 # Counter zurücksetzen, da Ziel da ist
            
            # Bounding Box Daten extrahieren
            x1, y1, x2, y2 = map(int, target_box.xyxy[0])
            bbox = [x1, y1, x2, y2]
            conf = float(target_box.conf[0])
            current_target_id = tracked_id
            
            # Mittelpunkt & Pixelfehler berechnen
            bx = (x1 + x2) // 2
            by = (y1 + y2) // 2
            error_x = bx - CENTER_X
            error_y = by - CENTER_Y
            
            # Winkel berechnen mit Invertierungs-Bools
            pan_direction = -1 if INVERT_PAN else 1
            tilt_direction = 1 if INVERT_TILT else -1

            pan_angle += (error_x * KP) * pan_direction
            tilt_angle += (error_y * KP) * tilt_direction
            
            pan_angle = max(0.0, min(180.0, pan_angle))
            tilt_angle = max(0.0, min(180.0, tilt_angle))
        else:
            if tracked_id is not None:
                lost_frame_counter += 1
                # Wenn das Ziel zu lange weg ist, gib den Lock wieder frei
                if lost_frame_counter > MAX_LOST_FRAMES:
                    print(f"[LOST] Ball #{tracked_id} dauerhaft verloren. Suche neues Ziel...")
                    tracked_id = None

        # --- DATEN EXPORTIEREN ---
        current_time = time.time()

        # Alle Spieler-Bboxen dieses Frames mit gecachter Jersey-Farbe sammeln
        players_in_frame = {}
        if results[0].boxes is not None and results[0].boxes.id is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id == PLAYER_CLASS_ID:
                    pid   = int(box.id[0])
                    pbbox = list(map(int, box.xyxy[0]))
                    color = get_jersey_color(frame, pbbox, pid)
                    players_in_frame[pid] = {
                        "bbox":             pbbox,
                        "jersey_color_bgr": color,
                    }

        # 1. Pickle (Nur wenn Ball getrackt wurde)
        if ball_detected:
            tracking_history.append({
                "frame":      frame_counter,
                "timestamp":  current_time,
                "track_id":   current_target_id,
                "bbox":       bbox,
                "center":     [bx, by],
                "confidence": conf,
                "sent_angles": [int(pan_angle), int(tilt_angle)],
                "players":    players_in_frame,   # neu: Spieler + Trikotfarben
            })
        
        # 2. CSV (Lückenloser Verlauf für jeden Frame)
        csv_movement_data.append([
            frame_counter, 
            current_time, 
            current_target_id if ball_detected else "None",
            error_x, 
            error_y, 
            int(pan_angle), 
            int(tilt_angle),
            1 if ball_detected else 0
        ])

        # UDP an ESP32 senden
        packet_string = f"{int(pan_angle)},{int(tilt_angle)}"
        sock.sendto(packet_string.encode('utf-8'), (ESP32_IP, ESP32_PORT))

        # Konsolen-Output inkl. Tracking ID
        status = f"TRACKING #{tracked_id}" if ball_detected else "SEARCHING...   "
        print(f"[{status}] Error X/Y: {error_x:4d},{error_y:4d} | Servo P/T: {int(pan_angle):3d}°,{int(tilt_angle):3d}°")

        # UI Kreuz zeichnen
        cv2.line(annotated_frame, (CENTER_X - 10, CENTER_Y), (CENTER_X + 10, CENTER_Y), (255, 0, 0), 2)
        cv2.line(annotated_frame, (CENTER_X, CENTER_Y - 10), (CENTER_X, CENTER_Y + 10), (255, 0, 0), 2)
        cv2.putText(annotated_frame, f"Winkel: {packet_string} | ID: {tracked_id}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("YOLO SORT/ByteTrack Tracker", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    sock.close()
    
    print("\n" + "="*40)
    if tracking_history:
        print(f"[INFO] Schreibe {len(tracking_history)} Erkennungen in '{PICKLE_FILENAME}'...")
        with open(PICKLE_FILENAME, "wb") as f:
            pickle.dump(tracking_history, f)
    
    if csv_movement_data:
        print(f"[INFO] Schreibe {len(csv_movement_data)} Zeilen in '{CSV_FILENAME}'...")
        with open(CSV_FILENAME, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Frame", "Timestamp", "Track_ID", "Error_X", "Error_Y", "Servo_Pan", "Servo_Tilt", "Object_Detected"])
            writer.writerows(csv_movement_data)
            
    print("[ERFOLG] Alle Daten sicher gespeichert!")
    print("="*40)