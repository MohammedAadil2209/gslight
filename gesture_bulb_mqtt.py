
import cv2
from matplotlib.pylab import square
import mediapipe as mp
import paho.mqtt.client as mqtt
import time

BROKER        = "broker.hivemq.com"
PORT          = 1883
TOPIC         = "gesture/bulb"
SEND_INTERVAL = 0.6
CONFIDENCE    = 0.7


client = mqtt.Client(client_id="python-gesture-controller")

def on_connect(c, userdata, flags, rc):
    if rc == 0:
        print(f"[INFO] Connected to MQTT broker at {BROKER}")
    else:
        print(f"[ERROR] MQTT connection failed, rc={rc}")

client.on_connect = on_connect
client.connect(BROKER, PORT, keepalive=60)
client.loop_start()


mp_hands  = mp.solutions.hands
mp_draw   = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=CONFIDENCE,
    min_tracking_confidence=CONFIDENCE,
)

FINGER_TIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_TIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
    mp_hands.HandLandmark.RING_FINGER_TIP,
    mp_hands.HandLandmark.PINKY_TIP,
]
FINGER_PIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_PIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
    mp_hands.HandLandmark.RING_FINGER_PIP,
    mp_hands.HandLandmark.PINKY_PIP,
]
THUMB_TIP = mp_hands.HandLandmark.THUMB_TIP
THUMB_IP  = mp_hands.HandLandmark.THUMB_IP


def count_fingers(landmarks) -> int:
    lm = landmarks.landmark
    count = 0
    if lm[THUMB_TIP].x < lm[THUMB_IP].x:
        count += 1
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip].y < lm[pip].y:
            count += 1
    return count


def finger_to_command(fingers: int):
    mapping = {
        0: ("OFF",    "OFF"),
        1: ("DIM:30", "DIM 30%"),
        2: ("DIM:70", "DIM 70%"),
        3: ("DIM:50", "DIM 50%"),
        5: ("ON",     "ON (full)"),
    }
    return mapping.get(fingers, (None, None))


def draw_ui(frame, fingers: int, label: str, ok: bool):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.putText(frame, f"Fingers: {fingers}", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    color = (0, 200, 80) if ok else (0, 140, 255)
    cv2.putText(frame, f"Command: {label}", (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    dot_color = (0, 220, 80) if ok else (0, 80, 220)
    cv2.circle(frame, (w - 25, 35), 12, dot_color, -1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    last_send  = 0.0
    last_cmd   = ""
    last_label = "—"
    last_ok    = True

    print("[INFO] Gesture detection running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        fingers = -1
        if result.multi_hand_landmarks:
            hand_lms = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(
                frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )
            fingers = count_fingers(hand_lms)
            cmd, label = finger_to_command(fingers)

            now = time.time()
            if cmd and cmd != last_cmd and (now - last_send) >= SEND_INTERVAL:
                result_mqtt = client.publish(TOPIC, cmd)
                ok = result_mqtt.rc == 0
                last_send  = now
                last_cmd   = cmd
                last_label = label
                last_ok    = ok
                status = "OK" if ok else "FAIL"
                print(f"[{status}] Fingers={fingers} → {label}  (MQTT: {cmd})")

        draw_ui(frame, max(fingers, 0), last_label, last_ok)
        square = cv2.resize(frame, (640, 480))
        cv2.imshow("Gesture Bulb — MQTT", square)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # q or ESC
          break

    client.loop_stop()
    client.disconnect()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")


if __name__ == "__main__":
    main()