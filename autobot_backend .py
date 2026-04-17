"""
AutoBot Dashboard Backend
- MQTT bridge for ROS2 topics (/odom, /cmd_vel)
- OpenCV color detection via Logitech C270
- Flask HTTP server for dashboard API
"""
from flask import send_from_directory
import os
import cv2
import json
import time
import base64
import threading
import numpy as np
from datetime import datetime
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import paho.mqtt.client as mqtt

#Config
MQTT_BROKER = "localhost"       # Change to Raspberry Pi IP
MQTT_PORT   = 1883
MQTT_TOPICS = {
    "odom":    "/odom",
    "cmd_vel": "/cmd_vel",
    "eta":     "/autobot/eta",
    "stop":    "/autobot/stop",
}
CAMERA_INDEX   = 0              # Logitech C270 index
SUCCESS_FOLDER = "images_success"
FLASK_PORT     = 5000

#State
state = {
    "odom": {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
    },
    "cmd_vel": {
        "linear_x": 0.0, "linear_y": 0.0,
        "angular_z": 0.0,
    },
    "eta": {"seconds": 0, "method": "N/A"},
    "last_detection": None,
    "mqtt_connected": False,
}

#Ensure output folder exists
os.makedirs(SUCCESS_FOLDER, exist_ok=True)

#MQTT
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        state["mqtt_connected"] = True
        print("[MQTT] Connected to broker")
        for topic in MQTT_TOPICS.values():
            client.subscribe(topic)
    else:
        print(f"[MQTT] Connection failed: {rc}")

def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
        topic   = msg.topic

        if topic == MQTT_TOPICS["odom"]:
            pos = payload.get("pose", {}).get("pose", {}).get("position", {})
            vel = payload.get("twist", {}).get("twist", {}).get("linear", {})
            state["odom"].update({
                "x": round(pos.get("x", 0), 3),
                "y": round(pos.get("y", 0), 3),
                "z": round(pos.get("z", 0), 3),
                "vx": round(vel.get("x", 0), 3),
                "vy": round(vel.get("y", 0), 3),
                "vz": round(vel.get("z", 0), 3),
            })
        elif topic == MQTT_TOPICS["cmd_vel"]:
            lin = payload.get("linear", {})
            ang = payload.get("angular", {})
            state["cmd_vel"].update({
                "linear_x":  round(lin.get("x", 0), 3),
                "linear_y":  round(lin.get("y", 0), 3),
                "angular_z": round(ang.get("z", 0), 3),
            })
        elif topic == MQTT_TOPICS["eta"]:
            state["eta"].update({
                "seconds": payload.get("seconds", 0),
                "method":  payload.get("method", "N/A"),
            })
    except Exception as e:
        print(f"[MQTT] Parse error: {e}")

mqtt_client = mqtt.Client()
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message

def start_mqtt():
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client.loop_forever()
    except Exception as e:
        print(f"[MQTT] Could not connect: {e}")

#Color Detection
def detect_color(image):
    """
    Detect if the object is black or not-black.
    Returns: dict with color, rack, bbox coordinates
    """
    h, w = image.shape[:2]

    # 2x2 bounding box: centre quadrant
    x1, y1 = w // 4, h // 4
    x2, y2 = 3 * w // 4, 3 * h // 4
    roi = image[y1:y2, x1:x2]

    # Convert to HSV and compute brightness
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mean_v = np.mean(hsv[:, :, 2])   # Value channel

    is_black = mean_v < 50           # Threshold: adjust if needed
    color    = "black" if is_black else "not-black"
    rack     = "Rack 1" if is_black else "Rack 4"

    return {
        "color":     color,
        "rack":      rack,
        "mean_brightness": round(float(mean_v), 2),
        "bbox":      {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

def capture_and_detect():
    """Capture from camera, run detection, save if successful."""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        return {"error": "Camera not available"}

    ret, frame = cap.read()
    cap.release()

    if not ret:
        return {"error": "Failed to capture frame"}

    result = detect_color(frame)

    # Draw bounding box on image
    b = result["bbox"]
    annotated = frame.copy()
    cv2.rectangle(annotated, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 255, 0), 2)
    label = f"{result['color'].upper()} → {result['rack']}"
    cv2.putText(annotated, label, (b["x1"], b["y1"] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Save to success folder
    fname = f"{SUCCESS_FOLDER}/capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(fname, annotated)
    result["saved_as"] = fname

    # Encode thumbnail for dashboard preview
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    result["image_b64"] = base64.b64encode(buf).decode("utf-8")

    state["last_detection"] = result
    return result

#Flask API
app = Flask(__name__, static_folder=".")
CORS(app)

@app.route("/api/status")
def api_status():
    return jsonify({
        "odom":           state["odom"],
        "cmd_vel":        state["cmd_vel"],
        "eta":            state["eta"],
        "mqtt_connected": state["mqtt_connected"],
        "last_detection": {k: v for k, v in (state["last_detection"] or {}).items()
                           if k != "image_b64"},
    })

@app.route("/api/capture", methods=["POST"])
def api_capture():
    result = capture_and_detect()
    return jsonify(result)

@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Publish stop command via MQTT."""
    payload = json.dumps({"command": "STOP", "timestamp": time.time()})
    mqtt_client.publish(MQTT_TOPICS["stop"], payload)
    print("[STOP] Emergency stop published")
    return jsonify({"status": "STOP command sent"})

@app.route("/api/last_image")
def api_last_image():
    d = state.get("last_detection")
    if d and "image_b64" in d:
        return jsonify({"image_b64": d["image_b64"], "result": {
            k: v for k, v in d.items() if k != "image_b64"
        }})
    return jsonify({"error": "No image captured yet"})

@app.route("/")
def serve_dashboard():
    return send_from_directory(".", "autobot_dashboard(1).html")

#Entry Point
if __name__ == "__main__":
    print("=" * 50)
    print("  AutoBot Dashboard Backend")
    print(f"  MQTT Broker : {MQTT_BROKER}:{MQTT_PORT}")
    print(f"  Dashboard   : http://localhost:{FLASK_PORT}")
    print(f"  Images      : ./{SUCCESS_FOLDER}/")
    print("=" * 50)

    mqtt_thread = threading.Thread(target=start_mqtt, daemon=True)
    mqtt_thread.start()

    app.run(host="0.0.0.0", port=FLASK_PORT, debug=False)
