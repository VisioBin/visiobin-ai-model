"""VisioBin edge node - Pi Camera + YOLOv8 ONNX + ESP32 UART + MJPEG in one process."""
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort
import requests
from picamera2 import Picamera2

from env_config import load_root_env, require_env

load_root_env()

ONNX        = os.environ.get("VISIOBIN_ONNX", "best.onnx")
CLASSIFY    = require_env("VISIOBIN_BACKEND")
API_BASE    = os.environ.get("VISIOBIN_BACKEND_API_BASE", "").rstrip("/")
API_KEY     = require_env("API_KEY")
BIN_ID      = os.environ.get("VISIOBIN_BIN_ID", "VBIN-01")
THRESHOLD   = float(os.environ.get("VISIOBIN_THRESHOLD", "0.75"))
COOLDOWN    = float(os.environ.get("VISIOBIN_COOLDOWN", "3.0"))
UART_PORT   = os.environ.get("VISIOBIN_UART_PORT", "/dev/ttyUSB0")
UART_BAUD   = int(os.environ.get("VISIOBIN_UART_BAUD", "115200"))
INTERVAL    = float(os.environ.get("VISIOBIN_INTERVAL", "5.0"))
STREAM_HOST = os.environ.get("CAMERA_STREAM_HOST", "0.0.0.0")
STREAM_PORT = int(os.environ.get("CAMERA_STREAM_PORT", "8000"))
LABELS      = {0: "Anorganik", 1: "Organik"}
MAX_WEIGHT_KG = float(os.environ.get("VISIOBIN_MAX_WEIGHT_KG", "20.0"))
BIN_HEIGHT_CM = 50.0  # ponytail: fixed; read from bin config when ToF is fitted
FRAME_DELAY = 0.4  # ponytail: ~2 fps is plenty for a bin; drop if sorting lags

_state = {"jpeg": None, "label": "...", "conf": 0.0, "ms": 0}
_lock = threading.Lock()


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _jpeg(self):
        with _lock:
            return _state["jpeg"]

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"ok": True, "label": _state["label"],
                               "conf": _state["conf"]}).encode()
            self._send(200, "application/json", body)
        elif self.path == "/frame":
            data = self._jpeg()
            if data:
                self._send(200, "image/jpeg", data)
            else:
                self._send(503, "text/plain", b"no frame yet")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    data = self._jpeg()
                    if data:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " + str(len(data)).encode()
                                         + b"\r\n\r\n" + data + b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class EdgeNode:
    def __init__(self):
        self.session = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.ser = None
        self.port = None
        self.buf = b""
        self.last_serial_try = 0.0
        self.pending = None
        self.last_telemetry = 0.0
        self._try_serial()

        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"},
            sensor={"output_size": (1640, 1232), "bit_depth": 10},
        ))
        self.cam.start()
        time.sleep(2)

        threading.Thread(target=ThreadingHTTPServer(
            (STREAM_HOST, STREAM_PORT), StreamHandler).serve_forever,
            daemon=True).start()
        print(f"stream: http://{STREAM_HOST}:{STREAM_PORT}/stream", flush=True)

    def _find_port(self):
        for pattern in (UART_PORT, "/dev/ttyUSB*", "/dev/ttyACM*"):
            found = sorted(glob.glob(pattern))
            if found:
                return found[0]
        return None

    def _try_serial(self):
        self.last_serial_try = time.time()
        port = self._find_port()
        if not port:
            self.ser = None
            return
        try:
            import serial
            self.ser = serial.Serial(port, UART_BAUD, timeout=0)
            self.port = port
            print(f"serial: {port} @ {UART_BAUD}", flush=True)
        except Exception as exc:
            print(f"serial unavailable ({exc}); retrying", flush=True)
            self.ser = None

    def infer(self, frame):
        img = cv2.resize(frame, (224, 224)).astype(np.float32) / 255.0
        img = np.expand_dims(np.transpose(img, (2, 0, 1)), 0)
        t0 = time.time()
        logits = self.session.run(None, {self.input_name: img})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        idx = int(probs.argmax())
        return LABELS[idx], float(probs[idx]), int((time.time() - t0) * 1000)

    def read_serial(self):
        if not self.ser:
            if time.time() - self.last_serial_try >= 10:
                self._try_serial()
            return
        try:
            data = self.ser.read(4096)
        except Exception:
            self.ser = None
            return
        if not data:
            return
        self.buf += data
        while b"\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n", 1)
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("type") == "telemetry":
                self.pending = msg

    def forward_telemetry(self, now):
        if not (self.pending and now - self.last_telemetry >= INTERVAL and API_BASE):
            return
        msg, self.pending = self.pending, None
        w_org = max(0.0, float(msg.get("weight_org", 0.0))) / 1000.0
        w_inorg = max(0.0, float(msg.get("weight_inorg", 0.0))) / 1000.0
        vol_org = min(100.0, w_org / MAX_WEIGHT_KG * 100.0)
        vol_inorg = min(100.0, w_inorg / MAX_WEIGHT_KG * 100.0)
        payload = {
            "bin_id": BIN_ID,
            "weight_organic_kg": round(w_org, 3),
            "weight_inorganic_kg": round(w_inorg, 3),
            "gas_amonia_ppm": round(max(0.0, float(msg.get("mq137_voltage", 0.0)) * 20.0), 1),
            "distance_organic_cm": round(BIN_HEIGHT_CM * (1.0 - vol_org / 100.0), 1),
            "distance_inorganic_cm": round(BIN_HEIGHT_CM * (1.0 - vol_inorg / 100.0), 1),
            "wifi_rssi_dbm": self.wifi_rssi(),
        }
        self.post(f"{API_BASE}/telemetry", payload)
        self.last_telemetry = now

    @staticmethod
    def wifi_rssi():
        try:
            with open("/proc/net/wireless", encoding="utf-8") as f:
                for line in f.readlines()[2:]:
                    if line.strip().startswith("wlan0"):
                        return int(float(line.split()[3].rstrip(".")))
        except (OSError, ValueError, IndexError):
            pass
        return 0

    def send_classify(self, label):
        if not self.ser:
            return
        cmd = "CLASSIFY:ORGANIK\n" if label == "Organik" else "CLASSIFY:ANORGANIK\n"
        try:
            self.ser.write(cmd.encode())
            print(f"uart: sent {cmd.strip()}", flush=True)
        except Exception:
            self.ser = None

    def post(self, url, payload):
        try:
            requests.post(url, json=payload, timeout=3,
                          headers={"Content-Type": "application/json",
                                   "X-API-Key": API_KEY})
        except requests.RequestException:
            pass

    def publish(self, frame, label, conf):
        disp = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        color = (0, 200, 0) if conf >= THRESHOLD else (0, 140, 255)
        cv2.putText(disp, f"{label} {conf*100:.0f}%", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        ok, jpg = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with _lock:
                _state.update(jpeg=jpg.tobytes(), label=label, conf=round(conf, 3))

    def run(self):
        last_classify = 0.0
        while True:
            frame = self.cam.capture_array()
            label, conf, ms = self.infer(frame)
            self.read_serial()
            now = time.time()

            if conf >= THRESHOLD and now - last_classify >= COOLDOWN:
                self.send_classify(label)
                self.post(CLASSIFY, {"bin_id": BIN_ID,
                                    "predicted_class": label.lower(),
                                    "confidence": round(conf, 4),
                                    "inference_time_ms": ms})
                last_classify = now
                print(f"detect: {label} {conf*100:.1f}% {ms}ms", flush=True)

            self.forward_telemetry(now)
            self.publish(frame, label, conf)
            time.sleep(FRAME_DELAY)


if __name__ == "__main__":
    EdgeNode().run()