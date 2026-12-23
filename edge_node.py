"""VisioBin edge node - Pi Camera + YOLOv8 ONNX + ESP32 UART + MJPEG + test page."""
import glob
import json
import math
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

ONNX          = os.environ.get("VISIOBIN_ONNX", "best.onnx")
CLASSIFY      = require_env("VISIOBIN_BACKEND")
API_BASE      = os.environ.get("VISIOBIN_BACKEND_API_BASE", "").rstrip("/")
API_KEY       = require_env("API_KEY")
BIN_ID        = os.environ.get("VISIOBIN_BIN_ID", "VBIN-01")
THRESHOLD     = float(os.environ.get("VISIOBIN_THRESHOLD", "0.85"))
COOLDOWN      = float(os.environ.get("VISIOBIN_COOLDOWN", "10.0"))
CONFIRM       = int(os.environ.get("VISIOBIN_CONFIRM_FRAMES", "3"))
REARM_BELOW   = THRESHOLD - 0.10
LATCH_TIMEOUT = float(os.environ.get("VISIOBIN_GATE_LATCH_TIMEOUT_S", "60.0"))
UART_PORT     = os.environ.get("VISIOBIN_UART_PORT", "/dev/ttyUSB0")
UART_BAUD     = int(os.environ.get("VISIOBIN_UART_BAUD", "115200"))
INTERVAL      = float(os.environ.get("VISIOBIN_INTERVAL", "5.0"))
STREAM_HOST   = os.environ.get("CAMERA_STREAM_HOST", "0.0.0.0")
STREAM_PORT   = int(os.environ.get("CAMERA_STREAM_PORT", "8000"))
LABELS        = {0: "Anorganik", 1: "Organik"}
MAX_WEIGHT_KG = float(os.environ.get("VISIOBIN_MAX_WEIGHT_KG", "20.0"))
BIN_HEIGHT_CM = 50.0  # ponytail: fixed; read from bin config when ToF is fitted
FRAME_DELAY   = 0.4  # ponytail: ~2 fps is plenty for a bin; drop if sorting lags
EMPTY_STD     = float(os.environ.get("VISIOBIN_EMPTY_STD", "20"))
# A near-uniform frame (empty white bin, lens covered, darkness) is not a
# class the model knows: a binary classifier then forces a confident
# Anorganik/Organik. Measured: empty background std ~11, any object >= 37.

_state = {
    "jpeg": None, "raw": None, "label": "...", "conf": 0.0, "ms": 0, "serial": False,
    "gate": "ARMED", "streak": 0, "fired": 0, "last_fire": None,
    "last_direction": None, "threshold": THRESHOLD, "confirm_frames": CONFIRM,
}
_lock = threading.Lock()


def _safe_float(value, default=0.0):
    """float(value) that falls back to default on junk/NaN/inf instead of raising."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def logits_to_probabilities(values):
    """Accept either raw logits (apply softmax) or an already-normalized
    probability vector (pass through). The current ONNX artifact emits
    logits (no Softmax node); a future re-export that adds Softmax would
    otherwise be re-softmaxed and its confidence could never reach the
    fire threshold."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size and np.all(arr >= 0) and np.all(arr <= 1) and abs(arr.sum() - 1.0) < 1e-3:
        return arr
    shifted = arr - arr.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def validate_output_width(width):
    """Fail fast at startup if the model's output width cannot be the
    configured label set (a retrain with renamed folders would otherwise
    silently invert both bins)."""
    if width is not None and width != len(LABELS):
        raise RuntimeError(f"model output width {width} != label count {len(LABELS)}")


def rearm_authorized(api_key_header, client_ip):
    """POST /rearm requires the device API key, except from the Pi itself
    (the bundled test page on loopback has no safe way to learn the key)."""
    return api_key_header == API_KEY or client_ip in ("127.0.0.1", "::1")


class TriggerGate:
    """Fire once per object: N consistent frames, then latch until scene clears."""

    def __init__(self, threshold, confirm, cooldown, rearm_below, rearm_frames=5, latch_timeout=60.0):
        self.threshold = threshold
        self.confirm = confirm
        self.cooldown = cooldown
        self.rearm_below = rearm_below
        self.rearm_frames = rearm_frames
        self.latch_timeout = latch_timeout
        self.streak = 0
        self.last = None
        self.armed = True
        self.clear = 0
        self.last_fire = -cooldown  # first object may fire immediately

    @property
    def state(self):
        if not self.armed:
            return "LATCHED"
        return "CONFIRMING" if self.streak else "ARMED"

    def force_rearm(self):
        self.armed = True
        self.streak = 0
        self.clear = 0
        self.last = None

    def update(self, label, conf, now):
        if conf >= self.threshold:
            self.streak = self.streak + 1 if label == self.last else 1
            self.last = label
        else:
            self.streak = 0
            self.last = None

        if not self.armed:
            # A binary classifier always assigns high confidence to some
            # class, so the low-confidence rearm alone can latch forever
            # (e.g. confident background). The timeout bounds that: after
            # it, the gate rearms even if the scene never goes quiet.
            if now - self.last_fire >= self.latch_timeout:
                self.armed = True
                self.clear = 0
                print("gate: rearmed (latch timeout)", flush=True)
            else:
                self.clear = self.clear + 1 if conf < self.rearm_below else 0
                if self.clear >= self.rearm_frames:
                    self.armed = True
                    self.clear = 0
                    print("gate: rearmed", flush=True)

        if (self.armed and self.streak >= self.confirm
                and now - self.last_fire >= self.cooldown):
            # VISIOBIN_LATCH=0: fire again after the cooldown without waiting
            # for the scene to empty (next person need not wait).
            self.armed = os.environ.get("VISIOBIN_LATCH", "1") == "0"
            self.streak = 0
            self.clear = 0
            self.last_fire = now
            return True
        return False


PAGE = """<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VisioBin - Cek Kamera &amp; Servo</title>
<style>
body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:#0f1216;color:#e6edf3}
main{max-width:1080px;margin:0 auto;padding:20px}
h1{font-size:20px;margin:0 0 4px}
.sub{color:#8b949e;margin-bottom:16px}
.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(280px,1fr);gap:16px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px}
img{width:100%;border-radius:8px;background:#000;display:block}
.row{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #21262d}
.row:last-child{border:0}
.k{color:#8b949e}.v{font-variant-numeric:tabular-nums;font-weight:600}
.big{font-size:28px;font-weight:700}
.ok{color:#3fb950}.warn{color:#d29922}.bad{color:#f85149}.idle{color:#8b949e}
.bar{height:8px;border-radius:99px;background:#21262d;overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%;width:0;background:#3fb950;transition:width .2s}
button{background:#238636;border:0;color:#fff;padding:9px 14px;border-radius:8px;font-weight:600;cursor:pointer}
button:disabled{background:#30363d;color:#8b949e;cursor:default}
.note{color:#8b949e;font-size:13px;margin-top:12px}
</style></head><body><main>
<h1>VisioBin - Cek Kamera &amp; Servo</h1>
<div class="sub">Arahkan sampah ke kamera. Servo hanya bergerak sekali per objek.</div>
<div class="grid">
  <div class="card"><img id="cam" src="/stream" alt="kamera"></div>
  <div class="card">
    <div class="row"><span class="k">Status</span><span id="status" class="idle">...</span></div>
    <div class="row"><span class="k">Prediksi</span><span class="v big" id="label">...</span></div>
    <div class="row"><span class="k">Confidence</span><span class="v" id="conf">-</span></div>
    <div class="bar"><i id="bar"></i></div>
    <div class="row"><span class="k">Ambang</span><span class="v" id="verdict">-</span></div>
    <div class="row"><span class="k">Ambang / frame</span><span class="v" id="thr">-</span></div>
    <div class="row"><span class="k">Streak</span><span class="v" id="streak">-</span></div>
    <div class="row"><span class="k">Gerakan servo</span><span class="v" id="fired">0</span></div>
    <div class="row"><span class="k">Terakhir</span><span class="v" id="last">-</span></div>
    <div class="row"><span class="k">UART ESP32</span><span class="v" id="uart">-</span></div>
    <div class="row"><span class="k">Inferensi</span><span class="v" id="ms">-</span></div>
    <div class="note" id="hint"></div>
    <div style="display:flex;gap:8px;margin-top:12px">
      <button id="rearm" disabled>Buka kunci (rearm)</button>
      <button id="reload" style="background:#30363d">Muat ulang</button>
    </div>
  </div>
</div>
</main><script>
const $ = id => document.getElementById(id);
async function tick(){
  try{
    const d = await (await fetch("/health",{cache:"no-store"})).json();
    const thr = d.threshold ?? 0.85;
    $("label").textContent = d.label ?? "...";
    $("label").style.color = d.label === "Organik" ? "#3fb950"
      : d.label === "Anorganik" ? "#58a6ff" : "";
    $("conf").textContent = d.conf != null ? (d.conf*100).toFixed(1)+"%" : "-";
    const okThr = (d.conf||0) >= thr;
    $("verdict").textContent = okThr ? "lolos" : "belum";
    $("verdict").className = "v " + (okThr ? "ok" : "warn");
    $("bar").style.width = Math.min(100,(d.conf||0)*100)+"%";
    $("bar").style.background = (d.conf||0) >= thr ? "#3fb950" : "#d29922";
    $("thr").textContent = (thr*100).toFixed(0)+"% / "+(d.confirm_frames??3);
    $("streak").textContent = d.streak ?? 0;
    $("fired").textContent = d.fired ?? 0;
    $("last").textContent = d.last_direction ? (d.last_direction+" "+d.last_fire) : "-";
    $("uart").textContent = d.serial ? "tersambung" : "tidak ada";
    $("uart").className = "v " + (d.serial ? "ok" : "bad");
    $("ms").textContent = (d.ms ?? 0)+" ms";
    const st = d.gate ?? "...";
    $("status").textContent = st;
    $("status").className = st==="ARMED" ? "ok" : st==="CONFIRMING" ? "warn" : "bad";
    $("rearm").disabled = st !== "LATCHED";
    $("hint").textContent = st==="LATCHED" ? "Servo sudah bergerak. Jauhkan objek ~2 detik atau tekan rearm."
      : st==="CONFIRMING" ? "Objek terdeteksi, menunggu frame konsisten."
      : "Siap mendeteksi.";
  }catch(e){ $("status").textContent="offline"; $("status").className="bad"; }
}
$("rearm").onclick = async ()=>{ await fetch("/rearm",{method:"POST"}); tick(); };
$("reload").onclick = ()=> location.reload();
tick(); setInterval(tick, 700);
</script></body></html>"""


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _jpeg(self):
        with _lock:
            return _state["jpeg"]

    def _raw(self):
        with _lock:
            return _state["raw"]

    def do_GET(self):
        if self.path == "/health":
            with _lock:
                body = json.dumps({"ok": True, **{k: v for k, v in _state.items()
                                                 if k not in ("jpeg", "raw")},
                                   "jpeg": bool(_state["jpeg"])}).encode()
            self._send(200, "application/json", body)
        elif self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/frame":
            data = self._jpeg()
            if data:
                self._send(200, "image/jpeg", data)
            else:
                self._send(503, "text/plain", b"no frame yet")
        elif self.path.startswith("/capture"):
            # Dataset collection: /capture?label=organik|anorganik|kosong.
            # ponytail: appended to one folder, review/cleanup is manual.
            label = self.path.split("label=")[1].split("&")[0] if "label=" in self.path else ""
            data = self._raw()
            if label not in ("organik", "anorganik", "kosong") or not data:
                self._send(400, "text/plain", b"label must be organik|anorganik|kosong")
            else:
                folder = os.path.join(os.path.expanduser("~"), "dataset_baru", label)
                os.makedirs(folder, exist_ok=True)
                name = time.strftime("%Y%m%d-%H%M%S-") + str(int(time.time() * 1000) % 1000) + ".jpg"
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(data)
                self._send(200, "text/plain", name.encode())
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

    def do_POST(self):
        if self.path == "/rearm":
            if not rearm_authorized(self.headers.get("X-API-Key") or "", self.client_address[0]):
                self._send(401, "application/json", b'{"ok":false,"error":"unauthorized"}')
                return
            if _GATE[0]:
                _GATE[0].force_rearm()
                with _lock:
                    _state["gate"] = _GATE[0].state
                    _state["streak"] = 0
            self._send(200, "application/json", b'{"ok":true}')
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


_GATE = [None]


class UsbCamera:
    """USB (UVC) webcam with the same capture_array() as Picamera2; returns RGB."""

    def __init__(self):
        self.cap = None
        self._open()

    def _open(self):
        path = os.environ.get("VISIOBIN_USB_DEVICE") or next(
            iter(sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))), None)
        if not path:
            raise RuntimeError("USB webcam not found")
        cap = cv2.VideoCapture(os.path.realpath(path), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap

    def capture_array(self):
        if self.cap is None:
            self._open()
        self.cap.grab()  # drop the buffered frame so inference sees the current scene
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            self.cap = None  # reopen on the next call (replug)
            raise RuntimeError("USB webcam read failed")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class EdgeNode:
    def __init__(self):
        self.session = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        if out_shape:
            last = out_shape[-1]
            validate_output_width(last if isinstance(last, int) else None)
        self.ser = None
        self.port = None
        self.buf = b""
        self.last_serial_try = 0.0
        self.pending = None
        self.last_telemetry = 0.0
        self._post_queue = []
        self._next_post_retry = 0.0
        self._try_serial()

        if os.environ.get("VISIOBIN_CAMERA", "picam") == "usb":
            self.cam = UsbCamera()
        else:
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
            with _lock:
                _state["serial"] = False
            return
        try:
            import serial
            self.ser = serial.Serial(port, UART_BAUD, timeout=0)
            self.port = port
            print(f"serial: {port} @ {UART_BAUD}", flush=True)
            with _lock:
                _state["serial"] = True
        except Exception as exc:
            print(f"serial unavailable ({exc}); retrying", flush=True)
            self.ser = None
            with _lock:
                _state["serial"] = False

    def infer(self, frame):
        # Same framing as Ultralytics classify training: centre square, no squashing.
        h, w = frame.shape[:2]
        m = min(h, w)
        square = frame[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2]
        img = cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img = np.expand_dims(np.transpose(img, (2, 0, 1)), 0)
        t0 = time.time()
        logits = self.session.run(None, {self.input_name: img})[0][0]
        probs = logits_to_probabilities(logits)
        idx = int(probs.argmax())
        label = LABELS.get(idx)
        if label is None:
            raise ValueError(f"model output index {idx} outside label set {sorted(LABELS)}")
        return label, float(probs[idx]), int((time.time() - t0) * 1000)

    def read_serial(self):
        if not self.ser:
            if time.time() - self.last_serial_try >= 10:
                self._try_serial()
            return
        try:
            data = self.ser.read(4096)
        except Exception:
            self.ser = None
            with _lock:
                _state["serial"] = False
            return
        if not data:
            return
        self.buf += data
        if len(self.buf) > 65536:
            # A sender that never terminates a line must not grow this forever.
            newline = self.buf.rfind(b"\n")
            self.buf = self.buf[newline + 1:] if newline >= 0 else b""
            print("serial: dropped oversized partial line", flush=True)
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
            elif msg.get("type") == "servo_done":
                print(f"servo: {msg.get('direction')} done", flush=True)

    def forward_telemetry(self, now):
        if not (self.pending and now - self.last_telemetry >= INTERVAL and API_BASE):
            return
        msg, self.pending = self.pending, None
        if msg.get("lc1_ready") is False or msg.get("lc2_ready") is False:
            # A load cell that timed out reports weight as missing/0 here,
            # which downstream reads as "bin empty" and clears full alerts.
            # Skip this reading entirely; the next one arrives in ~2s.
            print("telemetry: load cell belum siap, reading dilewati", flush=True)
            self.last_telemetry = now
            return
        w_org = max(0.0, _safe_float(msg.get("weight_org", 0.0))) / 1000.0
        w_inorg = max(0.0, _safe_float(msg.get("weight_inorg", 0.0))) / 1000.0
        vol_org = min(100.0, w_org / MAX_WEIGHT_KG * 100.0)
        vol_inorg = min(100.0, w_inorg / MAX_WEIGHT_KG * 100.0)
        payload = {
            "bin_id": BIN_ID,
            "weight_organic_kg": round(w_org, 3),
            "weight_inorganic_kg": round(w_inorg, 3),
            "gas_amonia_ppm": round(max(0.0, _safe_float(msg.get("mq137_voltage", 0.0)) * 20.0), 1),
            "distance_organic_cm": round(BIN_HEIGHT_CM * (1.0 - vol_org / 100.0), 1),
            "distance_inorganic_cm": round(BIN_HEIGHT_CM * (1.0 - vol_inorg / 100.0), 1),
            "wifi_rssi_dbm": self.wifi_rssi(),
        }
        if self.post(f"{API_BASE}/telemetry", payload):
            self.last_telemetry = now
        else:
            # Keep the payload for the next interval; a fresher reading
            # arriving meanwhile simply replaces it in read_serial.
            self.pending = msg
            print("telemetry: backend unreachable, will retry", flush=True)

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
            with _lock:
                _state["serial"] = False

    def post(self, url, payload):
        """True only when the backend accepted the payload (2xx)."""
        try:
            resp = requests.post(url, json=payload, timeout=3,
                                 headers={"Content-Type": "application/json",
                                          "X-API-Key": API_KEY})
        except requests.RequestException as exc:
            print(f"post failed {url}: {exc}", flush=True)
            return False
        if resp.status_code >= 400:
            print(f"post rejected {url}: HTTP {resp.status_code}", flush=True)
            return False
        return True

    def _queue_post(self, url, payload, is_classification=False):
        if len(self._post_queue) >= 50:
            dropped = self._post_queue.pop(0)
            print(f"post queue full; dropped oldest item for {dropped[0]}", flush=True)
        self._post_queue.append((url, payload, is_classification))

    def _flush_post_queue(self, now):
        if now < self._next_post_retry:
            return
        while self._post_queue:
            url, payload, is_classification = self._post_queue[0]
            if not self.post(url, payload):
                self._next_post_retry = now + 5.0
                return
            self._post_queue.pop(0)
            if is_classification:
                with _lock:
                    _state.update(fired=_state["fired"] + 1,
                                  last_fire=time.strftime("%H:%M:%S"),
                                  last_direction=payload.get("predicted_class"))

    def publish(self, frame, label, conf):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok_raw, raw = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        color = (80, 185, 63) if label == "Organik" else (255, 166, 88) if label == "Anorganik" else (140, 140, 140)  # BGR
        cv2.putText(bgr, f"{label} {conf*100:.0f}%", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with _lock:
                _state.update(jpeg=jpg.tobytes(),
                              raw=raw.tobytes() if ok_raw else None,
                              label=label, conf=round(conf, 3))

    def run(self):
        gate = TriggerGate(THRESHOLD, CONFIRM, COOLDOWN, REARM_BELOW, latch_timeout=LATCH_TIMEOUT)
        _GATE[0] = gate
        while True:
            try:
                frame = self.cam.capture_array()
                # Judge emptiness on the same centre square the model sees, so edges
                # of the rig outside it do not count as an object.
                # Ignore the bottom of the view (rig edge, floor) if configured.
                roi = frame[:int(frame.shape[0] * float(os.environ.get("VISIOBIN_ROI_HEIGHT", "1.0")))]
                h, w = roi.shape[:2]
                m = min(h, w)
                seen = roi[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2]
                if float(cv2.cvtColor(seen, cv2.COLOR_RGB2GRAY).std()) < EMPTY_STD:
                    # Empty/covered/dark scene: no object to classify.
                    label, conf, ms = "Kosong", 0.0, 0
                else:
                    label, conf, ms = self.infer(roi)
            except Exception as exc:
                # A single camera/inference glitch must not kill the node
                # (systemd would restart-loop the camera + serial link).
                print(f"camera/inference glitch: {exc}; continuing", flush=True)
                time.sleep(0.5)
                continue
            self.read_serial()
            now = time.time()
            self._flush_post_queue(now)

            fired = gate.update(label, conf, now)
            with _lock:
                _state.update(gate=gate.state, streak=gate.streak, ms=ms)
            if fired:
                self.send_classify(label)
                payload = {"bin_id": BIN_ID,
                           "predicted_class": label.lower(),
                           "confidence": round(conf, 4),
                           "inference_time_ms": ms}
                if self.post(CLASSIFY, payload):
                    with _lock:
                        _state.update(fired=_state["fired"] + 1,
                                      last_fire=time.strftime("%H:%M:%S"),
                                      last_direction=label.lower())
                else:
                    self._queue_post(CLASSIFY, payload, is_classification=True)
                    print("classification queued for retry (backend unreachable)", flush=True)
                print(f"detect: {label} {conf*100:.1f}% {ms}ms", flush=True)

            self.forward_telemetry(now)
            self.publish(frame, label, conf)
            time.sleep(FRAME_DELAY)


if __name__ == "__main__":
    EdgeNode().run()