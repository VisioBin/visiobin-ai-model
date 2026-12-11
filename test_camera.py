"""
VisioBin - Tes Kamera Live (Picamera2 + MJPEG)
==============================================
Script ini untuk menguji kamera CSI IMX219 dan model ONNX secara langsung,
tanpa backend dan tanpa UART. Cocok untuk mengecek apakah sampah organik
atau anorganik terbaca oleh kamera dan model.

Cara pakai di Raspberry Pi:
    cd ~/visiobin/ai-model
    ../venv/bin/python test_camera.py

Lalu buka di browser laptop:
    http://<IP-Pi>:8000

Hentikan dengan Ctrl+C di terminal.

Opsi penting:
    --threshold 0.75   ambang confidence agar dianggap terdeteksi
    --smooth 5         rata-rata probabilitas dari N frame terakhir
    --save             simpan foto setiap kali objek terdeteksi
    --rotate 180       putar gambar jika kamera terpasang terbalik
"""

import argparse
import json
import os
import socket
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort
from picamera2 import Picamera2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LABELS = {0: "Anorganik", 1: "Organik"}

STATE_LOCK = threading.Lock()
JPEG_LOCK = threading.Lock()
LATEST_JPEG = None
STATE = {
    "ready": False,
    "label": "-",
    "confidence": 0.0,
    "above_threshold": False,
    "latency_ms": 0,
    "fps": 0.0,
    "detections": 0,
    "threshold": 0.75,
    "frame_age": None,
}
LAST_FRAME_AT = None


def parse_args():
    parser = argparse.ArgumentParser(description="VisioBin - Tes kamera CSI + model ONNX")
    parser.add_argument("--onnx", default=os.environ.get("VISIOBIN_ONNX", "best.onnx"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--threshold", type=float,
                        default=float(os.environ.get("VISIOBIN_THRESHOLD", "0.75")))
    parser.add_argument("--smooth", type=int, default=5,
                        help="Jumlah frame untuk merata-ratakan probabilitas")
    parser.add_argument("--cooldown", type=float, default=2.0,
                        help="Jeda minimal antar penyimpanan foto (detik)")
    parser.add_argument("--save", action="store_true", help="Simpan foto saat terdeteksi")
    parser.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--uart-port", default=os.environ.get("VISIOBIN_UART_PORT", "/dev/ttyUSB0"),
                        help="Port serial ESP32 untuk servo")
    parser.add_argument("--uart-baud", type=int,
                        default=int(os.environ.get("VISIOBIN_UART_BAUD", "115200")))
    parser.add_argument("--no-uart", action="store_true", help="Nonaktifkan servo/UART")
    return parser.parse_args()


def local_ip():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "IP-Pi"


def load_model(path):
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session, session.get_inputs()[0].name


def preprocess(frame):
    # Frame dari Picamera2 sudah RGB, jadi tidak perlu konversi warna.
    img = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)


def softmax(logits):
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


def draw_overlay(frame_bgr, label, confidence, latency_ms, fps, threshold):
    h, w = frame_bgr.shape[:2]
    bar_h = 88
    shade = frame_bgr.copy()
    cv2.rectangle(shade, (0, h - bar_h), (w, h), (10, 12, 11), -1)
    frame_bgr = cv2.addWeighted(shade, 0.72, frame_bgr, 0.28, 0)

    above = confidence >= threshold
    color = (138, 217, 70) if above else (41, 180, 240)  # BGR: hijau / amber

    cv2.putText(frame_bgr, f"{label} {confidence * 100:.1f}%", (18, h - 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    meta = f"{latency_ms} ms   {fps:.1f} fps"
    cv2.putText(frame_bgr, meta, (w - 190, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 214, 210), 1, cv2.LINE_AA)

    bx, by, bw, bh = 18, h - 30, w - 36, 8
    cv2.rectangle(frame_bgr, (bx, by), (bx + bw, by + bh), (52, 58, 54), -1)
    cv2.rectangle(frame_bgr, (bx, by), (bx + int(bw * confidence), by + bh), color, -1)

    mark = bx + int(bw * threshold)
    cv2.line(frame_bgr, (mark, by - 5), (mark, by + bh + 5), (235, 238, 235), 1, cv2.LINE_AA)
    cv2.putText(frame_bgr, "ambang", (min(mark + 4, w - 60), by - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 204, 200), 1, cv2.LINE_AA)
    return frame_bgr


def drain_serial(ser):
    """
    Buang telemetry ESP32 yang tidak dipakai di sini. Kalau host tidak
    membaca, buffer USB penuh dan Serial.print di firmware bisa macet.
    """
    try:
        while ser.is_open:
            ser.readline()
    except Exception:
        pass


def init_serial(port, baud):
    """Buka serial ke ESP32. Gagal bukan masalah fatal, servo saja yang mati."""
    try:
        import serial
        ser = serial.Serial(port, baud, timeout=1)
        threading.Thread(target=drain_serial, args=(ser,), daemon=True).start()
        print(f"Servo siap: ESP32 di {port} @ {baud} baud")
        return ser
    except Exception as e:
        print(f"Servo nonaktif: tidak bisa buka {port} ({e})")
        return None


def send_servo_command(ser, label):
    """Organik -> kanan, anorganik -> kiri, sesuai firmware ESP32."""
    if ser is None or not ser.is_open:
        return
    # Bandingkan persis. Cek substring "organik" juga cocok untuk
    # "anorganik", jadi jangan pakai "in".
    cmd = "CLASSIFY:ORGANIK\n" if label.strip().lower() == "organik" else "CLASSIFY:ANORGANIK\n"
    try:
        ser.write(cmd.encode("utf-8"))
        print(f"  Servo: {cmd.strip()}")
    except Exception as e:
        print(f"  Gagal kirim servo: {e}")


def save_capture(frame_bgr, label, confidence):
    folder = "captures"
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(folder, f"tes_{label.lower()}_{stamp}_{int(confidence * 100)}.jpg")
    cv2.imwrite(path, frame_bgr)
    return path


def run_camera(args):
    global LATEST_JPEG, STATE, LAST_FRAME_AT

    print(f"Memuat model: {args.onnx}")
    session, input_name = load_model(args.onnx)

    ser = None if args.no_uart else init_serial(args.uart_port, args.uart_baud)

    picam2 = Picamera2()
    # Mode 640x480 bawaan hanya memakai crop 1280x960 dari sensor 3280x2464,
    # sehingga gambar terlihat zoom. Paksa sensor membaca frame penuh lalu
    # biarkan ISP yang mengecilkan ke ukuran stream.
    config = picam2.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"},
        sensor={"output_size": (1640, 1232), "bit_depth": 10},
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(2)
    print(f"Kamera aktif: {args.width}x{args.height}, ambang {args.threshold:.0%}")

    probs_window = deque(maxlen=max(1, args.smooth))
    last_time = time.monotonic()
    fps = 0.0
    frames = 0
    detections = 0
    was_above = False
    last_save = 0.0
    last_servo = 0.0
    last_servo_label = None
    inference_ms = 0

    with STATE_LOCK:
        STATE["threshold"] = args.threshold

    try:
        while True:
            frame = picam2.capture_array()

            if args.rotate:
                frame = cv2.rotate(frame, {
                    90: cv2.ROTATE_90_CLOCKWISE,
                    180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
                }[args.rotate])

            t0 = time.monotonic()
            logits = session.run(None, {input_name: preprocess(frame)})[0][0]
            probs_window.append(softmax(logits))
            inference_ms = int((time.monotonic() - t0) * 1000)

            probs = np.mean(probs_window, axis=0)
            idx = int(np.argmax(probs))
            label = LABELS[idx]
            confidence = float(probs[idx])
            above = confidence >= args.threshold

            now = time.monotonic()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = fps * 0.9 + (1.0 / dt) * 0.1
            frames += 1

            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            bgr = draw_overlay(bgr, label, confidence, inference_ms, fps, args.threshold)
            ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                continue

            with JPEG_LOCK:
                LATEST_JPEG = jpeg.tobytes()

            if above and not was_above:
                detections += 1
                print(f"\nTERDETEKSI: {label} {confidence * 100:.1f}% ({inference_ms} ms), frame {frames}")

            # Servo bergerak saat deteksi baru muncul atau kelasnya berubah,
            # tidak setiap frame, supaya tidak bergetar di satu objek.
            if above and (not was_above or label != last_servo_label) \
                    and (now - last_servo) >= args.cooldown:
                send_servo_command(ser, label)
                last_servo = now
                last_servo_label = label
            elif not above:
                last_servo_label = None

            if above and not was_above and args.save and (now - last_save) >= args.cooldown:
                path = save_capture(bgr, label, confidence)
                last_save = now
                print(f"  Foto disimpan: {path}")

            was_above = above

            LAST_FRAME_AT = now
            with STATE_LOCK:
                STATE.update({
                    "ready": True,
                    "label": label,
                    "confidence": confidence,
                    "above_threshold": above,
                    "latency_ms": inference_ms,
                    "fps": fps,
                    "detections": detections,
                    "frame_age": 0.0,
                })

            status = "TERDETEKSI" if above else "di bawah ambang"
            sys.stdout.write(
                f"\r{label:<10} {confidence * 100:5.1f}%  {inference_ms:3d} ms  "
                f"{fps:4.1f} fps  {status:<16}"
            )
            sys.stdout.flush()
            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n\nDihentikan.")
    finally:
        picam2.stop()
        if ser is not None:
            ser.close()
        print("Kamera dilepas.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            body = PAGE.replace("__THRESHOLD__", f"{STATE['threshold'] * 100:.0f}").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/status":
            with STATE_LOCK:
                data = dict(STATE)
            data["frame_age"] = None if LAST_FRAME_AT is None else round(time.monotonic() - LAST_FRAME_AT, 2)
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/snapshot":
            with JPEG_LOCK:
                frame = LATEST_JPEG
            if frame is None:
                self.send_error(503, "Belum ada frame")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(frame)

        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    with JPEG_LOCK:
                        frame = LATEST_JPEG
                    if frame:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass

        else:
            self.send_error(404, "Tidak ditemukan")


PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Tes Kamera VisioBin</title>
<style>
  :root {
    --bg: #0c0e0d;
    --panel: #141816;
    --line: #262c28;
    --text: #e9eeea;
    --muted: #9aa49d;
    --ok: #46d98a;
    --warn: #f0b429;
    --err: #ff7a7a;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  main { max-width: 880px; margin: 0 auto; padding: 28px 20px 40px; }
  header { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
  h1 { font-size: 1.25rem; font-weight: 600; letter-spacing: -0.01em; margin: 0; }
  .meta { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .stage {
    position: relative;
    aspect-ratio: 4 / 3;
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
    background: #070807;
  }
  .stage img { display: block; width: 100%; height: 100%; object-fit: contain; }
  #placeholder { position: absolute; inset: 0; display: grid; place-items: center; color: var(--muted); font-size: 0.95rem; }
  #placeholder[hidden] { display: none; }
  .readout { margin-top: 16px; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; }
  .verdict { font-size: 1.9rem; font-weight: 650; margin: 0 0 12px; letter-spacing: -0.02em; }
  .verdict.ok { color: var(--ok); }
  .verdict.warn { color: var(--warn); }
  .verdict.idle, .verdict.err { color: var(--muted); font-size: 1.15rem; font-weight: 500; }
  .verdict.err { color: var(--err); }
  .bar { position: relative; height: 10px; background: #232925; border-radius: 5px; }
  .bar i { position: absolute; inset: 0 auto 0 0; width: 0; background: var(--muted); border-radius: 5px; }
  .bar b { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #dfe6e1; left: 75%; }
  .facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 18px 0 0; }
  .facts dt { color: var(--muted); font-size: 0.78rem; }
  .facts dd { margin: 2px 0 0; font-variant-numeric: tabular-nums; font-weight: 600; }
  @media (max-width: 560px) {
    .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .verdict { font-size: 1.5rem; }
  }
</style>
</head>
<body>
<main>
  <header>
    <h1>Tes Kamera VisioBin</h1>
    <p class="meta">IMX219 &middot; ambang <span id="thr">__THRESHOLD__</span>%</p>
  </header>

  <div class="stage">
    <img id="feed" src="/stream" alt="Feed kamera langsung" width="640" height="480">
    <div id="placeholder">Menunggu frame dari kamera</div>
  </div>

  <section class="readout">
    <p class="verdict idle" id="verdict">Menunggu data klasifikasi</p>
    <div class="bar" role="presentation"><i id="fill"></i><b id="mark"></b></div>
    <dl class="facts">
      <div><dt>Confidence</dt><dd id="conf">-</dd></div>
      <div><dt>Latensi</dt><dd id="ms">-</dd></div>
      <div><dt>Frame rate</dt><dd id="fps">-</dd></div>
      <div><dt>Terdeteksi</dt><dd id="count">0</dd></div>
    </dl>
  </section>
</main>
<script>
  const el = (id) => document.getElementById(id);
  const feed = el('feed');
  let fails = 0;
  let streamOn = false;
  let lastReady = null;

  function tampilkanPlaceholder(pesan) {
    const p = el('placeholder');
    p.hidden = false;
    if (pesan) p.textContent = pesan;
  }

  async function tick() {
    try {
      const res = await fetch('/status', { cache: 'no-store' });
      if (!res.ok) throw new Error('status');
      const d = await res.json();
      fails = 0;

      // Kamera dibuka sekali saat skrip start. Kalau frame berhenti lalu
      // muncul lagi (server dijalankan ulang), sambungkan ulang stream
      // tanpa perlu refresh halaman.
      if (d.ready !== lastReady) {
        if (d.ready && !streamOn) {
          feed.src = '/stream?t=' + Date.now();
        } else if (!d.ready) {
          streamOn = false;
          feed.removeAttribute('src');
          tampilkanPlaceholder('Menunggu frame dari kamera');
        }
        lastReady = d.ready;
      }

      el('thr').textContent = Math.round(d.threshold * 100);
      el('mark').style.left = (d.threshold * 100) + '%';
      el('fill').style.width = (d.confidence * 100).toFixed(1) + '%';
      el('fill').style.background = d.above_threshold ? 'var(--ok)' : 'var(--warn)';
      el('conf').textContent = (d.confidence * 100).toFixed(1) + '%';
      el('ms').textContent = d.latency_ms + ' ms';
      el('fps').textContent = d.fps.toFixed(1) + ' fps';
      el('count').textContent = d.detections;

      const v = el('verdict');
      if (!d.ready) {
        v.className = 'verdict idle';
        v.textContent = 'Menunggu frame dari kamera';
      } else if (d.frame_age !== null && d.frame_age > 3) {
        v.className = 'verdict err';
        v.textContent = 'Frame berhenti. Cek terminal Pi.';
      } else if (d.label === '-') {
        v.className = 'verdict idle';
        v.textContent = 'Arahkan objek ke kamera';
      } else {
        v.className = 'verdict ' + (d.above_threshold ? 'ok' : 'warn');
        v.textContent = d.label + ' ' + Math.round(d.confidence * 100) + '%' +
          (d.above_threshold ? ' - terdeteksi' : ' - di bawah ambang');
      }
    } catch (e) {
      fails++;
      if (fails >= 2) {
        const v = el('verdict');
        v.className = 'verdict err';
        v.textContent = 'Tidak bisa menghubungi server kamera. Cek terminal Pi.';
      }
    }
    setTimeout(tick, 400);
  }

  feed.addEventListener('load', () => {
    streamOn = true;
    el('placeholder').hidden = true;
  });
  feed.addEventListener('error', () => {
    streamOn = false;
    tampilkanPlaceholder('Stream terputus. Menunggu kamera...');
  });
  tick();
</script>
</body>
</html>
"""


def main():
    args = parse_args()

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"Port {args.port} tidak bisa dipakai: {exc}")
        raise SystemExit(1)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"Stream siap di http://{local_ip()}:{args.port}")
    print("Buka alamat itu di browser laptop, lalu arahkan sampah ke kamera.")
    if args.save:
        print("Foto hasil deteksi disimpan di folder captures/")

    run_camera(args)


if __name__ == "__main__":
    main()
