# Deploy ke Raspberry Pi (edge node)

Satu proses menangani kamera, inferensi ONNX, perintah servo, telemetry ESP32,
stream MJPEG, dan halaman uji kamera/servo.

## Prasyarat di Pi

```bash
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-serial git
```

Driver USB serial (CP210x/CH340) biasanya sudah tersedia. Aktifkan saat boot:

```bash
echo -e "cp210x\nch341" | sudo tee /etc/modules-load.d/visiobin-usb.conf
```

## Instalasi

```bash
git clone https://github.com/VisioBin/visiobin-ai-model.git ~/visiobin-ai-model
cd ~/visiobin-ai-model
cp .env.example .env      # sesuaikan IP backend + API_KEY
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

## Service

```bash
mkdir -p ~/.config/systemd/user
cp deploy/visiobin-ai.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now visiobin-ai

sudo loginctl enable-linger $USER   # agar jalan tanpa login
```

## Halaman uji kamera & servo

Buka `http://<ip-pi>:8000/` di browser:

- live kamera + prediksi + confidence
- status gate: `ARMED` / `CONFIRMING` / `LATCHED`
- jumlah gerakan servo dan arah terakhir
- tombol **Buka kunci (rearm)** untuk mengulang tanpa menunggu objek hilang

## Endpoint

| Path | Isi |
|---|---|
| `/` | halaman uji kamera & servo |
| `/stream` | MJPEG untuk dashboard |
| `/frame` | satu JPEG |
| `/health` | status JSON (gate, servo, UART, inferensi) |
| `POST /rearm` | paksa gate siap memicu lagi |

## Aturan trigger servo

Servo tidak lagi bergerak tiap 3 detik. Syaratnya:

1. confidence >= `VISIOBIN_THRESHOLD` (default 0.85)
2. minimal `VISIOBIN_CONFIRM_FRAMES` frame berturut-turut (default 3)
3. lalu gate **terkunci**; baru terbuka lagi setelah objek hilang
   (confidence < threshold-0.10 selama 5 frame) atau `POST /rearm`

## Tes

```bash
.venv/bin/python test_gate.py      # logika latch/rearm
.venv/bin/python test_payload.py   # payload telemetry
```

## Catatan

- `edge_node.py` menggantikan `ai_bridge_picam.py` + `uart_bridge.py` supaya
  satu port serial dipakai bersama (tanpa rebutan `/dev/ttyUSB0`).
- Firmware ESP32 mengirim berat dalam gram dan `mq137_voltage`; node ini
  mengonversi ke kg, ppm, dan estimasi jarak untuk backend.
- ToF tidak dipasang, jadi jarak dihitung dari berat (kapasitas 20 kg).
