# Deploy ke Raspberry Pi (edge node)

Satu proses menangani kamera, inferensi ONNX, perintah servo, telemetry ESP32,
dan stream MJPEG untuk dashboard.

## Prasyarat di Pi

```bash
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-serial git
```

Driver USB serial (CP210x/CH340) biasanya sudah tersedia. Pastikan aktif saat boot:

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

# agar jalan tanpa login
sudo loginctl enable-linger $USER
```

Cek status dan log:

```bash
systemctl --user status visiobin-ai
journalctl --user -u visiobin-ai -f
```

## Endpoint kamera

| Path | Isi |
|---|---|
| `http://<ip-pi>:8000/stream` | MJPEG untuk dashboard |
| `http://<ip-pi>:8000/frame`  | satu JPEG |
| `http://<ip-pi>:8000/health` | status inferensi terakhir |

## Tes

```bash
.venv/bin/python test_edge_node.py
```

## Catatan

- `edge_node.py` menggantikan `ai_bridge_picam.py` + `uart_bridge.py` supaya
  satu port serial dipakai bersama (tanpa rebutan `/dev/ttyUSB0`).
- Firmware ESP32 mengirim berat dalam gram dan `mq137_voltage`; node ini
  mengonversi ke kg, ppm, dan estimasi jarak untuk backend.
- ToF belum terpasang, jadi jarak dihitung dari berat (kapasitas 20 kg).
