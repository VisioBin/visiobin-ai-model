"""Small runnable check for the telemetry payload built by edge_node."""
import sys, types

# Stub hardware modules so this runs on any machine with numpy only? Keep light:
# we import the module after faking picamera2/serial/onnxruntime.
for name in ("picamera2", "onnxruntime", "requests"):
    mod = types.ModuleType(name)
    if name == "picamera2":
        mod.Picamera2 = object
    if name == "onnxruntime":
        mod.InferenceSession = object
    if name == "requests":
        mod.post = lambda *a, **k: None
        mod.RequestException = Exception
    sys.modules[name] = mod

import json
import edge_node as en

msg = {"type": "telemetry", "read": 12, "mq137": 4095, "mq137_voltage": 3.3,
       "weight_org": 1250.0, "weight_inorg": 500.0, "total_weight": 1750.0,
       "lc1_ready": True, "lc2_ready": True}

node = en.EdgeNode.__new__(en.EdgeNode)
node.pending = msg
node.last_telemetry = 0.0
sent = []
node.post = lambda url, payload: sent.append((url, payload)) or True
node.wifi_rssi = staticmethod(lambda: -51)
node.forward_telemetry(now=100.0)

assert len(sent) == 1, sent
payload = sent[0][1]
assert payload["bin_id"] == "VBIN-01"
assert payload["weight_organic_kg"] == 1.25, payload
assert payload["weight_inorganic_kg"] == 0.5, payload
assert payload["gas_amonia_ppm"] == 66.0, payload
assert abs(payload["distance_organic_cm"] - 50.0 * (1 - 1.25 / 20)) < 0.1, payload
assert payload["wifi_rssi_dbm"] == -51
assert "mq137" not in payload and "weight_org" not in payload
print("TELEMETRY_PAYLOAD_OK", json.dumps(payload, sort_keys=True))

# interval gate: a second call within INTERVAL must not send
node.pending = dict(msg)
node.forward_telemetry(now=101.0)
assert len(sent) == 1, "interval gate failed"
print("INTERVAL_GATE_OK")

# post(): HTTP status decides success; transport errors are failures, not swallowed OKs
class _Resp:
    def __init__(self, status_code): self.status_code = status_code

real_post = en.requests.post
en.requests.post = lambda *a, **k: _Resp(201)
node2 = en.EdgeNode.__new__(en.EdgeNode)
assert en.EdgeNode.post(node2, "http://x", {}) is True, "201 must succeed"
en.requests.post = lambda *a, **k: _Resp(500)
assert en.EdgeNode.post(node2, "http://x", {}) is False, "500 must fail"
def _raise(*a, **k): raise en.requests.RequestException("down")
en.requests.post = _raise
assert en.EdgeNode.post(node2, "http://x", {}) is False, "transport error must fail"
en.requests.post = real_post
print("POST_STATUS_OK")

# forward_telemetry: failed post restores pending for retry on the next interval
node.pending = dict(msg)
node.last_telemetry = 0.0
node.post = lambda url, payload: False
node.forward_telemetry(now=200.0)
assert node.pending is not None, "failed forward must restore pending"
node.post = lambda url, payload: True
node.forward_telemetry(now=206.0)
assert node.pending is None, "successful retry must clear pending"
print("PENDING_RETRY_OK")

# safe float + buffer cap helpers
assert en._safe_float("1.5") == 1.5
assert en._safe_float("junk") == 0.0
assert en._safe_float(None) == 0.0
assert en._safe_float(float("nan")) == 0.0
assert en._safe_float(float("inf")) == 0.0

class _FakeSerial:
    def read(self, _n): return b"x" * 70000  # no newline ever

node3 = en.EdgeNode.__new__(en.EdgeNode)
node3.ser = _FakeSerial()
node3.buf = b""
node3.last_serial_try = 0.0
node3.pending = None
node3.read_serial()
assert len(node3.buf) <= 65536, f"buffer must be capped, got {len(node3.buf)}"
print("SERIAL_BUFFER_CAP_OK")

# rearm authorization: loopback operator UI allowed, LAN callers need the API key
assert en.rearm_authorized("", "127.0.0.1") is True
assert en.rearm_authorized("", "::1") is True
assert en.rearm_authorized("", "192.168.1.99") is False
assert en.rearm_authorized(en.API_KEY, "192.168.1.99") is True
assert en.rearm_authorized("wrong-key", "192.168.1.99") is False
print("REARM_AUTH_OK")

# load cell not ready: reading is skipped, never forwarded as empty-bin weights
node.pending = dict(msg, lc1_ready=False)
node.last_telemetry = 0.0
before = len(sent)
node.forward_telemetry(now=300.0)
assert node.pending is None, "skipped reading must not linger as pending"
assert len(sent) == before, "not-ready load cell reading must not be forwarded"
print("LC_NOT_READY_SKIP_OK")

# logits vs probabilities: raw logits get softmaxed, a normalized
# probability vector passes through untouched (future Softmax export).
p = en.logits_to_probabilities([2.0, 0.0])
assert abs(p[0] - 0.880797) < 1e-5 and abs(p.sum() - 1.0) < 1e-9, p
p2 = en.logits_to_probabilities([0.7, 0.3])
assert abs(p2[0] - 0.7) < 1e-9 and abs(p2[1] - 0.3) < 1e-9, p2
print("SOFTMAX_AWARE_OK")

# output width validation catches a retrain with a different label count
en.validate_output_width(2)
en.validate_output_width(None)
try:
    en.validate_output_width(6)
    raise AssertionError("width 6 must be rejected")
except RuntimeError:
    pass
print("OUTPUT_WIDTH_OK")