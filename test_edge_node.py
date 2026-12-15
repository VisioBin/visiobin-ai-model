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
node.post = lambda url, payload: sent.append((url, payload))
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