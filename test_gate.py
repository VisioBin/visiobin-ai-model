from edge_node import TriggerGate

T = 0.85
g = TriggerGate(T, confirm=3, cooldown=10, rearm_below=0.75)

# one strong frame is not enough
assert not g.update("Organik", 0.90, 0.0), "single frame must not fire"
assert not g.update("Organik", 0.91, 1.0), "two frames must not fire"
assert g.update("Organik", 0.92, 2.0), "third consistent frame should fire"
print("CONFIRM_3_OK")

# latched while object stays in view
for t in range(3, 60):
    assert not g.update("Organik", 0.95, float(t)), "must stay latched while object present"
print("LATCH_OK")

# still latched during cooldown even after scene clears once
assert not g.update("Organik", 0.40, 70.0)
assert not g.update("Organik", 0.20, 70.5)
assert not g.update("Organik", 0.10, 71.0)
assert not g.update("Organik", 0.10, 71.5)

# object gone long enough -> rearm, then a new object fires again
for t in range(72, 90):
    fired = g.update("Organik", 0.10, float(t))
    if fired:
        raise AssertionError("must not fire while scene empty")
print("REARM_OK", g.armed)
assert g.armed
assert not g.update("Organik", 0.90, 100.0)
assert not g.update("Organik", 0.91, 101.0)
assert g.update("Organik", 0.93, 102.0)
print("REFIRE_OK")

# weak frames never trigger
g2 = TriggerGate(T, confirm=3, cooldown=10, rearm_below=0.75)
for t in range(10):
    assert not g2.update("Anorganik", 0.70, float(t))
print("BELOW_THRESHOLD_OK")

# alternating labels reset the streak
g3 = TriggerGate(T, confirm=3, cooldown=10, rearm_below=0.75)
assert not g3.update("Organik", 0.90, 2.1)
assert not g3.update("Anorganik", 0.90, 2.2)
assert not g3.update("Organik", 0.90, 2.3)
assert not g3.update("Anorganik", 0.90, 2.4)
assert not g3.update("Anorganik", 0.90, 2.5)
assert g3.update("Anorganik", 0.90, 2.6)
print("LABEL_RESET_OK")
# latch timeout: a confidently-classified background must not latch forever
g4 = TriggerGate(T, confirm=3, cooldown=10, rearm_below=0.75, latch_timeout=30.0)
assert not g4.update("Organik", 0.90, 0.0)
assert not g4.update("Organik", 0.91, 1.0)
assert g4.update("Organik", 0.92, 2.0)
for t in range(3, 32):
    assert not g4.update("Anorganik", 0.95, float(t)), f"must not refire before latch timeout (t={t})"
assert g4.update("Anorganik", 0.95, 32.0), "latch timeout must rearm and allow refire"
print("LATCH_TIMEOUT_OK")
print("ALL_GATE_TESTS_PASS")