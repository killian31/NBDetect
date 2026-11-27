"""python test_evaluate_alerts.py — checks the alert replay on a synthetic session."""
from evaluate_alerts import replay, roc_auc

# 10 min at 1 frame/s: biting from 100-130 s, a vape-like false spike at 400-405 s.
times = [float(t) for t in range(600)]
labels = [int(100 <= t < 130) for t in times]
probs = [0.95 if 100 <= t < 130 or 400 <= t < 405 else 0.05 for t in times]
r = replay(times, probs, labels, 0.75)
assert r["episodes"] == 1 and r["caught"] == 1, r
assert r["delays"][0] <= 2, r["delays"]  # EMA needs a frame or two to cross 0.75
assert r["false_alerts"] == 1, r  # the spike, once
assert r["frame_fp"] == 5 and r["frame_tp"] == 30, r
assert abs(r["not_biting_hours"] - 570 / 3600) < 1e-9
assert roc_auc([0.9, 0.1], [1, 0]) == 1.0
assert replay([0.0, 1.0], [0.9, 0.9], [1, 1], 0.75)["interval_s"] == 1.0  # two frames, one gap
print("ok")
