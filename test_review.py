"""Checks the studio's /review routes on fake inbox clips in a temp folder (never touches dataset/)."""
import json, os, sys, tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
inbox = tmp / "dataset/inbox"
for cid, verdict, n in [("alert_20261128_101500", "not_biting", 15),
                        ("alert_20261128_101600", "not_biting", 15),  # 1 min later: same moment
                        ("alert_20261128_103000", "not_biting", 15),
                        ("alert_20261128_113200", "biting", 15),
                        ("missed_20261128_120400", None, 10)]:
    d = inbox / cid; (d / "images").mkdir(parents=True)
    rows = []
    for i in range(n):
        cv2.imwrite(str(d / "images" / f"{i:05d}_x.jpg"), np.zeros((9, 16, 3), np.uint8))
        rows.append(f"{i:05d}_x.jpg")
    (d / "captures.csv").write_text("filename,captured_at\n" + "".join(f"{r},2026-11-28T10:15:00\n" for r in rows))
    (d / "scores.csv").write_text("filename,score\n" + "".join(f"{r},{min(1, max(0, (i - 6) / 6)):.4f}\n" for i, r in enumerate(rows)))
    (d / "clip.json").write_text(json.dumps({"kind": cid.split("_")[0], "threshold": 0.75, "verdict": verdict}))
os.chdir(tmp)
sys.path.insert(0, str(HERE))
import app as studio
c = studio.app.test_client()
assert c.get("/review").status_code == 200
assert c.post("/review/missed_20261128_120400/file", json={"split": "train"}).status_code == 400  # unlabeled
assert c.post("/review/alert_20261128_113200/file", json={"split": "train"}).status_code == 400   # verdict biting alone isn't labels
r = c.post("/review/file-ready").get_json()
assert r == {"train": 1, "test": 2}, r  # first no-bite moment to test, its neighbor follows it, the next to train
assert (tmp / "dataset/test/alert_20261128_101600").is_dir() and (tmp / "dataset/train/alert_20261128_103000").is_dir()
ann = (tmp / "dataset/test/alert_20261128_101500/annotations.csv").read_text().splitlines()
assert len(ann) == 16 and all(l.split(",")[1] == "not_biting" for l in ann[1:])
labels = {f"{i:05d}_x.jpg": "biting" for i in range(10)}
assert c.post("/review/missed_20261128_120400/labels", json={"labels": labels}).get_json()["ready"]
assert c.post("/review/missed_20261128_120400/file", json={}).get_json() == {"split": "test"}  # first biting clip: test gets biting too
assert c.post("/review/alert_20261128_113200/delete").status_code == 200
assert not any(inbox.iterdir())
assert c.get("/review/x/../../app.py").status_code in (404, 405)
print("ok")
