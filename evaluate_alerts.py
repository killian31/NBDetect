"""Score a checkpoint the way NailBiteMenu uses it: alerts, not frames.

For every session in a split, replays the app's alert logic on the captured frames and reports
  - false alerts per hour of not-biting time,
  - share of biting episodes that got an alert, and how long the alert took,
  - frame-level recall and false-positive rate, for reference.

    python evaluate_alerts.py checkpoint/nbdetect_mobilenetv3_224.pt --split test
    python evaluate_alerts.py runs/exp/best_model.pt --json runs/exp/alerts.json

ponytail: frames are captured every 1-3 s while the app sees 5 fps, so the app's per-frame EMA
is rescaled to the capture interval and each frame stands in for its whole interval. Good for
comparing models with each other; absolute numbers are approximate.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image

from nbdetect.data import create_transforms, load_split_records
from nbdetect.model import LABEL_TO_INDEX, build_model

# Mirrors NailBiteMenu's MonitorViewModel / Episode.
APP_FPS = 5.0
APP_ALPHA = 0.40
EPISODE_GAP = 30.0  # seconds without a hit before the next hit is a new alert
LABEL_SLACK = 5.0  # an alert within this many seconds of a biting frame counts as correct


def frame_time(path: Path) -> float:
    # Filenames are "<index>_<YYYYmmdd_HHMMSS_ffffff>.jpg" (see app.py).
    stamp = path.stem.split("_", 1)[1]
    return datetime.strptime(stamp, "%Y%m%d_%H%M%S_%f").timestamp()


@torch.no_grad()
def predict(checkpoint: Path, paths: List[Path], image_size: int, device: str) -> List[float]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    image_size = image_size or state.get("args", {}).get("image_size", 224)
    model = build_model(pretrained=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.eval().to(device)
    _, tf = create_transforms(image_size)
    probs: List[float] = []
    for i in range(0, len(paths), 32):
        batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i : i + 32]])
        logits = model(batch.to(device))
        probs += logits.softmax(1)[:, LABEL_TO_INDEX["biting"]].cpu().tolist()
    return probs


def replay(times: List[float], probs: List[float], labels: List[int], threshold: float) -> Dict:
    """Run the app's EMA + episode logic over one session."""
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    dt = gaps[len(gaps) // 2] if gaps else 1.0  # median capture interval
    alpha = 1 - (1 - APP_ALPHA) ** (APP_FPS * dt)  # same smoothing per second as the app
    ema, last_hit = 0.0, float("-inf")
    hits, alerts = [], []
    for t, p in zip(times, probs):
        ema = (1 - alpha) * ema + alpha * p
        if ema >= threshold:
            if t - last_hit > EPISODE_GAP:
                alerts.append(t)
            hits.append(t)
            last_hit = t

    biting_times = [t for t, y in zip(times, labels) if y]
    correct = lambda t: any(abs(t - b) <= LABEL_SLACK for b in biting_times)
    false_alerts = sum(not correct(t) for t in alerts)

    # Biting episodes: runs of biting frames with no gap longer than EPISODE_GAP.
    episodes: List[Tuple[float, float]] = []
    for t in biting_times:
        if episodes and t - episodes[-1][1] <= EPISODE_GAP:
            episodes[-1] = (episodes[-1][0], t)
        else:
            episodes.append((t, t))
    delays = []
    for start, end in episodes:
        first = next((h for h in hits if start - LABEL_SLACK <= h <= end + LABEL_SLACK), None)
        if first is not None:
            delays.append(max(0.0, first - start))

    pos = [p >= threshold for p, y in zip(probs, labels) if y]
    neg = [p >= threshold for p, y in zip(probs, labels) if not y]
    return {
        "frames": len(times),
        "interval_s": dt,
        "not_biting_hours": len(neg) * dt / 3600,
        "false_alerts": false_alerts,
        "episodes": len(episodes),
        "caught": len(delays),
        "delays": delays,
        "frame_tp": sum(pos),
        "frame_pos": len(pos),
        "frame_fp": sum(neg),
        "frame_neg": len(neg),
    }


def roc_auc(probs: List[float], labels: List[int]) -> float:
    pos = [p for p, y in zip(probs, labels) if y]
    neg = [p for p, y in zip(probs, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def summarize(rows: List[Dict]) -> Dict:
    total = {k: sum(r[k] for r in rows) for k in ("not_biting_hours", "false_alerts", "episodes", "caught", "frame_tp", "frame_pos", "frame_fp", "frame_neg")}
    delays = sorted(d for r in rows for d in r["delays"])
    hours = total["not_biting_hours"]
    return {
        "false_alerts_per_hour": total["false_alerts"] / hours if hours else float("nan"),
        "false_alerts": total["false_alerts"],
        "episodes_caught": f"{total['caught']}/{total['episodes']}",
        "median_delay_s": delays[len(delays) // 2] if delays else float("nan"),
        "frame_recall": total["frame_tp"] / total["frame_pos"] if total["frame_pos"] else float("nan"),
        "frame_fpr": total["frame_fp"] / total["frame_neg"] if total["frame_neg"] else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--image-size", type=int, default=0, help="Default: from the checkpoint.")
    ap.add_argument("--thresholds", default="0.5,0.75,0.9", help="App default is 0.75.")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json", type=Path, help="Also write the results here.")
    args = ap.parse_args()

    records = load_split_records(args.dataset, args.split)
    probs = predict(args.checkpoint, [r.image_path for r in records], args.image_size, args.device)

    sessions: Dict[str, List[Tuple[float, float, int]]] = {}
    for r, p in zip(records, probs):
        sessions.setdefault(r.image_path.parent.parent.name, []).append(
            (frame_time(r.image_path), p, int(r.label == "biting"))
        )
    thresholds = [float(t) for t in args.thresholds.split(",")]
    labels = [int(r.label == "biting") for r in records]
    out = {"checkpoint": str(args.checkpoint), "split": args.split, "roc_auc": roc_auc(probs, labels), "thresholds": {}}

    print(f"{args.checkpoint} on {args.split}: {len(records)} frames, ROC AUC {out['roc_auc']:.3f}")
    for thr in thresholds:
        rows = {}
        for name, items in sorted(sessions.items()):
            items.sort()
            t, p, y = zip(*items)
            rows[name] = replay(list(t), list(p), list(y), thr)
        summary = summarize(list(rows.values()))
        out["thresholds"][str(thr)] = {"summary": summary, "sessions": rows}

        print(f"\nThreshold {thr:.2f}: {summary['false_alerts_per_hour']:.1f} false alerts/h, "
              f"episodes caught {summary['episodes_caught']}, median delay {summary['median_delay_s']:.1f}s, "
              f"frame recall {summary['frame_recall']:.3f}, frame FPR {summary['frame_fpr']:.3f}")
        print(f"  {'session':<44} {'frames':>6} {'false':>5} {'caught':>7} {'FPR':>6}")
        for name, r in rows.items():
            fpr = r["frame_fp"] / r["frame_neg"] if r["frame_neg"] else float("nan")
            print(f"  {name:<44} {r['frames']:>6} {r['false_alerts']:>5} {r['caught']:>3}/{r['episodes']:<3} {fpr:>6.3f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
