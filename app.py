import csv
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)

app = Flask(__name__)

DATASET_ROOT = Path("dataset")
DATASET_ROOT.mkdir(parents=True, exist_ok=True)

SPLITS = ("train", "val", "test")
for split_name in SPLITS:
    (DATASET_ROOT / split_name).mkdir(parents=True, exist_ok=True)
# Clips saved by NailBiteMenu's personal Collect build around each alert. Reviewed on /review,
# then moved whole into train or test (never split frame by frame: neighbors are near-duplicates).
INBOX = DATASET_ROOT / "inbox"
INBOX.mkdir(exist_ok=True)
TEST_SHARE = 0.25
GROUP_GAP_S = 120  # clips this close show the same moment and stay in one split

ALLOWED_LABELS = {"biting", "not_biting"}
CSV_HEADERS = ["filename", "label", "captured_at", "annotated_at"]

# Checked on 2026-11-27 and left out because the model already ignores them:
# drinking from a bottle, phone at your ear, adjusting glasses.
# Sessions worth recording to teach the model what is NOT biting. Each one is recorded twice,
# once into train and once into test, so the test set measures what training didn't see.
# (slug, title, label written while capturing; None = annotate frame by frame afterwards)
SCENARIOS = [
    ("vaping", "Vaping", "not_biting"),
    ("drinking-cup", "Drinking from a cup", "not_biting"),
    ("eating", "Eating a snack", "not_biting"),
    ("chin-on-hand", "Chin resting on your hand", "not_biting"),
    ("touching-lips", "Touching lips or face", "not_biting"),
    ("pen-in-mouth", "Pen or pencil in your mouth", "not_biting"),
    ("scratching-nose", "Scratching your nose", "not_biting"),
    ("yawning", "Yawning, hand over mouth", "not_biting"),
    ("normal-work", "Normal work, no biting (5 min)", "not_biting"),
    # Biting the existing data doesn't cover: other hand, other angle or light, other seat.
    ("biting-new-place", "Biting in a new setting", None),
]

STATE_LOCK = threading.Lock()
PREVIEW_LOCK = threading.Lock()
LATEST_PREVIEW: Optional[bytes] = None
CAPTURE_STATE: Dict[str, Optional[object]] = {
    "status": "idle",
    "session_id": None,
    "session_dir": None,
    "split": None,
    "duration": 0.0,
    "started_at": None,
    "captured": 0,
    "message": "",
    "label": None,
    "stop_event": None,
    "thread": None,
}


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower())
    slug = slug.strip("-")
    return slug or "session"


def _set_state(**kwargs) -> None:
    with STATE_LOCK:
        CAPTURE_STATE.update(kwargs)


def _public_state() -> Dict[str, object]:
    with STATE_LOCK:
        state_copy = CAPTURE_STATE.copy()
    progress = 0.0
    remaining = None
    if (
        state_copy["status"] == "running"
        and state_copy["started_at"]
        and state_copy["duration"]
    ):
        elapsed = time.time() - float(state_copy["started_at"])
        duration = float(state_copy["duration"])
        progress = max(0.0, min(elapsed / duration, 1.0))
        remaining = max(duration - elapsed, 0.0)

    return {
        "status": state_copy["status"],
        "sessionId": state_copy["session_id"],
        "split": state_copy.get("split"),
        "captured": state_copy["captured"],
        "message": state_copy["message"],
        "progress": progress,
        "remaining": remaining,
        "duration": state_copy["duration"],
        "label": state_copy.get("label"),
    }


def _reset_preview() -> None:
    global LATEST_PREVIEW
    with PREVIEW_LOCK:
        LATEST_PREVIEW = None


def _update_preview(frame: Optional[bytes]) -> None:
    global LATEST_PREVIEW
    with PREVIEW_LOCK:
        LATEST_PREVIEW = frame


def start_capture(
    session_name: str,
    duration_minutes: float,
    interval_seconds: float,
    split: str,
    label: Optional[str] = None,
    camera: int = 0,
) -> str:
    if interval_seconds <= 0:
        raise ValueError("Interval must be greater than zero.")
    duration_seconds = duration_minutes * 60
    if duration_seconds <= 0:
        raise ValueError("Duration must be greater than zero.")

    if split not in SPLITS:
        raise ValueError(f"Split must be one of {', '.join(SPLITS)}")
    if label is not None and label not in ALLOWED_LABELS:
        raise ValueError(f"Label must be one of {', '.join(sorted(ALLOWED_LABELS))}")

    session_slug = slugify(session_name or "session")
    session_id = f"{session_slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_dir = DATASET_ROOT / split / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    images_dir = session_dir / "images"
    images_dir.mkdir(exist_ok=True)

    captures_log = session_dir / "captures.csv"
    if not captures_log.exists():
        with captures_log.open("w", newline="") as log_file:
            writer = csv.DictWriter(log_file, fieldnames=["filename", "captured_at"])
            writer.writeheader()

    _reset_preview()
    stop_event = threading.Event()
    with STATE_LOCK:
        if CAPTURE_STATE["status"] == "running":
            raise RuntimeError("Capture already in progress.")
        CAPTURE_STATE.update(
            {
                "status": "running",
                "session_id": session_id,
                "session_dir": session_dir,
                "split": split,
                "duration": duration_seconds,
                "started_at": time.time(),
                "captured": 0,
                "message": "Capturing...",
                "label": label,
                "stop_event": stop_event,
            }
        )

    worker_args = (session_dir, duration_seconds, interval_seconds, stop_event, label, camera)
    thread = threading.Thread(target=capture_worker, args=worker_args, daemon=True)
    _set_state(thread=thread)
    thread.start()
    return session_id


def capture_worker(
    session_dir: Path,
    duration_seconds: float,
    interval_seconds: float,
    stop_event: threading.Event,
    label: Optional[str] = None,
    camera: int = 0,
) -> None:
    images_dir = session_dir / "images"
    captures_log = session_dir / "captures.csv"
    annotations_path = session_dir / "annotations.csv"
    # Index order is macOS's: with Continuity Camera an iPhone can take 0, so it's selectable.
    cap = cv2.VideoCapture(camera)
    # Same 16:9 frames as the existing dataset and NailBiteMenu's camera preset.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        _set_state(
            status="failed",
            message=f"Unable to open camera {camera}.",
            thread=None,
            stop_event=None,
        )
        _reset_preview()
        return

    end_time = time.time() + duration_seconds
    shot_idx = 0
    # A whole-session label is written as frames arrive, so the session needs no annotating.
    ann_file = None
    ann_writer = None
    if label:
        is_new = not annotations_path.exists()
        ann_file = annotations_path.open("a", newline="")
        ann_writer = csv.DictWriter(ann_file, fieldnames=CSV_HEADERS)
        if is_new:
            ann_writer.writeheader()

    with captures_log.open("a", newline="") as log_file:
        capture_writer = csv.DictWriter(
            log_file, fieldnames=["filename", "captured_at"]
        )

        while time.time() < end_time and not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.2)
                continue

            success_encode, jpeg = cv2.imencode(".jpg", frame)
            if success_encode:
                _update_preview(jpeg.tobytes())

            timestamp = datetime.utcnow()
            filename = f"{shot_idx:05d}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            file_path = images_dir / filename
            if cv2.imwrite(str(file_path), frame):
                capture_writer.writerow(
                    {"filename": filename, "captured_at": timestamp.isoformat()}
                )
                log_file.flush()
                if ann_writer:
                    ann_writer.writerow(
                        {
                            "filename": filename,
                            "label": label,
                            "captured_at": timestamp.isoformat(),
                            "annotated_at": timestamp.isoformat(),
                        }
                    )
                    ann_file.flush()
                shot_idx += 1
                _set_state(captured=shot_idx)

            # Sleep to respect the remaining interval while allowing cancellation.
            remaining_interval = interval_seconds
            while remaining_interval > 0 and not stop_event.is_set():
                chunk = min(0.1, remaining_interval)
                time.sleep(chunk)
                remaining_interval -= chunk

    cap.release()
    if ann_file:
        ann_file.close()

    if stop_event.is_set():
        _set_state(
            status="cancelled",
            message="Capture cancelled.",
            thread=None,
            stop_event=None,
        )
        _reset_preview()
    elif shot_idx == 0:
        _set_state(
            status="failed",
            message="No frames captured. Please retry.",
            thread=None,
            stop_event=None,
        )
        _reset_preview()
    else:
        _set_state(
            status="completed",
            message=f"Capture complete. Saved {shot_idx} frames.",
            thread=None,
            stop_event=None,
        )
        _reset_preview()


def cancel_capture() -> None:
    with STATE_LOCK:
        stop_event = CAPTURE_STATE.get("stop_event")
    if stop_event:
        stop_event.set()


def list_sessions() -> (
    Tuple[List[Dict[str, object]], Dict[str, int], Dict[str, Dict[str, int]]]
):
    groups: List[Dict[str, object]] = []
    dataset_root = DATASET_ROOT.resolve()
    totals = {"captured": 0, "annotated": 0}
    label_totals = {"biting": 0, "not_biting": 0}
    for split in SPLITS:
        split_dir = (dataset_root / split).resolve()
        sessions: List[Dict[str, object]] = []
        split_captured = 0
        split_annotated = 0
        split_labels = {"biting": 0, "not_biting": 0}
        if split_dir.exists():
            for session_dir in sorted(
                split_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True
            ):
                images_dir = session_dir / "images"
                if not images_dir.exists():
                    continue
                session_id = session_dir.name
                image_files = sorted(images_dir.glob("*.jpg"))
                annotations = _load_annotations(session_dir)
                captured_count = len(image_files)
                annotated_count = len(annotations)
                for ann in annotations.values():
                    label = ann.get("label")
                    if label in split_labels:
                        split_labels[label] += 1
                sessions.append(
                    {
                        "session_id": session_id,
                        "captured": captured_count,
                        "annotated": annotated_count,
                        "created_at": datetime.fromtimestamp(
                            session_dir.stat().st_mtime
                        ).strftime("%b %d, %Y %H:%M"),
                        "split": split,
                    }
                )
                split_captured += captured_count
                split_annotated += annotated_count
        totals["captured"] += split_captured
        totals["annotated"] += split_annotated
        for label_name, count in split_labels.items():
            label_totals[label_name] += count
        groups.append(
            {
                "split": split,
                "sessions": sessions,
                "captured": split_captured,
                "annotated": split_annotated,
            }
        )
        groups[-1]["label_counts"] = split_labels
    return groups, totals, label_totals


def _ensure_session_dir(split: str, session_id: str) -> Path:
    if split not in SPLITS:
        abort(404)
    dataset_root = DATASET_ROOT.resolve()
    candidate = (DATASET_ROOT / split / session_id).resolve()
    if not candidate.exists() or not candidate.is_dir():
        abort(404)
    if dataset_root not in candidate.parents:
        abort(404)
    return candidate


def _load_annotations(session_dir: Path) -> Dict[str, Dict[str, str]]:
    annotations_path = session_dir / "annotations.csv"
    if not annotations_path.exists():
        return {}
    annotations: Dict[str, Dict[str, str]] = {}
    with annotations_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            annotations[row["filename"]] = row
    return annotations


def _load_capture_log(session_dir: Path) -> Dict[str, str]:
    captures_path = session_dir / "captures.csv"
    if not captures_path.exists():
        return {}
    captures: Dict[str, str] = {}
    with captures_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            captures[row["filename"]] = row["captured_at"]
    return captures


def _append_annotation(session_dir: Path, filename: str, label: str) -> None:
    annotations_path = session_dir / "annotations.csv"
    is_new_file = not annotations_path.exists()
    captured_at_map = _load_capture_log(session_dir)
    captured_at = captured_at_map.get(filename, "")
    with annotations_path.open("a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_HEADERS)
        if is_new_file:
            writer.writeheader()
        writer.writerow(
            {
                "filename": filename,
                "label": label,
                "captured_at": captured_at,
                "annotated_at": datetime.utcnow().isoformat(),
            }
        )


def scenario_progress() -> List[Dict[str, object]]:
    """Which suggested sessions already exist in train and in test."""
    names = {
        split: [p.name for p in (DATASET_ROOT / split).iterdir() if p.is_dir()]
        for split in SPLITS
    }
    return [
        {
            "slug": slug,
            "title": title,
            "label": label,
            **{
                split: sum(n.startswith(slug + "_") for n in names[split])
                for split in SPLITS
            },
        }
        for slug, title, label in SCENARIOS
    ]


@app.get("/")
def index() -> str:
    return render_template(
        "index.html", state=_public_state(), scenarios=scenario_progress()
    )


@app.post("/start")
def start_endpoint():
    data = request.get_json(force=True, silent=True) or {}
    try:
        session_name = data.get("sessionName", "")
        duration = float(data.get("durationMinutes", 5))
        interval = float(data.get("intervalSeconds", 5))
        split = data.get("splitName", "train")
        label = data.get("label") or None
        camera = int(data.get("camera", 0))
        session_id = start_capture(session_name, duration, interval, split, label, camera)
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"status": "ok", "sessionId": session_id, "split": split})


@app.post("/cancel")
def cancel_endpoint():
    cancel_capture()
    return jsonify({"status": "cancelled"})


@app.get("/status")
def status_endpoint():
    return jsonify(_public_state())


@app.get("/sessions")
def sessions_view():
    session_groups, totals, label_totals = list_sessions()
    has_any = any(group["sessions"] for group in session_groups)
    return render_template(
        "sessions.html",
        sessions=session_groups,
        totals=totals,
        label_totals=label_totals,
        has_any=has_any,
    )


@app.get("/preview")
def preview_endpoint():
    with PREVIEW_LOCK:
        frame = LATEST_PREVIEW
    if not frame:
        return Response(status=204)
    response = Response(frame, mimetype="image/jpeg")
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.get("/annotate/<split>/<session_id>")
def annotate_view(split: str, session_id: str):
    session_dir = _ensure_session_dir(split, session_id)
    images_dir = session_dir / "images"
    image_files = sorted([p.name for p in images_dir.glob("*.jpg")])
    annotations = _load_annotations(session_dir)
    payload = [
        {"filename": name, "label": annotations.get(name, {}).get("label")}
        for name in image_files
    ]
    start_index = 0
    for idx, entry in enumerate(payload):
        if not entry["label"]:
            start_index = idx
            break
    else:
        start_index = 0
    return render_template(
        "annotate.html",
        split=split,
        session_id=session_id,
        images_json=json.dumps(payload),
        start_index=start_index,
    )


@app.post("/annotate/<split>/<session_id>")
def annotate_endpoint(split: str, session_id: str):
    session_dir = _ensure_session_dir(split, session_id)
    data = request.get_json(force=True, silent=True) or {}
    filename = data.get("filename", "")
    label = data.get("label", "")
    if label not in ALLOWED_LABELS:
        return jsonify({"error": "Invalid label."}), 400
    image_path = (session_dir / "images" / filename).resolve()
    if not image_path.exists() or not image_path.is_file():
        return jsonify({"error": "Image not found."}), 404
    if os.path.commonpath([image_path, session_dir]) != str(session_dir):
        abort(400)
    _append_annotation(session_dir, filename, label)
    return jsonify({"status": "ok"})


@app.get("/dataset/<split>/<session_id>/<path:filename>")
def serve_image(split: str, session_id: str, filename: str):
    session_dir = _ensure_session_dir(split, session_id)
    images_dir = session_dir / "images"
    return send_from_directory(images_dir, filename)


def _clip_dir(clip_id: str) -> Path:
    candidate = (INBOX / clip_id).resolve()
    if candidate.parent != INBOX.resolve() or not (candidate / "images").is_dir():
        abort(404)
    return candidate


def _read_csv(path: Path, key: str, value: str) -> Dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row[key]: row[value] for row in csv.DictReader(f)}


def _write_annotations(clip: Path, labels: Dict[str, str]) -> None:
    captured = _load_capture_log(clip)
    now = datetime.utcnow().isoformat()
    with (clip / "annotations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for name, label in sorted(labels.items()):
            writer.writerow({"filename": name, "label": label, "captured_at": captured.get(name, ""), "annotated_at": now})


def _clip_state(clip: Path) -> Dict[str, object]:
    meta_path = clip / "clip.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    frames = sorted(p.name for p in (clip / "images").glob("*.jpg"))
    labels = {name: row["label"] for name, row in _load_annotations(clip).items()}
    # One click in the menu bar said "not biting": every frame of a false alert is not biting.
    if meta.get("verdict") == "not_biting" and not labels:
        labels = {name: "not_biting" for name in frames}
        _write_annotations(clip, labels)
    scores = _read_csv(clip / "scores.csv", "filename", "score")
    kind = meta.get("kind") or clip.name.split("_")[0]
    created = meta.get("created_at")
    when = datetime.strptime(clip.name.split("_", 1)[1], "%Y%m%d_%H%M%S") if "_" in clip.name else None
    return {
        "id": clip.name,
        "kind": kind,
        "app": meta.get("app"),
        "verdict": meta.get("verdict"),
        "threshold": meta.get("threshold", 0.75),
        "when": when.strftime("%a %b %-d, %H:%M") if when else (created or ""),
        "frames": [
            {"name": n, "score": float(scores[n]) if n in scores else None, "label": labels.get(n)}
            for n in frames
        ],
        "ready": bool(frames) and all(n in labels for n in frames),
    }


def _clip_time(name: str) -> Optional[datetime]:
    try:
        return datetime.strptime(name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    except (IndexError, ValueError):
        return None


def _has_biting(clip: Path) -> bool:
    return any(row["label"] == "biting" for row in _load_annotations(clip).values())


def _next_split(clip: Path) -> str:
    """Keep about a quarter of the alert clips in test, so evaluation sees clips training didn't.

    Clips within GROUP_GAP_S of a filed clip show the same moment, so they follow it: otherwise test
    partly repeats train. A new moment goes to test while its kind (with or without biting frames)
    has less than TEST_SHARE there, so test keeps biting clips too."""
    filed = [(s, p) for s in ("train", "test") for p in (DATASET_ROOT / s).glob("*") if p.name.split("_")[0] in ("alert", "missed")]
    t = _clip_time(clip.name)
    if t:
        near = [(abs((pt - t).total_seconds()), s) for s, p in filed if (pt := _clip_time(p.name))]
        near = [x for x in near if x[0] <= GROUP_GAP_S]
        if near:
            return min(near)[1]
    biting = _has_biting(clip)
    same = [s for s, p in filed if _has_biting(p) == biting]
    return "test" if same.count("test") < TEST_SHARE * (len(same) + 1) else "train"


def _file_clip(clip: Path, split: str) -> str:
    shutil.move(str(clip), str(DATASET_ROOT / split / clip.name))
    return split


@app.get("/review")
def review_view():
    clips = [_clip_state(p) for p in sorted(INBOX.iterdir(), reverse=True) if (p / "images").is_dir()]
    return render_template("review.html", clips_json=json.dumps(clips), test_share=int(TEST_SHARE * 100))


@app.post("/review/<clip_id>/labels")
def review_labels(clip_id: str):
    clip = _clip_dir(clip_id)
    data = request.get_json(force=True, silent=True) or {}
    frames = {p.name for p in (clip / "images").glob("*.jpg")}
    labels = {n: l for n, l in (data.get("labels") or {}).items() if n in frames and l in ALLOWED_LABELS}
    _write_annotations(clip, labels)
    return jsonify(_clip_state(clip))


@app.post("/review/<clip_id>/file")
def review_file(clip_id: str):
    clip = _clip_dir(clip_id)
    split = (request.get_json(force=True, silent=True) or {}).get("split") or _next_split(clip)
    if split not in ("train", "test") or not _clip_state(clip)["ready"]:
        return jsonify({"error": "Label every frame first."}), 400
    return jsonify({"split": _file_clip(clip, split)})


@app.post("/review/file-ready")
def review_file_ready():
    filed = {"train": 0, "test": 0}
    for clip in sorted(INBOX.iterdir()):
        if (clip / "images").is_dir() and _clip_state(clip)["ready"]:
            filed[_file_clip(clip, _next_split(clip))] += 1
    return jsonify(filed)


@app.post("/review/<clip_id>/delete")
def review_delete(clip_id: str):
    shutil.rmtree(_clip_dir(clip_id))
    return jsonify({"status": "deleted"})


@app.get("/inbox/<clip_id>/<path:filename>")
def serve_clip_image(clip_id: str, filename: str):
    return send_from_directory(_clip_dir(clip_id) / "images", filename)


def main() -> None:
    app.run(host="127.0.0.1", port=5009, debug=False)  # camera control: never expose on the LAN


if __name__ == "__main__":
    main()
