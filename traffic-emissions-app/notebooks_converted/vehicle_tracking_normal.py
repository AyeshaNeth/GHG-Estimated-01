# Single entry point used by the app: run_counting(...)
# Returns a DataFrame with columns: interval, direction, vehicle_class, count
from pathlib import Path
from collections import defaultdict, deque

# Map model class names to reporting buckets (EDIT keys to match your model.names exactly, lowercase)
CLASS_TO_BUCKET = {
    "motorbike": "Motorbike",
    "motorcycle": "Motorbike",
    "bike": "Motorbike",

    "threewheel": "Threewheel",      # ✅ add this exact key
    "threewheeler": "Threewheel",
    "three_wheeler": "Threewheel",
    "auto_rickshaw": "Threewheel",
    "tuk": "Threewheel",

    "car": "Car",
    "lorry": "Lorry",
    "truck": "Lorry",
    "bus": "Bus",
    "van": "Van",
}


# Map buckets to the canonical class names used by the app/factors
BUCKET_TO_CLASS = {
    "Motorbike":  "motorbike",
    "Threewheel": "three_wheeler",
    "Car":        "car",
    "Lorry":      "truck",
    "Bus":        "bus",
    "Van":        "van",
}

def _bucket_from_class_id(cls_id, names):
    key = str(names[int(cls_id)]).lower().strip()
    return CLASS_TO_BUCKET.get(key)

def _video_duration_seconds(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return (frames / fps) if fps > 0 else 0.0

def _count_stream(model, video_path, line_orientation="vertical", line_frac=0.5, conf_thres=0.25,
                  imgsz=640, vid_stride=2, max_frames=1200):
    """
    Count crossings with Ultralytics track(). To keep the MVP responsive:
      - process at lower imgsz,
      - skip frames (vid_stride),
      - stop after max_frames frames.
    """
    import cv2
    video_path = str(video_path)
    cap_probe = cv2.VideoCapture(video_path)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width  = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read video frame size")

    line_pos = int((width if line_orientation == "vertical" else height) * float(line_frac))

    trails = defaultdict(lambda: deque(maxlen=2))
    counted = set()
    dir_counts = {"L2R": defaultdict(int), "R2L": defaultdict(int),
                  "T2B": defaultdict(int), "B2T": defaultdict(int)}

    # Stream tracking with stride & smaller size
    stream = model.track(
        source=video_path,
        tracker="bytetrack.yaml",
        conf=conf_thres,
        stream=True,
        verbose=False,
        persist=True,
        imgsz=imgsz,
        vid_stride=vid_stride
    )

    names = model.names
    frame_seen = 0
    for result in stream:
        frame_seen += 1
        if max_frames and frame_seen > max_frames:
            break

        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        ids  = boxes.id
        clss = boxes.cls
        xyxy = boxes.xyxy
        if ids is None:
            continue

        for i in range(len(ids)):
            tid = int(ids[i].item())
            cls = int(clss[i].item())
            x1, y1, x2, y2 = [float(v.item()) for v in xyxy[i]]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            trails[tid].append((cx, cy, cls))
            if len(trails[tid]) < 2:
                continue

            prev_x, prev_y, _ = trails[tid][0]
            curr_x, curr_y, ccls = trails[tid][1]
            bucket = _bucket_from_class_id(ccls, names)
            if not bucket:
                continue

            if line_orientation == "vertical":
                if prev_x < line_pos <= curr_x and (tid, "L2R") not in counted:
                    dir_counts["L2R"][bucket] += 1; counted.add((tid, "L2R"))
                elif prev_x > line_pos >= curr_x and (tid, "R2L") not in counted:
                    dir_counts["R2L"][bucket] += 1; counted.add((tid, "R2L"))
            else:
                if prev_y < line_pos <= curr_y and (tid, "T2B") not in counted:
                    dir_counts["T2B"][bucket] += 1; counted.add((tid, "T2B"))
                elif prev_y > line_pos >= curr_y and (tid, "B2T") not in counted:
                    dir_counts["B2T"][bucket] += 1; counted.add((tid, "B2T"))

    return dir_counts


def _scale_to_hour(raw_counts, video_path, extrapolate_to_hour=True):
    if not extrapolate_to_hour:
        return raw_counts
    dur = _video_duration_seconds(video_path) or 120.0
    scale = (3600.0 / dur) if dur > 0 else 1.0
    return {k: int(round(v * scale)) for k, v in raw_counts.items()}

def run_counting(video_path: str,
                 model_path: str,
                 direction: str,
                 interval: str,
                 conf: float = 0.25,
                 iou: float = 0.5,  # kept for symmetry, not used directly here
                 *,
                 line_orientation: str = "vertical",
                 line_frac: float = 0.5,
                 left_right_name: str = "Malabe → Kaduwela",
                 right_left_name: str = "Kaduwela → Malabe",
                 extrapolate_to_hour: bool = True):
    """
    Returns DataFrame columns: interval, direction, vehicle_class, count
    """
    from ultralytics import YOLO
    print("DEBUG model names:", YOLO("models/yolov11_custom.pt").names)

    import pandas as pd

    vp, mp = Path(video_path), Path(model_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    if not mp.exists():
        raise FileNotFoundError(f"Model weights not found: {mp}")

    model = YOLO(str(mp))
    dir_counts = _count_stream(
        model=model,
        video_path=vp,
        line_orientation=line_orientation,
        line_frac=line_frac,
        conf_thres=conf
    )

    # Map UI label to a direction tag
    if line_orientation == "vertical":
        desired = "L2R" if direction == left_right_name else "R2L"
    else:
        desired = "T2B" if direction == left_right_name else "B2T"
    if direction not in (left_right_name, right_left_name):
        desired = "L2R" if line_orientation == "vertical" else "T2B"

    raw = dict(dir_counts.get(desired, {}))
    raw = _scale_to_hour(raw, vp, extrapolate_to_hour=extrapolate_to_hour)

    # Build result table in app’s canonical schema
    rows = []
    for bucket, val in raw.items():
        vclass = BUCKET_TO_CLASS.get(bucket)
        if not vclass:
            continue
        rows.append({
            "interval": interval,
            "direction": direction,
            "vehicle_class": vclass,
            "count": int(val)
        })

    # Ensure all 6 classes exist with zeros if missing
    all_classes = ["car", "motorbike", "three_wheeler", "van", "bus", "truck"]
    present = {r["vehicle_class"] for r in rows}
    for cls in all_classes:
        if cls not in present:
            rows.append({
                "interval": interval,
                "direction": direction,
                "vehicle_class": cls,
                "count": 0
            })

    return pd.DataFrame(rows, columns=["interval","direction","vehicle_class","count"])
