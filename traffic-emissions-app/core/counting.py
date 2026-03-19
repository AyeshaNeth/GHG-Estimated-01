from pathlib import Path
import pandas as pd

def run_counting_pipeline(video_path: Path, model_path: Path, direction: str, interval_key: str, conf: float, iou: float) -> pd.DataFrame:
    # Call your real YOLOv11 + ByteTrack code exposed from notebooks_converted
    from notebooks_converted.vehicle_tracking_normal import run_counting
    df = run_counting(
        video_path=str(video_path),
        model_path=str(model_path),
        direction=direction,
        interval=interval_key,
        conf=conf,
        iou=iou
    )
    required = ["interval","direction","vehicle_class","count"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Counting output missing columns: {missing}")
    return df
