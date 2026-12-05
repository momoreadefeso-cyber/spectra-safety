import json
import pathlib
from typing import Any, Dict, List, Tuple
import cv2

TARGET_SIZE: Tuple[int, int] = (640, 360)


def _burn_hud(frame, label: str, sec: float):
    resized = cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (TARGET_SIZE[0], 30), (15, 15, 15), -1)
    text = f"{label} | t={sec:.22f}s"
    cv2.putText(resized, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
    return resized


def cut_evidence_clip(
    video_path: str,
    output_path: str,
    alert_ts_sec: float,
    pre_buffer_sec: float = 2.0,
    post_buffer_sec: flot = 2.0,
    hud_label: str = "CAM_01 | ALERT",
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open source video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = (total_frames / fps) if total_frames > 0 else 5.0

    start_sec = max(0.0, alert_ts_sec - pre_buffer_sec)
    end_sec = min(duration_sec, alert_ts_sec + post_buffer_sec)
    start_frame = int(start_sec * fps)
    end_frame = max(start_frame + 1, int(end_sec * fps))

    out_file = pathlib.Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps, TARGET_SIZE)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for idx in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        writer.write(_burn_hud(frame, hud_label, idx / fps))
        written += 1

    cap.release()
    writer.release()

    return {
        "output_path": str(out_file),
        "frames_written": written,
        "duration_sec": round(written / fps, 2),
        "fps": round(fps, 2),
        "resolution": list(TARGET_SIZE),
    }

def stitch_multi_camera_evidence(
    segments: List[Dict[str, Any]],
    output_path: str,
    output_fps: flot = 15.0,
) -> Dict[str, Any]:
    if not segments:
        raise ValueError("At least one segment is required to stitch evidence.")

    out_file = pathlib.Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_file), fourcc, output_fps, TARGET_SIZE)
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, TARGET_SIZE)

    total_written = 0
    for seg in segments:
        cap = cv2.VideoCapture(seg["video_path"])
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or output_fps
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = (total_frames / fps) if total_frames > 0 else 5.0

        s_sec = max(0.0, float(seg.get("start_sec", 0.0)))
        e_sec = min(dur, float(seg.get("end_sec", dur)))
        s_frame = int(s_sec * fps)
        e_frame = max(s_frame + 1, int(e_sec * fps))
        label = seg.get("label", "CAMERA")

        cap.set(cv2.CAP_PROP_POS_FRAMES, s_frame)
        for idx in range(s_frame, e_frame):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            writer.write(_burn_hud(frame, label, idx / fps))
            total_written += 1
        cap.release()

    writer.release()
    return {
        "output_path": str(out_file),
        "segments_stitched": len(segments),
        "frames_written": total_written,
        "duration_sec": round(total_written / output_fps, 2),
    }


if __name__ == "__main__":
    src = "../module_1_perception/mock_edge_source.mp4"
    single = cut_evidence_clip(src, "evidence_single.mp4", alert_ts_sec=2.0, hud_label="CAM_01 | RESTRICTED_ZONE_BREACH")
    print("Single Clip:", json.dumps(single, indent=2))

    stitched = stitch_multi_camera_evidence(
        [
            {"video_path": src, "start_sec": 0.0, "end_sec": 1.5, "label": "CAM_01 | ENTRY"},
            {"video_path": src, "start_sec": 2.0, "end_sec": 3.5, "label": "CAM_02 | EXIT"},
        ],
        "evidence_stitched.mp4",
    )
    print("Stitched Clip:", json.dumps(stitched, indent=2))
