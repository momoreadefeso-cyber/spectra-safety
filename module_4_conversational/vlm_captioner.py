import base64
import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

OLLAMA_HOST = "127" + ".0.0.1"
OLLAMA_PORT = 11434
OLLAMA_GENERATE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate"
DEFAULT_VLM_MODEL = "gemma3:4b"


def extract_sharpest_keyframe(
    video_path: str, num_samples: int = 10
) -> Tuple[np.ndarray, float, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps > 0 and total_frames > 0:
        duration_ms = (total_frames / fps) * 1000.0
    else:
        duration_ms = 5000.0

    timestamps_ms = np.linspace(0, duration_ms, num=num_samples, endpoint=False)
    candidates = []

    for ms in timestamps_ms:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        candidates.append((score, float(ms) / 1000.0, frame))

    cap.release()

    if not candidates:
        raise RuntimeError(f"No readable frames found in {video_path}")

    candidates.sort(key=lambda item: item.__getitem__(0), reverse=True)
    best_score, best_ts, best_frame = candidates.pop(0)
    return best_frame, best_score, best_ts

def encode_frame_base64(frame: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("Failed to encode keyframe to JPEG bytes.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def build_metadata_fallback(alert_metadata: Dict[str, Any]) -> str:
    alert_type = alert_metadata.get("alert_type", "SECURITY_EVENT")
    camera_id = alert_metadata.get("camera_id", "unknown_camera")
    obj_class = alert_metadata.get("object_class", "object")
    color = alert_metadata.get("color", "")
    plate = alert_metadata.get("license_plate", "")

    subject = f"{color} {obj_class}".strip()
    plate_note = f" (Plate: {plate})" if plate else ""
    return f"[Fallback Summary] {alert_type} on {camera_id}: {subject}{plate_note} detected."


def caption_alert_clip(
    video_path: str,
    alert_metadata: Optional[Dict[str, Any]] = None,
    model: str = DEFAULT_VLM_MODEL,
    timeout_sec: int = 30,
) -> Dict[str, Any]:
    metadata = alert_metadata or {}
    best_frame, sharpness_score, keyframe_ts = extract_sharpest_keyframe(video_path)
    image_b64 = encode_frame_base64(best_frame)

    prompt = (
        f"Security alert '{metadata.get('alert_type', 'EVENT')}' triggered on "
        f"camera '{metadata.get('camera_id', 'cam_01')}'. "
        "Describe the people, vehicles, clothing colors, and activity visible in "
        "this surveillance frame in 2 concise, factual sentences."
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 2048},
    }

    req = urllib.request.Request(
        OLLAMA_GENERATE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            caption = body.get("response", "").strip()
            if not caption:
                raise ValueError("VLM returned an empty caption.")
            source = f"ollama:{model}"
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        caption = f"{build_metadata_fallback(metadata)} (VLM unavailable: {exc})"
        source = "metadata_fallback"

    return {
        "caption": caption,
        "source": source,
        "keyframe_timestamp_s": round(keyframe_ts, 2),
        "sharpness_score": round(sharpness_score, 2),
    }


if __name__ == "__main__":
    sample_alert = {
        "alert_type": "RESTRICTED_ZONE_BREACH",
        "camera_id": "cam_01_entrance",
        "object_class": "person",
        "color": "black",
    }
    result = caption_alert_clip("../module_1_perception/mock_edge_source.mp4", sample_alert)
    print(json.dumps(result, indent=2))
