import os
import shutil
import urllib.request
import cv2
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None

MODEL_URL = "https://github.com"
EXPECTED_MIN_BYTES = 10 * 1024 * 1024  # ~10 MB minimum for yolov8s.onnx


def ensure_model_file(model_path="yolov8s.onnx"):
    """
    Verifies that the ONNX model file exists and is not corrupted.
    If missing or smaller than EXPECTED_MIN_BYTES, downloads it from GitHub releases.
    """
    resolved_path = model_path
    if not os.path.exists(resolved_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, os.path.basename(model_path))
        if os.path.exists(alt_path):
            resolved_path = alt_path

    need_download = False
    if not os.path.exists(resolved_path):
        need_download = True
    elif os.path.getsize(resolved_path) < EXPECTED_MIN_BYTES:
        print(f"Warning: Existing model at {resolved_path} appears corrupted/incomplete. Re-downloading.")
        need_download = True

    if need_download:
        save_target = resolved_path if os.path.isabs(resolved_path) else os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(model_path))
        print(f"Downloading yolov8s.onnx from {MODEL_URL} to {save_target}...")
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0 (SpectraV1-Client)"})
        with urllib.request.urlopen(req, timeout=30) as response, open(save_target, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        print(f"Download complete: {os.path.getsize(save_target)} bytes.")
        resolved_path = save_target

    return resolved_path


class ObjectDetector:
    def __init__(self, model_path="yolov8s.onnx", conf_threshold=0.35, nms_threshold=0.60):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.resolved_model_path = ensure_model_file(model_path)

        if ort is not None:
            self._use_ort = True
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(self.resolved_model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
        else:
            self._use_ort = False
            self.net = cv2.dnn.readNetFromONNX(self.resolved_model_path)
        self.input_shape = (640, 640)

        # Strict COCO class whitelist for security & traffic perception
        self.target_classes = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        }

        # Static-object suppression memory (for fixed CCTV video streams)
        self._static_history = []
        self._static_max_frames = 15

    def _passes_geometry_filter(self, x1, y1, x2, y2, orig_w, orig_h):
        """Rejects huge lens/building blobs, tiny noise specks, and distorted shadow streaks."""
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 0 or box_h <= 0:
            return False

        frame_area = float(orig_w * orig_h)
        box_area = float(box_w * box_h)
        area_ratio = box_area / frame_area

        if area_ratio < 0.0005 or area_ratio > 0.45:
            return False

        aspect_ratio = box_h / float(box_w)
        if aspect_ratio > 4.5 or aspect_ratio < 0.2:
            return False

        return True

    def _is_static_background(self, cx, cy, label):
        """Suppresses stationary false positives (buildings, containers, sheds) across video frames."""
        matched = None
        for item in self._static_history:
            if item["label"] == label and abs(item["cx"] - cx) < 6 and abs(item["cy"] - cy) < 6:
                matched = item
                break

        if matched is not None:
            matched["cx"] = cx
            matched["cy"] = cy
            matched["hits"] += 1
            matched["stale"] = 0
            return matched["hits"] >= self._static_max_frames
        else:
            self._static_history.append({"cx": cx, "cy": cy, "label": label, "hits": 1, "stale": 0})
            return False

    def _tick_static_history(self):
        updated = []
        for item in self._static_history:
            item["stale"] += 1
            if item["stale"] <= 5:
                updated.append(item)
        self._static_history = updated

    def _extract_dominant_color(self, crop_bgr, label):
        """Lightweight HSV color-space crop analyzer for shirt or vehicle color."""
        if crop_bgr is None or crop_bgr.size == 0:
            return "unknown"

        h, w = crop_bgr.shape[:2]
        if h < 4 or w < 4:
            return "unknown"

        if label == "person":
            roi = crop_bgr[int(h * 0.2):int(h * 0.55), int(w * 0.25):int(w * 0.75)]
        else:
            roi = crop_bgr[int(h * 0.3):int(h * 0.7), int(w * 0.2):int(w * 0.8)]

        if roi.size == 0:
            roi = crop_bgr

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mean_h, mean_s, mean_v = np.mean(hsv, axis=(0, 1))

        if mean_v < 55:
            return "black"
        if mean_s < 40:
            return "white" if mean_v > 180 else "gray"

        if mean_h < 10 or mean_h >= 165:
            return "red"
        elif 10 <= mean_h < 25:
            return "orange"
        elif 25 <= mean_h < 35:
            return "yellow"
        elif 35 <= mean_h < 85:
            return "green"
        elif 85 <= mean_h < 130:
            return "blue"
        elif 130 <= mean_h < 165:
            return "purple"
        return "unknown"

    def detect(self, frame, is_video=False):
        """
        Runs object detection on input frame (BGR numpy array).
        Set is_video=True for live streams/videos to enable static-object suppression.
        """
        if frame is None or frame.size == 0:
            return []

        orig_h, orig_w = frame.shape[:2]
        input_w, input_h = self.input_shape

        resized = cv2.resize(frame, (input_w, input_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_tensor = rgb.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)

        if self._use_ort:
            outputs = self.session.run(None, {self.input_name: input_tensor})
        else:
            self.net.setInput(input_tensor)
            outputs = [self.net.forward()]
        predictions = np.squeeze(outputs[0]).T

        boxes, confidences, class_ids = [], [], []
        x_factor = orig_w / float(input_w)
        y_factor = orig_h / float(input_h)

        for row in predictions:
            classes_scores = row[4:]
            class_id = int(np.argmax(classes_scores))
            max_score = float(classes_scores[class_id])

            if max_score >= self.conf_threshold and class_id in self.target_classes:
                cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                left = int((cx - w / 2.0) * x_factor)
                top = int((cy - h / 2.0) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)
                boxes.append([left, top, width, height])
                confidences.append(max_score)
                class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        if is_video:
            self._tick_static_history()

        detections = []
        if len(indices) > 0:
            for i in np.array(indices).flatten():
                x, y, w, h = boxes[i]
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(orig_w, x + w), min(orig_h, y + h)

                if not self._passes_geometry_filter(x1, y1, x2, y2, orig_w, orig_h):
                    continue

                raw_label = self.target_classes[class_ids[i]]
                label = "person" if raw_label == "person" else "vehicle"

                if is_video and self._is_static_background((x1 + x2) // 2, (y1 + y2) // 2, label):
                    continue

                crop = frame[y1:y2, x1:x2]
                color_attr = self._extract_dominant_color(crop, label)

                detections.append({
                    "class_id": class_ids[i],
                    "label": label,
                    "confidence": round(confidences[i], 2),
                    "bbox": [x1, y1, x2, y2],
                    "attributes": {"color": color_attr, "sub_label": raw_label}
                })

        return detections
