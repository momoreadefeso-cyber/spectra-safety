import json, pathlib, sys, cv2
ROOT = pathlib.Path(__file__).resolve().parent
for m in ("module_1_perception", "module_2_memory", "module_3_automation", "module_4_conversational"):
    sys.path.insert(0, str(ROOT / m))
from detector import ObjectDetector
from event_store import TimeSeriesEventStore
from vlm_captioner import caption_alert_clip
from video_stitcher import cut_evidence_clip
from text_to_sql import ask_database

def main():
    vid = str(ROOT / "module_1_perception" / "mock_edge_source.mp4")
    onnx = str(ROOT / "module_1_perception" / "yolov8s.onnx")
    db = str(ROOT / "module_3_automation" / "spectra_events.db")
    out_vid = str(ROOT / "outputs" / "evidence_breach_cam01.mp4")
    print("=== [1/4] MODULE 1: EDGE PERCEPTION ===")
    det = ObjectDetector(model_path=onnx, conf_threshold=0.4)
    cap = cv2.VideoCapture(vid)
    store = TimeSeriesEventStore(db)
    breach, count = None, 0
    for _ in range(10):
        ret, frame = cap.read()
        if not ret: break
        for idx, d in enumerate(det.detect(cv2.resize(frame, (360, 640))), start=1):
            count += 1
            lbl, col = d["label"], d.get("attributes", {}).get("color", "unknown")
            eid = f"ent_cam01_{idx}"
            store.insert_observation(eid, "cam_01", idx, lbl, color=col, zone_id="restricted_zone_a")
            if breach is None and lbl == "person":
                breach = {"global_entity_id": eid, "camera_id": "cam_01", "object_class": lbl, "color": col, "alert_type": "RESTRICTED_ZONE_BREACH"}
    cap.release()
    breach = breach or {"global_entity_id": "ent_cam01_1", "camera_id": "cam_01", "object_class": "person", "color": "black", "alert_type": "RESTRICTED_ZONE_BREACH"}
    print(f"Detections logged: {count} - Total DB observations: {store.count_observations()}")
    print("\n=== [2/4] MODULE 3 AND 4.1: ALERT AND GEMMA3 CAPTIONING ===")
    vlm = caption_alert_clip(vid, breach)
    alt_id = store.insert_alert("RESTRICTED_ZONE_BREACH", "HIGH", breach["global_entity_id"], "cam_01", vlm["caption"], zone_id="restricted_zone_a", metadata=vlm)
    print(f"Stored Alert ID: {alt_id}")
    print(json.dumps(vlm, indent=2))
    print("\n=== [3/4] MODULE 4.3: EVIDENCE VIDEO STITCHER ===")
    clip = cut_evidence_clip(vid, out_vid, vlm["keyframe_timestamp_s"], hud_label=f"CAM_01 - {alt_id}")
    print(json.dumps(clip, indent=2))
    print("\n=== [4/4] MODULE 4.2: GUARDED TEXT-TO-SQL ===")
    qres = ask_database("Summarize all HIGH severity alerts on cam_01 and what was seen.", db_path=db)
    print(json.dumps(qres, indent=2))

if __name__ == "__main__":
    main()
