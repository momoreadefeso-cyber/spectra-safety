import cv2

# 1. Input video path & verification
video_path = "../module_1_perception/mock_edge_source.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError(f"Failed to open video at: {video_path}")

# 2. 10 target timestamps in milliseconds (0.5s to 5.0s)
timestamps_ms = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
candidates = []

# 3. Jump, guard, and score each frame
for ms in timestamps_ms:
    cap.set(cv2.CAP_PROP_POS_MSEC, ms)
    ret, frame = cap.read()

    if not ret or frame is None:
        print(f"[{ms / 1000:.1f}s] End of video reached early. Stopping.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    candidates.append((score, ms / 1000.0, frame))
    print(f"[{ms / 1000:.1f}s] Sharpness Score: {score:.2f}")

cap.release()

# 4. Rank candidates and save the sharpest frame
if not candidates:
    raise RuntimeError("No frames were extracted from the video.")

candidates.sort(key=lambda item: item[0], reverse=True)
best_score, best_ts, best_frame = candidates[0]

cv2.imwrite("best_keyframe.jpg", best_frame)
print(f"\nWinner: {best_ts:.1f}s (Score: {best_score:.2f}) -> Saved to best_keyframe.jpg")
