import cv2
import os
import pandas as pd
import numpy as np
import torch
import glob
from pathlib import Path
from ultralytics import YOLO
from src.paths import EXTERNAL_DATA_ROOT, INTERIM_DATA_ROOT, ensure_directory

# --- CONFIGURATION ---
SITE = os.environ.get("SFBM_SITE", "site1").lower()
SENSOR = os.environ.get("SFBM_SENSOR", "bosch").lower()
VIDEO_DIR = EXTERNAL_DATA_ROOT / "videos" / SITE / SENSOR
OUTPUT_DIR = ensure_directory(INTERIM_DATA_ROOT / "tracking" / SITE / SENSOR)
MASTER_CSV_PATH = OUTPUT_DIR / f"{SITE}_{SENSOR}_all_tracks.csv"
MODEL_WEIGHTS = Path(
    os.environ.get("SFBM_YOLO_WEIGHTS", EXTERNAL_DATA_ROOT / "yolo11x.pt")
)

# --- DEVICE SELECTION ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 Initializing Batch Process on {device}...")

# Load YOLO11
model = YOLO(str(MODEL_WEIGHTS)).to(device)

def process_video_batch():
    video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
    if not video_files:
        print(f"❌ No videos found in {VIDEO_DIR}")
        return

    all_csv_paths = []
    current_id_offset = 0 # Ensures ID continuity across videos
    class_map = {0: 'Pedestrian', 2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}

    # Persistent direction memory across frames
    locked_direction = {}
    prev_x = {}

    for video_path in video_files:
        video_filename = os.path.basename(video_path)
        base_name = os.path.splitext(video_filename)[0]
        print(f"\n--- 🎥 Processing Segment: {video_filename} ---")

        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Define per-video outputs
        segment_video_out = os.path.join(OUTPUT_DIR, f"detection_{base_name}.mp4")
        segment_csv_out = os.path.join(OUTPUT_DIR, f"data_{base_name}.csv")

        out = cv2.VideoWriter(segment_video_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        segment_data = []
        video_max_id_segment = 0
        frame_count = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            frame_count += 1

            results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=[0,2,3,5,7], verbose=False, device=device)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                tids = results[0].boxes.id.cpu().numpy().astype(int)
                clss = results[0].boxes.cls.cpu().numpy()

                for box, tid, cid in zip(boxes, tids, clss):
                    # Apply continuous ID
                    continuous_id = tid + current_id_offset
                    if continuous_id > video_max_id_segment:
                        video_max_id_segment = continuous_id

                    x1, y1, x2, y2 = box
                    curr_x = (x1 + x2) / 2
                    v_type = class_map.get(int(cid))

                    # Direction Lock Logic: Keeps front point steady when stopped
                    if continuous_id not in locked_direction:
                        if continuous_id in prev_x:
                            dx = curr_x - prev_x[continuous_id]
                            if dx > 1.2: locked_direction[continuous_id] = "Left-to-Right"
                            elif dx < -1.2: locked_direction[continuous_id] = "Right-to-Left"
                    prev_x[continuous_id] = curr_x
                    direction = locked_direction.get(continuous_id, "Stationary")

                    # SSM Point selection based on your specific rules
                    if v_type == 'Pedestrian':
                        ssm_x, ssm_y = int(curr_x), int(y2)
                    elif v_type in ['Car', 'Motorcycle']:
                        side_x = x2 if direction == "Left-to-Right" else (x1 if direction == "Right-to-Left" else curr_x)
                        ssm_x, ssm_y = int(side_x), int(y2 - (y2 - y1) * 0.25)
                    else: # Bus or Truck
                        side_x = x2 if direction == "Left-to-Right" else (x1 if direction == "Right-to-Left" else curr_x)
                        ssm_x, ssm_y = int(side_x), int((y1 + y2) / 2)

                    segment_data.append({
                        "Video": video_filename, "Frame": frame_count, "Track_ID": continuous_id, "Type": v_type,
                        "X_TopLeft": int(x1), "Y_TopLeft": int(y1),
                        "X_TopRight": int(x2), "Y_TopRight": int(y1),
                        "X_BottomLeft": int(x1), "Y_BottomLeft": int(y2),
                        "X_BottomRight": int(x2), "Y_BottomRight": int(y2),
                        "Foot_X": int(curr_x), "Foot_Y": int(y2),
                        "SSM_X": ssm_x, "SSM_Y": ssm_y,
                        "Direction": direction
                    })

                    # Annotate frame
                    color = (255, 0, 255) if v_type != 'Pedestrian' else (255, 255, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.circle(frame, (ssm_x, ssm_y), 7, (0, 255, 0), -1)
                    cv2.putText(frame, f"ID:{continuous_id}", (int(x1), int(y1-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            out.write(frame)
            if frame_count % 500 == 0:
                print(f"   Progress: {frame_count}/{total_frames} frames.")

        # Save individual CSV to Drive
        pd.DataFrame(segment_data).to_csv(segment_csv_out, index=False)
        all_csv_paths.append(segment_csv_out)

        # Prepare ID offset for the next chronological video
        current_id_offset = video_max_id_segment
        cap.release()
        out.release()
        print(f"✅ Segment Complete: {video_filename}")

    # Final Master Consolidation
    print(f"\n--- 🏁 Consolidating {SITE} {SENSOR} data ---")
    master_df = pd.concat([pd.read_csv(f) for f in all_csv_paths])
    master_df.to_csv(MASTER_CSV_PATH, index=False)
    print(f"🚀 FINAL Master CSV saved: {MASTER_CSV_PATH}")

if __name__ == "__main__":
    process_video_batch()
