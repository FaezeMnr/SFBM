import pandas as pd
import numpy as np
import os
import glob
import cv2
from scipy.signal import savgol_filter
from src.paths import CALIBRATION_DIR, INTERIM_DATA_ROOT

# --- PATHS ---
SITE = os.environ.get("SFBM_SITE", "site1").lower()
INPUT_DIR = INTERIM_DATA_ROOT / "tracking" / SITE / "flir"
OUTPUT_DIR = INTERIM_DATA_ROOT / "kinematics" / SITE / "flir"
HOMOGRAPHY_PATH = CALIBRATION_DIR / f"homography_flir_to_bev_{SITE}.npy"

# --- CONSTANTS ---
FPS = 29.87821
MPP = 0.075
MPH_CONV = 2.23694
M_TO_FT = 3.28084

def get_bev_meters(x, y, H):
    p = np.array([[[x, y]]], dtype=np.float32)
    t = cv2.perspectiveTransform(p, H)
    return t[0][0][0] * MPP, t[0][0][1] * MPP

def process_kinematics():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    if not os.path.exists(HOMOGRAPHY_PATH):
        print(f"❌ Error: Homography file not found at {HOMOGRAPHY_PATH}")
        return

    H = np.load(HOMOGRAPHY_PATH)
    csv_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))

    for f in csv_files:
        # Check if file is empty before trying to read it
        if os.stat(f).st_size == 0:
            print(f"⚠️ Skipping empty file: {os.path.basename(f)}")
            continue

        try:
            df = pd.read_csv(f)

            # Check if dataframe is actually empty or missing required columns
            if df.empty or 'Track_ID' not in df.columns or 'SSM_X' not in df.columns:
                print(f"⚠️ Skipping {os.path.basename(f)}: No valid tracking data found.")
                continue

            processed_rows = []
            track_groups = df.groupby('Track_ID')

            for tid, group in track_groups:
                group = group.sort_values('Frame').copy()

                # Apply Savitzky-Golay Smoothing (Window must be odd and < len(group))
                # We use a smaller window if the track is short
                window = min(11, len(group))
                if window % 2 == 0: window -= 1 # Ensure window is odd

                if window >= 5: # Need a minimum length to smooth
                    group['SSM_X_Smooth'] = savgol_filter(group['SSM_X'], window, 3)
                    group['SSM_Y_Smooth'] = savgol_filter(group['SSM_Y'], window, 3)
                else:
                    group['SSM_X_Smooth'] = group['SSM_X']
                    group['SSM_Y_Smooth'] = group['SSM_Y']

                # Transform to BEV Meters
                bev_coords = [get_bev_meters(x, y, H) for x, y in zip(group['SSM_X_Smooth'], group['SSM_Y_Smooth'])]
                group['BEV_X'], group['BEV_Y'] = zip(*bev_coords)

                # Speed (MPH)
                group['Speed_mph'] = (np.sqrt(group['BEV_X'].diff()**2 + group['BEV_Y'].diff()**2) * FPS) * MPH_CONV

                # Acceleration (ft/s^2)
                # Calculating dv in m/s first, then converting to ft/s^2
                v_mps = (np.sqrt(group['BEV_X'].diff()**2 + group['BEV_Y'].diff()**2) * FPS)
                group['Accel_ft_s2'] = v_mps.diff() * FPS * M_TO_FT

                # Standard research clipping for realistic data
                group['Accel_ft_s2'] = group['Accel_ft_s2'].clip(-35, 35)

                # --- NEW ADDITION ---
                # Backfill to replace the initial NaNs with the first valid calculated value
                group['Speed_mph'] = group['Speed_mph'].bfill()
                group['Accel_ft_s2'] = group['Accel_ft_s2'].bfill()
                # --------------------

                # Catch any remaining NaNs (e.g., if an object only exists for 1 frame total)
                group.fillna(0, inplace=True)

                processed_rows.append(group)

            if processed_rows:
                final_df = pd.concat(processed_rows).sort_values(['Frame', 'Track_ID'])
                out_name = os.path.basename(f).replace(".csv", "_kinematics.csv")
                final_df.to_csv(os.path.join(OUTPUT_DIR, out_name), index=False)
                print(f"✅ Processed: {out_name}")

        except Exception as e:
            print(f"❌ Failed to process {os.path.basename(f)}: {e}")

if __name__ == "__main__":
    process_kinematics()
