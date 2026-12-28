import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from matplotlib.path import Path
import re
from src.paths import CALIBRATION_DIR, EXTERNAL_DATA_ROOT, INTERIM_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
INPUT_CSV_DIR = INTERIM_DATA_ROOT / "matching" / "site1" / "Individual_Match_CSVs"
OUTPUT_DIR = INTERIM_DATA_ROOT / "fusion" / "site1"

MATCH_REPORT_PATH = INTERIM_DATA_ROOT / "matching" / "site1" / "Stitched_Match_Report.csv"
BOSCH_KIN_DIR = INTERIM_DATA_ROOT / "kinematics" / "site1" / "bosch"
FLIR_KIN_DIR = INTERIM_DATA_ROOT / "kinematics" / "site1" / "flir"

BEV_IMAGE_PATH = EXTERNAL_DATA_ROOT / "assets" / "site1" / "bev.jpg"
H_bosch = CALIBRATION_DIR / "homography_bosch_to_bev_site1.npy"
H_flir = CALIBRATION_DIR / "homography_flir_to_bev_site1.npy"

# --- STREET BOUNDARY DEFINITION ---
BOSCH_STREET_CAM = np.array([
    [0, 217], [226, 226], [466, 241], [704, 262], [887, 280], [1027, 295],
    [1107, 307], [1202, 326], [1351, 358], [1468, 384], [1552, 403], [1642, 423],
    [1805, 463], [1919, 493], [1919, 947], [1787, 938], [1551, 910], [1358, 881],
    [1135, 836], [848, 765], [671, 715], [427, 643], [243, 575], [111, 520], [0, 467]
])

def image_to_bev(u, v, H, mpp=0.075):
    if pd.isna(u) or pd.isna(v): return np.nan, np.nan
    pt = np.array([u, v, 1.0]).reshape(3, 1)
    bev_pt = H @ pt
    w = bev_pt[2, 0]
    if abs(w) < 1e-9: return np.nan, np.nan
    return (bev_pt[0, 0]/w)*mpp, (bev_pt[1, 0]/w)*mpp

# --- 2. DYNAMIC KALMAN FILTER FUNCTION ---
def apply_kalman_filter(df, obj_type="Unknown", h_matrix=None):
    x0, y0 = 0.0, 0.0
    for _, row in df.iterrows():
        b_v, f_v = not pd.isna(row.get('BEV_X_B')), not pd.isna(row.get('BEV_X_F'))
        if b_v or f_v:
            x0 = np.nanmean([row.get('BEV_X_B', np.nan), row.get('BEV_X_F', np.nan)])
            y0 = np.nanmean([row.get('BEV_Y_B', np.nan), row.get('BEV_Y_F', np.nan)])
            break

    X = np.array([[x0], [y0], [0.0], [0.0]])
    P = np.eye(4) * 10.0

    if obj_type.lower() in ['bus', 'truck', 'large_vehicle']:
        q, noise_b, noise_f = 0.005, 30.0, 45.0
    elif obj_type.lower() in ['car', 'van']:
        q, noise_b, noise_f = 0.05, 15.0, 25.0
    else:
        q, noise_b, noise_f = 0.5, 2.0, 5.0

    dir_labels = []
    if 'Direction_B' in df.columns: dir_labels.extend(df['Direction_B'].dropna().tolist())
    if 'Direction_F' in df.columns: dir_labels.extend(df['Direction_F'].dropna().tolist())

    valid_labels = [d for d in dir_labels if d in ['Left-to-Right', 'Right-to-Left']]
    majority_dir = max(set(valid_labels), key=valid_labels.count) if valid_labels else "Unknown"

    use_lane_constraint = False
    A_lane, B_lane, C_lane = 0, 0, 0
    norm_factor_sq = 1
    home_sign = 1

    if h_matrix is not None and obj_type.lower() in ['car', 'van', 'truck', 'bus', 'motorcycle']:
        x1, y1 = image_to_bev(0, 289, h_matrix)
        x2, y2 = image_to_bev(1919, 634, h_matrix)

        if not pd.isna(x1) and not pd.isna(x2):
            A_lane, B_lane, C_lane = (y2 - y1), (x1 - x2), (x2*y1 - x1*y2)
            norm_factor_sq = A_lane**2 + B_lane**2
            use_lane_constraint = True

            lx, ly = image_to_bev(1000, 800, h_matrix)
            rx, ry = image_to_bev(1000, 100, h_matrix)

            sign_LR = np.sign(A_lane*lx + B_lane*ly + C_lane) if not pd.isna(lx) else 1
            sign_RL = np.sign(A_lane*rx + B_lane*ry + C_lane) if not pd.isna(rx) else -1

            vec_road_x = x2 - x1
            vec_road_y = y2 - y1

            valid_pts = []
            for _, r in df.iterrows():
                if pd.notna(r.get('BEV_X_B')): valid_pts.append((r['BEV_X_B'], r['BEV_Y_B']))
                elif pd.notna(r.get('BEV_X_F')): valid_pts.append((r['BEV_X_F'], r['BEV_Y_F']))

            kinematic_dir = "Unknown"
            if len(valid_pts) >= 5:
                start_x = np.median([p[0] for p in valid_pts[:5]])
                start_y = np.median([p[1] for p in valid_pts[:5]])
                end_x = np.median([p[0] for p in valid_pts[-5:]])
                end_y = np.median([p[1] for p in valid_pts[-5:]])

                vec_veh_x = end_x - start_x
                vec_veh_y = end_y - start_y

                dot_product = (vec_road_x * vec_veh_x) + (vec_road_y * vec_veh_y)

                if dot_product > 0: kinematic_dir = 'Left-to-Right'
                elif dot_product < 0: kinematic_dir = 'Right-to-Left'

            final_dir = majority_dir
            if kinematic_dir != "Unknown":
                if majority_dir != "Unknown" and majority_dir != kinematic_dir:
                    print(f"   [Correction] CSV Strings voted '{majority_dir}', but Dot Product physics show '{kinematic_dir}'. Trusting Physics!")
                final_dir = kinematic_dir

            if final_dir == 'Left-to-Right':
                home_sign = sign_LR
            elif final_dir == 'Right-to-Left':
                home_sign = sign_RL
            else:
                if valid_pts:
                    home_sign = np.sign(np.median([A_lane*x + B_lane*y + C_lane for x, y in valid_pts]))
                    if home_sign == 0: home_sign = 1
                else:
                    use_lane_constraint = False

    fused_x, fused_y = [], []
    prev_t = df['Time_abs'].iloc[0]

    for _, row in df.iterrows():
        dt = max(row['Time_abs'] - prev_t, 0.033)

        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        Q = np.array([[(q*dt**3)/3, 0, (q*dt**2)/2, 0], [0, (q*dt**3)/3, 0, (q*dt**2)/2],
                      [(q*dt**2)/2, 0, q*dt, 0], [0, (q*dt**2)/2, 0, q*dt]])

        X = F @ X
        P = F @ P @ F.T + Q

        b_v, f_v = not pd.isna(row.get('BEV_X_B')), not pd.isna(row.get('BEV_X_F'))

        if b_v or f_v:
            Z_l, H_l, R_l = [], [], []
            if b_v:
                Z_l.extend([row['BEV_X_B'], row['BEV_Y_B']])
                H_l.extend([[1,0,0,0], [0,1,0,0]])
                R_l.extend([noise_b, noise_b])
            if f_v:
                Z_l.extend([row['BEV_X_F'], row['BEV_Y_F']])
                H_l.extend([[1,0,0,0], [0,1,0,0]])
                R_l.extend([noise_f, noise_f])

            Z, H_d, R_d = np.array(Z_l).reshape(-1,1), np.array(H_l), np.diag(R_l)
            S = H_d @ P @ H_d.T + R_d
            K = P @ H_d.T @ np.linalg.pinv(S)

            X = X + K @ (Z - H_d @ X)
            P = (np.eye(4) - K @ H_d) @ P
            P = (P + P.T) / 2.0

        fused_x.append(X[0,0])
        fused_y.append(X[1,0])
        prev_t = row['Time_abs']

    fused_x = np.array(fused_x)
    fused_y = np.array(fused_y)

    if use_lane_constraint and len(fused_x) > 0:
        evals = A_lane * fused_x + B_lane * fused_y + C_lane

        if np.sign(np.median(evals)) != home_sign and home_sign != 0:
            current_eval_mean = np.mean(evals)

            target_eval = home_sign * 1.5 * np.sqrt(norm_factor_sq)
            shift_eval = target_eval - current_eval_mean

            offset_x = shift_eval * A_lane / norm_factor_sq
            offset_y = shift_eval * B_lane / norm_factor_sq

            fused_x = fused_x + offset_x
            fused_y = fused_y + offset_y

    df['Fused_X'] = fused_x.tolist()
    df['Fused_Y'] = fused_y.tolist()
    return df

def bev_to_image(x_meter, y_meter, H, mpp=0.075):
    if pd.isna(x_meter) or pd.isna(y_meter): return np.nan, np.nan
    x_bev_px, y_bev_px = x_meter / mpp, y_meter / mpp
    H_inv = np.linalg.inv(H)
    point_bev = np.array([x_bev_px, y_bev_px, 1.0]).reshape(3, 1)
    point_img = H_inv @ point_bev
    w = point_img[2, 0]
    if abs(w) < 1e-9: return np.nan, np.nan
    return point_img[0, 0] / w, point_img[1, 0] / w

# --- 3. PUBLICATION-READY PLOTTING FUNCTION ---
def plot_trajectories(df, filename, output_folder, bev_img=None, obj_type=""):
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'axes.labelsize': 14, 'axes.titlesize': 15, 'legend.fontsize': 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    conv_factor = 3.28084
    unit = "ft"

    df_plot = df.copy()
    for col in ['BEV_X_B', 'BEV_Y_B', 'BEV_X_F', 'BEV_Y_F', 'Fused_X', 'Fused_Y']:
        if col in df_plot.columns: df_plot[col] = df_plot[col] * conv_factor

    BEV_W, BEV_H = (916 * 0.075) * conv_factor, (646 * 0.075) * conv_factor
    if bev_img is not None: ax1.imshow(bev_img, extent=[0, BEV_W, BEV_H, 0], alpha=0.7)

    ax1.set_xlim([0, BEV_W])
    ax1.set_ylim([BEV_H, 0])

    if 'BEV_X_B' in df_plot.columns and not df_plot['BEV_X_B'].isna().all(): ax1.scatter(df_plot['BEV_X_B'], df_plot['BEV_Y_B'], color='red', marker='o', s=15, alpha=0.5, label='Bosch Raw')
    if 'BEV_X_F' in df_plot.columns and not df_plot['BEV_X_F'].isna().all(): ax1.scatter(df_plot['BEV_X_F'], df_plot['BEV_Y_F'], color='blue', marker='s', s=15, alpha=0.5, label='FLIR Raw')
    ax1.plot(df_plot['Fused_X'], df_plot['Fused_Y'], color='black', linewidth=2.5, linestyle='-', label='Kalman Fused', zorder=3)

    ax1.set_title(f"Trajectory Map: {obj_type}", fontweight='bold', pad=10)
    ax1.set_xlabel(f"Bird's Eye View X ({unit})", fontweight='bold')
    ax1.set_ylabel(f"Bird's Eye View Y ({unit})", fontweight='bold')
    ax1.legend(loc='upper right', frameon=True, edgecolor='black', facecolor='white', framealpha=0.9)

    df_plot = df_plot.sort_values('Time_abs')
    if 'BEV_X_B' in df_plot.columns and not df_plot['BEV_X_B'].isna().all():
        valid_b = df_plot.dropna(subset=['BEV_X_B', 'BEV_Y_B']).copy()
        valid_b['Dist_Step_B'] = np.sqrt(valid_b['BEV_X_B'].diff()**2 + valid_b['BEV_Y_B'].diff()**2).fillna(0)
        df_plot['Cum_Dist_B'] = valid_b['Dist_Step_B'].cumsum()
        ax2.plot(df_plot['Time_abs'], df_plot['Cum_Dist_B'], color='red', linestyle='--', alpha=0.6, label='Bosch Raw Distance')

    if 'BEV_X_F' in df_plot.columns and not df_plot['BEV_X_F'].isna().all():
        valid_f = df_plot.dropna(subset=['BEV_X_F', 'BEV_Y_F']).copy()
        valid_f['Dist_Step_F'] = np.sqrt(valid_f['BEV_X_F'].diff()**2 + valid_f['BEV_Y_F'].diff()**2).fillna(0)
        df_plot['Cum_Dist_F'] = valid_f['Dist_Step_F'].cumsum()
        ax2.plot(df_plot['Time_abs'], df_plot['Cum_Dist_F'], color='blue', linestyle='--', alpha=0.6, label='FLIR Raw Distance')

    df_plot['Dist_Step_Fused'] = np.sqrt(df_plot['Fused_X'].diff()**2 + df_plot['Fused_Y'].diff()**2).fillna(0)
    df_plot['Cum_Dist_Fused'] = df_plot['Dist_Step_Fused'].cumsum()
    ax2.plot(df_plot['Time_abs'], df_plot['Cum_Dist_Fused'], color='black', linewidth=3.0, label='Kalman Fused Distance')

    ax2.set_title(f"Distance-Time Diagram: {obj_type}", fontweight='bold', pad=10)
    ax2.set_xlabel("Absolute Time (Seconds)", fontweight='bold')
    ax2.set_ylabel(f"Cumulative Distance Traveled ({unit})", fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='upper left', frameon=True, edgecolor='black', facecolor='white', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"Plot_{filename}.png"), dpi=300, bbox_inches='tight')
    plt.close()


# --- HELPER: PROCESS A SINGLE DATAFRAME THROUGH THE PIPELINE ---
def process_fusion_pipeline(df, base_filename, obj_type, h_matrix_bosch, h_matrix_flir, bev_img):

    # --- ADD THIS FIX HERE ---
    # --- FIX: ENSURE 'Time_abs' EXISTS WITH CAMERA-SPECIFIC FPS ---
    # --- FIX: ENSURE 'Time_abs' EXISTS WITH CAMERA-SPECIFIC FPS ---
    # Update this line to check for all NaNs:
    if 'Time_abs' not in df.columns or df['Time_abs'].isna().all():
        if 'Time' in df.columns:
            df['Time_abs'] = df['Time']
        # If columns are already renamed (e.g., from a matched CSV):
        elif 'Frame_B' in df.columns and not df['Frame_B'].isna().all():
            df['Time_abs'] = df['Frame_B'] / 30.0
        elif 'Frame_F' in df.columns and not df['Frame_F'].isna().all():
            df['Time_abs'] = df['Frame_F'] / 29.87821
        # If columns are not renamed yet, infer camera type from the filename:
        elif 'Frame' in df.columns:
            if 'BNone' in base_filename:  # It's a FLIR-only unmatched track
                df['Time_abs'] = df['Frame'] / 29.87821
            else:                         # It's a Bosch-only track
                df['Time_abs'] = df['Frame'] / 30.0
        else:
            print(f"   [Error] '{base_filename}' is missing Time data. Skipping.")
            return

    # --- GHOST TRACK FILTER (< 1.0 SECONDS) ---
    if 'Time_abs' in df.columns:
        duration = df['Time_abs'].max() - df['Time_abs'].min()
        if obj_type.lower() in ['car', 'van', 'truck', 'bus', 'motorcycle'] and duration <= 1.0:
            print(f"   [Skipped] {base_filename}: Ghost track too short ({duration:.1f}s). Eliminated duplicate ID.")
            return

    cols_to_convert = ['BEV_X_B', 'BEV_Y_B', 'BEV_X_F', 'BEV_Y_F', 'Time_abs']
    for col in cols_to_convert:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')

    df_fused = apply_kalman_filter(df, obj_type, h_matrix_bosch)

    if obj_type.lower() in ['bus', 'truck']:
        df_fused['Fused_X'] = df_fused['Fused_X'].rolling(window=9, center=True, min_periods=1).mean()
        df_fused['Fused_Y'] = df_fused['Fused_Y'].rolling(window=9, center=True, min_periods=1).mean()

    bosch_coords = [bev_to_image(x, y, h_matrix_bosch) for x, y in zip(df_fused['Fused_X'], df_fused['Fused_Y'])]
    flir_coords = [bev_to_image(x, y, h_matrix_flir) for x, y in zip(df_fused['Fused_X'], df_fused['Fused_Y'])]

    df_fused['Fused_U_Bosch'], df_fused['Fused_V_Bosch'] = zip(*bosch_coords)
    df_fused['Fused_U_FLIR'], df_fused['Fused_V_FLIR'] = zip(*flir_coords)

    df_fused.to_csv(os.path.join(OUTPUT_DIR, f"{base_filename}_Fused.csv"), index=False)
    plot_trajectories(df_fused, base_filename, os.path.join(OUTPUT_DIR, "Diagrams"), bev_img, obj_type)
    print(f"✓ Fused and Saved: {base_filename} (Type: {obj_type})")


# --- 4. MAIN EXECUTION ---
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "Diagrams"), exist_ok=True)

    if os.path.exists(H_bosch) and os.path.exists(H_flir):
        h_matrix_bosch = np.load(H_bosch)
        h_matrix_flir = np.load(H_flir)
    else:
        print("Error: One or both homography .npy files are missing!")
        return

    bev_img = plt.imread(BEV_IMAGE_PATH) if os.path.exists(BEV_IMAGE_PATH) else None

    print("Processing Matched Pairs...")
    csv_files = glob.glob(os.path.join(INPUT_CSV_DIR, "*.csv"))

    master_columns = []
    if csv_files:
        sample_df = pd.read_csv(csv_files[0], nrows=0)
        master_columns = sample_df.columns.tolist()

    for file in csv_files:
        df = pd.read_csv(file, low_memory=False)

        # --- NEW: MAJORITY VOTE FOR OBJECT TYPE (MATCHED) ---
        types = []
        if 'Type_B' in df.columns: types.extend(df['Type_B'].dropna().tolist())
        if 'Type_F' in df.columns: types.extend(df['Type_F'].dropna().tolist())

        if types:
            # Use pandas Mode to find the most frequent type label across all frames
            obj_type = str(pd.Series(types).mode().iloc[0]).capitalize()
        else:
            obj_type = "Unknown"

        base_filename = os.path.basename(file).replace('.csv', f"_{obj_type}")
        process_fusion_pipeline(df, base_filename, obj_type, h_matrix_bosch, h_matrix_flir, bev_img)

    if not os.path.exists(MATCH_REPORT_PATH):
        print("Done! (Match Report not found, skipping single-camera objects)")
        return

    print("\nProcessing Unmatched Single-Camera Objects (with full stitched chains)...")
    match_report = pd.read_csv(MATCH_REPORT_PATH)

    cols = match_report.columns.tolist()
    b_id_col = next((c for c in cols if c in ['Bosch_ID', 'Track_ID_B', 'Bosch_Track_ID', 'ID_B', 'Bosch_IDs']), 'Bosch_IDs')
    f_id_col = next((c for c in cols if c in ['FLIR_ID', 'Track_ID_F', 'FLIR_Track_ID', 'ID_F', 'FLIR_IDs']), 'FLIR_IDs')
    b_vid_col = next((c for c in cols if c in ['Bosch_Video', 'Video_B', 'Video']), 'Video')
    f_vid_col = next((c for c in cols if c in ['FLIR_Video', 'Video_F', 'Video']), 'Video')

    def parse_chain(chain_str):
        if pd.isna(chain_str) or str(chain_str).strip() == 'No Match': return []
        return [float(x.strip()) for x in str(chain_str).split('->')]

    # 1. BOSCH ONLY OBJECTS
    bosch_only = match_report[(match_report[f_id_col] == 'No Match') | (match_report[f_id_col].isna())]
    for _, row in bosch_only.iterrows():
        vid_name = row.get(b_vid_col)
        if pd.isna(vid_name): continue

        b_id_chain = parse_chain(row.get(b_id_col))
        if not b_id_chain: continue

        ts_match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', str(vid_name))
        if not ts_match: continue

        kin_files = glob.glob(os.path.join(BOSCH_KIN_DIR, f"*{ts_match.group(1)}*.csv"))
        if not kin_files: continue

        kin_df = pd.read_csv(kin_files[0], low_memory=False)

        chain_dfs = []
        for b_id in b_id_chain:
            track_df = kin_df[kin_df['Track_ID'] == b_id].copy()
            if not track_df.empty:
                chain_dfs.append(track_df)

        if not chain_dfs: continue

        obj_df = pd.concat(chain_dfs, ignore_index=True)
        if 'Time' in obj_df.columns:
            obj_df = obj_df.sort_values('Time')
        elif 'Frame' in obj_df.columns:
            obj_df = obj_df.sort_values('Frame')

        # --- NEW: MAJORITY VOTE FOR OBJECT TYPE (BOSCH ONLY) ---
        if 'Type' in obj_df.columns and not obj_df['Type'].dropna().empty:
            obj_type = str(obj_df['Type'].mode().iloc[0]).capitalize()
        else:
            obj_type = "Unknown"

        cols_to_rename = {c: f"{c}_B" for c in obj_df.columns if c not in ['Time_abs']}
        obj_df = obj_df.rename(columns=cols_to_rename)

        if master_columns: obj_df = obj_df.reindex(columns=master_columns)

        master_id = int(b_id_chain[0])
        stitched_suffix = "_stitched" if len(b_id_chain) > 1 else ""
        base_filename = f"Data_B{master_id}{stitched_suffix}_FNone_{obj_type}"

        process_fusion_pipeline(obj_df, base_filename, obj_type, h_matrix_bosch, h_matrix_flir, bev_img)

    # 2. FLIR ONLY OBJECTS
    flir_only = match_report[(match_report[b_id_col] == 'No Match') | (match_report[b_id_col].isna())]
    for _, row in flir_only.iterrows():
        vid_name = row.get(f_vid_col)
        if pd.isna(vid_name): continue

        f_id_chain = parse_chain(row.get(f_id_col))
        if not f_id_chain: continue

        ts_match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', str(vid_name))
        if not ts_match: continue

        kin_files = glob.glob(os.path.join(FLIR_KIN_DIR, f"*{ts_match.group(1)}*.csv"))
        if not kin_files: continue

        kin_df = pd.read_csv(kin_files[0], low_memory=False)

        chain_dfs = []
        for f_id in f_id_chain:
            track_df = kin_df[kin_df['Track_ID'] == f_id].copy()
            if not track_df.empty:
                chain_dfs.append(track_df)

        if not chain_dfs: continue

        obj_df = pd.concat(chain_dfs, ignore_index=True)
        if 'Time' in obj_df.columns:
            obj_df = obj_df.sort_values('Time')
        elif 'Frame' in obj_df.columns:
            obj_df = obj_df.sort_values('Frame')

        # --- NEW: MAJORITY VOTE FOR OBJECT TYPE (FLIR ONLY) ---
        if 'Type' in obj_df.columns and not obj_df['Type'].dropna().empty:
            obj_type = str(obj_df['Type'].mode().iloc[0]).capitalize()
        else:
            obj_type = "Unknown"

        cols_to_rename = {c: f"{c}_F" for c in obj_df.columns if c not in ['Time_abs']}
        obj_df = obj_df.rename(columns=cols_to_rename)

        if master_columns: obj_df = obj_df.reindex(columns=master_columns)

        master_id = int(f_id_chain[0])
        stitched_suffix = "_stitched" if len(f_id_chain) > 1 else ""
        base_filename = f"Data_BNone_F{master_id}{stitched_suffix}_{obj_type}"

        process_fusion_pipeline(obj_df, base_filename, obj_type, h_matrix_bosch, h_matrix_flir, bev_img)

    print("\n🏁 All Fused Trajectories Completed!")
    from fusion_count_summary import print_and_save_summary

    print_and_save_summary(OUTPUT_DIR, "Site 1")


if __name__ == "__main__":
    main()
