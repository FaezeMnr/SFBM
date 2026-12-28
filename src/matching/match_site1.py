import cv2
import pandas as pd
import numpy as np
import os
import glob
import re
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from src.paths import EXTERNAL_DATA_ROOT, INTERIM_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
BOSCH_KIN_DIR = INTERIM_DATA_ROOT / "kinematics" / "site1" / "bosch"
FLIR_KIN_DIR = INTERIM_DATA_ROOT / "kinematics" / "site1" / "flir"

BOSCH_VID_DIR = EXTERNAL_DATA_ROOT / "videos" / "site1" / "bosch"
FLIR_VID_DIR = EXTERNAL_DATA_ROOT / "videos" / "site1" / "flir"

# Fresh Output Directories
OUTPUT_DIR = INTERIM_DATA_ROOT / "matching" / "site1"
MATCH_DATA_DIR = os.path.join(OUTPUT_DIR, "Individual_Match_CSVs")
CSV_OUT = os.path.join(OUTPUT_DIR, "Sensor_Match_Final_Report.csv")

# Constants
FPS_BOSCH = 30.0
FPS_FLIR = 29.87821
M_TO_FT = 3.28084

# Thresholds
MAX_ERROR_VEH = 4.0
MAX_ERROR_PED = 2.5

# --- 2. ROI CONFIGURATION ---

STREET_POLYGON_BOSCH = np.array([
    [0, 217], [226, 226], [466, 241], [704, 262], [887, 280], [1027, 295],
    [1107, 307], [1202, 326], [1351, 358], [1468, 384], [1552, 403],
    [1642, 423], [1805, 463], [1919, 493], [1919, 947], [1787, 938],
    [1551, 910], [1358, 881], [1135, 836], [848, 765], [671, 715],
    [427, 643], [243, 575], [111, 520], [0, 467]
], np.int32)

STREET_POLYGON_FLIR = np.array([
    [639, 386], [570, 369], [468, 339], [317, 286], [114, 209], [81, 193],
    [62, 186],  [0, 156],   [0, 69],    [110, 74],  [177, 81],  [296, 99],
    [428, 129], [470, 142], [493, 151], [571, 182], [639, 214]
], np.int32)

# --- 3. HELPER FUNCTIONS ---

def extract_timestamp(filename):
    match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', filename)
    return datetime.strptime(match.group(1), '%Y_%m_%d_%H_%M_%S') if match else None

def find_video_file(directory, csv_video_name):
    ts_match = re.search(r'\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}', str(csv_video_name))
    if not ts_match: return None
    ts = ts_match.group(0)
    matches = glob.glob(os.path.join(directory, f"*{ts}*.mp4"))
    return matches[0] if matches else None

def touches_street(df_traj, polygon):
    for _, row in df_traj.iterrows():
        px, py = row.get('Foot_X'), row.get('Foot_Y')
        if pd.isna(px) or pd.isna(py): continue

        px, py = int(px), int(py)
        obj_type = str(row.get('Type', '')).lower()

        if obj_type in ['pedestrian', 'person', 'driver']:
            if cv2.pointPolygonTest(polygon, (px, py), False) >= 0: return True
        else:
            x_l = int(row.get('X_BottomLeft', px))
            x_r = int(row.get('X_BottomRight', px))
            if any(cv2.pointPolygonTest(polygon, (x, py), False) >= 0 for x in [x_l, px, x_r]):
                return True
    return False

def flag_drivers(df):
    df = df.copy()
    req_cols = ['Type', 'X_TopLeft', 'Y_TopLeft', 'X_BottomRight', 'Y_BottomRight']
    if not all(c in df.columns for c in req_cols): return df

    vehicles = df[df['Type'].str.lower().isin(['car', 'bus', 'truck', 'van'])]
    people = df[df['Type'].str.lower().isin(['pedestrian', 'person'])]
    if vehicles.empty or people.empty: return df

    veh_by_frame = vehicles.groupby('Frame')
    for pid in people['Track_ID'].unique():
        p_data = people[people['Track_ID'] == pid]
        inside_count, total_count = 0, len(p_data)
        if total_count == 0: continue

        for _, row in p_data.iterrows():
            f = row['Frame']
            if f in veh_by_frame.groups:
                v_frame = veh_by_frame.get_group(f)
                px1, py1 = row['X_TopLeft'], row['Y_TopLeft']
                px2, py2 = row['X_BottomRight'], row['Y_BottomRight']
                inside = ((v_frame['X_TopLeft'] <= px1 + 15) & (v_frame['Y_TopLeft'] <= py1 + 15) &
                          (v_frame['X_BottomRight'] >= px2 - 15) & (v_frame['Y_BottomRight'] >= py2 - 15)).any()
                if inside: inside_count += 1

        if inside_count / total_count > 0.5:
            df.loc[df['Track_ID'] == pid, 'Type'] = 'Driver'
    return df

def find_chunk_sync_offset(df_b, df_f, base_time_diff):
    cars_b = df_b[df_b['Type'].str.lower().isin(['car', 'van'])]
    if cars_b.empty: return 0.0
    cars_f = df_f[df_f['Type'].str.lower().isin(['car', 'van'])]
    if cars_f.empty: return 0.0

    # NEW: Try the top 3 longest tracks to guarantee we find a valid anchor
    top_b_ids = cars_b['Track_ID'].value_counts().head(3).index
    frame_step = 1.0 / FPS_BOSCH

    for anchor_id in top_b_ids:
        traj_b = cars_b[cars_b['Track_ID'] == anchor_id].sort_values('Frame')
        traj_b['Time_abs'] = traj_b['Frame'] / FPS_BOSCH

        best_error, best_offset = float('inf'), 0.0

        for f_id in cars_f.Track_ID.unique():
            traj_f = cars_f[cars_f['Track_ID'] == f_id].sort_values('Frame')
            traj_f['Time_abs_base'] = (traj_f['Frame'] / FPS_FLIR) + base_time_diff

            for off in np.arange(-1.5, 1.55 + frame_step, frame_step):
                tf = traj_f.copy()
                tf['Time_abs'] = tf['Time_abs_base'] + off

                min_t = min(traj_b['Time_abs'].min(), tf['Time_abs'].min())
                max_t = max(traj_b['Time_abs'].max(), tf['Time_abs'].max())
                mt = pd.DataFrame({'Time_abs': np.arange(min_t, max_t + (frame_step / 2), frame_step)})

                mb = pd.merge_asof(mt, traj_b, on='Time_abs', direction='nearest', tolerance=(frame_step / 1.5))
                mf = pd.merge_asof(mt, tf, on='Time_abs', direction='nearest', tolerance=(1.0/FPS_FLIR / 1.5))
                m = pd.merge(mb, mf, on='Time_abs', suffixes=('_B', '_F')).dropna(subset=['BEV_X_B', 'BEV_X_F'])

                if len(m) > 30:
                    e = np.sqrt((m.BEV_X_B - m.BEV_X_F)**2 + (m.BEV_Y_B - m.BEV_Y_F)**2).mean()
                    if e < best_error: best_error, best_offset = e, off

        # If we found a good match (< 4.0 ft), stop searching and lock in this offset!
        if best_error < MAX_ERROR_VEH:
            return best_offset

    return 0.0

def calculate_2d_path(df_veh, is_flipped=False):
    valid_data = df_veh.dropna(subset=['BEV_X', 'BEV_Y'])
    if len(valid_data) == 0: return np.zeros(len(df_veh))
    start_x, start_y = valid_data['BEV_X'].iloc[0], valid_data['BEV_Y'].iloc[0]
    disp = np.sqrt((df_veh['BEV_X'] - start_x)**2 + (df_veh['BEV_Y'] - start_y)**2)
    if is_flipped: return (disp.max() - disp) * M_TO_FT
    return disp * M_TO_FT

def plot_to_numpy(fig):
    fig.canvas.draw()
    rgba_buffer = fig.canvas.buffer_rgba()
    img = np.frombuffer(rgba_buffer, dtype=np.uint8).reshape((fig.canvas.get_width_height()[1], fig.canvas.get_width_height()[0], 4))
    return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

def get_full_chain(df, start_id, max_gap=30, max_dist=5.0, overlap_allowance=15, is_ped=False):
    actual_overlap_allowance = overlap_allowance if is_ped else 0
    all_ids = {start_id}
    start_type = str(df[df.Track_ID == start_id]['Type'].iloc[0]).lower()
    is_start_human = start_type in ['pedestrian', 'person', 'driver']

    for direction in ['back', 'fwd']:
        curr = start_id
        while True:
            traj = df[df.Track_ID == curr].sort_values('Frame')
            if traj.empty: break

            current_blob = df[df.Track_ID.isin(all_ids)].sort_values('Frame')
            blob_min_f, blob_max_f = current_blob['Frame'].min(), current_blob['Frame'].max()

            if direction == 'back':
                f, x, y = traj['Frame'].iloc[0], traj['BEV_X'].iloc[0], traj['BEV_Y'].iloc[0]
                pots = df[(df.Frame >= f - max_gap) & (df.Frame <= f + actual_overlap_allowance)]
            else:
                f, x, y = traj['Frame'].iloc[-1], traj['BEV_X'].iloc[-1], traj['BEV_Y'].iloc[-1]
                pots = df[(df.Frame >= f - actual_overlap_allowance) & (df.Frame <= f + max_gap)]

            if pots.empty: break
            candidate_ids = pots.Track_ID.unique()
            best_match, best_dist = None, max_dist

            for c_id in candidate_ids:
                if c_id in all_ids: continue
                c_traj = df[df.Track_ID == c_id].sort_values('Frame')
                if c_traj.empty: continue

                c_type = str(c_traj['Type'].iloc[0]).lower()
                if is_start_human != (c_type in ['pedestrian', 'person', 'driver']): continue

                c_min_f, c_max_f = c_traj['Frame'].min(), c_traj['Frame'].max()
                if (min(blob_max_f, c_max_f) - max(blob_min_f, c_min_f)) > actual_overlap_allowance: continue

                if direction == 'back':
                    ref_f = c_traj['Frame'].iloc[-1]
                    if not (f - max_gap <= ref_f <= f + actual_overlap_allowance): continue
                    ref_x, ref_y = c_traj['BEV_X'].iloc[-1], c_traj['BEV_Y'].iloc[-1]
                    tail_df, head_df = c_traj.tail(15), traj.head(15)
                    gx, gy = x - ref_x, y - ref_y
                else:
                    ref_f = c_traj['Frame'].iloc[0]
                    if not (f - actual_overlap_allowance <= ref_f <= f + max_gap): continue
                    ref_x, ref_y = c_traj['BEV_X'].iloc[0], c_traj['BEV_Y'].iloc[0]
                    tail_df, head_df = traj.tail(15), c_traj.head(15)
                    gx, gy = ref_x - x, ref_y - y

                dist = np.sqrt((ref_x - x)**2 + (ref_y - y)**2)
                dt_seconds = max(1.0, abs(ref_f - f)) / 30.0
                if (dist / dt_seconds) > (10.0 if is_ped else 45.0): continue

                if len(tail_df) >= 5 and len(head_df) >= 5:
                    dx1, dy1 = tail_df['BEV_X'].iloc[-1] - tail_df['BEV_X'].iloc[0], tail_df['BEV_Y'].iloc[-1] - tail_df['BEV_Y'].iloc[0]
                    dx2, dy2 = head_df['BEV_X'].iloc[-1] - head_df['BEV_X'].iloc[0], head_df['BEV_Y'].iloc[-1] - head_df['BEV_Y'].iloc[0]
                    mag1, mag2 = np.sqrt(dx1**2 + dy1**2), np.sqrt(dx2**2 + dy2**2)

                    mps1, mps2 = mag1 / (len(tail_df)/30.0), mag2 / (len(head_df)/30.0)
                    if abs(mps1 - mps2) > 5.0: continue
                    if (mps1 < 0.5 and mps2 > 1.5) or (mps2 < 0.5 and mps1 > 1.5): continue

                    if mag1 > 0.5 and mag2 > 0.5:
                        if (dx1*dx2 + dy1*dy2) / (mag1*mag2) < 0.0: continue
                    if mag1 > 1.0 and dist > 1.0:
                        if (dx1*gx + dy1*gy) / (mag1*dist) < -0.2: continue

                odx1, ody1 = current_blob['BEV_X'].iloc[-1] - current_blob['BEV_X'].iloc[0], current_blob['BEV_Y'].iloc[-1] - current_blob['BEV_Y'].iloc[0]
                odx2, ody2 = c_traj['BEV_X'].iloc[-1] - c_traj['BEV_X'].iloc[0], c_traj['BEV_Y'].iloc[-1] - c_traj['BEV_Y'].iloc[0]
                omag1, omag2 = np.sqrt(odx1**2 + ody1**2), np.sqrt(odx2**2 + ody2**2)

                if omag1 > 2.0 and omag2 > 2.0:
                    if (odx1*odx2 + ody1*ody2) / (omag1*omag2) < 0.0: continue

                if dist < best_dist: best_dist, best_match = dist, c_id

            if best_match is not None: all_ids.add(best_match); curr = best_match
            else: break

    full_traj = df[df.Track_ID.isin(all_ids)].sort_values('Frame').drop_duplicates('Frame', keep='last').copy()
    full_traj['Type'] = start_type
    if 'Speed_mph' in full_traj.columns and len(full_traj) > 1:
        full_traj.iloc[0, full_traj.columns.get_loc('Speed_mph')] = full_traj['Speed_mph'].iloc[1]

    id_start_times = {i: df[df.Track_ID == i]['Frame'].min() for i in all_ids}
    return full_traj, " -> ".join(map(str, sorted(list(all_ids), key=lambda x: id_start_times[x]))), all_ids

# --- 4. CORE LOGIC ---

def create_verification_video(bosch_data, flir_data, merged_df, b_hist, f_hist, obj_type, out_path, b_path, f_path, mean_err):
    plt.rcParams['font.family'] = 'serif'
    cmap, norm = plt.get_cmap('RdYlBu'), colors.Normalize(vmin=0, vmax=35)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    t_base = merged_df['Time_abs'].min()

    valid_b_check = merged_df.dropna(subset=['BEV_X_B'])
    shared_flip = (valid_b_check['BEV_X_B'].iloc[-1] - valid_b_check['BEV_X_B'].iloc[0]) < -1.0 if not valid_b_check.empty else False

    for ax, x_col, y_col, s_col, title in zip([ax1, ax2], ['BEV_X_B', 'BEV_X_F'], ['BEV_Y_B', 'BEV_Y_F'], ['Speed_mph_B', 'Speed_mph_F'], [f"BOSCH ({b_hist})", f"FLIR ({f_hist})"]):
        valid_data = merged_df.dropna(subset=[x_col, y_col]).copy()
        if len(valid_data) > 1:
            valid_data[s_col] = valid_data[s_col].fillna(0.0)
            y_path = calculate_2d_path(valid_data.rename(columns={x_col: 'BEV_X', y_col: 'BEV_Y'}), is_flipped=shared_flip)
            pts = np.array([valid_data['Time_abs'].values - t_base, y_path]).T.reshape(-1, 1, 2)
            lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=norm, linewidth=4)
            lc.set_array(valid_data[s_col].values); ax.add_collection(lc)

        ax.autoscale(); ax.set_title(title, fontweight='bold', fontsize=14)
        ax.set_ylabel("Distance (ft)"); ax.set_xlabel("Time (s)")

    fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=fig.add_axes([0.93, 0.25, 0.015, 0.5]), orientation='vertical').set_label('Speed (mph)', fontsize=12, fontweight='bold', labelpad=15)
    fig.suptitle(f"SENSOR MATCH | {obj_type} | Mean Error: {mean_err:.2f} ft", fontsize=16, y=0.96, fontweight='bold')
    plt.subplots_adjust(top=0.85, bottom=0.2, left=0.07, right=0.91, wspace=0.25)

    cap_b, cap_f = cv2.VideoCapture(b_path), cv2.VideoCapture(f_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (1600, 900))
    vlines = [ax.axvline(0, color='red', linestyle='--', linewidth=2) for ax in [ax1, ax2]]

    valid_b, valid_f = merged_df.dropna(subset=['Frame_B']), merged_df.dropna(subset=['Frame_F'])
    if len(valid_b) > 0 and len(valid_f) > 0:
        merged_df['cB'] = (valid_b.iloc[0]['Frame_B'] + (merged_df['Time_abs'] - valid_b.iloc[0]['Time_abs']) * FPS_BOSCH).round()
        merged_df['cF'] = (valid_f.iloc[0]['Frame_F'] + (merged_df['Time_abs'] - valid_f.iloc[0]['Time_abs']) * FPS_FLIR).round()

        for _, row in merged_df.iterrows():
            for vl in vlines: vl.set_xdata([row['Time_abs'] - t_base, row['Time_abs'] - t_base])
            top_row = cv2.resize(plot_to_numpy(fig), (1600, 450))

            cap_b.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(row['cB']) - 1))
            ret_b, fb = cap_b.read()
            fb = cv2.resize(fb, (800, 450)) if ret_b else np.zeros((450, 800, 3), dtype=np.uint8)

            cap_f.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(row['cF']) - 1))
            ret_f, ff = cap_f.read()
            ff = cv2.resize(ff, (800, 450)) if ret_f else np.zeros((450, 800, 3), dtype=np.uint8)

            writer.write(np.vstack((top_row, np.hstack((fb, ff)))))

    cap_b.release(); cap_f.release(); writer.release(); plt.close(fig)

def main_run():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(MATCH_DATA_DIR): os.makedirs(MATCH_DATA_DIR)

    b_csvs = sorted(glob.glob(os.path.join(BOSCH_KIN_DIR, "*.csv")))
    f_csvs = sorted(glob.glob(os.path.join(FLIR_KIN_DIR, "*.csv")))
    existing_b_ids, existing_f_ids, master_records = set(), set(), []

    for b_file in b_csvs:
        b_ts = extract_timestamp(b_file)
        nearby_f = [f for f in f_csvs if abs((extract_timestamp(f)-b_ts).total_seconds()) < 60]
        if not nearby_f: continue

        df_b = flag_drivers(pd.read_csv(b_file))
        df_b['Time_abs'] = df_b['Frame'] / FPS_BOSCH
        processed_b_ids = set()

        for b_id in sorted(df_b.Track_ID.unique()):
            if b_id in processed_b_ids or b_id in existing_b_ids: continue

            raw_type = str(df_b[df_b.Track_ID == b_id]['Type'].iloc[0]).lower()
            is_b_ped = raw_type in ['pedestrian', 'person', 'driver']
            is_large_veh = raw_type in ['truck', 'bus', 'van']

            b_gap = 30 if is_b_ped else 15
            b_dist = 4.0 if is_b_ped else 3.0

            traj_b, b_history, b_chain = get_full_chain(df_b, b_id, max_gap=b_gap, max_dist=b_dist, is_ped=is_b_ped)
            if len(traj_b) < 10: continue

            if not touches_street(traj_b, STREET_POLYGON_BOSCH):
                processed_b_ids.update(b_chain); existing_b_ids.update(b_chain)
                continue

            obj_type = traj_b['Type'].iloc[0]
            best_m = None
            global_best_metric = float('inf')

            for f_file in nearby_f:
                base_time_diff = (extract_timestamp(f_file) - b_ts).total_seconds()
                df_f = flag_drivers(pd.read_csv(f_file))
                df_f['Time_abs'] = (df_f['Frame'] / FPS_FLIR) + base_time_diff

                chunk_sync_offset = find_chunk_sync_offset(df_b, df_f, base_time_diff)

                for f_id in sorted(df_f.Track_ID.unique()):
                    if f_id in existing_f_ids: continue

                    f_type_raw = str(df_f[df_f.Track_ID == f_id]['Type'].iloc[0]).lower()
                    is_f_ped = f_type_raw in ['pedestrian', 'person', 'driver']

                    if is_b_ped != is_f_ped: continue
                    if (raw_type == 'driver') != (f_type_raw == 'driver'): continue

                    f_gap = 45 if is_f_ped else 60
                    f_dist = 5.0 if is_f_ped else 8.0

                    traj_f, f_history, f_chain = get_full_chain(df_f, f_id, max_gap=f_gap, max_dist=f_dist, overlap_allowance=15, is_ped=is_f_ped)

                    best_offset_spatial_e, best_pair_merged = float('inf'), None
                    local_best_metric = float('inf')
                    frame_step = 1.0 / FPS_BOSCH

                    if is_large_veh and chunk_sync_offset != 0.0:
                        search_window = np.arange(chunk_sync_offset - 0.1, chunk_sync_offset + 0.15, frame_step)
                    else:
                        search_window = np.arange(-1.5, 1.55 + frame_step, frame_step)

                    for offset in search_window:
                        traj_f_shifted = traj_f.copy()
                        traj_f_shifted['Time_abs'] += offset

                        min_t, max_t = min(traj_b['Time_abs'].min(), traj_f_shifted['Time_abs'].min()), max(traj_b['Time_abs'].max(), traj_f_shifted['Time_abs'].max())
                        master_timeline = pd.DataFrame({'Time_abs': np.arange(min_t, max_t + (1.0/FPS_BOSCH / 2), 1.0/FPS_BOSCH)})

                        merged = pd.merge(pd.merge_asof(master_timeline, traj_b, on='Time_abs', direction='nearest', tolerance=(1.0/FPS_BOSCH / 1.5)),
                                          pd.merge_asof(master_timeline, traj_f_shifted, on='Time_abs', direction='nearest', tolerance=(1.0/FPS_FLIR / 1.5)), on='Time_abs', suffixes=('_B', '_F'))

                        overlap_only = merged.dropna(subset=['BEV_X_B', 'BEV_X_F']).copy()
                        if len(overlap_only) < 15: continue

                        dx_b, dy_b = overlap_only['BEV_X_B'].iloc[-1] - overlap_only['BEV_X_B'].iloc[0], overlap_only['BEV_Y_B'].iloc[-1] - overlap_only['BEV_Y_B'].iloc[0]
                        dx_f, dy_f = overlap_only['BEV_X_F'].iloc[-1] - overlap_only['BEV_X_F'].iloc[0], overlap_only['BEV_Y_F'].iloc[-1] - overlap_only['BEV_Y_F'].iloc[0]
                        mag_b, mag_f = np.sqrt(dx_b**2 + dy_b**2), np.sqrt(dx_f**2 + dy_f**2)

                        if (mag_b < 1.5 and mag_f > 3.0) or (mag_f < 1.5 and mag_b > 3.0): continue
                        if mag_b > 1.0 and mag_f > 1.0:
                            if (dx_b * dx_f + dy_b * dy_f) / (mag_b * mag_f) < 0.5: continue

                        # --- NEW: KINEMATIC ALIGNMENT SCORING ---
                        e_spatial = np.sqrt((overlap_only.BEV_X_B - overlap_only.BEV_X_F)**2 + (overlap_only.BEV_Y_B - overlap_only.BEV_Y_F)**2).mean()

                        if is_large_veh and 'Speed_mph_B' in overlap_only.columns and 'Speed_mph_F' in overlap_only.columns:
                            # Calculate difference in speed profiles
                            e_speed = abs(overlap_only['Speed_mph_B'].fillna(0) - overlap_only['Speed_mph_F'].fillna(0)).mean()
                            # Heavily penalize sliding the timeline out of phase!
                            metric = e_spatial + (e_speed * 3.0)
                        else:
                            metric = e_spatial

                        if metric < local_best_metric:
                            local_best_metric = metric
                            best_offset_spatial_e = e_spatial
                            best_pair_merged = merged

                    if best_pair_merged is not None:
                        if is_large_veh: limit = 15.0 # Allowed up to 15ft for extreme bus lengths
                        elif is_b_ped: limit = MAX_ERROR_PED
                        else: limit = MAX_ERROR_VEH

                        valid_overlap_frames = len(best_pair_merged.dropna(subset=['BEV_X_B', 'BEV_X_F']))
                        min_req_frames = 30 if is_b_ped else 15

                        # Compare against GLOBAL best metric so we always pick the right car/bus!
                        if valid_overlap_frames >= min_req_frames and best_offset_spatial_e <= limit and local_best_metric < global_best_metric:
                            global_best_metric = local_best_metric
                            best_m = {'traj_f': traj_f, 'f_history': f_history, 'f_chain': f_chain, 'merged': best_pair_merged, 'min_e': best_offset_spatial_e}

            v_b = find_video_file(BOSCH_VID_DIR, os.path.basename(b_file))
            if best_m and v_b:
                v_f = find_video_file(FLIR_VID_DIR, best_m['traj_f']['Video'].iloc[0])
                if v_f:
                    b_key, f_key = b_history.split(' -> ')[0], best_m['f_history'].split(' -> ')[0]
                    if not pd.isna(best_m['merged']['Speed_mph_B'].iloc[1]): best_m['merged'].loc[best_m['merged'].index[0], 'Speed_mph_B'] = best_m['merged']['Speed_mph_B'].iloc[1]
                    if not pd.isna(best_m['merged']['Speed_mph_F'].iloc[1]): best_m['merged'].loc[best_m['merged'].index[0], 'Speed_mph_F'] = best_m['merged']['Speed_mph_F'].iloc[1]

                    best_m['merged'].to_csv(os.path.join(MATCH_DATA_DIR, f"Data_B{b_key}_F{f_key}.csv"), index=False)
                    #create_verification_video(traj_b, best_m['traj_f'], best_m['merged'], b_history, best_m['f_history'], obj_type, os.path.join(OUTPUT_DIR, f"Sync_{obj_type}_B{b_key}_F{f_key}.mp4"), v_b, v_f, best_m['min_e']*M_TO_FT)

                    master_records.append({'Video': os.path.basename(v_b), 'Type': obj_type, 'Bosch_IDs': b_history, 'FLIR_IDs': best_m['f_history'], 'Error_ft': round(best_m['min_e']*M_TO_FT, 2)})
                    processed_b_ids.update(b_chain); existing_b_ids.update(b_chain); existing_f_ids.update(best_m['f_chain'])
                    pd.DataFrame(master_records).to_csv(CSV_OUT, index=False)
            else:
                master_records.append({'Video': os.path.basename(v_b) if v_b else "Unknown", 'Type': obj_type, 'Bosch_IDs': b_history, 'FLIR_IDs': 'No Match', 'Error_ft': 'N/A'})
                processed_b_ids.update(b_chain); existing_b_ids.update(b_chain)
                pd.DataFrame(master_records).to_csv(CSV_OUT, index=False)

    for f_file in f_csvs:
        df_f = flag_drivers(pd.read_csv(f_file))
        df_f['Time_abs'] = df_f['Frame'] / FPS_FLIR
        for f_id in sorted(df_f.Track_ID.unique()):
            if f_id in existing_f_ids: continue

            f_type_raw = str(df_f[df_f.Track_ID == f_id]['Type'].iloc[0]).lower()
            is_f_ped = f_type_raw in ['pedestrian', 'person', 'driver']

            f_gap = 45 if is_f_ped else 60
            f_dist = 5.0 if is_f_ped else 8.0

            traj_f, f_history, f_chain = get_full_chain(df_f, f_id, max_gap=f_gap, max_dist=f_dist, overlap_allowance=15, is_ped=is_f_ped)
            if len(traj_f) < 10: continue

            if not touches_street(traj_f, STREET_POLYGON_FLIR):
                existing_f_ids.update(f_chain)
                continue

            v_f = find_video_file(FLIR_VID_DIR, os.path.basename(f_file))
            master_records.append({'Video': os.path.basename(v_f) if v_f else "Unknown", 'Type': traj_f['Type'].iloc[0], 'Bosch_IDs': 'No Match', 'FLIR_IDs': f_history, 'Error_ft': 'N/A'})
            existing_f_ids.update(f_chain)

    pd.DataFrame(master_records).to_csv(CSV_OUT, index=False)

if __name__ == "__main__":
    main_run()
