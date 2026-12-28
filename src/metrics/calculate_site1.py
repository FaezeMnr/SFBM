import pandas as pd
import numpy as np
import os
import glob
import cv2
import re                                       # <--- MAKE SURE THIS IS HERE
from datetime import datetime, timedelta        # <--- MAKE SURE THIS IS HERE
from src.paths import INTERIM_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
EVENTS_DIR = INTERIM_DATA_ROOT / "interactions" / "site1" / "Events"
METRICS_DIR = INTERIM_DATA_ROOT / "metrics" / "site1"
os.makedirs(METRICS_DIR, exist_ok=True)
FUSED_TRAJ_DIR = INTERIM_DATA_ROOT / "fusion" / "site1"

# --- 2. CONSTANTS ---
MPP = 0.075
M_TO_FT = 3.28084
FPS_BOSCH = 30.0

# <--- ADD YOUR POLYGONS HERE so they are only created once
bosch_street_poly = np.array([[0, 217], [226, 226], [466, 241], [704, 262], [887, 280], [1027, 295], [1107, 307], [1202, 326], [1351, 358], [1468, 384], [1552, 403], [1642, 423], [1805, 463], [1919, 493], [1919, 947], [1787, 938], [1551, 910], [1358, 881], [1135, 836], [848, 765], [671, 715], [427, 643], [243, 575], [111, 520], [0, 467]], dtype=np.int32)
flir_street_poly = np.array([[639, 386], [570, 369], [468, 339], [317, 286], [114, 209], [81, 193], [62, 186], [0, 156], [0, 69], [110, 74], [177, 81], [296, 99], [428, 129], [470, 142], [493, 151], [571, 182], [639, 214]], dtype=np.int32)

crosswalk_poly_bev_px = np.array([
    [402, 353],
    [465, 359],
    [477, 243],
    [413, 237]
], dtype=np.int32)

# --- 3. EXACT HELPER FUNCTIONS FROM YOUR ORIGINAL CODE ---
def extract_timestamp(filename):
    match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', str(filename))
    return datetime.strptime(match.group(1), '%Y_%m_%d_%H_%M_%S') if match else None

def get_path_array(df, x_col, y_col):
    """Replaces your get_bev_trajectory / get_trajectory_points"""
    if x_col not in df.columns or y_col not in df.columns:
        return None
    valid_pts = df[[x_col, y_col]].dropna().values.astype(np.float32)
    if len(valid_pts) == 0:
        return None
    return valid_pts.reshape((-1, 1, 2))

def _safe_mode(s: pd.Series):
    s2 = s.dropna()
    if s2.empty:
        return np.nan
    try:
        return s2.mode().iloc[0]
    except Exception:
        return s2.iloc[0]

def collapse_duplicate_frames(df: pd.DataFrame, frame_col: str = "Frame_B") -> pd.DataFrame:
    """
    Event CSVs are created via outer merges, so a single Frame_B can appear multiple times.
    This collapses duplicates in a stable way:
    - numeric columns -> median
    - non-numeric columns -> mode (or first non-null)
    """
    if frame_col not in df.columns:
        return df

    d = df.copy()
    d[frame_col] = pd.to_numeric(d[frame_col], errors="coerce")
    d = d.dropna(subset=[frame_col])
    if d.empty:
        return d

    num_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    obj_cols = [c for c in d.columns if c not in num_cols and c != frame_col]

    g = d.groupby(frame_col, as_index=False)
    out_num = g[num_cols].median(numeric_only=True) if num_cols else g[[frame_col]].first()

    if obj_cols:
        out_obj = g[obj_cols].agg(_safe_mode)
        out = out_num.merge(out_obj, on=frame_col, how="left")
    else:
        out = out_num

    # preserve original column order as much as possible
    cols = [frame_col] + [c for c in df.columns if c != frame_col]
    cols = [c for c in cols if c in out.columns]
    return out[cols]

def build_clean_traj(
    df: pd.DataFrame,
    frame_col: str,
    x_col: str,
    y_col: str,
    max_jump_m: float,
) -> np.ndarray | None:
    """
    Build a stable trajectory for intersection computation:
    - sort by frame
    - collapse duplicate frames (median)
    - remove unrealistic jumps that can create looping paths
    """
    if frame_col not in df.columns or x_col not in df.columns or y_col not in df.columns:
        return None

    d = df[[frame_col, x_col, y_col]].copy()
    d[frame_col] = pd.to_numeric(d[frame_col], errors="coerce")
    d[x_col] = pd.to_numeric(d[x_col], errors="coerce")
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")
    d = d.dropna(subset=[frame_col, x_col, y_col])
    if d.empty:
        return None

    d = d.sort_values(frame_col)
    d = d.groupby(frame_col, as_index=False).median(numeric_only=True)

    pts = d[[x_col, y_col]].values.astype(np.float32)
    if len(pts) < 2:
        return None

    keep = [0]
    last = pts[0]
    for i in range(1, len(pts)):
        cur = pts[i]
        if np.linalg.norm(cur - last) <= max_jump_m:
            keep.append(i)
            last = cur

    pts2 = pts[keep]
    if len(pts2) < 2:
        pts2 = pts

    return pts2.reshape((-1, 1, 2))

def find_path_intersection(p1_path, p2_path):
    """Calculates the exact 2D pixel intersection of two trajectories, with extrapolation fallback."""
    if p1_path is None or p2_path is None: return None
    p1 = p1_path.reshape(-1, 2)
    p2 = p2_path.reshape(-1, 2)
    if len(p1) < 2 or len(p2) < 2: return None

    # 1. Try to find an exact physical crossing first (Original Logic)
    for i in range(len(p1)-1):
        for j in range(len(p2)-1):
            A, B = p1[i], p1[i+1]
            C, D = p2[j], p2[j+1]
            denom = (D[1]-C[1])*(B[0]-A[0]) - (D[0]-C[0])*(B[1]-A[1])
            if denom == 0: continue
            ua = ((D[0]-C[0])*(A[1]-C[1]) - (D[1]-C[1])*(A[0]-C[0])) / denom
            ub = ((B[0]-A[0])*(A[1]-C[1]) - (B[1]-A[1])*(A[0]-C[0])) / denom
            if 0 <= ua <= 1 and 0 <= ub <= 1:
                intersect_x = A[0] + ua*(B[0]-A[0])
                intersect_y = A[1] + ua*(B[1]-A[1])
                return (intersect_x, intersect_y)

    # 2. NEW: Extrapolate Theoretical Intersection Point
    # If they didn't physically cross, define a line using their start and end points
    A, B = p1[0], p1[-1]
    C, D = p2[0], p2[-1]

    denom = (D[1]-C[1])*(B[0]-A[0]) - (D[0]-C[0])*(B[1]-A[1])

    # If denom is 0, they are walking perfectly parallel (no intersection ever)
    if denom == 0:
        return None

    # Calculate where the infinite lines intersect mathematically
    ua = ((D[0]-C[0])*(A[1]-C[1]) - (D[1]-C[1])*(A[0]-C[0])) / denom

    intersect_x = A[0] + ua*(B[0]-A[0])
    intersect_y = A[1] + ua*(B[1]-A[1])

    return (intersect_x, intersect_y)

# --- 4. MAIN METRIC CALCULATION LOGIC ---
def calculate_metrics_from_baseline():
    raw_event_csvs = glob.glob(os.path.join(EVENTS_DIR, "Interaction_Raw_*.csv"))

    if not raw_event_csvs:
        print(f"No baseline interaction CSVs found in {EVENTS_DIR}.")
        return

    for csv_file in raw_event_csvs:
        merged = pd.read_csv(csv_file)
        if merged.empty: continue

        filename = os.path.basename(csv_file)
        print(f"Processing: {filename}")

        if 'Platoon_Role' in merged.columns:
            merged = merged[merged['Platoon_Role'] == 'Leader'].copy()
        else:
            merged = merged.drop_duplicates(subset=['Frame_B']).copy()

        # --- CLEAN EVENT TIME SERIES (outer-merge artifacts) ---
        if "Frame_B" in merged.columns:
            merged = collapse_duplicate_frames(merged, frame_col="Frame_B")
            merged = merged.sort_values("Frame_B").reset_index(drop=True)

        # Use unrounded time for any dt-based computations (SSMs, speeds, stop times, etc.)
        if 'Time_abs_Veh' in merged.columns and 'Time_abs_Ped' in merged.columns:
            merged['Time_sec'] = merged['Time_abs_Veh'].fillna(merged['Time_abs_Ped'])
        elif 'Time_abs_Veh' in merged.columns:
            merged['Time_sec'] = merged['Time_abs_Veh']
        else:
            merged['Time_sec'] = (merged['Frame_B'] / FPS_BOSCH)

        # Keep a rounded version only for display / coarse windowing
        merged['Time_round'] = merged['Time_sec'].round(2)

        # 1. Calculate Path Intersections using YOUR mathematical function
        traj_veh_bev = build_clean_traj(merged, "Frame_B", "Fused_X_Veh", "Fused_Y_Veh", max_jump_m=3.0)
        traj_ped_bev = build_clean_traj(merged, "Frame_B", "Fused_X_Ped", "Fused_Y_Ped", max_jump_m=2.5)
        intersect_bev = find_path_intersection(traj_veh_bev, traj_ped_bev)

        traj_veh_b = build_clean_traj(merged, "Frame_B", "Fused_U_Bosch_Veh", "Fused_V_Bosch_Veh", max_jump_m=75.0)
        traj_ped_b = build_clean_traj(merged, "Frame_B", "Fused_U_Bosch_Ped", "Fused_V_Bosch_Ped", max_jump_m=60.0)
        intersect_b = find_path_intersection(traj_veh_b, traj_ped_b)

        traj_veh_f = build_clean_traj(merged, "Frame_B", "Fused_U_FLIR_Veh", "Fused_V_FLIR_Veh", max_jump_m=35.0)
        traj_ped_f = build_clean_traj(merged, "Frame_B", "Fused_U_FLIR_Ped", "Fused_V_FLIR_Ped", max_jump_m=30.0)
        intersect_f = find_path_intersection(traj_veh_f, traj_ped_f)

        merged['Conflict_BEV_X'] = intersect_bev[0] if intersect_bev else np.nan
        merged['Conflict_BEV_Y'] = intersect_bev[1] if intersect_bev else np.nan
        merged['Conflict_U_Bosch'] = intersect_b[0] if intersect_b else np.nan
        merged['Conflict_V_Bosch'] = intersect_b[1] if intersect_b else np.nan
        merged['Conflict_U_FLIR'] = intersect_f[0] if intersect_f else np.nan
        merged['Conflict_V_FLIR'] = intersect_f[1] if intersect_f else np.nan

        # 2. Extract Variables
        if intersect_bev is not None:
            # Distances (ft)
            merged['Dist_to_Conflict_Veh_ft'] = np.sqrt(
                (merged['Fused_X_Veh'] - intersect_bev[0])**2 +
                (merged['Fused_Y_Veh'] - intersect_bev[1])**2
            ) * M_TO_FT

            merged['Dist_to_Conflict_Ped_ft'] = np.sqrt(
                (merged['Fused_X_Ped'] - intersect_bev[0])**2 +
                (merged['Fused_Y_Ped'] - intersect_bev[1])**2
            ) * M_TO_FT

            # ========================================================
            # ---> NEW: POST-CONFLICT DETECTION <---
            # Find the exact row index where they reach the conflict point
            idx_veh_cross = merged['Dist_to_Conflict_Veh_ft'].idxmin()
            idx_ped_cross = merged['Dist_to_Conflict_Ped_ft'].idxmin()

            # Flag rows that happen AFTER the crossing point (1 = Post Conflict, 0 = Pre-Conflict Approach)
            merged['Veh_Passed_Conflict'] = (merged.index > idx_veh_cross).astype(int)
            merged['Ped_Passed_Conflict'] = (merged.index > idx_ped_cross).astype(int)

            # The interaction is considered "Post-Conflict" if EITHER the car or ped has crossed the point
            merged['Is_Post_Conflict'] = ((merged.index > idx_veh_cross) | (merged.index > idx_ped_cross)).astype(int)
            # ========================================================

            # Instantaneous Speeds (ft/s)
            # dt from unrounded time to avoid speed spikes from rounding collisions
            merged['dt'] = merged['Time_sec'].diff()
            min_dt = 1.0 / FPS_BOSCH
            merged['dt'] = merged['dt'].fillna(min_dt)
            merged.loc[merged['dt'] <= 0, 'dt'] = min_dt

            merged['Veh_Moved_ft'] = np.sqrt(
                merged['Fused_X_Veh'].diff()**2 + merged['Fused_Y_Veh'].diff()**2
            ) * M_TO_FT
            merged['Speed_Veh_fps'] = (merged['Veh_Moved_ft'] / merged['dt']).bfill()

            merged['Ped_Moved_ft'] = np.sqrt(
                merged['Fused_X_Ped'].diff()**2 + merged['Fused_Y_Ped'].diff()**2
            ) * M_TO_FT
            merged['Speed_Ped_fps'] = (merged['Ped_Moved_ft'] / merged['dt']).bfill()

            # TTC & RTTC
            merged['TTC_v'] = np.where(merged['Speed_Veh_fps'] > 0, merged['Dist_to_Conflict_Veh_ft'] / merged['Speed_Veh_fps'], np.nan)
            merged['TTC_p'] = np.where(merged['Speed_Ped_fps'] > 0, merged['Dist_to_Conflict_Ped_ft'] / merged['Speed_Ped_fps'], np.nan)

            merged['RTTC'] = abs(merged['TTC_v'] - merged['TTC_p'])
            merged['Spatial_Gap_ft'] = merged['Dist_to_Conflict_Veh_ft']
            merged['Temporal_Gap_sec'] = merged['TTC_v']

            # 3. Post Encroachment Time (PET)
            valid_veh_dists = merged['Dist_to_Conflict_Veh_ft'].dropna()
            valid_ped_dists = merged['Dist_to_Conflict_Ped_ft'].dropna()

            if not valid_veh_dists.empty and not valid_ped_dists.empty:
                idx_veh_closest = valid_veh_dists.idxmin()
                time_veh_arrives = merged.loc[idx_veh_closest, 'Time_sec']

                idx_ped_closest = valid_ped_dists.idxmin()
                time_ped_arrives = merged.loc[idx_ped_closest, 'Time_sec']

                pet_value = abs(time_veh_arrives - time_ped_arrives)
                merged['PET_Event_sec'] = pet_value

                print(f"   -> Calculated PET for this event: {pet_value:.2f} seconds")
            else:
                merged['PET_Event_sec'] = np.nan
                print("   -> Skipping PET: Missing valid distance data for this pair.")
        else:
            merged['Dist_to_Conflict_Veh_ft'] = np.nan
            merged['Dist_to_Conflict_Ped_ft'] = np.nan
            merged['Veh_Passed_Conflict'] = 0     # <--- Add fallback
            merged['Ped_Passed_Conflict'] = 0     # <--- Add fallback
            merged['Is_Post_Conflict'] = 0        # <--- Add fallback
            merged['Speed_Veh_fps'] = np.nan
            merged['Speed_Ped_fps'] = np.nan
            merged['TTC_v'] = np.nan
            merged['TTC_p'] = np.nan
            merged['RTTC'] = np.nan
            merged['Spatial_Gap_ft'] = np.nan
            merged['Temporal_Gap_sec'] = np.nan
            merged['PET_Event_sec'] = np.nan
            print("   -> Skipping PET: No physical intersection point found.")


        # --- 3. Pedestrian Starting Position (Near End vs Far End) ---
        valid_veh = merged.dropna(subset=['Fused_X_Veh', 'Fused_Y_Veh'])
        valid_ped = merged.dropna(subset=['Fused_X_Ped', 'Fused_Y_Ped'])

        if not valid_veh.empty and not valid_ped.empty:
            # Get the vehicle's full direction of travel vector
            v_start_x, v_start_y = valid_veh.iloc[0]['Fused_X_Veh'], valid_veh.iloc[0]['Fused_Y_Veh']
            v_end_x, v_end_y = valid_veh.iloc[-1]['Fused_X_Veh'], valid_veh.iloc[-1]['Fused_Y_Veh']

            # Get the pedestrian's starting point
            p_start_x, p_start_y = valid_ped.iloc[0]['Fused_X_Ped'], valid_ped.iloc[0]['Fused_Y_Ped']

            # Create the math vectors
            vec_veh_x = v_end_x - v_start_x
            vec_veh_y = v_end_y - v_start_y

            vec_ped_x = p_start_x - v_start_x
            vec_ped_y = p_start_y - v_start_y

            # 2D Cross Product
            cross_product = (vec_veh_x * vec_ped_y) - (vec_veh_y * vec_ped_x)

            # In image coordinates, a positive cross product means the pedestrian
            # is on the RIGHT side of the vehicle's path (Near End).
            if cross_product > 0:
                merged['Ped_Starting_Position'] = 0  # 0: Near End
            else:
                merged['Ped_Starting_Position'] = 1  # 1: Far End
        else:
            merged['Ped_Starting_Position'] = np.nan


        # --- 4. Pedestrian Crossing Speed (Measured while on the street) ---
        def is_on_street(row):
            # Check Bosch view
            if pd.notna(row['Fused_U_Bosch_Ped']) and pd.notna(row['Fused_V_Bosch_Ped']):
                if cv2.pointPolygonTest(bosch_street_poly, (int(row['Fused_U_Bosch_Ped']), int(row['Fused_V_Bosch_Ped'])), False) >= 0:
                    return True
            # Check FLIR view fallback
            if pd.notna(row['Fused_U_FLIR_Ped']) and pd.notna(row['Fused_V_FLIR_Ped']):
                if cv2.pointPolygonTest(flir_street_poly, (int(row['Fused_U_FLIR_Ped']), int(row['Fused_V_FLIR_Ped'])), False) >= 0:
                    return True
            return False

        # Apply the check to every row
        merged['Ped_On_Street'] = merged.apply(is_on_street, axis=1)

        # Use the Pedestrian speed column
        on_street_speeds = merged.loc[merged['Ped_On_Street'] == True, 'Speed_Ped_fps']

        if not on_street_speeds.empty:
            avg_crossing_speed_fps = on_street_speeds.mean()
            # Convert to MPH (1 fps = 0.681818 mph)
            avg_crossing_speed_mph = avg_crossing_speed_fps * 0.681818

            merged['Avg_Ped_Crossing_Speed_Event_fps'] = avg_crossing_speed_fps
            merged['Avg_Ped_Crossing_Speed_Event_mph'] = avg_crossing_speed_mph
        else:
            merged['Avg_Ped_Crossing_Speed_Event_fps'] = np.nan
            merged['Avg_Ped_Crossing_Speed_Event_mph'] = np.nan



        # --- 5. Pedestrian Wait Time (Smoothed Trajectory Slope Method) ---
        street_rows = merged[merged['Ped_On_Street'] == True]

        if not street_rows.empty:
            entry_time = street_rows.iloc[0]['Time_round']

            # Check for waiting from 5 seconds before entering up to 3 seconds after.
            start_check = entry_time - 5.0
            end_check = entry_time + 3.0

            # Filter the merged dataframe using the ped suffixes
            ped_valid = merged.dropna(subset=['Fused_X_Ped', 'Fused_Y_Ped'])
            traj_to_check = ped_valid[(ped_valid['Time_round'] >= start_check) & (ped_valid['Time_round'] <= end_check)].copy()

            if len(traj_to_check) > 10:
                traj_to_check = traj_to_check.sort_values('Time_round')

                # Use Fused_X_Ped and Fused_Y_Ped (multiplied by MPP and M_TO_FT if they are in pixels,
                # but since you note they are in meters, just M_TO_FT is applied per your logic)
                traj_to_check['Moved_ft'] = np.sqrt(traj_to_check['Fused_X_Ped'].diff()**2 + traj_to_check['Fused_Y_Ped'].diff()**2) * M_TO_FT

                traj_to_check['dt'] = traj_to_check['Time_round'].diff()

                # Prevent division by zero
                traj_to_check['dt'] = traj_to_check['dt'].replace(0, 0.033)
                traj_to_check['Speed_fps'] = (traj_to_check['Moved_ft'] / traj_to_check['dt']).fillna(0)

                # Smooth the speed over 30 frames (~1 sec)
                traj_to_check['Smooth_Speed'] = traj_to_check['Speed_fps'].rolling(window=30, center=True, min_periods=1).mean()

                # Anyone moving slower than 1.0 ft/s is physically stopped/shuffling
                waiting_frames = traj_to_check[traj_to_check['Smooth_Speed'] < 1.0]

                wait_time_sec = waiting_frames['dt'].sum()

                # Prevent micro-fractions from registering as a stop
                if wait_time_sec < 0.4:
                    wait_time_sec = 0.0

                merged['Ped_Wait_Time_sec'] = wait_time_sec
            else:
                merged['Ped_Wait_Time_sec'] = 0.0
        else:
            merged['Ped_Wait_Time_sec'] = np.nan

        # --- 6. Site-Specific Context Variables (Site 1) ---

        # These are critical for the Discrete Choice Model when combining with Site 2
        merged['Site_ID'] = 'Site 1'
        merged['Land_Use'] = 'University'
        merged['Traffic_Control'] = 'Stop Sign'

        # ========================================================
        # 8. Pedestrian Crosswalk Usage Analysis
        def check_in_crosswalk(row):
            # Convert the pedestrian's meter coordinates back to BEV pixels to check the polygon
            if pd.isna(row['Fused_X_Ped']) or pd.isna(row['Fused_Y_Ped']):
                return False
            px = int(row['Fused_X_Ped'] / MPP)
            py = int(row['Fused_Y_Ped'] / MPP)

            return cv2.pointPolygonTest(crosswalk_poly_bev_px, (px, py), False) >= 0

        # Only evaluate crosswalk usage while they are actually physically on the street
        # (This relies on 'Ped_On_Street' which was calculated earlier in the loop)
        street_eval_rows = merged[merged['Ped_On_Street'] == True].copy()

        if not street_eval_rows.empty:
            street_eval_rows['In_Crosswalk'] = street_eval_rows.apply(check_in_crosswalk, axis=1)

            # Calculate the proportion of frames spent inside the crosswalk
            crosswalk_pct = street_eval_rows['In_Crosswalk'].mean()

            merged['Ped_Crosswalk_Usage_Pct'] = round(crosswalk_pct, 3)

            # Binary Dummy Variable: 1 if they used the crosswalk for > 30% of their crossing
            merged['Ped_Used_Crosswalk'] = 1 if crosswalk_pct > 0.30 else 0
        else:
            merged['Ped_Crosswalk_Usage_Pct'] = np.nan
            merged['Ped_Used_Crosswalk'] = np.nan

        # ========================================================
        # 10. Vehicle Stop & Stop Line Distance Analysis (Jaywalking Support)

        df_veh = merged.dropna(subset=['Fused_X_Veh', 'Fused_Y_Veh']).copy()

        if not df_veh.empty:
            # Time_round is already calculated globally, so we can just sort by it
            traj_v_check = df_veh.sort_values('Time_round').copy()

            if len(traj_v_check) > 10:
                traj_v_check['Moved_ft'] = np.sqrt(traj_v_check['Fused_X_Veh'].diff()**2 + traj_v_check['Fused_Y_Veh'].diff()**2) * M_TO_FT
                traj_v_check['dt'] = traj_v_check['Time_round'].diff().replace(0, 0.033)
                traj_v_check['Speed_fps'] = (traj_v_check['Moved_ft'] / traj_v_check['dt']).fillna(0)

                # Smooth the speed to handle jitter
                traj_v_check['Smooth_Speed'] = traj_v_check['Speed_fps'].rolling(window=15, center=True, min_periods=1).mean()

                # Overall Stop Times
                hard_stop_time = traj_v_check[traj_v_check['Smooth_Speed'] < 1.5]['dt'].sum()
                rolling_stop_time = traj_v_check[traj_v_check['Smooth_Speed'] < 5.0]['dt'].sum()

                merged['Veh_Hard_Stop_Time_sec'] = hard_stop_time if hard_stop_time >= 0.5 else 0.0
                merged['Veh_Rolling_Stop_Time_sec'] = rolling_stop_time if rolling_stop_time >= 0.5 else 0.0

                # ----------------------------------------------------
                # A. CALCULATE DISTANCE TO STOP LINE FOR EVERY FRAME
                # ----------------------------------------------------
                start_x = traj_v_check['Fused_X_Veh'].iloc[0]
                end_x = traj_v_check['Fused_X_Veh'].iloc[-1]
                is_rtl = start_x > end_x

                if is_rtl:
                    px1, py1 = 503 * MPP, 301 * MPP
                    px2, py2 = 508 * MPP, 244 * MPP
                else:
                    px1, py1 = 377 * MPP, 296 * MPP
                    px2, py2 = 372 * MPP, 350 * MPP

                # 1. Calculate raw absolute distance
                num = abs((px2 - px1)*(py1 - traj_v_check['Fused_Y_Veh']) - (px1 - traj_v_check['Fused_X_Veh'])*(py2 - py1))
                den = np.sqrt((px2 - px1)**2 + (py2 - py1)**2)
                raw_dist = (num / den if den != 0 else 0) * M_TO_FT

                # 2. Apply a negative sign if the car's front bumper PASSED the line
                avg_line_x = (px1 + px2) / 2.0
                if is_rtl:
                    # Moving Right-to-Left: Passed the line if X is smaller than the line
                    sign_mask = np.where(traj_v_check['Fused_X_Veh'] < avg_line_x, -1, 1)
                else:
                    # Moving Left-to-Right: Passed the line if X is larger than the line
                    sign_mask = np.where(traj_v_check['Fused_X_Veh'] > avg_line_x, -1, 1)

                traj_v_check['Dist_to_Stop_Line_ft'] = raw_dist * sign_mask

                # ----------------------------------------------------
                # B. CALCULATE DISTANCE TO CONFLICT POINT FOR EVERY FRAME
                # ----------------------------------------------------
                if intersect_bev is not None:
                    traj_v_check['Dist_to_Conflict_ft'] = np.sqrt(
                        (traj_v_check['Fused_X_Veh'] - intersect_bev[0])**2 +
                        (traj_v_check['Fused_Y_Veh'] - intersect_bev[1])**2
                    ) * M_TO_FT
                else:
                    traj_v_check['Dist_to_Conflict_ft'] = 999.0

                # ----------------------------------------------------
                # C. COMPLIANCE STOP (Did they stop AT the stop line?)
                # ----------------------------------------------------
                # Use .abs() here so we still capture the 30ft zone on BOTH sides of the line
                stop_line_zone = traj_v_check[traj_v_check['Dist_to_Stop_Line_ft'].abs() <= 30]
                if not stop_line_zone.empty:
                    min_compliance_speed = stop_line_zone['Smooth_Speed'].min()
                    merged['Veh_Compliance_Min_Speed_fps'] = min_compliance_speed
                    merged['Veh_Did_Stop_At_Line'] = 1 if min_compliance_speed < 5.0 else 0

                    compliance_stop_idx = stop_line_zone['Smooth_Speed'].idxmin()

                    # This will now export as -10.93 ft if they stopped past the line!
                    merged['Veh_Dist_to_Stop_Line_ft'] = stop_line_zone.loc[compliance_stop_idx, 'Dist_to_Stop_Line_ft']
                else:
                    merged['Veh_Compliance_Min_Speed_fps'] = np.nan
                    merged['Veh_Did_Stop_At_Line'] = 0
                    merged['Veh_Dist_to_Stop_Line_ft'] = np.nan

                # ----------------------------------------------------
                # D. YIELDING STOP (Did they stop FOR the pedestrian?)
                # ----------------------------------------------------
                # 1. First, check who arrived at the conflict point first
                vehicle_crossed_first = False
                if intersect_bev is not None:
                    # Time vehicle arrived
                    idx_v = traj_v_check['Dist_to_Conflict_ft'].idxmin()
                    time_v_arrives = traj_v_check.loc[idx_v, 'Time_round']

                    # Time pedestrian arrived
                    ped_dists = np.sqrt((merged['Fused_X_Ped'] - intersect_bev[0])**2 + (merged['Fused_Y_Ped'] - intersect_bev[1])**2)
                    if not ped_dists.dropna().empty:
                        idx_p = ped_dists.idxmin()
                        time_p_arrives = merged.loc[idx_p, 'Time_round']

                        # If the vehicle passed the point before the pedestrian, it beat them across
                        if time_v_arrives < time_p_arrives:
                            vehicle_crossed_first = True

                # ====================================================
                # ---> ADD THIS NEW BLOCK RIGHT HERE <---
                # E. GAP ACCEPTANCE
                # If vehicle crossed first, ped rejected gap (0). Otherwise accepted (1).
                merged['Ped_Accepted_Gap'] = 0 if vehicle_crossed_first else 1
                # ====================================================

                # 2. Check if they yielded
                conflict_zone = traj_v_check[traj_v_check['Dist_to_Conflict_ft'] <= 40]
                if not conflict_zone.empty:
                    min_yield_speed = conflict_zone['Smooth_Speed'].min()
                    merged['Veh_Yield_Min_Speed_fps'] = min_yield_speed

                    # If the car crossed first, it definitively DID NOT yield
                    if vehicle_crossed_first:
                        merged['Veh_Did_Yield_To_Ped'] = 0
                    else:
                        merged['Veh_Did_Yield_To_Ped'] = 1 if min_yield_speed < 5.0 else 0
                else:
                    overall_min = traj_v_check['Smooth_Speed'].min()
                    merged['Veh_Yield_Min_Speed_fps'] = overall_min

                    if vehicle_crossed_first:
                        merged['Veh_Did_Yield_To_Ped'] = 0
                    else:
                        merged['Veh_Did_Yield_To_Ped'] = 1 if overall_min < 5.0 else 0

            else:
                merged['Veh_Compliance_Min_Speed_fps'] = np.nan
                merged['Veh_Did_Stop_At_Line'] = 0
                merged['Veh_Dist_to_Stop_Line_ft'] = np.nan
                merged['Veh_Yield_Min_Speed_fps'] = np.nan
                merged['Veh_Did_Yield_To_Ped'] = 0
                merged['Veh_Hard_Stop_Time_sec'] = 0.0
                merged['Veh_Rolling_Stop_Time_sec'] = 0.0
        else:
            merged['Veh_Compliance_Min_Speed_fps'] = np.nan
            merged['Veh_Did_Stop_At_Line'] = np.nan
            merged['Veh_Dist_to_Stop_Line_ft'] = np.nan
            merged['Veh_Yield_Min_Speed_fps'] = np.nan
            merged['Veh_Did_Yield_To_Ped'] = np.nan
            merged['Veh_Hard_Stop_Time_sec'] = np.nan
            merged['Veh_Rolling_Stop_Time_sec'] = np.nan

        # ========================================================
        # 11. Time of Day & Shifted Dummies (Contiguous Bins)
        file_ts = extract_timestamp(filename)

        if file_ts:
            # UPDATED OFFSET:
            # Baseline file "2024_11_25_00_40_43" represents 2024_11_26 04:07:00 AM.
            # Offset = + 1 Day, 3 hours, 26 minutes, and 17 seconds.
            time_offset = timedelta(days=1, hours=3, minutes=26, seconds=17)
            actual_time = file_ts + time_offset

            # Convert to decimal hours for easy filtering
            decimal_hour = actual_time.hour + (actual_time.minute / 60.0) + (actual_time.second / 3600.0)

            merged['Event_Time_Actual'] = actual_time.strftime('%H:%M:%S')
            merged['Event_Hour_Decimal'] = round(decimal_hour, 2)

            # Contiguous Bins covering the full 24-hour cycle
            merged['Dummy_Morning_Peak'] = 1 if 6.0 <= decimal_hour < 10.0 else 0
            merged['Dummy_Midday'] = 1 if 10.0 <= decimal_hour < 15.0 else 0
            merged['Dummy_PM_Peak'] = 1 if 15.0 <= decimal_hour < 19.0 else 0
            merged['Dummy_Night'] = 1 if (decimal_hour >= 19.0 or decimal_hour < 6.0) else 0
        else:
            # Fallback if filename doesn't have a timestamp
            merged['Event_Time_Actual'] = np.nan
            merged['Event_Hour_Decimal'] = np.nan
            merged['Dummy_Morning_Peak'] = 0
            merged['Dummy_Midday'] = 0
            merged['Dummy_PM_Peak'] = 0
            merged['Dummy_Night'] = 0

        # ========================================================
        # 12. Weather Conditions (Visual Ground Truth from Video)
        if file_ts:
            # Rain period on Bosch camera clock (2024-11-25), from video review.
            # Compare the extracted video timestamp, not the full Interaction_Raw_* basename.
            ts_str = file_ts.strftime("%Y_%m_%d_%H_%M_%S")
            rain_lo = "2024_11_25_01_50_01"
            rain_hi = "2024_11_25_03_40_02"

            if rain_lo <= ts_str <= rain_hi:
                merged["Weather_Precipitation"] = 1
            else:
                merged["Weather_Precipitation"] = 0

            # Edge videos: rain starts / stops mid-file (frame-level override)
            if ts_str == rain_lo and "Frame_B" in merged.columns:
                merged.loc[merged["Frame_B"] < 9283, "Weather_Precipitation"] = 0

            if ts_str == rain_hi and "Frame_B" in merged.columns:
                merged.loc[merged["Frame_B"] > 17985, "Weather_Precipitation"] = 0
        else:
            merged['Weather_Precipitation'] = np.nan

        # ========================================================
        # 13. Vehicle Classification (Sensor-Fused Heavy vs. Light)
        # Check both Bosch and FLIR types for the highest accuracy
        merged['Veh_Type_Label'] = 'unknown'
        merged['Dummy_Heavy_Vehicle'] = 0

        # Define 'Heavy' vehicles: Truck, Bus, Van, etc.
        heavy_classes = ['truck', 'bus', 'van', 'heavy vehicle', 'trailer', 'large vehicle']

        # Determine best type from either sensor
        # We use mode() to get the most frequent label across the whole interaction
        bosch_type_series = merged['Type_B_Veh'].dropna().mode() if 'Type_B_Veh' in merged.columns else pd.Series(dtype=object)
        flir_type_series = merged['Type_F_Veh'].dropna().mode() if 'Type_F_Veh' in merged.columns else pd.Series(dtype=object)

        if not bosch_type_series.empty:
            best_type = str(bosch_type_series.iloc[0]).strip().lower()
        elif not flir_type_series.empty:
            best_type = str(flir_type_series.iloc[0]).strip().lower()
        else:
            best_type = 'unknown'

        if best_type != 'unknown':
            merged['Veh_Type_Label'] = best_type
            # Flag as heavy if any keyword matches
            if any(h_class in best_type for h_class in heavy_classes):
                merged['Dummy_Heavy_Vehicle'] = 1
            else:
                merged['Dummy_Heavy_Vehicle'] = 0

        # ========================================================
        # ========================================================
        # 14. Opposing Traffic Presence (The Two-Way Threat)
        opposing_presence = 0

        if not df_veh.empty and file_ts:

            # 1. Get the direction of the primary vehicle using the ACTUAL column
            # We use mode() to ignore any brief "Stationary" glitches
            if 'Direction_B_Veh' in merged.columns and not merged['Direction_B_Veh'].dropna().empty:
                primary_dir = merged['Direction_B_Veh'].replace('Stationary', np.nan).dropna().mode()
                primary_direction = primary_dir.iloc[0] if not primary_dir.empty else "Unknown"
            else:
                primary_direction = "Unknown"

            # Get the primary vehicle ID(s) so we don't compare the car to itself
            # Force them to strings (e.g. '579736.0' -> '579736')
            primary_veh_ids = [str(int(float(x))) for x in merged['Track_ID_B_Veh'].dropna().unique()]

            ts_str = file_ts.strftime('%Y_%m_%d_%H_%M_%S')
            start_f = merged['Frame_B'].min()
            end_f = merged['Frame_B'].max()

            if primary_direction != "Unknown":
                # Find ALL individual files in the fused directory
                all_files = glob.glob(os.path.join(FUSED_TRAJ_DIR, "*.csv"))

                # Pre-filter filenames to only check vehicle files (massive speedup)
                vehicle_keywords = ['car', 'veh', 'truck', 'bus', 'van', 'motorcycle']
                veh_files = [f for f in all_files if any(kw in os.path.basename(f).lower() for kw in vehicle_keywords)]

                # Use a specific list of columns to read the CSV 100x faster
                cols_to_read = ['Video_B', 'Video', 'Frame_B', 'Frame', 'Track_ID_B', 'Track_ID', 'Direction_B', 'Direction']

                for f in veh_files:
                    try:
                        # Load only the essential columns (makes reading tiny and instant)
                        df_other = pd.read_csv(f, usecols=lambda c: c in cols_to_read, low_memory=False)

                        # 1. Check if this vehicle is from the exact same video timestamp
                        vid_col = 'Video_B' if 'Video_B' in df_other.columns else 'Video'
                        if vid_col not in df_other.columns: continue

                        # Filter to only rows matching our timestamp
                        df_other = df_other[df_other[vid_col].str.contains(ts_str, na=False)]
                        if df_other.empty: continue

                        # 2. Find the correct Frame column and filter by our interaction window
                        frame_col = 'Frame_B' if 'Frame_B' in df_other.columns else 'Frame'
                        if frame_col not in df_other.columns: continue

                        overlap = df_other[(df_other[frame_col] >= start_f) & (df_other[frame_col] <= end_f)]
                        if overlap.empty: continue

                        # 3. Check if this file is actually our primary vehicle; if so, skip it
                        id_col = 'Track_ID_B' if 'Track_ID_B' in overlap.columns else 'Track_ID'
                        if id_col in overlap.columns and not overlap[id_col].dropna().empty:
                            other_id = str(int(float(overlap[id_col].dropna().iloc[0])))
                            if other_id in primary_veh_ids:
                                continue

                        # 4. Get the mode direction of this overlapping vehicle
                        dir_col = 'Direction_B' if 'Direction_B' in overlap.columns else 'Direction'
                        if dir_col in overlap.columns:
                            other_dir_series = overlap[dir_col].replace('Stationary', np.nan).dropna().mode()
                            if not other_dir_series.empty:
                                other_direction = other_dir_series.iloc[0]

                                # If the direction text is the OPPOSITE of the primary, flag it!
                                if other_direction != primary_direction and other_direction not in ["Unknown", "Stationary"]:
                                    opposing_presence = 1
                                    break  # We found one! Stop searching
                    except Exception as e:
                        pass # Silently skip unreadable or badly formatted files

        merged['Opposing_Traffic_Presence'] = opposing_presence

        # ========================================================

        # --- 6. EXPORT RESULTS ---
        out_name = filename.replace("Interaction_Raw_", "Interaction_Metrics_")
        out_path = os.path.join(METRICS_DIR, out_name)
        merged.to_csv(out_path, index=False)

    print(f"\n🏁 All metrics calculated and saved to {METRICS_DIR}")

if __name__ == "__main__":
    calculate_metrics_from_baseline()
