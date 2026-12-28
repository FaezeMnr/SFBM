import cv2
import pandas as pd
import numpy as np
import os
import glob
import re
from src.paths import EXTERNAL_DATA_ROOT, INTERIM_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
MATCH_REPORT_PATH = INTERIM_DATA_ROOT / "matching" / "site1" / "Stitched_Match_Report.csv"
FUSED_CSV_DIR = INTERIM_DATA_ROOT / "fusion" / "site1"
BOSCH_VID_DIR = EXTERNAL_DATA_ROOT / "videos" / "site1" / "bosch"
FLIR_VID_DIR = EXTERNAL_DATA_ROOT / "videos" / "site1" / "flir"

OUTPUT_DIR = INTERIM_DATA_ROOT / "interactions" / "site1"
EVENTS_DIR = os.path.join(OUTPUT_DIR, "Events")
os.makedirs(EVENTS_DIR, exist_ok=True)

MPP = 0.075
M_TO_FT = 3.28084
INTERACTION_DIST_FT = 120.0

# --- 2. ROI DEFINITIONS & HELPERS ---
bosch_street_cam = np.array([[0, 217], [226, 226], [466, 241], [704, 262], [887, 280], [1027, 295], [1107, 307], [1202, 326], [1351, 358], [1468, 384], [1552, 403], [1642, 423], [1805, 463], [1919, 493], [1919, 947], [1787, 938], [1551, 910], [1358, 881], [1135, 836], [848, 765], [671, 715], [427, 643], [243, 575], [111, 520], [0, 467]], np.int32)
bosch_crossing_cam = np.array([[263, 583], [752, 738], [1087, 304], [742, 266]], np.int32)
flir_crossing_cam = np.array([[114, 209], [317, 286], [428, 129], [296, 99]], np.int32)
flir_street_cam = np.array([[639, 386], [570, 369], [468, 339], [317, 286], [114, 209], [81, 193], [62, 186], [0, 156], [0, 69], [110, 74], [177, 81], [296, 99], [428, 129], [470, 142], [493, 151], [571, 182], [639, 214]], np.int32)

def find_path_intersection(p1_path, p2_path):
    """Calculates the exact 2D pixel intersection of two trajectories"""
    if p1_path is None or p2_path is None: return None
    p1 = p1_path.reshape(-1, 2)
    p2 = p2_path.reshape(-1, 2)
    if len(p1) < 2 or len(p2) < 2: return None

    # 1. Exact physical crossing
    for i in range(len(p1)-1):
        for j in range(len(p2)-1):
            A, B = p1[i], p1[i+1]
            C, D = p2[j], p2[j+1]
            denom = (D[1]-C[1])*(B[0]-A[0]) - (D[0]-C[0])*(B[1]-A[1])
            if denom == 0: continue
            ua = ((D[0]-C[0])*(A[1]-C[1]) - (D[1]-C[1])*(A[0]-C[0])) / denom
            ub = ((B[0]-A[0])*(A[1]-C[1]) - (B[1]-A[1])*(A[0]-C[0])) / denom
            if 0 <= ua <= 1 and 0 <= ub <= 1:
                ix = A[0] + ua*(B[0]-A[0])
                iy = A[1] + ua*(B[1]-A[1])
                return (ix, iy, True) # True = Actual Physical Crossing!

    # 2. Accurate Extrapolation (Directional Ray Casting)
    v_window = min(45, len(p1) - 1)
    A_veh_fwd, B_veh_fwd = p1[-(v_window+1)], p1[-1]
    A_veh_bwd, B_veh_bwd = p1[0], p1[v_window]

    p_window = min(45, len(p2) - 1)
    A_ped_fwd, B_ped_fwd = p2[-(p_window+1)], p2[-1]
    A_ped_bwd, B_ped_bwd = p2[0], p2[p_window]

    def get_ray_intersect(A, B, C, D, ray_dir_A, ray_dir_B):
        denom = (D[1]-C[1])*(B[0]-A[0]) - (D[0]-C[0])*(B[1]-A[1])
        if denom == 0: return None
        ua = ((D[0]-C[0])*(A[1]-C[1]) - (D[1]-C[1])*(A[0]-C[0])) / denom
        ub = ((B[0]-A[0])*(A[1]-C[1]) - (B[1]-A[1])*(A[0]-C[0])) / denom
        valid_a = (ua >= 1.0) if ray_dir_A == 1 else (ua <= 0.0)
        valid_b = (ub >= 1.0) if ray_dir_B == 1 else (ub <= 0.0)
        if valid_a and valid_b:
            return (A[0] + ua*(B[0]-A[0]), A[1] + ua*(B[1]-A[1]))
        return None

    test_points = [
        get_ray_intersect(A_veh_fwd, B_veh_fwd, A_ped_fwd, B_ped_fwd, 1, 1),
        get_ray_intersect(A_veh_fwd, B_veh_fwd, A_ped_bwd, B_ped_bwd, 1, -1),
        get_ray_intersect(A_veh_bwd, B_veh_bwd, A_ped_fwd, B_ped_fwd, -1, 1),
        get_ray_intersect(A_veh_bwd, B_veh_bwd, A_ped_bwd, B_ped_bwd, -1, -1)
    ]

    valid_points = [pt for pt in test_points if pt is not None]
    if not valid_points: return None

    best_point = None
    min_dist = float('inf')

    for pt in valid_points:
        dist_to_v = np.min(np.sqrt((p1[:,0] - pt[0])**2 + (p1[:,1] - pt[1])**2))
        dist_to_p = np.min(np.sqrt((p2[:,0] - pt[0])**2 + (p2[:,1] - pt[1])**2))
        if (dist_to_v + dist_to_p) < min_dist:
            min_dist = dist_to_v + dist_to_p
            best_point = pt

    return (best_point[0], best_point[1], False) # False = Extrapolated Crossing

def is_within(box_small, box_large):
    if any(pd.isna(x) for x in box_small + box_large): return False
    s_x1, s_y1, s_x2, s_y2 = box_small
    l_x1, l_y1, l_x2, l_y2 = box_large
    return s_x1 >= l_x1 and s_y1 >= l_y1 and s_x2 <= l_x2 and s_y2 <= l_y2

def get_leader_by_street_edge(platoon_members):
    if len(platoon_members) <= 1:
        return platoon_members[0]

    leader = platoon_members[0]
    earliest_street_frame = float('inf')

    for p in platoon_members:
        df_p = p['df'].dropna(subset=['Frame_B', 'Fused_U_Bosch', 'Fused_V_Bosch']).sort_values('Frame_B')

        # Find the very first frame this person is physically inside the street
        entered_street = False
        for _, row in df_p.iterrows():
            px, py = row['Fused_U_Bosch'], row['Fused_V_Bosch']

            # Check if their feet are inside either the crossing polygon or the street polygon
            if cv2.pointPolygonTest(bosch_crossing_cam, (int(px), int(py)), False) >= 0 or \
               cv2.pointPolygonTest(bosch_street_cam, (int(px), int(py)), False) >= 0:

                # We found the exact moment they stepped off the curb!
                entry_frame = row['Frame_B']
                entered_street = True

                # If they entered the street earlier than anyone else checked so far, they are the leader
                if entry_frame < earliest_street_frame:
                    earliest_street_frame = entry_frame
                    leader = p
                break # Stop checking this person's trajectory once we find their entry point

        # Fallback: If they somehow completely bypassed the polygons (data glitch),
        # just check their overall starting frame.
        if not entered_street:
            fallback_frame = df_p['Frame_B'].iloc[0]
            if fallback_frame < earliest_street_frame:
                earliest_street_frame = fallback_frame
                leader = p

    return leader

def stitch_tracks_using_report(track_list, match_report, video_name):
    ts_match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', video_name)
    if not ts_match: return track_list
    timestamp = ts_match.group(1)

    vid_report = match_report[match_report['Video'].str.contains(timestamp, na=False)]
    if vid_report.empty: return track_list

    def parse_chain(chain_str):
        if pd.isna(chain_str) or chain_str == 'No Match': return set()
        return set([int(float(x.strip())) for x in str(chain_str).split('->')])

    b_groups, f_groups = [], []
    for _, row in vid_report.iterrows():
        b_set = parse_chain(row['Bosch_IDs'])
        if b_set:
            b_int = [g for g in b_groups if not g.isdisjoint(b_set)]
            if b_int:
                b_groups = [g for g in b_groups if g not in b_int]
                b_groups.append(set().union(b_set, *b_int))
            else: b_groups.append(b_set)

        f_set = parse_chain(row['FLIR_IDs'])
        if f_set:
            f_int = [g for g in f_groups if not g.isdisjoint(f_set)]
            if f_int:
                f_groups = [g for g in f_groups if g not in f_int]
                f_groups.append(set().union(f_set, *f_int))
            else: f_groups.append(f_set)

    b_id_map, f_id_map = {}, {}
    for group in b_groups:
        sorted_group = sorted(list(group))
        master_id_str = "+".join([f"B_{g}" for g in sorted_group])
        for b in sorted_group: b_id_map[f"B_{b}"] = master_id_str

    for group in f_groups:
        sorted_group = sorted(list(group))
        master_id_str = "+".join([f"F_{g}" for g in sorted_group])
        for f in sorted_group: f_id_map[f"F_{f}"] = master_id_str

    grouped_tracks = {}
    for track in track_list:
        orig_id = track['b_id']
        master_id = orig_id
        if orig_id in b_id_map: master_id = b_id_map[orig_id]
        elif orig_id in f_id_map: master_id = f_id_map[orig_id]

        if master_id not in grouped_tracks:
            new_track = track.copy()
            new_track['b_id'] = master_id
            grouped_tracks[master_id] = new_track
        else:
            ex_track = grouped_tracks[master_id]
            combined_df = pd.concat([ex_track['df'], track['df']])
            combined_df = combined_df.drop_duplicates(subset=['Frame_B']).sort_values('Time_abs')
            ex_track['df'] = combined_df

    stitched_list = list(grouped_tracks.values())
    stitched_list.sort(key=lambda x: x['df']['Time_abs'].min() if 'Time_abs' in x['df'].columns and not x['df']['Time_abs'].dropna().empty else float('inf'))
    return stitched_list

def auto_stitch_remaining_gaps(track_list, obj_type):
    stitched = []
    for track in track_list:
        df_curr = track['df'].dropna(subset=['Time_abs', 'Fused_X', 'Fused_Y']).sort_values('Time_abs')
        if df_curr.empty: continue

        c_start_t = df_curr['Time_abs'].iloc[0]
        c_start_x, c_start_y = df_curr['Fused_X'].iloc[0], df_curr['Fused_Y'].iloc[0]

        merged = False
        for ex_track in stitched:
            df_ex = ex_track['df']
            e_end_t = df_ex['Time_abs'].iloc[-1]
            e_end_x, e_end_y = df_ex['Fused_X'].iloc[-1], df_ex['Fused_Y'].iloc[-1]

            time_gap = c_start_t - e_end_t
            if 0.0 <= time_gap <= 1.5:
                dist_ft = np.sqrt((c_start_x - e_end_x)**2 + (c_start_y - e_end_y)**2) * M_TO_FT
                max_dist = max(25.0, time_gap * 45.0) if obj_type == 'veh' else max(10.0, time_gap * 10.0)

                if dist_ft < max_dist:

                    # --- DIRECTIONAL CONSISTENCY CHECK ---
                    if len(df_ex) >= 5 and len(df_curr) >= 5:
                        ex_start_y = df_ex['Fused_Y'].head(5).median()
                        ex_last_y = df_ex['Fused_Y'].tail(5).median()
                        curr_first_y = df_curr['Fused_Y'].head(5).median()
                        curr_end_y = df_curr['Fused_Y'].tail(5).median()

                        ex_dy = ex_last_y - ex_start_y
                        curr_dy = curr_end_y - curr_first_y

                        if abs(ex_dy) > 1.0 and abs(curr_dy) > 1.0:
                            ex_is_down = (ex_dy > 0)
                            curr_is_down = (curr_dy > 0)
                            if ex_is_down != curr_is_down:
                                continue # Abort stitch! Tracks are going opposite directions
                    # -------------------------------------

                    combined_df = pd.concat([df_ex, df_curr])
                    combined_df = combined_df.drop_duplicates(subset=['Frame_B']).sort_values('Time_abs')
                    ex_track['df'] = combined_df
                    ex_track['b_id'] = f"{ex_track['b_id']}+{track['b_id']}"
                    merged = True
                    break
        if not merged: stitched.append(track)
    return stitched

def create_platoon_clip(platoon_members, interacting_vehs, b_path, f_path, out_path):
    # 1. Check which videos actually exist
    has_b = b_path and os.path.exists(b_path)
    has_f = f_path and os.path.exists(f_path)

    # Only skip if BOTH videos are entirely missing
    if not has_b and not has_f:
        print("    ⚠️ Missing BOTH Bosch and FLIR videos, skipping clip generation.")
        return

    # Safely initialize captures only if the file exists
    cap_b = cv2.VideoCapture(b_path) if has_b else None
    cap_f = cv2.VideoCapture(f_path) if has_f else None

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (1600, 450))

    # Safely get dimensions (with fallbacks if camera is missing so math doesn't break)
    w_b = cap_b.get(cv2.CAP_PROP_FRAME_WIDTH) if cap_b else 1920
    h_b = cap_b.get(cv2.CAP_PROP_FRAME_HEIGHT) if cap_b else 1080
    if w_b == 0 or h_b == 0: w_b, h_b = 1920, 1080

    w_f = cap_f.get(cv2.CAP_PROP_FRAME_WIDTH) if cap_f else 640
    h_f = cap_f.get(cv2.CAP_PROP_FRAME_HEIGHT) if cap_f else 512
    if w_f == 0 or h_f == 0: w_f, h_f = 640, 512

    sx_b, sy_b = 800 / w_b, 450 / h_b
    sx_f, sy_f = 800 / w_f, 450 / h_f

    def get_scaled_traj(df, u_col, v_col, sx, sy):
        valid = df[[u_col, v_col]].dropna()
        if valid.empty: return None
        pts = valid.values.astype(np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        return pts.astype(np.int32).reshape((-1, 1, 2))

    leader_df = platoon_members[0]['df']

    min_frames = [p['df']['Frame_B'].min() for p in platoon_members if not p['df'].empty]
    max_frames = [p['df']['Frame_B'].max() for p in platoon_members if not p['df'].empty]

    start_frame = int(min(min_frames) - 30) if min_frames else 0
    end_frame = int(max(max_frames) + 30) if max_frames else 100

    if interacting_vehs:
        for v_info in interacting_vehs:
            v_min = int(v_info['df']['Frame_B'].min())
            v_max = int(v_info['df']['Frame_B'].max())
            if start_frame - v_min < 60: start_frame = min(start_frame, v_min)
            if v_max - end_frame < 60: end_frame = max(end_frame, v_max)

    start_frame = max(0, start_frame)

    veh_trajectories_b, veh_trajectories_f = [], []
    for v_info in interacting_vehs:
        tb = get_scaled_traj(v_info['df'], 'Fused_U_Bosch', 'Fused_V_Bosch', sx_b, sy_b)
        tf = get_scaled_traj(v_info['df'], 'Fused_U_FLIR', 'Fused_V_FLIR', sx_f, sy_f)
        if tb is not None: veh_trajectories_b.append(tb)
        if tf is not None: veh_trajectories_f.append(tf)

    # --- PRE-CALCULATE CONFLICT POINTS ---
    conflict_pts_b, conflict_pts_f = [], []
    for tb in veh_trajectories_b:
        for ped in platoon_members:
            t_b = get_scaled_traj(ped['df'], 'Fused_U_Bosch', 'Fused_V_Bosch', sx_b, sy_b)
            if t_b is not None:
                intersect = find_path_intersection(tb, t_b)
                if intersect:
                    ix, iy, is_exact = intersect

                    # IF THEY PHYSICALLY CROSSED, ALWAYS DRAW THE STAR
                    if is_exact:
                        conflict_pts_b.append((int(ix), int(iy)))
                    else:
                        # IF WE HAD TO EXTRAPOLATE, CHECK THE POLYGON
                        orig_x, orig_y = ix / sx_b, iy / sy_b
                        in_cross = cv2.pointPolygonTest(bosch_crossing_cam, (orig_x, orig_y), False) >= 0
                        in_street = cv2.pointPolygonTest(bosch_street_cam, (orig_x, orig_y), False) >= 0
                        if in_cross or in_street:
                            conflict_pts_b.append((int(ix), int(iy)))

    for tf in veh_trajectories_f:
        for ped in platoon_members:
            t_f = get_scaled_traj(ped['df'], 'Fused_U_FLIR', 'Fused_V_FLIR', sx_f, sy_f)
            if t_f is not None:
                intersect = find_path_intersection(tf, t_f)
                if intersect:
                    ix, iy, is_exact = intersect
                    if is_exact:
                        conflict_pts_f.append((int(ix), int(iy)))
                    else:
                        orig_x, orig_y = ix / sx_f, iy / sy_f
                        in_cross = cv2.pointPolygonTest(flir_crossing_cam, (orig_x, orig_y), False) >= 0
                        in_street = cv2.pointPolygonTest(flir_street_cam, (orig_x, orig_y), False) >= 0
                        if in_cross or in_street:
                            conflict_pts_f.append((int(ix), int(iy)))
    # ------------------------------------------
    # ------------------------------------------

    # --- DETERMINE VEHICLE DIRECTION FOR STOP LINES ---
    is_rtl = True
    if interacting_vehs:
        v_df_check = interacting_vehs[0]['df'].dropna(subset=['Fused_X'])
        if not v_df_check.empty:
            is_rtl = v_df_check['Fused_X'].iloc[0] > v_df_check['Fused_X'].iloc[-1]

    def scale_pt(pt, sx, sy): return (int(pt[0] * sx), int(pt[1] * sy))
    b_rtl_line = (scale_pt((1272, 341), sx_b, sy_b), scale_pt((1234, 490), sx_b, sy_b))
    b_ltr_line = (scale_pt((388, 362), sx_b, sy_b), scale_pt((129, 527), sx_b, sy_b))
    f_rtl_line = (scale_pt((493, 151), sx_f, sy_f), scale_pt((483, 205), sx_f, sy_f))
    f_ltr_line = (scale_pt((62, 186), sx_f, sy_f), scale_pt((161, 124), sx_f, sy_f))
    # -------------------------------------------------------

    sync_offset = 0
    leader_valid_sync = leader_df.dropna(subset=['Frame_B', 'Frame_F'])
    if not leader_valid_sync.empty:
        sync_offset = int(leader_valid_sync.iloc[0]['Frame_F'] - leader_valid_sync.iloc[0]['Frame_B'])

    for current_f in range(start_frame, end_frame + 1):

        # Safely read Bosch frame
        if cap_b:
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_f - 1))
            ret_b, fb = cap_b.read()
        else:
            ret_b, fb = False, None

        # Safely read FLIR frame
        if cap_f:
            cap_f.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_f + sync_offset - 1))
            ret_f, ff = cap_f.read()
        else:
            ret_f, ff = False, None

        # Create black backgrounds if the camera is missing or the frame failed to read
        fb_resized = cv2.resize(fb, (800, 450)) if ret_b else np.zeros((450, 800, 3), dtype=np.uint8)
        ff_resized = cv2.resize(ff, (800, 450)) if ret_f else np.zeros((450, 800, 3), dtype=np.uint8)

        # Write Warning Text on the missing video
        if not has_b: cv2.putText(fb_resized, "BOSCH VIDEO MISSING", (220, 225), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if not has_f: cv2.putText(ff_resized, "FLIR VIDEO MISSING", (240, 225), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # --- DRAW STOP LINES ---
        if is_rtl:
            cv2.line(fb_resized, b_rtl_line[0], b_rtl_line[1], (0, 255, 0), 4) # Active (Green)
            cv2.line(fb_resized, b_ltr_line[0], b_ltr_line[1], (0, 0, 255), 1) # Inactive (Red)
            cv2.line(ff_resized, f_rtl_line[0], f_rtl_line[1], (0, 255, 0), 4)
            cv2.line(ff_resized, f_ltr_line[0], f_ltr_line[1], (0, 0, 255), 1)
        else:
            cv2.line(fb_resized, b_ltr_line[0], b_ltr_line[1], (0, 255, 0), 4) # Active (Green)
            cv2.line(fb_resized, b_rtl_line[0], b_rtl_line[1], (0, 0, 255), 1) # Inactive (Red)
            cv2.line(ff_resized, f_ltr_line[0], f_ltr_line[1], (0, 255, 0), 4)
            cv2.line(ff_resized, f_rtl_line[0], f_rtl_line[1], (0, 0, 255), 1)
        # -----------------------

        # Draw Trajectories
        for tb in veh_trajectories_b: cv2.polylines(fb_resized, [tb], False, (0, 165, 255), 2)
        for tf in veh_trajectories_f: cv2.polylines(ff_resized, [tf], False, (0, 165, 255), 2)

        # --- DRAW CONFLICT POINT STARS ---
        for pt in conflict_pts_b:
            cv2.drawMarker(fb_resized, pt, (0, 0, 255), markerType=cv2.MARKER_STAR, markerSize=20, thickness=2)
        for pt in conflict_pts_f:
            cv2.drawMarker(ff_resized, pt, (0, 0, 255), markerType=cv2.MARKER_STAR, markerSize=15, thickness=2)
        # ---------------------------------

        active_vehs_this_frame = []
        for v_info in interacting_vehs:
            v_match = v_info['df'][v_info['df']['Frame_B'] == current_f]
            if not v_match.empty:
                vr = v_match.iloc[0]
                active_vehs_this_frame.append((v_info['veh_id'], vr))
                if pd.notna(vr.get('Fused_U_Bosch')): cv2.circle(fb_resized, (int(vr['Fused_U_Bosch']*sx_b), int(vr['Fused_V_Bosch']*sy_b)), 6, (0,0,255), -1)
                if pd.notna(vr.get('Fused_U_FLIR')): cv2.circle(ff_resized, (int(vr['Fused_U_FLIR']*sx_f), int(vr['Fused_V_FLIR']*sy_f)), 6, (0,0,255), -1)

        for i, ped in enumerate(platoon_members):
            color = (0, 255, 255) if i == 0 else (0, 140, 255)
            thickness = 3 if i == 0 else 1
            label = "LEADER" if i == 0 else "FOLLOWER"

            t_b = get_scaled_traj(ped['df'], 'Fused_U_Bosch', 'Fused_V_Bosch', sx_b, sy_b)
            t_f = get_scaled_traj(ped['df'], 'Fused_U_FLIR', 'Fused_V_FLIR', sx_f, sy_f)
            if t_b is not None: cv2.polylines(fb_resized, [t_b], False, color, thickness)
            if t_f is not None: cv2.polylines(ff_resized, [t_f], False, color, thickness)

            p_match = ped['df'][ped['df']['Frame_B'] == current_f]
            if not p_match.empty:
                pr = p_match.iloc[0]
                if pd.notna(pr.get('Fused_U_Bosch')):
                    p_pt_b = (int(pr['Fused_U_Bosch']*sx_b), int(pr['Fused_V_Bosch']*sy_b))
                    cv2.circle(fb_resized, p_pt_b, 6, color, -1)
                    cv2.putText(fb_resized, f"{label} {ped['b_id']}", (p_pt_b[0], p_pt_b[1]-10), 0, 0.5, color, 2)

                    if i == 0:
                        for veh_id, vr in active_vehs_this_frame:
                            if pd.notna(vr.get('Fused_X')) and pd.notna(pr.get('Fused_X')):
                                dist_ft = np.sqrt((vr['Fused_X'] - pr['Fused_X'])**2 + (vr['Fused_Y'] - pr['Fused_Y'])**2) * M_TO_FT
                                if dist_ft < INTERACTION_DIST_FT:
                                    v_pt_b = (int(vr['Fused_U_Bosch']*sx_b), int(vr['Fused_V_Bosch']*sy_b))
                                    cv2.arrowedLine(fb_resized, v_pt_b, p_pt_b, (0, 215, 255), 3, tipLength=0.08)
                                    mid = ((v_pt_b[0]+p_pt_b[0])//2, (v_pt_b[1]+p_pt_b[1])//2 - 10)
                                    cv2.putText(fb_resized, f"V{veh_id}: {dist_ft:.1f}ft", mid, 0, 0.6, (0, 215, 255), 2)

                if pd.notna(pr.get('Fused_U_FLIR')):
                    p_pt_f = (int(pr['Fused_U_FLIR']*sx_f), int(pr['Fused_V_FLIR']*sy_f))
                    cv2.circle(ff_resized, p_pt_f, 6, color, -1)
                    if i == 0:
                        for veh_id, vr in active_vehs_this_frame:
                            if pd.notna(vr.get('Fused_U_FLIR')):
                                dist_ft = np.sqrt((vr['Fused_X'] - pr['Fused_X'])**2 + (vr['Fused_Y'] - pr['Fused_Y'])**2) * M_TO_FT
                                if dist_ft < INTERACTION_DIST_FT:
                                    v_pt_f = (int(vr['Fused_U_FLIR']*sx_f), int(vr['Fused_V_FLIR']*sy_f))
                                    cv2.arrowedLine(ff_resized, v_pt_f, p_pt_f, (0, 215, 255), 3, tipLength=0.08)

        if interacting_vehs:
            veh_ids = ", ".join([str(v['veh_id']) for v in interacting_vehs])
            cv2.putText(fb_resized, f"PLATOON INTERACTING WITH VEHICLES: {veh_ids}", (20, 30), 0, 0.7, (0, 255, 0), 2)

        writer.write(np.hstack((fb_resized, ff_resized)))

    if cap_b: cap_b.release()
    if cap_f: cap_f.release()
    writer.release()

def extract_baseline_interactions():
    if not os.path.exists(MATCH_REPORT_PATH):
        print(f"Error: Match report not found at {MATCH_REPORT_PATH}")
        return

    match_report = pd.read_csv(MATCH_REPORT_PATH)
    csv_files = glob.glob(os.path.join(FUSED_CSV_DIR, "*.csv"))

    ped_dict_dedup, veh_dict_dedup = {}, {}
    for file in csv_files:
        try:
            df = pd.read_csv(file, low_memory=False)
            if df.empty: continue

            if 'Fused_X' not in df.columns:
                if 'BEV_X_B' in df.columns: df['Fused_X'] = df['BEV_X_B']; df['Fused_Y'] = df['BEV_Y_B']
                elif 'BEV_X_F' in df.columns: df['Fused_X'] = df['BEV_X_F']; df['Fused_Y'] = df['BEV_Y_F']
            if 'Fused_U_Bosch' not in df.columns:
                if 'Foot_X_B' in df.columns: df['Fused_U_Bosch'] = df['Foot_X_B']; df['Fused_V_Bosch'] = df['Foot_Y_B']
                elif 'X_BottomLeft_B' in df.columns: df['Fused_U_Bosch'] = df['X_BottomLeft_B']; df['Fused_V_Bosch'] = df['Y_BottomRight_B']
            if 'Fused_U_FLIR' not in df.columns:
                if 'Foot_X_F' in df.columns: df['Fused_U_FLIR'] = df['Foot_X_F']; df['Fused_V_FLIR'] = df['Foot_Y_F']
                elif 'X_BottomLeft_F' in df.columns: df['Fused_U_FLIR'] = df['X_BottomLeft_F']; df['Fused_V_FLIR'] = df['Y_BottomRight_F']

            video_b = str(df['Video_B'].dropna().iloc[0]) if 'Video_B' in df.columns and not df['Video_B'].dropna().empty else None
            video_f = str(df['Video_F'].dropna().iloc[0]) if 'Video_F' in df.columns and not df['Video_F'].dropna().empty else None

            if not video_b: continue

            obj_type = "Unknown"
            if 'Type_B' in df.columns and not df['Type_B'].dropna().empty: obj_type = str(df['Type_B'].dropna().iloc[0]).lower()
            elif 'Type_F' in df.columns and not df['Type_F'].dropna().empty: obj_type = str(df['Type_F'].dropna().iloc[0]).lower()

            b_id = f"Unk_{os.path.basename(file)}"
            if 'Track_ID_B' in df.columns and not df['Track_ID_B'].dropna().empty: b_id = f"B_{int(df['Track_ID_B'].dropna().iloc[0])}"
            elif 'Track_ID_F' in df.columns and not df['Track_ID_F'].dropna().empty: b_id = f"F_{int(df['Track_ID_F'].dropna().iloc[0])}"

            record = {'file': file, 'df': df, 'type': obj_type, 'video_b': video_b, 'video_f': video_f, 'b_id': b_id}

            if obj_type in ['pedestrian', 'person']: ped_dict_dedup[b_id] = record
            elif obj_type in ['car', 'van', 'truck', 'bus', 'motorcycle']: veh_dict_dedup[b_id] = record
        except Exception: pass

    pedestrians = list(ped_dict_dedup.values())
    vehicles = list(veh_dict_dedup.values())

    unique_videos = set([p['video_b'] for p in pedestrians])

    for vid_b_name in unique_videos:
        print(f"\nProcessing Video Chunk: {vid_b_name}")
        vid_peds = [p for p in pedestrians if p['video_b'] == vid_b_name]
        vid_vehs = [v for v in vehicles if v['video_b'] == vid_b_name]

        vid_f_name = None
        for p in vid_peds:
            if p['video_f']:
                vid_f_name = p['video_f']
                break

        vid_peds = stitch_tracks_using_report(vid_peds, match_report, vid_b_name)
        vid_vehs = stitch_tracks_using_report(vid_vehs, match_report, vid_b_name)
        vid_peds = auto_stitch_remaining_gaps(vid_peds, 'ped')
        vid_vehs = auto_stitch_remaining_gaps(vid_vehs, 'veh')

        ts_match = re.search(r'(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})', vid_b_name)
        timestamp = ts_match.group(1) if ts_match else "UNKNOWN_TIME"

        b_vid_file = None
        f_vid_file = None

        b_search_term = re.sub(r"^(detection_|data_|fused1111_)", "", vid_b_name)
        b_search_path = glob.glob(os.path.join(BOSCH_VID_DIR, f"*{b_search_term}*"))
        if b_search_path:
            b_vid_file = b_search_path[0]

        if vid_f_name:
            f_search_term = re.sub(r"^(detection_|data_|fused1111_|flir_overlay_)", "", vid_f_name)
            f_search_path = glob.glob(os.path.join(FLIR_VID_DIR, f"*{f_search_term}*"))
            if f_search_path:
                f_vid_file = f_search_path[0]

        # GLOBAL DRIVER/PASSENGER FILTER (STEP 0)
        real_peds = []
        for ped in vid_peds:
            ped_df = ped['df'].copy()
            if ped_df.empty:
                real_peds.append(ped)
                continue

            valid_idx = []
            for idx, prow in ped_df.iterrows():
                frame = prow.get('Frame_B')
                px1, py1 = prow.get('X_TopLeft_B'), prow.get('Y_TopLeft_B')
                px2, py2 = prow.get('X_BottomRight_B'), prow.get('Y_BottomRight_B')
                p_box = (px1, py1, px2, py2)

                is_driver = False
                if pd.notna(px1):
                    for veh in vid_vehs:
                        v_df = veh['df']
                        vrow = v_df[v_df['Frame_B'] == frame]
                        if not vrow.empty:
                            vrow = vrow.iloc[0]
                            v_box = (vrow.get('X_TopLeft_B'), vrow.get('Y_TopLeft_B'), vrow.get('X_BottomRight_B'), vrow.get('Y_BottomRight_B'))
                            if is_within(p_box, v_box):
                                is_driver = True
                                break
                if not is_driver:
                    valid_idx.append(idx)

            ped['df'] = ped_df.loc[valid_idx]
            if not ped['df'].empty:
                real_peds.append(ped)

        vid_peds = real_peds

        # STEP A: Identify valid pedestrians in the zone
        valid_crossing_peds = []
        for ped in vid_peds:
            ped_df = ped['df'].dropna(subset=['Frame_B', 'Fused_X', 'Fused_Y'])
            if len(ped_df) < 10: continue

            in_zone = False
            for _, row in ped_df.iterrows():
                px, py = row.get('Fused_U_Bosch'), row.get('Fused_V_Bosch')
                if pd.notna(px) and pd.notna(py) and (cv2.pointPolygonTest(bosch_crossing_cam, (int(px), int(py)), False) >= 0 or cv2.pointPolygonTest(bosch_street_cam, (int(px), int(py)), False) >= 0):
                    in_zone = True; break

            if in_zone: valid_crossing_peds.append(ped)

        # STEP B: Platoon Formation (Revised Graph + Curb Approach Check)
        platoons = []

        # 1. Pre-compute trajectory stats and ENTRY FRAMES
        ped_stats = {}
        for ped in valid_crossing_peds:
            df = ped['df'].dropna(subset=['Frame_B', 'Fused_U_Bosch', 'Fused_V_Bosch', 'Fused_X', 'Fused_Y'])
            if len(df) < 10: continue

            # --- FIND THE EXACT FRAME THEY ENTER THE CROSSING/STREET ---
            entry_frame = df['Frame_B'].min()
            for _, row in df.iterrows():
                px, py = row.get('Fused_U_Bosch'), row.get('Fused_V_Bosch')
                if cv2.pointPolygonTest(bosch_crossing_cam, (int(px), int(py)), False) >= 0 or \
                   cv2.pointPolygonTest(bosch_street_cam, (int(px), int(py)), False) >= 0:
                    entry_frame = row['Frame_B']
                    break

            # --- CALCULATE PURE DIRECTIONAL UNIT VECTOR ---
            start_x, start_y = df['Fused_X'].head(5).median(), df['Fused_Y'].head(5).median()
            end_x, end_y = df['Fused_X'].tail(5).median(), df['Fused_Y'].tail(5).median()

            vec_x, vec_y = end_x - start_x, end_y - start_y
            norm = np.sqrt(vec_x**2 + vec_y**2)
            if norm > 0:
                vec_x, vec_y = vec_x / norm, vec_y / norm
            else:
                vec_x, vec_y = 0, 0

            ped_stats[ped['b_id']] = {
                'ped': ped,
                'df': df,
                'vec_x': vec_x,
                'vec_y': vec_y,
                'entry_frame': entry_frame,
                'min_frame': df['Frame_B'].min(),
                'max_frame': df['Frame_B'].max()
            }

        valid_ids = list(ped_stats.keys())

        # 2. Build Adjacency List (Strict Platoon Logic)
        adjacency = {pid: set() for pid in valid_ids}

        for i in range(len(valid_ids)):
            for j in range(i + 1, len(valid_ids)):
                id1, id2 = valid_ids[i], valid_ids[j]
                p1, p2 = ped_stats[id1], ped_stats[id2]

                # Rule 1: Temporal Overlap (Must exist at the same time)
                if p1['max_frame'] < p2['min_frame'] or p2['max_frame'] < p1['min_frame']:
                    continue

                # Rule 2: TIME OF ENTRY CHECK
                # They must step into the street within 4 seconds (120 frames) of each other.
                if abs(p1['entry_frame'] - p2['entry_frame']) > 120:
                    continue

                # Rule 3: PARALLEL VECTOR CHECK (Anti-Crossing-Paths Rule)
                # The dot product of two unit vectors is the cosine of the angle between them.
                # 0.866 is ~30 degrees. If it's less than this, they are walking in different directions!
                dot_product = (p1['vec_x'] * p2['vec_x']) + (p1['vec_y'] * p2['vec_y'])
                if dot_product < 0.85:
                    continue

                # Rule 4: CURB COHESION CHECK (Were they standing together when crossing started?)
                overlap = pd.merge(p1['df'], p2['df'], on='Frame_B', suffixes=('_1', '_2'))
                if overlap.empty: continue

                overlap['Real_Dist_ft'] = np.sqrt((overlap['Fused_X_1'] - overlap['Fused_X_2'])**2 +
                                                  (overlap['Fused_Y_1'] - overlap['Fused_Y_2'])**2) * M_TO_FT

                # Find the exact moment the FIRST person of the two stepped into the street
                first_entry_frame = min(p1['entry_frame'], p2['entry_frame'])

                # Look at a tight 1.5-second window around that exact moment
                curb_window = overlap[abs(overlap['Frame_B'] - first_entry_frame) <= 45]

                if curb_window.empty:
                    continue

                # If their minimum distance during the curb step-off was greater than 15 feet, they aren't a group
                if curb_window['Real_Dist_ft'].min() > 15.0:
                    continue

                # Rule 5: CROSSING COHESION (Did they stay together?)
                # During the entire time they were both on camera, their median distance shouldn't exceed 25 feet
                if overlap['Real_Dist_ft'].median() > 25.0:
                    continue

                # If they passed ALL strict checks, they are definitively a platoon!
                adjacency[id1].add(id2)
                adjacency[id2].add(id1)

        # 3. Find Connected Components (Chain grouping)
        processed = set()
        for pid in valid_ids:
            if pid not in processed:
                group_ids = []
                queue = [pid]
                while queue:
                    curr = queue.pop(0)
                    if curr not in processed:
                        processed.add(curr)
                        group_ids.append(curr)
                        queue.extend(list(adjacency[curr] - processed))

                if len(group_ids) > 0:
                    current_platoon = [ped_stats[g_id]['ped'] for g_id in group_ids]

                    # Determine the leader physically closest to the street edge
                    leader_ped = get_leader_by_street_edge(current_platoon)
                    current_platoon.remove(leader_ped)
                    current_platoon.insert(0, leader_ped)
                    platoons.append(current_platoon)

        # STEP C: Interaction Check
        for platoon in platoons:
            leader = platoon[0]
            interacting_vehs = []

            for veh in vid_vehs:
                veh_df = veh['df'].dropna(subset=['Frame_B', 'Fused_X', 'Fused_Y']).sort_values('Frame_B')
                if len(veh_df) < 10: continue

                interaction_found = False
                for ped in platoon:
                    if interaction_found: break

                    ped_df = ped['df'].dropna(subset=['Frame_B', 'Fused_X', 'Fused_Y'])
                    merged = pd.merge(veh_df, ped_df, on='Frame_B', suffixes=('_Veh', '_Ped'), how='inner')
                    if merged.empty: continue

                    for _, row in merged.iterrows():
                        current_frame = row['Frame_B']

                        past_veh = veh_df[veh_df['Frame_B'] <= current_frame]
                        if len(past_veh) > 10:
                            v_start = past_veh.iloc[0]
                            v_end = past_veh.iloc[-1]
                            v_dir = np.array([v_end['Fused_X'] - v_start['Fused_X'], v_end['Fused_Y'] - v_start['Fused_Y']])
                            norm = np.linalg.norm(v_dir)
                            if norm > 0:
                                v_dir = v_dir / norm
                            else:
                                continue
                        else:
                            continue

                        px, py = row.get('Fused_U_Bosch_Ped'), row.get('Fused_V_Bosch_Ped')
                        in_zone = False
                        if pd.notna(px) and pd.notna(py):
                            if cv2.pointPolygonTest(bosch_crossing_cam, (int(px), int(py)), False) >= 0 or cv2.pointPolygonTest(bosch_street_cam, (int(px), int(py)), False) >= 0:
                                in_zone = True

                        if not in_zone: continue
                        if pd.isna(row.get('Fused_X_Ped')) or pd.isna(row.get('Fused_X_Veh')): continue

                        dist = np.sqrt((row['Fused_X_Ped'] - row['Fused_X_Veh'])**2 + (row['Fused_Y_Ped'] - row['Fused_Y_Veh'])**2) * M_TO_FT
                        if dist < INTERACTION_DIST_FT:
                            interaction_found = True
                            break

                if interaction_found:
                    interacting_vehs.append({'veh_id': veh['b_id'], 'df': veh_df})

            # STEP D: Output Generation
            if interacting_vehs:
                total_group_size = len(platoon)
                fol_str = f"_Plus{total_group_size - 1}Peds" if total_group_size > 1 else ""

                # NEW: Grab only the primary ID if the track was stitched together
                short_leader_id = str(leader['b_id']).split('+')[0]

                for v_info in interacting_vehs:
                    # NEW: Grab only the primary ID for the vehicle as well
                    short_veh_id = str(v_info['veh_id']).split('+')[0]

                    all_ped_merged = []

                    for i, ped in enumerate(platoon):
                        merged = pd.merge(v_info['df'], ped['df'], on='Frame_B', suffixes=('_Veh', '_Ped'), how='outer')
                        if merged.empty: continue

                        merged['Platoon_Role'] = 'Leader' if i == 0 else 'Follower'
                        merged['Pedestrian_ID'] = ped['b_id'] # Keep full ID in the CSV data

                        # Keep the raw count just in case you ever want to see the exact number
                        merged['Ped_Group_Size'] = total_group_size

                        # NEW: Create the Dummy Variable (1 if Group, 0 if Solo)
                        merged['Dummy_Ped_Group'] = 1 if total_group_size > 1 else 0

                        all_ped_merged.append(merged)

                    if all_ped_merged:
                        final_csv_df = pd.concat(all_ped_merged, ignore_index=True)
                        final_csv_df = final_csv_df.sort_values(by=['Frame_B', 'Platoon_Role'], ascending=[True, False])

                        # UPDATED: Use the short_leader_id and short_veh_id
                        csv_name = f"Interaction_Raw_{timestamp}_Leader{short_leader_id}{fol_str}_Veh{short_veh_id}.csv"
                        final_csv_df.to_csv(os.path.join(EVENTS_DIR, csv_name), index=False)
                        print(f"✅ Saved CSV: {csv_name}")

                # UPDATED: Use the short_leader_id
                vid_name = f"Interaction_Event_{timestamp}_Leader{short_leader_id}{fol_str}.mp4"
                create_platoon_clip(platoon, interacting_vehs, b_vid_file, f_vid_file, os.path.join(EVENTS_DIR, vid_name))
                print(f"🎬 Saved Video: {vid_name}")

    print("\n🏁 All baseline interaction events successfully extracted!")

if __name__ == "__main__":
    extract_baseline_interactions()
