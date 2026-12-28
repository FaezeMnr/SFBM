import pandas as pd
import glob
import os
import numpy as np
from src.paths import INTERIM_DATA_ROOT, PROCESSED_DATA_ROOT

# --- 1. DEFINE BOTH DIRECTORIES HERE ---
METRICS_DIRS = [
    INTERIM_DATA_ROOT / "metrics" / "site1",
    INTERIM_DATA_ROOT / "metrics" / "site2",
]

def create_event_master_csv():
    print("Finding all individual metric files across all sites...")

    # --- 2. GATHER FILES FROM ALL DIRECTORIES ---
    all_files = []
    for directory in METRICS_DIRS:
        files_in_dir = glob.glob(os.path.join(directory, "Interaction_Metrics_*.csv"))
        all_files.extend(files_in_dir)

    if not all_files:
        print("No files found!")
        return

    master_records = []

    print(f"Aggregating {len(all_files)} total events...")
    for f in all_files:
        df = pd.read_csv(f, low_memory=False)
        if df.empty: continue

        # --- THE FIX: SMART VALUE EXTRACTOR ---
        def get_valid_value(col_name):
            if col_name in df.columns:
                valid_data = df[col_name].dropna()
                if not valid_data.empty:
                    return valid_data.iloc[0]
            return np.nan
        # --------------------------------------

        # SAFE ID EXTRACTION
        b_veh_id = get_valid_value('Track_ID_B_Veh')
        f_veh_id = get_valid_value('Track_ID_F_Veh')
        final_veh_id = b_veh_id if pd.notna(b_veh_id) else f_veh_id

        b_vid_name = get_valid_value('Video_B_Veh')
        f_vid_name = get_valid_value('Video_F_Veh')
        final_vid_name = b_vid_name if pd.notna(b_vid_name) else f_vid_name

        # 1. Base the record on the CONSTANTS
        event = {
            'Video': final_vid_name,
            'Veh_ID': final_veh_id,
            'Ped_ID': get_valid_value('Pedestrian_ID'),
            'Platoon_Role': get_valid_value('Platoon_Role') or "Unknown",
            'Dummy_Ped_Group': get_valid_value('Dummy_Ped_Group'),

            # Context & Environment
            'Site_ID': get_valid_value('Site_ID'),
            'Event_Time_Actual': get_valid_value('Event_Time_Actual'),
            'Dummy_Morning_Peak': get_valid_value('Dummy_Morning_Peak'),
            'Dummy_Midday': get_valid_value('Dummy_Midday'),
            'Dummy_PM_Peak': get_valid_value('Dummy_PM_Peak'),
            'Dummy_Night': get_valid_value('Dummy_Night'),
            'Weather_Precipitation': get_valid_value('Weather_Precipitation'),
            'Opposing_Traffic_Presence': get_valid_value('Opposing_Traffic_Presence'),

            # Pre-Calculated Vehicle Behaviors
            'Veh_Type_Label': get_valid_value('Veh_Type_Label'),
            'Dummy_Heavy_Vehicle': get_valid_value('Dummy_Heavy_Vehicle'),
            'Veh_Did_Yield_To_Ped': get_valid_value('Veh_Did_Yield_To_Ped'),
            'Veh_Compliance_Min_Speed_fps': get_valid_value('Veh_Compliance_Min_Speed_fps'),
            'Veh_Did_Stop_At_Line': get_valid_value('Veh_Did_Stop_At_Line'),
            'Veh_Dist_to_Stop_Line_ft': get_valid_value('Veh_Dist_to_Stop_Line_ft'),
            'Veh_Hard_Stop_Time_sec': get_valid_value('Veh_Hard_Stop_Time_sec'),

            # Pre-Calculated Pedestrian Behaviors
            'Ped_Starting_Position': get_valid_value('Ped_Starting_Position'),
            'Ped_Wait_Time_sec': get_valid_value('Ped_Wait_Time_sec'),
            'Ped_Used_Crosswalk': get_valid_value('Ped_Used_Crosswalk'),
            'Ped_Crosswalk_Usage_Pct': get_valid_value('Ped_Crosswalk_Usage_Pct'),
            'Avg_Ped_Crossing_Speed_Event_fps': get_valid_value('Avg_Ped_Crossing_Speed_Event_fps'),
            'Ped_Accepted_Gap': get_valid_value('Ped_Accepted_Gap')
        }

        # 2. DYNAMIC SAFETY MEASURES
        def get_min_valid(col_name):
            if col_name in df.columns and 'Is_Post_Conflict' in df.columns:
                pre_conflict_data = df[df['Is_Post_Conflict'] == 0]
                valid_vals = pre_conflict_data[col_name].replace(0, np.nan).dropna()
                return valid_vals.min() if not valid_vals.empty else np.nan
            return np.nan

        event['TTC_v'] = get_min_valid('TTC_v')
        event['TTC_p'] = get_min_valid('TTC_p')
        event['RTTC'] = get_min_valid('RTTC')
        event['Spatial_Gap_ft'] = get_min_valid('Spatial_Gap_ft')
        event['Temporal_Gap_sec'] = get_min_valid('Temporal_Gap_sec')
        event['Dist_to_Conflict_Veh_ft'] = get_min_valid('Dist_to_Conflict_Veh_ft')
        event['Dist_to_Conflict_Ped_ft'] = get_min_valid('Dist_to_Conflict_Ped_ft')
        event['PET_Event_sec'] = get_valid_value('PET_Event_sec')

        # 3. KINEMATICS
        if 'Speed_Veh_fps' in df.columns and 'Is_Post_Conflict' in df.columns:
            approach_data = df[df['Is_Post_Conflict'] == 0]
            if not approach_data.empty:
                event['Veh_Approach_Max_Speed_fps'] = approach_data['Speed_Veh_fps'].max()
                event['Veh_Mean_Speed_fps'] = approach_data['Speed_Veh_fps'].mean()
            else:
                event['Veh_Approach_Max_Speed_fps'] = np.nan
                event['Veh_Mean_Speed_fps'] = np.nan

        master_records.append(event)

    # Build final DataFrame
    master_df = pd.DataFrame(master_records)

    # Site indicator for modeling (1 = Site 2, 0 = Site 1; reference = Site 1)
    master_df["site_indicator"] = (master_df["Site_ID"].astype(str) == "Site 2").astype(int)
    if "Site_ID" in master_df.columns:
        cols = [c for c in master_df.columns if c != "site_indicator"]
        site_idx = cols.index("Site_ID") + 1
        cols.insert(site_idx, "site_indicator")
        master_df = master_df[cols]

    # Drop exact duplicates just in case (Site_ID added to subset for safety)
    master_df = master_df.drop_duplicates(subset=['Site_ID', 'Veh_ID', 'Ped_ID', 'Event_Time_Actual'])

    # --- 3. COMBINED OUTPUT NAME ---
    PROCESSED_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_ROOT / "modeling_dataset.csv"
    master_df.to_csv(out_path, index=False)
    print(f"\n✅ SUCCESS! Created Combined Master CSV with {len(master_df)} rows and {len(master_df.columns)} columns.")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    create_event_master_csv()
