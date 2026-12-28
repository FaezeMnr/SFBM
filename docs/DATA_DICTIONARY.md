# Modeling data dictionary

The final dataset has one row per unique site/vehicle/pedestrian/event-time
combination. Units are encoded in variable names where applicable.

## Identifiers and context

- `Video`, `Veh_ID`, `Ped_ID`: source event identifiers.
- `Site_ID`, `site_indicator`: site label and Site 2 indicator.
- `Event_Time_Actual`: event clock time.
- `Platoon_Role`, `Dummy_Ped_Group`: pedestrian platoon context.
- `Dummy_Morning_Peak`, `Dummy_Midday`, `Dummy_PM_Peak`, `Dummy_Night`:
  mutually interpretable time-period indicators.
- `Weather_Precipitation`, `Opposing_Traffic_Presence`: event context.

## Vehicle behavior

- `Veh_Type_Label`, `Dummy_Heavy_Vehicle`: vehicle classification.
- `Veh_Did_Yield_To_Ped`: binary yielding outcome.
- `Veh_Compliance_Min_Speed_fps`: minimum speed in the compliance zone.
- `Veh_Did_Stop_At_Line`, `Veh_Dist_to_Stop_Line_ft`,
  `Veh_Hard_Stop_Time_sec`: stopping behavior.
- `Veh_Approach_Max_Speed_fps`, `Veh_Mean_Speed_fps`: pre-conflict approach
  kinematics.

## Pedestrian behavior

- `Ped_Starting_Position`: coded starting side/location.
- `Ped_Wait_Time_sec`: pre-crossing wait.
- `Ped_Used_Crosswalk`, `Ped_Crosswalk_Usage_Pct`: crosswalk behavior.
- `Avg_Ped_Crossing_Speed_Event_fps`: event-average crossing speed.
- `Ped_Accepted_Gap`: binary accepted-gap indicator.

## Safety surrogate measures

- `TTC_v`, `TTC_p`, `RTTC`: vehicle/pedestrian time-to-conflict measures.
- `Spatial_Gap_ft`, `Temporal_Gap_sec`: minimum pre-conflict gaps.
- `Dist_to_Conflict_Veh_ft`, `Dist_to_Conflict_Ped_ft`: distances to the
  conflict point.
- `PET_Event_sec`: event post-encroachment time.
