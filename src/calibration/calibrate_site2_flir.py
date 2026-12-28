import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.paths import CALIBRATION_DIR, EXTERNAL_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
# Using the Flir specific camera view you established earlier
CAMERA_VIEW_IMG = EXTERNAL_DATA_ROOT / "assets" / "site2" / "flir_camera_view.jpg"
BEV_IMAGE_PATH = EXTERNAL_DATA_ROOT / "assets" / "site2" / "bev.jpg"
OUTPUT_DIR = CALIBRATION_DIR

MPP = 0.075  # Meters Per Pixel

# --- 2. GROUND TRUTH COORDINATES (32 Points) ---
src_pts = np.array([
    (305, 184), (303, 179), (175, 189), (166, 196), (68, 184), (57, 184), (298, 156),
    (296, 152), (200, 160), (194, 166), (434, 149), (447, 149), (267, 391), (195, 379),
    (143, 436), (128, 402), (417, 224), (121, 239), (504, 240), (532, 238), (178, 236)
], dtype=np.float32)

# Destination: Bird's Eye View Pixels (Corresponding to Thermal points)
dst_pts = np.array([
    (515, 399), (519, 390), (458, 372), (454, 381), (379, 299), (369, 296), (532, 348),
    (536, 338), (474, 319), (470, 330), (626, 366), (637, 370), (458, 550), (449, 544),
    (438, 555), (437, 546), (535, 471), (430, 435), (559, 503), (570, 506), (453, 443)
], dtype=np.float32)


# --- ROI DATA (Site 2 FLIR) ---
crossing_boundary = np.array([
    [306, 188], [160, 202], [208, 147], [294, 142]
])

# Re-ordered in a clean loop for the FLIR perspective
street_boundary = np.array([
    [639, 189], [539, 182], [487, 179], [365, 182], [306, 188], [160, 202],
    [64, 212], [0, 218], [0, 181], [67, 167], [124, 157], [208, 147],
    [294, 142], [384, 141], [474, 141], [574, 149], [639, 158]
])

# --- 4. HOMOGRAPHY CALCULATION ---
H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

def run_calibration_site2_flir():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    # Save Matrix for the overall M3D-STCE pipeline
    matrix_path = os.path.join(OUTPUT_DIR, "homography_flir_to_bev_site2.npy")
    np.save(matrix_path, H)
    print(f"✅ Flir Homography Matrix saved: {matrix_path}")

    # --- HIGH-RES VALIDATION DISPLAY & PDF SAVE ---
    cam_img = cv2.imread(str(CAMERA_VIEW_IMG))
    bev_img = cv2.imread(str(BEV_IMAGE_PATH))

    if cam_img is not None and bev_img is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))

        # Panel A: Flir View with ROI Overlays
        ax1.imshow(cv2.cvtColor(cam_img, cv2.COLOR_BGR2RGB))
        ax1.add_patch(Polygon(street_boundary, closed=True, fill=True, color='red', alpha=0.2, label='Street ROI'))
        ax1.add_patch(Polygon(crossing_boundary, closed=True, fill=True, color='cyan', alpha=0.4, label='Crossing ROI'))
        ax1.scatter(src_pts[:, 0], src_pts[:, 1], c='blue', s=45, edgecolors='white', label='Calibration Points')
        ax1.set_title("Site 2: Flir Visible View (Validated ROI)", fontsize=18, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.axis('off')

        # Panel B: Bird's Eye View Projection
        ax2.imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
        ax2.scatter(dst_pts[:, 0], dst_pts[:, 1], c='red', s=45, edgecolors='white', label='BEV Mapped Points')
        ax2.set_title("Site 2: Bird's Eye View Projection (Flir)", fontsize=18, fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.axis('off')

        plt.tight_layout()

        # --- PDF EXPORT FOR DISSERTATION ---
        pdf_path = os.path.join(OUTPUT_DIR, "site2_flir_calibration_validation.pdf")
        plt.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"✅ Flir Validation PDF generated: {pdf_path}")

        plt.show()
    else:
        print("❌ Error: Images not found. Check paths for CAMERA_VIEW_IMG and BEV_IMAGE_PATH.")

if __name__ == "__main__":
    run_calibration_site2_flir()
