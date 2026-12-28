import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.paths import CALIBRATION_DIR, EXTERNAL_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
# Using the Flir specific camera view you established earlier
CAMERA_VIEW_IMG = EXTERNAL_DATA_ROOT / "assets" / "site1" / "flir_camera_view.jpg"
BEV_IMAGE_PATH = EXTERNAL_DATA_ROOT / "assets" / "site1" / "bev.jpg"
OUTPUT_DIR = CALIBRATION_DIR

MPP = 0.075  # Meters Per Pixel

# --- 2. GROUND TRUTH COORDINATES (32 Points) ---
src_pts =  np.array([
    (140, 192), (335, 256), (351, 234), (163, 177), (183, 164), (366, 214), (377, 197), (200, 151),
    (221, 140), (388, 182), (396, 171), (234, 131), (250, 123), (404, 160), (410, 150), (264, 115),
    (272, 111), (415, 143), (422, 135), (285, 104), (319, 56), (252, 56), (116, 62), (103, 55),
    (323, 100), (413, 111), (470, 142), (493, 151), (397, 354), (218, 335), (112, 242), (177, 81), (81, 193), (62, 186), (580, 372), (548, 174)
], dtype=np.float32)

dst_pts = np.array([
    (404, 342), (466, 347), (467, 337), (406, 332), (406, 321), (469, 326), (469, 316), (407, 311),
    (408, 299), (471, 304), (472, 295), (409, 290), (410, 279), (473, 284), (474, 273), (412, 268),
    (412, 258), (475, 263), (476, 252), (413, 248), (396, 142), (354, 161), (250, 193), (204, 165),
    (427, 228), (469, 222), (497, 244), (508, 245), (485, 371), (453, 380), (412, 366), (336, 229), (382, 350), (372, 350), (528, 361), (538, 247)
], dtype=np.float32)

# --- CORRECTED ROI DATA ---
crossing_boundary = np.array([[114, 209], [317, 286], [428, 129], [296, 99]])

street_boundary = np.array([[639, 386], [570, 369], [468, 339], [317, 286], [114, 209], [81, 193], [62, 186], [0, 156], [0, 69], [110, 74], [177, 81], [296, 99], [428, 129], [470, 142], [493, 151], [571, 182], [639, 214]])

# --- 4. HOMOGRAPHY CALCULATION ---
H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

def run_calibration_site1_flir():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    # Save Matrix for the overall M3D-STCE pipeline
    matrix_path = os.path.join(OUTPUT_DIR, "homography_flir_to_bev_site1.npy")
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
        ax1.set_title("Site 1: Flir Visible View (Validated ROI)", fontsize=18, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.axis('off')

        # Panel B: Bird's Eye View Projection
        ax2.imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
        ax2.scatter(dst_pts[:, 0], dst_pts[:, 1], c='red', s=45, edgecolors='white', label='BEV Mapped Points')
        ax2.set_title("Site 1: Bird's Eye View Projection (Flir)", fontsize=18, fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.axis('off')

        plt.tight_layout()

        # --- PDF EXPORT FOR DISSERTATION ---
        pdf_path = os.path.join(OUTPUT_DIR, "site1_flir_calibration_validation.pdf")
        plt.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"✅ Flir Validation PDF generated: {pdf_path}")

        plt.show()
    else:
        print("❌ Error: Images not found. Check paths for CAMERA_VIEW_IMG and BEV_IMAGE_PATH.")

if __name__ == "__main__":
    run_calibration_site1_flir()
