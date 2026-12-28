import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.paths import CALIBRATION_DIR, EXTERNAL_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
# Using the Bosch specific camera view you established earlier
CAMERA_VIEW_IMG = EXTERNAL_DATA_ROOT / "assets" / "site1" / "bosch_camera_view.jpg"
BEV_IMAGE_PATH = EXTERNAL_DATA_ROOT / "assets" / "site1" / "bev.jpg"
OUTPUT_DIR = CALIBRATION_DIR

MPP = 0.075  # Meters Per Pixel

# --- 2. GROUND TRUTH COORDINATES (32 Points) ---
# Reusing the Bosch source points and BEV destination points from your previous check
src_pts = np.array([
    (326, 537), (808, 662), (856, 599), (385, 493), (437, 457), (895, 547), (931, 499), (487, 422),
    (535, 390), (963, 459), (990, 424), (578, 363), (616, 340), (1014, 394), (1036, 367), (654, 317),
    (688, 299), (1054, 345), (1071, 323), (718, 281), (283, 190), (251, 168), (1647, 316), (1914, 455),
    (1433, 265), (47, 190), (644, 156), (1141, 122), (438, 370), (388, 362), (171, 543), (129, 527),
    (1234, 490), (1143, 472), (1272, 341), (1449, 341), (1205, 327), (959, 894), (1536, 908), (1437, 377), (497,	875), (250,	665), (820, 257), (1052, 262)
], dtype=np.float32)

dst_pts = np.array([
    (404, 342), (466, 347), (467, 337), (406, 332), (406, 321), (469, 326), (469, 316), (407, 311),
    (408, 299), (471, 304), (472, 295), (409, 290), (410, 279), (473, 284), (474, 273), (412, 268),
    (412, 258), (475, 263), (476, 252), (413, 248), (250, 193), (204, 165), (594, 188), (642, 238),
    (544, 185), (50, 158), (354, 161), (476, 100), (389, 296), (377, 296), (382, 350), (372, 350),
    (503, 301), (492, 301), (508, 244), (541, 232), (497, 244), (485, 371), (528, 361), (538, 247), (453,	380), (412, 366), (427, 228), (469, 222)
], dtype=np.float32)

# --- 3. BOSCH ROI BOUNDARIES (Your Data) ---
street_boundary = np.array([[0, 217], [226, 226], [466, 241], [704, 262], [887, 280], [1027, 295], [1107, 307], [1202, 326], [1351, 358], [1468, 384], [1552, 403], [1642, 423], [1805, 463], [1919, 493], [1919, 947], [1787, 938], [1551, 910], [1358, 881], [1135, 836], [848, 765], [671, 715], [427, 643], [243, 575], [111, 520], [0, 467]])

crossing_boundary = np.array([[263, 583], [752, 738], [1087, 304], [742, 266]])

# --- 4. HOMOGRAPHY CALCULATION ---
H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

def run_calibration_site1_bosch():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    # Save Matrix for the overall M3D-STCE pipeline
    matrix_path = os.path.join(OUTPUT_DIR, "homography_bosch_to_bev_site1.npy")
    np.save(matrix_path, H)
    print(f"✅ Bosch Homography Matrix saved: {matrix_path}")

    # --- HIGH-RES VALIDATION DISPLAY & PDF SAVE ---
    cam_img = cv2.imread(str(CAMERA_VIEW_IMG))
    bev_img = cv2.imread(str(BEV_IMAGE_PATH))

    if cam_img is not None and bev_img is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))

        # Panel A: Bosch View with ROI Overlays
        ax1.imshow(cv2.cvtColor(cam_img, cv2.COLOR_BGR2RGB))
        ax1.add_patch(Polygon(street_boundary, closed=True, fill=True, color='red', alpha=0.2, label='Street ROI'))
        ax1.add_patch(Polygon(crossing_boundary, closed=True, fill=True, color='cyan', alpha=0.4, label='Crossing ROI'))
        ax1.scatter(src_pts[:, 0], src_pts[:, 1], c='blue', s=45, edgecolors='white', label='Calibration Points')
        ax1.set_title("Site 1: Bosch Visible View (Validated ROI)", fontsize=18, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.axis('off')

        # Panel B: Bird's Eye View Projection
        ax2.imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
        ax2.scatter(dst_pts[:, 0], dst_pts[:, 1], c='red', s=45, edgecolors='white', label='BEV Mapped Points')
        ax2.set_title("Site 1: Bird's Eye View Projection (Bosch)", fontsize=18, fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.axis('off')

        plt.tight_layout()

        # --- PDF EXPORT FOR DISSERTATION ---
        pdf_path = os.path.join(OUTPUT_DIR, "site1_bosch_calibration_validation.pdf")
        plt.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"✅ Bosch Validation PDF generated: {pdf_path}")

        plt.show()
    else:
        print("❌ Error: Images not found. Check paths for CAMERA_VIEW_IMG and BEV_IMAGE_PATH.")

if __name__ == "__main__":
    run_calibration_site1_bosch()
