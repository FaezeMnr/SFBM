import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from src.paths import CALIBRATION_DIR, EXTERNAL_DATA_ROOT

# --- 1. PATH CONFIGURATION ---
# Using the Bosch specific camera view you established earlier
CAMERA_VIEW_IMG = EXTERNAL_DATA_ROOT / "assets" / "site2" / "bosch_camera_view.jpg"
BEV_IMAGE_PATH = EXTERNAL_DATA_ROOT / "assets" / "site2" / "bev.jpg"
OUTPUT_DIR = CALIBRATION_DIR

MPP = 0.075  # Meters Per Pixel

# --- 2. GROUND TRUTH COORDINATES (32 Points) ---
# Reusing the Bosch source points and BEV destination points from your previous check
src_pts = np.array([
    (1146, 478), (1145, 463), (823, 484), (809, 501), (1147, 439), (1146, 427), (856, 446),
    (845, 460), (1149, 405), (1148, 397), (883, 415), (875, 426), (1150, 388), (1150, 382),
    (911, 398), (903, 403), (1152, 373), (926, 388), (858, 618), (839, 636), (630, 673),
    (530, 455), (498, 458), (1534, 382), (1571, 381), (1471, 354), (255, 964), (1835, 485),
    (167, 564), (860, 1002), (689, 954), (503, 992), (1428, 580), (645, 602), (1671, 618),
    (1751, 612), (801, 600)
], dtype=np.float32)

# Destination: Bird's Eye View Pixels
dst_pts = np.array([
    (515, 399), (519, 390), (458, 372), (454, 381), (523, 375), (526, 365), (466, 346),
    (463, 356), (532, 348), (536, 338), (474, 319), (470, 330), (541, 323), (544, 313),
    (482, 292), (479, 303), (549, 294), (488, 274), (461, 454), (458, 460), (430, 461),
    (379, 299), (369, 296), (626, 366), (637, 370), (645, 306), (398, 519), (628, 467),
    (297, 363), (458, 550), (449, 544), (437, 546), (535, 471), (430, 435), (559, 503),
    (570, 506), (453, 443)
], dtype=np.float32)

# --- ROI DATA (Site 2 Street and Crossing) ---
crossing_boundary = np.array([
    [1152, 366], [934, 381], [809, 501], [1147, 478]
])

street_boundary = np.array([
    [1919, 354], [1753, 352], [1581, 352], [1410, 355], [1261, 361], [1152, 366],
    [934, 381], [778, 396], [633, 410], [474, 427], [351, 442], [214, 461],
    [112, 475], [0, 491], [0, 559], [172, 547], [320, 534], [490, 524],
    [809, 501], [1147, 478], [1278, 470], [1439, 463], [1606, 457], [1766, 452], [1919, 447]
])

# --- 4. HOMOGRAPHY CALCULATION ---
H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

def run_calibration_site2_bosch():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    # Save Matrix for the overall M3D-STCE pipeline
    matrix_path = os.path.join(OUTPUT_DIR, "homography_bosch_to_bev_site2.npy")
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
        ax1.set_title("Site 2: Bosch Visible View (Validated ROI)", fontsize=18, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.axis('off')

        # Panel B: Bird's Eye View Projection
        ax2.imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
        ax2.scatter(dst_pts[:, 0], dst_pts[:, 1], c='red', s=45, edgecolors='white', label='BEV Mapped Points')
        ax2.set_title("Site 2: Bird's Eye View Projection (Bosch)", fontsize=18, fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.axis('off')

        plt.tight_layout()

        # --- PDF EXPORT FOR DISSERTATION ---
        pdf_path = os.path.join(OUTPUT_DIR, "site2_bosch_calibration_validation.pdf")
        plt.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"✅ Bosch Validation PDF generated: {pdf_path}")

        plt.show()
    else:
        print("❌ Error: Images not found. Check paths for CAMERA_VIEW_IMG and BEV_IMAGE_PATH.")

if __name__ == "__main__":
    run_calibration_site2_bosch()
