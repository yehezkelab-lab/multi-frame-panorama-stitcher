import argparse
import math
import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = r"C:\Users\1chiz\.gemini\antigravity-cli\brain\f5b0eeac-8b7f-4477-af25-1f9c2896a7af"

# Bounding box and color mappings for regions in test_a.png (BGR colors)
REGION_DEFINITIONS = {
    "Checkerboard": {
        "color": (0, 220, 255),      # Yellow
        "rgb": (255, 220, 0),
        "bbox": (35, 35, 180, 180),
        "label": "Checkerboard (Yellow)"
    },
    "Star": {
        "color": (20, 20, 235),       # Red
        "rgb": (235, 20, 20),
        "bbox": (290, 45, 430, 185),
        "label": "Star (Red)"
    },
    "Polygon": {
        "color": (40, 200, 50),       # Green
        "rgb": (50, 200, 40),
        "bbox": (70, 245, 200, 375),
        "label": "Heptagon Polygon (Green)"
    },
    "Striped Block": {
        "color": (220, 30, 180),     # Magenta
        "rgb": (180, 30, 220),
        "bbox": (275, 235, 445, 350),
        "label": "Striped Block (Magenta)"
    },
    "Text": {
        "color": (235, 160, 20),      # Cyan
        "rgb": (20, 160, 235),
        "bbox": (30, 390, 470, 495),
        "label": "Text Labels (Cyan)"
    }
}


def classify_region(pt):
    """Determine which semantic region in test_a.png a keypoint belongs to."""
    x, y = pt
    for name, data in REGION_DEFINITIONS.items():
        x1, y1, x2, y2 = data["bbox"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return "Other"


def generate_synthetic_images(h: int = 500, w: int = 500):
    """Generate reference image test_a and transformed image test_b."""
    img_a = np.full((h, w, 3), 245, dtype=np.uint8)

    # 1. Checkerboard block (Top-Left)
    x0, y0, cell_size = 45, 45, 18
    num_cells = 7
    for r in range(num_cells):
        for c in range(num_cells):
            col = (25, 25, 25) if (r + c) % 2 == 0 else (240, 240, 240)
            cv2.rectangle(
                img_a,
                (x0 + c * cell_size, y0 + r * cell_size),
                (x0 + (c + 1) * cell_size, y0 + (r + 1) * cell_size),
                col,
                -1
            )
    cv2.rectangle(img_a, (x0, y0), (x0 + num_cells * cell_size, y0 + num_cells * cell_size), (0, 0, 0), 2)

    # 2. 6-Point Star (Top-Right)
    cx, cy = 360, 115
    pts_star = []
    for i in range(12):
        angle = i * math.pi / 6 - math.pi / 2
        r = 60 if i % 2 == 0 else 28
        pts_star.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))])
    cv2.fillPoly(img_a, [np.array(pts_star, np.int32)], (20, 190, 245))
    cv2.polylines(img_a, [np.array(pts_star, np.int32)], True, (10, 120, 180), 2)

    # 3. Regular Heptagon Polygon (Bottom-Left)
    cx, cy = 135, 310
    pts_poly = []
    for i in range(7):
        angle = i * (2 * math.pi / 7) - math.pi / 2
        pts_poly.append([int(cx + 55 * math.cos(angle)), int(cy + 55 * math.sin(angle))])
    cv2.fillPoly(img_a, [np.array(pts_poly, np.int32)], (50, 175, 80))
    cv2.polylines(img_a, [np.array(pts_poly, np.int32)], True, (20, 110, 40), 2)

    # 4. Striped block (Bottom-Right)
    sx, sy, sw, sh, stripe_w = 285, 245, 150, 95, 15
    for i in range(0, sw, stripe_w):
        col = (190, 60, 40) if (i // stripe_w) % 2 == 0 else (245, 225, 220)
        cv2.rectangle(img_a, (sx + i, sy), (min(sx + i + stripe_w, sx + sw), sy + sh), col, -1)
    cv2.rectangle(img_a, (sx, sy), (sx + sw, sy + sh), (120, 30, 20), 2)

    # 5. Text elements (Bottom)
    cv2.putText(img_a, "Feature Benchmark A", (45, 435), cv2.FONT_HERSHEY_DUPLEX, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img_a, "Corners, Stripes & Polygons", (45, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)

    # 6. Transformed Image B (+15 deg rotation, dx=+35, dy=-25 translation)
    center = (w // 2, h // 2)
    angle = 15.0
    scale = 1.0
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += 35
    M[1, 2] += -25

    img_b = cv2.warpAffine(img_a, M, (w, h), borderValue=(245, 245, 245), flags=cv2.INTER_LINEAR)

    path_a = os.path.join(WORKSPACE_DIR, "test_a.png")
    path_b = os.path.join(WORKSPACE_DIR, "test_b.png")

    cv2.imwrite(path_a, img_a)
    cv2.imwrite(path_b, img_b)

    if os.path.exists(ARTIFACT_DIR):
        for fname in ["test_a.png", "test_b.png"]:
            src = os.path.join(WORKSPACE_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ARTIFACT_DIR, fname))

    return img_a, img_b


def detect_and_match(img_a, img_b, detector_type: str = "sift"):
    """Detect keypoints, compute descriptors, and match with ratio test."""
    if detector_type.lower() == "sift":
        detector = cv2.SIFT_create()
        norm_type = cv2.NORM_L2
    elif detector_type.lower() == "orb":
        detector = cv2.ORB_create(nfeatures=1500)
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unsupported detector: {detector_type}. Choose 'sift' or 'orb'.")

    kp1, des1 = detector.detectAndCompute(img_a, None)
    kp2, des2 = detector.detectAndCompute(img_b, None)

    print(f"[{detector_type.upper()}] Keypoints detected: Image A = {len(kp1)}, Image B = {len(kp2)}")

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        raise RuntimeError("Insufficient keypoints found for matching.")

    matcher = cv2.BFMatcher(norm_type)
    knn_matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = [m for m, n in knn_matches if m.distance < 0.75 * n.distance]
    print(f"[{detector_type.upper()}] Candidate matches (Lowe's ratio < 0.75): {len(good_matches)}")

    return kp1, kp2, good_matches


def draw_region_colored_matches(img_a, img_b, kp1, kp2, inliers, max_per_region: int = 20):
    """Draw match lines color-coded by region in test_a.png."""
    h_a, w_a = img_a.shape[:2]
    composite = np.hstack([img_a, img_b])

    grouped = {k: [] for k in REGION_DEFINITIONS}
    grouped["Other"] = []
    for m in inliers:
        r = classify_region(kp1[m.queryIdx].pt)
        grouped[r].append(m)

    drawn_counts = {}
    for r_name, r_matches in grouped.items():
        color = REGION_DEFINITIONS[r_name]["color"] if r_name in REGION_DEFINITIONS else (160, 160, 160)
        selected = r_matches[:max_per_region] if max_per_region > 0 else r_matches
        drawn_counts[r_name] = len(selected)

        for m in selected:
            pt_a = tuple(np.round(kp1[m.queryIdx].pt).astype(int))
            pt_b = (int(round(kp2[m.trainIdx].pt[0] + w_a)), int(round(kp2[m.trainIdx].pt[1])))

            cv2.line(composite, pt_a, pt_b, color, thickness=1, lineType=cv2.LINE_AA)
            cv2.circle(composite, pt_a, radius=3, color=color, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(composite, pt_a, radius=4, color=(30, 30, 30), thickness=1, lineType=cv2.LINE_AA)
            cv2.circle(composite, pt_b, radius=3, color=color, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(composite, pt_b, radius=4, color=(30, 30, 30), thickness=1, lineType=cv2.LINE_AA)

    header_h = 45
    footer_h = 55
    canvas_w = composite.shape[1]
    canvas_h = composite.shape[0] + header_h + footer_h
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

    canvas[header_h:header_h + composite.shape[0], :canvas_w] = composite

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(canvas, "Reference (test_a.png) [Regions]", (35, 30), font, 0.72, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Transformed (test_b.png)", (w_a + 35, 30), font, 0.72, (30, 30, 30), 2, cv2.LINE_AA)

    y_leg = header_h + composite.shape[0] + 34
    x_cursor = 20
    for name, info in REGION_DEFINITIONS.items():
        col = info["color"]
        total = len(grouped.get(name, []))
        shown = drawn_counts.get(name, 0)
        cv2.rectangle(canvas, (x_cursor, y_leg - 14), (x_cursor + 18, y_leg + 4), col, -1)
        cv2.rectangle(canvas, (x_cursor, y_leg - 14), (x_cursor + 18, y_leg + 4), (40, 40, 40), 1)
        text_str = f"{name}: {shown}/{total}"
        cv2.putText(canvas, text_str, (x_cursor + 24, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 30), 1, cv2.LINE_AA)
        x_cursor += len(text_str) * 9 + 42

    return canvas, grouped


def estimate_and_align(img_a, img_b, kp1, kp2, matches, model: str = "homography", max_per_region: int = 20):
    """
    Estimate geometric transformation with outlier rejection (RANSAC),
    warp test_b to align with test_a, and compute per-region inlier statistics.
    """
    pts_a = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    h_a, w_a = img_a.shape[:2]

    if model == "homography":
        matrix, inlier_mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, ransacReprojThreshold=3.0)
        img_b_aligned = cv2.warpPerspective(img_b, matrix, (w_a, h_a), borderValue=(245, 245, 245), flags=cv2.INTER_LINEAR)
        scale = math.hypot(matrix[0, 0], matrix[0, 1])
        angle_deg = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        tx, ty = matrix[0, 2], matrix[1, 2]
    elif model in ["affine", "rigid"]:
        if model == "rigid":
            matrix, inlier_mask = cv2.estimateAffinePartial2D(pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        else:
            matrix, inlier_mask = cv2.estimateAffine2D(pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        img_b_aligned = cv2.warpAffine(img_b, matrix, (w_a, h_a), borderValue=(245, 245, 245), flags=cv2.INTER_LINEAR)
        scale = math.hypot(matrix[0, 0], matrix[0, 1])
        angle_deg = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        tx, ty = matrix[0, 2], matrix[1, 2]
    else:
        raise ValueError(f"Unknown model: {model}")

    inliers = [m for idx, m in enumerate(matches) if inlier_mask[idx][0] == 1]
    inliers.sort(key=lambda m: m.distance)
    inlier_ratio = (len(inliers) / len(matches)) * 100 if len(matches) > 0 else 0.0

    candidates_per_region = {k: 0 for k in list(REGION_DEFINITIONS.keys()) + ["Other"]}
    inliers_per_region = {k: 0 for k in list(REGION_DEFINITIONS.keys()) + ["Other"]}

    for m in matches:
        r = classify_region(kp1[m.queryIdx].pt)
        candidates_per_region[r] += 1

    for m in inliers:
        r = classify_region(kp1[m.queryIdx].pt)
        inliers_per_region[r] += 1

    print("\n" + "=" * 68)
    print("GEOMETRIC TRANSFORMATION & REGIONAL INLIER SUMMARY")
    print("=" * 68)
    print(f"Model: {model.upper()} with RANSAC (reprojection threshold = 3.0 px)")
    print(f"Recovered Parameters: Scale={scale:.4f}, Rotation={angle_deg:.2f} deg, Tx={tx:.2f}px, Ty={ty:.2f}px")
    print(f"Overall Inlier Ratio: {len(inliers)} / {len(matches)} ({inlier_ratio:.1f}%)")
    print("-" * 68)
    print(f"{'Region':<16} | {'Inliers Kept':<14} | {'Candidates':<11} | {'Inlier %':<9}")
    print("-" * 68)
    for r_name in list(REGION_DEFINITIONS.keys()) + ["Other"]:
        in_cnt = inliers_per_region.get(r_name, 0)
        cand_cnt = candidates_per_region.get(r_name, 0)
        pct = (in_cnt / cand_cnt * 100) if cand_cnt > 0 else 0.0
        print(f"{r_name:<16} | {in_cnt:<14} | {cand_cnt:<11} | {pct:>6.1f}%")
    print("=" * 68 + "\n")

    match_img, _ = draw_region_colored_matches(
        img_a, img_b, kp1, kp2, inliers, max_per_region=max_per_region
    )

    diff = cv2.absdiff(img_a, img_b_aligned)
    mae = float(diff.mean())
    mse = float(np.mean((img_a.astype(np.float64) - img_b_aligned.astype(np.float64)) ** 2))
    psnr = 10.0 * math.log10((255.0 ** 2) / mse) if mse > 0 else float("inf")
    print(f"Alignment Quality: Mean Absolute Error (MAE) = {mae:.3f} px, PSNR = {psnr:.2f} dB")

    overlay = cv2.addWeighted(img_a, 0.5, img_b_aligned, 0.5, 0)

    return {
        "matrix": matrix,
        "inliers": inliers,
        "candidates_per_region": candidates_per_region,
        "inliers_per_region": inliers_per_region,
        "match_img": match_img,
        "img_b_aligned": img_b_aligned,
        "overlay": overlay,
        "mae": mae,
        "psnr": psnr,
        "scale": scale,
        "angle_deg": angle_deg,
        "tx": tx,
        "ty": ty
    }


def stitch_unclipped_shared_canvas(img_a, img_b, matrix, pad: int = 20):
    """
    Stitch test_a and aligned test_b onto a single shared canvas calculated from their
    joint union bounding box so neither image suffers any clipping from rotation/translation.
    Saves the composite as stitched_test.png.
    """
    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]

    if matrix.shape == (2, 3):
        H = np.vstack([matrix, [0, 0, 1]])
    else:
        H = matrix

    # Corners of B transformed into A's coordinate space
    corners_b = np.float32([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]]).reshape(-1, 1, 2)
    warped_b_corners = cv2.perspectiveTransform(corners_b, H)
    corners_a = np.float32([[0, 0], [w_a, 0], [w_a, h_a], [0, h_a]]).reshape(-1, 1, 2)

    # Union bounding box across both images
    all_corners = np.concatenate((corners_a, warped_b_corners), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    canvas_w = int(x_max - x_min + pad * 2)
    canvas_h = int(y_max - y_min + pad * 2)
    tx = int(-x_min + pad)
    ty = int(-y_min + pad)

    H_trans = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
    H_total = H_trans.dot(H)

    # Warp img_b onto shared canvas with full field of view (no clipping)
    canvas_b = cv2.warpPerspective(img_b, H_total, (canvas_w, canvas_h), borderValue=(245, 245, 245), flags=cv2.INTER_LINEAR)
    mask_b = cv2.warpPerspective(np.ones((h_b, w_b), dtype=np.uint8) * 255, H_total, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST) > 0

    # Place img_a onto shared canvas (no clipping)
    canvas_a = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
    canvas_a[ty:ty + h_a, tx:tx + w_a] = img_a
    mask_a = np.zeros((canvas_h, canvas_w), dtype=bool)
    mask_a[ty:ty + h_a, tx:tx + w_a] = True

    # Composite: where both exist, alpha blend 50/50 so both are visible together
    overlap = mask_a & mask_b
    only_a = mask_a & (~mask_b)
    only_b = mask_b & (~mask_a)

    stitched = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
    stitched[only_a] = canvas_a[only_a]
    stitched[only_b] = canvas_b[only_b]
    stitched[overlap] = cv2.addWeighted(canvas_a, 0.5, canvas_b, 0.5, 0)[overlap]

    # Create annotated version with footprint outlines for clarity
    annotated = stitched.copy()
    warped_b_poly = cv2.perspectiveTransform(corners_b, H_total).astype(np.int32)
    cv2.polylines(annotated, [warped_b_poly], True, (0, 130, 255), 2, cv2.LINE_AA)
    cv2.rectangle(annotated, (tx, ty), (tx + w_a, ty + h_a), (220, 50, 20), 2, cv2.LINE_AA)

    print(f"Unclipped Shared Canvas: Dimensions = {canvas_w}x{canvas_h} px")
    print(f"  - Overlap Area: {int(np.sum(overlap))} px | Unique to A: {int(np.sum(only_a))} px | Unique to B: {int(np.sum(only_b))} px")

    return stitched, annotated, (canvas_w, canvas_h)


def stitch_side_by_side(img_a, img_b, padding: int = 30, title: str = "Shared Canvas: test_a.png & test_b.png"):
    """Stitch test_a and test_b side-by-side onto a unified shared canvas."""
    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]

    header_h = 70
    canvas_h = max(h_a, h_b) + padding * 2 + header_h
    canvas_w = w_a + w_b + padding * 3

    canvas = np.full((canvas_h, canvas_w, 3), 248, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(canvas, title, (padding, 45), font, 0.9, (35, 35, 35), 2, cv2.LINE_AA)

    y_a = header_h + padding + (max(h_a, h_b) - h_a) // 2
    x_a = padding
    canvas[y_a:y_a + h_a, x_a:x_a + w_a] = img_a
    cv2.rectangle(canvas, (x_a - 1, y_a - 1), (x_a + w_a, y_a + h_a), (180, 180, 180), 1)
    cv2.putText(canvas, "test_a.png (Reference)", (x_a + 5, y_a - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 50, 50), 2, cv2.LINE_AA)

    y_b = header_h + padding + (max(h_a, h_b) - h_b) // 2
    x_b = x_a + w_a + padding
    canvas[y_b:y_b + h_b, x_b:x_b + w_b] = img_b
    cv2.rectangle(canvas, (x_b - 1, y_b - 1), (x_b + w_b, y_b + h_b), (180, 180, 180), 1)
    cv2.putText(canvas, "test_b.png (Shifted & Rotated)", (x_b + 5, y_b - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 50, 50), 2, cv2.LINE_AA)

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Image alignment, regional inlier rejection, and unclipped canvas stitching.")
    parser.add_argument("--detector", choices=["sift", "orb"], default="sift", help="Keypoint detector (default: sift)")
    parser.add_argument("--model", choices=["homography", "affine", "rigid"], default="homography", help="Geometric model (default: homography)")
    parser.add_argument("--max-per-region", type=int, default=20, help="Max match lines to display per region (default: 20, 0 for all)")
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive matplotlib window")
    args = parser.parse_args()

    # 1. Ensure test images are generated
    path_a = os.path.join(WORKSPACE_DIR, "test_a.png")
    path_b = os.path.join(WORKSPACE_DIR, "test_b.png")
    if not (os.path.exists(path_a) and os.path.exists(path_b)):
        img_a, img_b = generate_synthetic_images()
    else:
        img_a = cv2.imread(path_a)
        img_b = cv2.imread(path_b)

    # 2. Keypoint detection and matching
    kp1, kp2, matches = detect_and_match(img_a, img_b, detector_type=args.detector)

    # 3. Geometric estimation, alignment, and regional inlier breakdown
    res = estimate_and_align(img_a, img_b, kp1, kp2, matches, model=args.model, max_per_region=args.max_per_region)

    # 4. Stitch test_a and aligned test_b onto a single shared canvas without clipping
    stitched_test, stitched_test_annotated, canvas_dims = stitch_unclipped_shared_canvas(img_a, img_b, res["matrix"])

    # Also generate the side-by-side canvas
    stitched_canvas = stitch_side_by_side(img_a, img_b)

    # 5. Build 4-panel alignment comparison grid
    h_block, w_block = img_a.shape[:2]
    row1 = np.hstack([img_a, img_b])
    row2 = np.hstack([res["img_b_aligned"], res["overlay"]])
    grid = np.vstack([row1, row2])
    annotated_grid = grid.copy()
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(annotated_grid, "1. Reference Target (test_a)", (20, 40), font, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(annotated_grid, "2. Unaligned Input (test_b)", (w_block + 20, 40), font, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(annotated_grid, "3. Warped Aligned Result (test_b_aligned)", (20, h_block + 40), font, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(annotated_grid, "4. 50/50 Overlay Blend (Alignment Check)", (w_block + 20, h_block + 40), font, 0.7, (20, 20, 20), 2, cv2.LINE_AA)

    # 6. Save all outputs to disk
    path_stitched_test = os.path.join(WORKSPACE_DIR, "stitched_test.png")
    path_stitched_annotated = os.path.join(WORKSPACE_DIR, "stitched_test_annotated.png")
    path_aligned = os.path.join(WORKSPACE_DIR, "test_b_aligned.png")
    path_comparison = os.path.join(WORKSPACE_DIR, "alignment_comparison.png")
    path_stitched_canvas = os.path.join(WORKSPACE_DIR, "stitched_canvas.png")
    path_matched = os.path.join(WORKSPACE_DIR, "matched_keypoints.png")

    cv2.imwrite(path_stitched_test, stitched_test)
    cv2.imwrite(path_stitched_annotated, stitched_test_annotated)
    cv2.imwrite(path_aligned, res["img_b_aligned"])
    cv2.imwrite(path_comparison, annotated_grid)
    cv2.imwrite(path_stitched_canvas, stitched_canvas)
    cv2.imwrite(path_matched, res["match_img"])

    print(f"Saved unclipped shared canvas: {path_stitched_test}")
    print(f"Saved aligned image: {path_aligned}")
    print(f"Saved alignment comparison: {path_comparison}")

    # Mirror files to artifact directory
    if os.path.exists(ARTIFACT_DIR):
        for fname in ["stitched_test.png", "stitched_test_annotated.png", "test_a.png", "test_b.png", "test_b_aligned.png", "alignment_comparison.png", "stitched_canvas.png", "matched_keypoints.png"]:
            src = os.path.join(WORKSPACE_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ARTIFACT_DIR, fname))

    # 7. Display stitched_test.png along with registration details
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3)

    # Main view: Stitched test image on shared canvas (unclipped)
    ax1 = fig.add_subplot(gs[:, 0:2])
    ax1.imshow(cv2.cvtColor(stitched_test, cv2.COLOR_BGR2RGB))
    ax1.set_title(
        f"stitched_test.png: Unclipped Shared Canvas ({canvas_dims[0]}x{canvas_dims[1]} px)\nBoth test_a.png & Aligned test_b.png Visible Without Clipping",
        fontsize=12,
        pad=10
    )
    ax1.axis("off")

    # Top right: Inlier match lines
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(cv2.cvtColor(res["match_img"], cv2.COLOR_BGR2RGB))
    ax2.set_title(f"Inlier Matches ({len(res['inliers'])} Total)", fontsize=10, pad=6)
    ax2.axis("off")

    # Bottom right: Annotated footprints on canvas
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.imshow(cv2.cvtColor(stitched_test_annotated, cv2.COLOR_BGR2RGB))
    ax3.set_title("Footprints: Blue=test_a, Orange=Aligned test_b", fontsize=10, pad=6)
    ax3.axis("off")

    plt.tight_layout()

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
