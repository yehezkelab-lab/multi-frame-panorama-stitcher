import argparse
import math
import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = r"C:\Users\1chiz\.gemini\antigravity-cli\brain\0889fb7f-b458-4cb2-83d7-15146cc93c67"


def create_rich_synthetic_scene(h: int = 600, w: int = 1000, seed: int = 42) -> np.ndarray:
    """
    Generate a high-frequency textured synthetic ground truth panorama
    with multi-scale Perlin-like turbulence, geometric structures,
    checkerboard patches, concentric ripples, and typography.
    """
    np.random.seed(seed)
    scene = np.zeros((h, w, 3), dtype=np.float32)

    # 1. Multi-scale turbulence noise
    for scale in [200, 100, 50, 25, 10]:
        noise = np.random.randn(h // scale + 2, w // scale + 2, 3)
        scene += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * (scale / 45.0)

    # Normalize base texture intensity to [30, 220]
    scene = (scene - scene.min()) / (scene.max() - scene.min()) * 190.0 + 30.0

    # 2. Structural brick grid texture
    grid = np.zeros((h, w, 3), dtype=np.float32)
    for y in range(0, h, 30):
        cv2.line(grid, (0, y), (w, y), (25, 25, 25), 1)
    for x in range(0, w, 40):
        offset = 15 if (x // 40) % 2 == 1 else 0
        for y in range(offset, h, 30):
            cv2.line(grid, (x, y), (x, min(y + 30, h)), (25, 25, 25), 1)
    scene = np.clip(scene - grid, 0, 255)

    # 3. Concentric circular ripples across left, middle, right
    landmarks = [
        (180, 200, (40, 110, 220)),   # Left zone
        (480, 290, (200, 40, 40)),    # Overlap zone
        (820, 220, (30, 170, 60)),    # Right zone
    ]
    for cx, cy, col in landmarks:
        for r in range(12, 85, 12):
            cv2.circle(scene, (cx, cy), r, col, 2, cv2.LINE_AA)

    # 4. Multi-corner star in left zone
    cx, cy = 320, 130
    pts_star = []
    for i in range(16):
        ang = i * math.pi / 8 - math.pi / 2
        r = 50 if i % 2 == 0 else 22
        pts_star.append([int(cx + r * math.cos(ang)), int(cy + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star, np.int32)], (220, 180, 30))
    cv2.polylines(scene, [np.array(pts_star, np.int32)], True, (150, 110, 10), 2)

    # 5. Checkerboard patches in overlap zone
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                cv2.rectangle(
                    scene,
                    (420 + c * 16, 90 + r * 16),
                    (420 + (c + 1) * 16, 90 + (r + 1) * 16),
                    (20, 20, 20),
                    -1
                )
    cv2.rectangle(scene, (420, 90), (420 + 8 * 16, 90 + 8 * 16), (0, 0, 0), 2)

    # 6. High-contrast grating/striped block in right zone
    for i in range(0, 120, 14):
        col = (180, 30, 180) if (i // 14) % 2 == 0 else (240, 220, 240)
        cv2.rectangle(scene, (680 + i, 320), (680 + i + 14, 420), col, -1)
    cv2.rectangle(scene, (680, 320), (800, 420), (100, 10, 100), 2)

    # 7. Typography labels
    cv2.putText(scene, "SYNTHETIC TEXTURE BENCHMARK", (60, 520), cv2.FONT_HERSHEY_DUPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(scene, "OVERLAP SECTOR: CALIBRATED (X=380..580)", (360, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (170, 30, 20), 2, cv2.LINE_AA)

    return np.clip(scene, 0, 255).astype(np.uint8)


def generate_overlapping_pair(w_crop: int = 550, h_crop: int = 500, extreme_exposure: bool = True, force: bool = False):
    """
    Generate partially overlapping images sim_left.png and sim_right.png
    with extreme brightness/exposure disparity (approx 5.1x ratio, ~2.35 EV difference).
    - Left view: heavily underexposed (0.38x scale + 25% radial vignetting).
    - Right view: heavily overexposed (1.55x base + 0.25x linear directional lighting gradient).
    """
    path_l = os.path.join(WORKSPACE_DIR, "sim_left.png")
    path_r = os.path.join(WORKSPACE_DIR, "sim_right.png")

    if not force and os.path.exists(path_l) and os.path.exists(path_r):
        sim_left = cv2.imread(path_l)
        sim_right = cv2.imread(path_r)
        if sim_left is not None and sim_right is not None:
            mean_l = float(sim_left.mean())
            mean_r = float(sim_right.mean())
            ratio = mean_r / mean_l if mean_l > 0 else float("inf")
            print("Loaded existing synthetic images:")
            print(f"  - sim_left.png  mean intensity: {mean_l:.1f} / 255 (deep underexposure)")
            print(f"  - sim_right.png mean intensity: {mean_r:.1f} / 255 (high overexposure)")
            print(f"  - Brightness Ratio: {ratio:.2f}x ({mean_r - mean_l:.1f} px luminance difference)")
            return sim_left, sim_right

    base_scene = create_rich_synthetic_scene(h=600, w=1000)
    yy, xx = np.mgrid[0:h_crop, 0:w_crop]

    # --- Left View Extraction (Heavily Underexposed) ---
    left_raw = base_scene[50:50 + h_crop, 50:50 + w_crop].astype(np.float32)

    if extreme_exposure:
        dist_norm = ((xx - w_crop / 2.0) / (w_crop / 2.0)) ** 2 + ((yy - h_crop / 2.0) / (h_crop / 2.0)) ** 2
        vignette = 1.0 - 0.25 * dist_norm
        left_photometric = left_raw * vignette[:, :, None] * 0.38
    else:
        dist_norm = ((xx - w_crop / 2.0) / (w_crop / 2.0)) ** 2 + ((yy - h_crop / 2.0) / (h_crop / 2.0)) ** 2
        vignette = 1.0 - 0.12 * dist_norm
        left_photometric = left_raw * vignette[:, :, None] * 1.04

    np.random.seed(101)
    left_noisy = left_photometric + np.random.normal(0.0, 3.0, left_photometric.shape)
    sim_left = np.clip(left_noisy, 0, 255).astype(np.uint8)

    # --- Right View Extraction (Heavily Overexposed) ---
    M_rot = cv2.getRotationMatrix2D((base_scene.shape[1] / 2.0, base_scene.shape[0] / 2.0), -3.5, 1.0)
    base_warped = cv2.warpAffine(base_scene, M_rot, (base_scene.shape[1], base_scene.shape[0]), borderValue=(245, 245, 245))

    right_raw = base_warped[55:55 + h_crop, 370:370 + w_crop].astype(np.float32)

    if extreme_exposure:
        lighting_gradient = 1.55 + 0.25 * (xx / float(w_crop))
        right_photometric = right_raw * lighting_gradient[:, :, None]
    else:
        lighting_gradient = 0.93 + 0.12 * (xx / float(w_crop))
        right_photometric = right_raw * lighting_gradient[:, :, None]

    np.random.seed(202)
    right_noisy = right_photometric + np.random.normal(0.0, 4.0, right_photometric.shape)
    sim_right = np.clip(right_noisy, 0, 255).astype(np.uint8)

    cv2.imwrite(path_l, sim_left)
    cv2.imwrite(path_r, sim_right)

    if os.path.exists(ARTIFACT_DIR):
        for fname in ["sim_left.png", "sim_right.png"]:
            src = os.path.join(WORKSPACE_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ARTIFACT_DIR, fname))

    mean_l = float(sim_left.mean())
    mean_r = float(sim_right.mean())
    ratio = mean_r / mean_l if mean_l > 0 else float("inf")
    print(f"Generated Images with Extreme Exposure Disparity:")
    print(f"  - sim_left.png  mean intensity: {mean_l:.1f} / 255 (deep underexposure)")
    print(f"  - sim_right.png mean intensity: {mean_r:.1f} / 255 (high overexposure)")
    print(f"  - Brightness Ratio: {ratio:.2f}x ({mean_r - mean_l:.1f} px luminance difference)")

    return sim_left, sim_right


def match_features(img_l, img_r, ratio_thresh: float = 0.75):
    """Detect SIFT features with tuned contrast threshold and match using Lowe's ratio test."""
    sift = cv2.SIFT_create(contrastThreshold=0.02)
    kp_l, des_l = sift.detectAndCompute(img_l, None)
    kp_r, des_r = sift.detectAndCompute(img_r, None)

    print(f"SIFT Keypoints: Left = {len(kp_l)}, Right = {len(kp_r)}")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = matcher.knnMatch(des_l, des_r, k=2)
    good_matches = [m for m, n in knn_matches if m.distance < ratio_thresh * n.distance]
    print(f"Candidate Matches (Lowe's ratio < {ratio_thresh}): {len(good_matches)}")

    return kp_l, kp_r, good_matches


def compute_exposure_direction_comparison(img_l, img_r, kp_l, kp_r, matches, max_draw_matches: int = 60, pad: int = 20):
    """
    Perform homography registration, then evaluate linear alpha blending under two compensation strategies:
    1. Dark-Matched Version (Previous): Dimming the brighter image down to the dark image floor (~36 intensity).
    2. Well-Lit Version (Updated): Brightening the darker image up toward the bright image (~186 intensity).
    Assemble a side-by-side comparison canvas highlighting overlap boundaries.
    """
    pts_l = np.float32([kp_l[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_r = np.float32([kp_r[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(pts_r, pts_l, cv2.RANSAC, ransacReprojThreshold=3.0)
    inliers = [m for idx, m in enumerate(matches) if inlier_mask[idx][0] == 1]
    inliers.sort(key=lambda m: m.distance)
    inlier_pct = len(inliers) / len(matches) * 100 if len(matches) > 0 else 0.0

    scale = math.hypot(H[0, 0], H[0, 1])
    angle_deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
    tx, ty = H[0, 2], H[1, 2]

    print("\n" + "=" * 68)
    print("GEOMETRIC ALIGNMENT & HOMOGRAPHY RECOVERY")
    print("=" * 68)
    print(f"Inliers Kept: {len(inliers)} / {len(matches)} ({inlier_pct:.1f}%)")
    print(f"Recovered Rotation: {angle_deg:.2f} deg (Ground Truth: ~ -3.5 deg)")
    print(f"Recovered Scale:    {scale:.4f}")
    print(f"Recovered Shift:    tx = {tx:.2f} px, ty = {ty:.2f} px")
    print("=" * 68 + "\n")

    h_l, w_l = img_l.shape[:2]
    h_r, w_r = img_r.shape[:2]

    corners_r = np.float32([[0, 0], [w_r, 0], [w_r, h_r], [0, h_r]]).reshape(-1, 1, 2)
    warped_corners_r = cv2.perspectiveTransform(corners_r, H)
    corners_l = np.float32([[0, 0], [w_l, 0], [w_l, h_l], [0, h_l]]).reshape(-1, 1, 2)

    all_corners = np.concatenate((corners_l, warped_corners_r), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    canvas_w = int(x_max - x_min + pad * 2)
    canvas_h = int(y_max - y_min + pad * 2)
    offset_x = int(-x_min + pad)
    offset_y = int(-y_min + pad)

    H_trans = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]], dtype=np.float64)
    H_total = H_trans.dot(H)

    # Warp right image onto canvas
    canvas_r = cv2.warpPerspective(img_r, H_total, (canvas_w, canvas_h), borderValue=(0, 0, 0), flags=cv2.INTER_LINEAR)
    mask_r = cv2.warpPerspective(np.ones((h_r, w_r), dtype=np.uint8) * 255, H_total, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST) > 0

    # Place left image onto canvas
    canvas_l = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas_l[offset_y:offset_y + h_l, offset_x:offset_x + w_l] = img_l
    mask_l = np.zeros((canvas_h, canvas_w), dtype=bool)
    mask_l[offset_y:offset_y + h_l, offset_x:offset_x + w_l] = True

    overlap = mask_l & mask_r
    only_l = mask_l & (~mask_r)
    only_r = mask_r & (~mask_l)

    overlap_xs = np.where(overlap)[1]
    x_overlap_start = int(overlap_xs.min())
    x_overlap_end = int(overlap_xs.max())
    overlap_width = x_overlap_end - x_overlap_start
    x_left_end = offset_x + w_l

    # Build linear alpha ramp across the overlap span
    alpha_ramp = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    for x in range(canvas_w):
        if x <= x_overlap_start:
            alpha_ramp[:, x] = 0.0
        elif x >= x_overlap_end:
            alpha_ramp[:, x] = 1.0
        else:
            alpha_ramp[:, x] = (x - x_overlap_start) / float(overlap_width)

    # Overlap statistics
    l_ov = canvas_l[overlap].astype(np.float32)
    r_ov = canvas_r[overlap].astype(np.float32)
    mean_l_overlap = l_ov.mean(axis=0)
    mean_r_overlap = r_ov.mean(axis=0)

    # Photometric gains
    gain_darken_r = mean_l_overlap / (mean_r_overlap + 1e-6)   # Dims Right (~0.194x)
    gain_brighten_l = mean_r_overlap / (mean_l_overlap + 1e-6) # Brightens Left (~5.14x)

    print("=" * 68)
    print("PHOTOMETRIC EXPOSURE COMPENSATION: WELL-LIT VS DARK-MATCHED")
    print("=" * 68)
    print(f"Overlap Left Mean Intensity:   B={mean_l_overlap[0]:.1f}, G={mean_l_overlap[1]:.1f}, R={mean_l_overlap[2]:.1f}")
    print(f"Overlap Right Mean Intensity:  B={mean_r_overlap[0]:.1f}, G={mean_r_overlap[1]:.1f}, R={mean_r_overlap[2]:.1f}")
    print(f"Gain to Brighten Left (L -> R): B={gain_brighten_l[0]:.3f}, G={gain_brighten_l[1]:.3f}, R={gain_brighten_l[2]:.3f} (Mean: {gain_brighten_l.mean():.2f}x)")
    print(f"Gain to Darken Right  (R -> L): B={gain_darken_r[0]:.3f}, G={gain_darken_r[1]:.3f}, R={gain_darken_r[2]:.3f} (Mean: {gain_darken_r.mean():.4f}x)")

    # =========================================================================
    # 1. DARK-MATCHED VERSION (Previous: Dimming brighter right image to dark left)
    # =========================================================================
    canvas_r_dark = np.clip(canvas_r.astype(np.float32) * gain_darken_r[None, None, :], 0, 255).astype(np.uint8)
    blend_dark = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    blend_dark[only_l] = canvas_l[only_l]
    blend_dark[only_r] = canvas_r_dark[only_r]
    blend_dark[overlap] = np.clip(
        canvas_l.astype(np.float32) * (1.0 - alpha_ramp[:, :, None]) +
        canvas_r_dark.astype(np.float32) * alpha_ramp[:, :, None],
        0, 255
    ).astype(np.uint8)[overlap]
    mean_dark_panorama = float(blend_dark[mask_l | mask_r].mean())

    # =========================================================================
    # 2. WELL-LIT VERSION (Updated: Brightening darker left image to bright right)
    # =========================================================================
    canvas_l_bright = np.clip(canvas_l.astype(np.float32) * gain_brighten_l[None, None, :], 0, 255).astype(np.uint8)
    blend_well_lit = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    blend_well_lit[only_l] = canvas_l_bright[only_l]
    blend_well_lit[only_r] = canvas_r[only_r]
    blend_well_lit[overlap] = np.clip(
        canvas_l_bright.astype(np.float32) * (1.0 - alpha_ramp[:, :, None]) +
        canvas_r.astype(np.float32) * alpha_ramp[:, :, None],
        0, 255
    ).astype(np.uint8)[overlap]
    mean_bright_panorama = float(blend_well_lit[mask_l | mask_r].mean())

    print(f"Overall Panorama Luminance: Dark-Matched = {mean_dark_panorama:.1f} px | Well-Lit = {mean_bright_panorama:.1f} px")
    print("=" * 68 + "\n")

    # =========================================================================
    # 3. BALANCED MIDTONE VERSION (Shifted/Scaled to Median ~128 with Clipping Protection)
    # =========================================================================
    # Using the unclipped dark-matched blend as the pristine photometric baseline
    # (median = 38.0, max = 90.0, 0 clipped pixels).
    valid_dark = blend_dark[mask_l | mask_r].astype(np.float32)
    med_dark_panorama = float(np.median(valid_dark))
    target_median = 128.0
    scale_median128 = target_median / (med_dark_panorama + 1e-6)

    # Soft-knee highlight compression function:
    # Linear below knee (195 px), maintaining full natural contrast in shadows and midtones.
    # Smooth hyperbolic tangent compression above knee, asymptotic to 255 px (0.00% hard clipping).
    def soft_knee_compress(img_float, knee: float = 195.0, max_val: float = 255.0):
        out = img_float.copy()
        above = img_float > knee
        span = max_val - knee
        out[above] = knee + span * np.tanh((img_float[above] - knee) / span)
        return out

    blend_mid_linear = blend_dark.astype(np.float32) * scale_median128
    blend_median128_float = soft_knee_compress(blend_mid_linear, knee=195.0, max_val=255.0)
    blend_median128 = np.clip(blend_median128_float, 0, 255).astype(np.uint8)
    blend_median128[~(mask_l | mask_r)] = 0

    valid_mid = blend_median128[mask_l | mask_r]
    med_mid_panorama = float(np.median(valid_mid))
    mean_mid_panorama = float(np.mean(valid_mid))
    clip_rate_mid = float(np.mean(valid_mid >= 255) * 100.0)

    # Affine shift & scale bounded strictly into [0, 255] (y = s * x + shift)
    max_d = float(np.max(valid_dark))
    min_d = float(np.min(valid_dark))
    s_affine = min(128.0 / (med_dark_panorama - min_d + 1e-6), 127.0 / (max_d - med_dark_panorama + 1e-6))
    shift_affine = 128.0 - s_affine * med_dark_panorama
    blend_affine = np.clip(s_affine * blend_dark.astype(np.float32) + shift_affine, 0, 255).astype(np.uint8)
    blend_affine[~(mask_l | mask_r)] = 0
    valid_affine = blend_affine[mask_l | mask_r]
    med_affine = float(np.median(valid_affine))
    mean_affine = float(np.mean(valid_affine))
    min_affine = int(np.min(valid_affine))
    max_affine = int(np.max(valid_affine))
    clip_rate_affine = float(np.mean(valid_affine >= 255) * 100.0)

    min_mid = int(np.min(valid_mid))
    max_mid = int(np.max(valid_mid))

    # Calculate statistics for Well-Lit and Dark-Matched
    valid_bright = blend_well_lit[mask_l | mask_r]
    med_bright_panorama = float(np.median(valid_bright))
    clip_rate_bright = float(np.mean(valid_bright >= 255) * 100.0)
    clip_rate_dark = float(np.mean(valid_dark >= 255) * 100.0)

    print("=" * 68)
    print("MEDIAN ~128 NORMALIZATION: MEDIAN-ONLY VS AFFINE-ADJUSTED")
    print("=" * 68)
    print(f"Target Median:                   {target_median:.1f} px")
    print(f"Photometric Base Scale:          {scale_median128:.4f}x (from dark baseline median {med_dark_panorama:.1f})")
    print(f"A. Median-Only Brightness Align: Median = {med_mid_panorama:.1f} px | Mean = {mean_mid_panorama:.1f} px | Min = {min_mid} px (True Black) | Max = {max_mid} px | Clipped = {clip_rate_mid:.2f}%")
    print(f"B. Affine-Adjusted Alignment:    Median = {med_affine:.1f} px | Mean = {mean_affine:.1f} px | Min = {min_affine} px (Lifted Floor) | Max = {max_affine} px | Clipped = {clip_rate_affine:.2f}%")
    print(f"   Affine Parameters:            Scale = {s_affine:.3f}x, Shift = {shift_affine:+.1f} px")
    print("=" * 68 + "\n")

    # ----------------------------------------------------
    # Highlight Overlap Boundaries
    # ----------------------------------------------------
    warped_poly_r = cv2.perspectiveTransform(corners_r, H_total).astype(np.int32)

    def highlight_boundaries(base_img):
        annotated = base_img.copy()
        # Red line: Right edge where Left Image ends
        cv2.line(annotated, (x_left_end, offset_y), (x_left_end, offset_y + h_l), (0, 0, 255), 2, cv2.LINE_AA)
        # Yellow contour: Warped boundary of Right Image
        cv2.polylines(annotated, [warped_poly_r], True, (0, 220, 255), 2, cv2.LINE_AA)
        return annotated

    dark_annotated = highlight_boundaries(blend_dark)
    well_lit_annotated = highlight_boundaries(blend_well_lit)
    median128_annotated = highlight_boundaries(blend_median128)
    affine_annotated = highlight_boundaries(blend_affine)

    # ----------------------------------------------------
    # Dedicated 2-Panel Side-by-Side: Median-Only vs Affine-Adjusted
    # ----------------------------------------------------
    header_h = 65
    footer_h = 52
    spacing = 20
    comp_w_2p = canvas_w * 2 + spacing * 3
    comp_h = canvas_h + header_h + footer_h
    comparison_canvas_median_vs_affine = np.full((comp_h, comp_w_2p, 3), 245, dtype=np.uint8)

    # Panel 1: Median-Only Brightness Alignment (Left)
    p1_2p_x = spacing
    comparison_canvas_median_vs_affine[header_h:header_h + canvas_h, p1_2p_x:p1_2p_x + canvas_w] = median128_annotated
    cv2.putText(
        comparison_canvas_median_vs_affine,
        f"A. Median-Only Brightness Alignment (Gain x{scale_median128:.3f} + Soft-Knee)",
        (p1_2p_x + 10, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (10, 120, 25),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        comparison_canvas_median_vs_affine,
        f"Median: {med_mid_panorama:.1f} | Mean: {mean_mid_panorama:.1f} | Min: {min_mid} (True Black) | Max: {max_mid} | Clipped: {clip_rate_mid:.2f}%",
        (p1_2p_x + 10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (40, 40, 40),
        1,
        cv2.LINE_AA
    )

    # Panel 2: Affine-Adjusted Version (Right)
    p2_2p_x = p1_2p_x + canvas_w + spacing
    comparison_canvas_median_vs_affine[header_h:header_h + canvas_h, p2_2p_x:p2_2p_x + canvas_w] = affine_annotated
    cv2.putText(
        comparison_canvas_median_vs_affine,
        f"B. Affine-Adjusted Version (Linear Dynamic Range: s={s_affine:.3f}, shift={shift_affine:+.1f} px)",
        (p2_2p_x + 10, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (120, 40, 10),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        comparison_canvas_median_vs_affine,
        f"Median: {med_affine:.1f} | Mean: {mean_affine:.1f} | Min: {min_affine} (Lifted Floor) | Max: {max_affine} | Clipped: {clip_rate_affine:.2f}%",
        (p2_2p_x + 10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (40, 40, 40),
        1,
        cv2.LINE_AA
    )

    # Footer for 2-panel
    y_leg = header_h + canvas_h + 34
    cv2.rectangle(comparison_canvas_median_vs_affine, (spacing + 10, y_leg - 14), (spacing + 28, y_leg + 4), (0, 0, 255), -1)
    cv2.putText(comparison_canvas_median_vs_affine, f"Left Image Edge (x={x_left_end} px)", (spacing + 36, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(comparison_canvas_median_vs_affine, (spacing + 320, y_leg - 14), (spacing + 338, y_leg + 4), (0, 220, 255), -1)
    cv2.putText(comparison_canvas_median_vs_affine, f"Right Boundary ({overlap_width} px overlap)", (spacing + 346, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)

    stat_text_2p = "Both at Median 128.0 px with 0% clipping: Median-Only keeps deep black contrast; Affine keeps linear tone transfer."
    cv2.putText(comparison_canvas_median_vs_affine, stat_text_2p, (comp_w_2p - 1050, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)

    # ----------------------------------------------------
    # 3-Panel Side-by-Side Comparison Canvas Construction
    # ----------------------------------------------------
    comp_w_3p = canvas_w * 3 + spacing * 4
    comparison_canvas_3way = np.full((comp_h, comp_w_3p, 3), 245, dtype=np.uint8)

    # Panel 1: Dark-Matched Version (Left)
    p1_3p_x = spacing
    comparison_canvas_3way[header_h:header_h + canvas_h, p1_3p_x:p1_3p_x + canvas_w] = dark_annotated
    cv2.putText(
        comparison_canvas_3way,
        f"1. Previous: Dark-Matched (Median ~{med_dark_panorama:.1f}, Mean ~{mean_dark_panorama:.1f})",
        (p1_3p_x + 10, 42),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (20, 20, 20),
        2,
        cv2.LINE_AA
    )

    # Panel 2: Well-Lit Version (Center)
    p2_3p_x = p1_3p_x + canvas_w + spacing
    comparison_canvas_3way[header_h:header_h + canvas_h, p2_3p_x:p2_3p_x + canvas_w] = well_lit_annotated
    cv2.putText(
        comparison_canvas_3way,
        f"2. Well-Lit (Median ~{med_bright_panorama:.1f}, Clipped: {clip_rate_bright:.1f}%)",
        (p2_3p_x + 10, 42),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (20, 20, 20),
        2,
        cv2.LINE_AA
    )

    # Panel 3: Median ~128 Normalized Version (Right)
    p3_3p_x = p2_3p_x + canvas_w + spacing
    comparison_canvas_3way[header_h:header_h + canvas_h, p3_3p_x:p3_3p_x + canvas_w] = median128_annotated
    cv2.putText(
        comparison_canvas_3way,
        f"3. Median ~128 (Median {med_mid_panorama:.1f}, Clipped: {clip_rate_mid:.2f}%)",
        (p3_3p_x + 10, 42),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (10, 120, 25),
        2,
        cv2.LINE_AA
    )

    # Legend in Footer for 3-panel
    cv2.rectangle(comparison_canvas_3way, (spacing + 10, y_leg - 14), (spacing + 28, y_leg + 4), (0, 0, 255), -1)
    cv2.putText(comparison_canvas_3way, f"Left Image Edge (x = {x_left_end} px)", (spacing + 36, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(comparison_canvas_3way, (spacing + 340, y_leg - 14), (spacing + 358, y_leg + 4), (0, 220, 255), -1)
    cv2.putText(comparison_canvas_3way, f"Right Image Boundary (Overlap Span = {overlap_width} px)", (spacing + 366, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA)
    stat_text_3p = f"Clipping Protection: Soft-Knee Roll-Off (knee=195 px) | Zero Clipped Px ({clip_rate_mid:.2f}%) vs Well-Lit ({clip_rate_bright:.1f}%)"
    cv2.putText(comparison_canvas_3way, stat_text_3p, (comp_w_3p - 950, y_leg), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)

    drawn_matches = inliers[:max_draw_matches]
    match_img = cv2.drawMatches(
        img1=img_l,
        keypoints1=kp_l,
        img2=img_r,
        keypoints2=kp_r,
        matches1to2=drawn_matches,
        outImg=None,
        matchColor=(0, 220, 40),
        singlePointColor=(0, 40, 230),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return {
        "blend_dark": blend_dark,
        "blend_well_lit": blend_well_lit,
        "blend_median128": blend_median128,
        "blend_affine": blend_affine,
        "dark_annotated": dark_annotated,
        "well_lit_annotated": well_lit_annotated,
        "median128_annotated": median128_annotated,
        "affine_annotated": affine_annotated,
        "comparison_canvas_3way": comparison_canvas_3way,
        "comparison_canvas_median_vs_affine": comparison_canvas_median_vs_affine,
        "match_img": match_img,
        "overlap_xs": (x_overlap_start, x_overlap_end),
        "overlap_width": overlap_width,
        "overlap_px": int(np.sum(overlap)),
        "mean_dark_panorama": mean_dark_panorama,
        "mean_bright_panorama": mean_bright_panorama,
        "mean_mid_panorama": mean_mid_panorama,
        "mean_affine": mean_affine,
        "med_dark_panorama": med_dark_panorama,
        "med_bright_panorama": med_bright_panorama,
        "med_mid_panorama": med_mid_panorama,
        "med_affine": med_affine,
        "min_mid": min_mid,
        "max_mid": max_mid,
        "min_affine": min_affine,
        "max_affine": max_affine,
        "clip_rate_dark": clip_rate_dark,
        "clip_rate_bright": clip_rate_bright,
        "clip_rate_mid": clip_rate_mid,
        "clip_rate_affine": clip_rate_affine,
        "scale_median128": scale_median128,
        "s_affine": s_affine,
        "shift_affine": shift_affine,
        "gain_brighten_l": gain_brighten_l,
        "gain_darken_r": gain_darken_r,
        "inliers": inliers,
        "rotation": angle_deg,
        "scale": scale,
        "tx": tx,
        "ty": ty,
        "valid_mask": (mask_l | mask_r)
    }


def main():
    parser = argparse.ArgumentParser(description="Partially overlapping textured image synthesis with direct comparison of Median-Only vs Affine-Adjusted alignment.")
    parser.add_argument("--force-regenerate", action="store_true", default=False, help="Force regenerate synthetic images with extreme exposure difference")
    parser.add_argument("--max-matches", type=int, default=60, help="Number of match lines to render (default: 60)")
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive matplotlib window")
    args = parser.parse_args()

    # 1. Load or generate synthetic images with extreme exposure disparity (~5.1x ratio)
    sim_left, sim_right = generate_overlapping_pair(extreme_exposure=True, force=args.force_regenerate)

    # 2. Feature detection and matching
    kp_l, kp_r, matches = match_features(sim_left, sim_right)

    # 3. Compute Dark-Matched, Well-Lit, Median-Only, and Affine-Adjusted linear blends
    res = compute_exposure_direction_comparison(sim_left, sim_right, kp_l, kp_r, matches, max_draw_matches=args.max_matches)

    # 4. Save image outputs
    path_median128 = os.path.join(WORKSPACE_DIR, "sim_blend_median128.png")
    path_affine = os.path.join(WORKSPACE_DIR, "sim_blend_median128_affine.png")
    path_well_lit = os.path.join(WORKSPACE_DIR, "sim_blend_well_lit.png")
    path_dark = os.path.join(WORKSPACE_DIR, "sim_blend_dark_matched.png")
    path_comp_med_vs_aff = os.path.join(WORKSPACE_DIR, "sim_median_vs_affine_comparison.png")
    path_comp3 = os.path.join(WORKSPACE_DIR, "sim_exposure_3way_comparison.png")
    path_matches = os.path.join(WORKSPACE_DIR, "sim_matches.png")
    path_hist = os.path.join(WORKSPACE_DIR, "sim_exposure_histogram_analysis.png")
    path_analysis_2x2 = os.path.join(WORKSPACE_DIR, "sim_median_vs_affine_analysis.png")

    cv2.imwrite(path_median128, res["blend_median128"])
    cv2.imwrite(path_affine, res["blend_affine"])
    cv2.imwrite(path_well_lit, res["blend_well_lit"])
    cv2.imwrite(path_dark, res["blend_dark"])
    cv2.imwrite(path_comp_med_vs_aff, res["comparison_canvas_median_vs_affine"])
    cv2.imwrite(path_comp3, res["comparison_canvas_3way"])
    cv2.imwrite(path_matches, res["match_img"])

    print(f"Saved Median-Only blend (soft-knee protected): {path_median128}")
    print(f"Saved Affine-Adjusted blend (linear bounded):  {path_affine}")
    print(f"Saved Side-by-Side Comparison Canvas:          {path_comp_med_vs_aff}")
    print(f"Saved 3-Way Exposure Comparison Canvas:        {path_comp3}")
    print(f"Saved Feature Matches:                         {path_matches}")

    # Generate 2x2 comparison figure (Panoramas + Direct Histograms)
    mask = res["valid_mask"]
    vals_mid = res["blend_median128"][mask].ravel()
    vals_affine = res["blend_affine"][mask].ravel()
    vals_dark = res["blend_dark"][mask].ravel()
    vals_bright = res["blend_well_lit"][mask].ravel()

    bins = np.linspace(0, 255, 65)

    # 1. 2x2 Side-by-Side Comparison Figure: Median-Only vs Affine-Adjusted
    fig_side_by_side, axes_sbs = plt.subplots(2, 2, figsize=(20, 10))

    # Row 1: Panoramas Side-by-Side
    axes_sbs[0, 0].imshow(cv2.cvtColor(res["median128_annotated"], cv2.COLOR_BGR2RGB))
    axes_sbs[0, 0].set_title(
        f"A. Median-Only Brightness Alignment (Soft-Knee Clipping Protection)\n"
        f"Scale = {res['scale_median128']:.3f}x | Median = {res['med_mid_panorama']:.1f} px | Mean = {res['mean_mid_panorama']:.1f} px\n"
        f"Min = {res['min_mid']} px (True Blacks Preserved) | Max = {res['max_mid']} px | Clipped = {res['clip_rate_mid']:.2f}%",
        fontsize=10,
        fontweight="bold",
        color="darkgreen",
        pad=8
    )
    axes_sbs[0, 0].axis("off")

    axes_sbs[0, 1].imshow(cv2.cvtColor(res["affine_annotated"], cv2.COLOR_BGR2RGB))
    axes_sbs[0, 1].set_title(
        f"B. Affine-Adjusted Alignment (Linear Dynamic Range Bounded)\n"
        f"Scale = {res['s_affine']:.3f}x, Shift = {res['shift_affine']:+.1f} px | Median = {res['med_affine']:.1f} px | Mean = {res['mean_affine']:.1f} px\n"
        f"Min = {res['min_affine']} px (Lifted Floor) | Max = {res['max_affine']} px | Clipped = {res['clip_rate_affine']:.2f}%",
        fontsize=10,
        fontweight="bold",
        color="navy",
        pad=8
    )
    axes_sbs[0, 1].axis("off")

    # Row 2: Histograms Side-by-Side
    axes_sbs[1, 0].hist(vals_mid, bins=bins, color="#2ca02c", alpha=0.85, edgecolor="none", density=True)
    axes_sbs[1, 0].axvline(res['med_mid_panorama'], color="red", linestyle="--", linewidth=2, label=f"Median: {res['med_mid_panorama']:.1f} px")
    axes_sbs[1, 0].axvline(res['min_mid'], color="black", linestyle=":", linewidth=1.5, label=f"True Black: {res['min_mid']} px")
    axes_sbs[1, 0].axvspan(195, 255, color="green", alpha=0.2, label=f"Soft-Knee Rolloff ({res['clip_rate_mid']:.2f}% Clipped)")
    axes_sbs[1, 0].set_title("Intensity Distribution: Median-Only Alignment", fontsize=10, fontweight="bold", color="darkgreen")
    axes_sbs[1, 0].set_xlabel("Pixel Intensity [0 .. 255]")
    axes_sbs[1, 0].set_ylabel("Normalized Density")
    axes_sbs[1, 0].set_xlim(0, 255)
    axes_sbs[1, 0].legend(loc="upper left")
    axes_sbs[1, 0].grid(True, alpha=0.3)

    axes_sbs[1, 1].hist(vals_affine, bins=bins, color="#1f77b4", alpha=0.85, edgecolor="none", density=True)
    axes_sbs[1, 1].axvline(res['med_affine'], color="red", linestyle="--", linewidth=2, label=f"Median: {res['med_affine']:.1f} px")
    axes_sbs[1, 1].axvline(res['min_affine'], color="orange", linestyle="-.", linewidth=2, label=f"Lifted Shadow Floor: {res['min_affine']} px")
    axes_sbs[1, 1].set_title("Intensity Distribution: Affine-Adjusted Alignment", fontsize=10, fontweight="bold", color="navy")
    axes_sbs[1, 1].set_xlabel("Pixel Intensity [0 .. 255]")
    axes_sbs[1, 1].set_xlim(0, 255)
    axes_sbs[1, 1].legend(loc="upper left")
    axes_sbs[1, 1].grid(True, alpha=0.3)

    fig_side_by_side.suptitle(
        "Direct Comparison: Median-Only Brightness Alignment vs Affine-Adjusted Alignment (Both Median = 128.0 px)",
        fontsize=13,
        fontweight="bold",
        y=0.98
    )
    fig_side_by_side.tight_layout()
    fig_side_by_side.savefig(path_analysis_2x2, dpi=140, bbox_inches="tight")
    print(f"Saved side-by-side analysis figure:            {path_analysis_2x2}")

    # 2. Also save full 3-way histogram analysis figure
    fig_hist, axes_h = plt.subplots(2, 3, figsize=(20, 10))
    axes_h[0, 0].imshow(cv2.cvtColor(res["dark_annotated"], cv2.COLOR_BGR2RGB))
    axes_h[0, 0].set_title(f"1. Dark-Matched Version\nMedian: {res['med_dark_panorama']:.1f} px | Mean: {res['mean_dark_panorama']:.1f} px", fontsize=11, fontweight="bold")
    axes_h[0, 0].axis("off")
    axes_h[0, 1].imshow(cv2.cvtColor(res["well_lit_annotated"], cv2.COLOR_BGR2RGB))
    axes_h[0, 1].set_title(f"2. Well-Lit Version\nMedian: {res['med_bright_panorama']:.1f} px | Clipped at 255: {res['clip_rate_bright']:.1f}%", fontsize=11, fontweight="bold")
    axes_h[0, 1].axis("off")
    axes_h[0, 2].imshow(cv2.cvtColor(res["median128_annotated"], cv2.COLOR_BGR2RGB))
    axes_h[0, 2].set_title(f"3. Median ~128 Normalized\nMedian: {res['med_mid_panorama']:.1f} px | Clipped at 255: {res['clip_rate_mid']:.2f}%", fontsize=11, fontweight="bold", color="darkgreen")
    axes_h[0, 2].axis("off")

    axes_h[1, 0].hist(vals_dark, bins=bins, color="#2b5c8f", alpha=0.85, edgecolor="none", density=True)
    axes_h[1, 0].axvline(res['med_dark_panorama'], color="red", linestyle="--", linewidth=2, label=f"Median: {res['med_dark_panorama']:.1f}")
    axes_h[1, 0].set_title("Intensity Distribution: Dark-Matched", fontsize=10)
    axes_h[1, 0].set_xlabel("Pixel Intensity [0 .. 255]")
    axes_h[1, 0].set_ylabel("Normalized Density")
    axes_h[1, 0].set_xlim(0, 255)
    axes_h[1, 0].legend(loc="upper right")
    axes_h[1, 0].grid(True, alpha=0.3)

    axes_h[1, 1].hist(vals_bright, bins=bins, color="#d95f02", alpha=0.85, edgecolor="none", density=True)
    axes_h[1, 1].axvline(res['med_bright_panorama'], color="red", linestyle="--", linewidth=2, label=f"Median: {res['med_bright_panorama']:.1f}")
    axes_h[1, 1].axvspan(250, 255, color="red", alpha=0.25, label=f"Clipped: {res['clip_rate_bright']:.1f}%")
    axes_h[1, 1].set_title("Intensity Distribution: Well-Lit (Highlight Saturation)", fontsize=10)
    axes_h[1, 1].set_xlabel("Pixel Intensity [0 .. 255]")
    axes_h[1, 1].set_xlim(0, 255)
    axes_h[1, 1].legend(loc="upper left")
    axes_h[1, 1].grid(True, alpha=0.3)

    axes_h[1, 2].hist(vals_mid, bins=bins, color="#2ca02c", alpha=0.85, edgecolor="none", density=True)
    axes_h[1, 2].axvline(res['med_mid_panorama'], color="red", linestyle="--", linewidth=2, label=f"Median: {res['med_mid_panorama']:.1f}")
    axes_h[1, 2].axvspan(195, 255, color="green", alpha=0.2, label=f"Soft-Knee Zone ({res['clip_rate_mid']:.2f}% clipped)")
    axes_h[1, 2].set_title("Intensity Distribution: Median ~128 (Clipping-Protected)", fontsize=10, fontweight="bold", color="darkgreen")
    axes_h[1, 2].set_xlabel("Pixel Intensity [0 .. 255]")
    axes_h[1, 2].set_xlim(0, 255)
    axes_h[1, 2].legend(loc="upper left")
    axes_h[1, 2].grid(True, alpha=0.3)

    fig_hist.tight_layout()
    fig_hist.savefig(path_hist, dpi=140, bbox_inches="tight")
    plt.close(fig_hist)
    print(f"Saved 3-way histogram analysis figure:         {path_hist}")

    # Mirror all outputs to artifact directory
    if os.path.exists(ARTIFACT_DIR):
        artifact_files = [
            "sim_left.png",
            "sim_right.png",
            "sim_blend_median128.png",
            "sim_blend_median128_affine.png",
            "sim_median_vs_affine_comparison.png",
            "sim_median_vs_affine_analysis.png",
            "sim_blend_well_lit.png",
            "sim_blend_dark_matched.png",
            "sim_exposure_3way_comparison.png",
            "sim_exposure_histogram_analysis.png",
            "sim_matches.png"
        ]
        for fname in artifact_files:
            src = os.path.join(WORKSPACE_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ARTIFACT_DIR, fname))

    # 5. Interactive Display
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig_side_by_side)


if __name__ == "__main__":
    main()
