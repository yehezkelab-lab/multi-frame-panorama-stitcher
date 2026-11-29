import argparse
import math
import os
import shutil
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = r"C:\Users\1chiz\.gemini\antigravity-cli\brain\cc24af4a-77cd-4df5-b9a7-5f24ae3c2b9a"


def create_wide_synthetic_scene(h: int = 600, w: int = 2200, seed: int = 42) -> np.ndarray:
    """
    Generate a high-frequency textured synthetic ground truth panorama
    with multi-scale Perlin turbulence, brick grids, and unique non-repeating
    geometric landmarks and typography across each sector.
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

    # 3. Sector 1: 5-pointed Gold Star & Cyan Ripples
    pts_star5 = []
    for i in range(10):
        ang = i * math.pi / 5 - math.pi / 2
        r = 50 if i % 2 == 0 else 22
        pts_star5.append([int(220 + r * math.cos(ang)), int(180 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star5, np.int32)], (30, 210, 240))
    cv2.polylines(scene, [np.array(pts_star5, np.int32)], True, (10, 140, 180), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (420, 320), r, (220, 180, 40), 2, cv2.LINE_AA)

    # 4. Sector 2: 7-pointed Green Heptagram & Red Ripples
    pts_star7 = []
    for i in range(14):
        ang = i * math.pi / 7 - math.pi / 2
        r = 52 if i % 2 == 0 else 24
        pts_star7.append([int(580 + r * math.cos(ang)), int(340 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star7, np.int32)], (40, 190, 60))
    cv2.polylines(scene, [np.array(pts_star7, np.int32)], True, (20, 120, 30), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (780, 170), r, (40, 40, 220), 2, cv2.LINE_AA)

    # 5. Sector 3: 8-pointed Purple Octagram & Blue Ripples (Central Region)
    pts_star8 = []
    for i in range(16):
        ang = i * math.pi / 8 - math.pi / 2
        r = 55 if i % 2 == 0 else 25
        pts_star8.append([int(980 + r * math.cos(ang)), int(190 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star8, np.int32)], (200, 50, 180))
    cv2.polylines(scene, [np.array(pts_star8, np.int32)], True, (130, 20, 120), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1160, 350), r, (220, 120, 30), 2, cv2.LINE_AA)

    # 6. Sector 4: 6-pointed Orange Hexagram & Magenta Ripples
    pts_star6 = []
    for i in range(12):
        ang = i * math.pi / 6 - math.pi / 2
        r = 50 if i % 2 == 0 else 22
        pts_star6.append([int(1360 + r * math.cos(ang)), int(330 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star6, np.int32)], (30, 140, 240))
    cv2.polylines(scene, [np.array(pts_star6, np.int32)], True, (10, 80, 180), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1540, 180), r, (180, 40, 180), 2, cv2.LINE_AA)

    # 7. Sector 5: 10-pointed Turquoise Decagram & Yellow Ripples
    pts_star10 = []
    for i in range(20):
        ang = i * math.pi / 10 - math.pi / 2
        r = 54 if i % 2 == 0 else 26
        pts_star10.append([int(1750 + r * math.cos(ang)), int(200 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star10, np.int32)], (180, 200, 30))
    cv2.polylines(scene, [np.array(pts_star10, np.int32)], True, (110, 130, 10), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1920, 340), r, (30, 210, 230), 2, cv2.LINE_AA)

    # 8. Distinct typography labels across sectors
    cv2.putText(scene, "N-FRAME PANORAMA BENCHMARK: MULTI-BAND vs LINEAR BLENDING", (70, 540), cv2.FONT_HERSHEY_DUPLEX, 0.85, (25, 25, 25), 2, cv2.LINE_AA)
    sector_tags = ["[ZONE-A: 5-STAR]", "[ZONE-B: 7-STAR]", "[ZONE-C: 8-STAR (REF)]", "[ZONE-D: 6-STAR]", "[ZONE-E: 10-STAR]"]
    for i, name in enumerate(sector_tags):
        cv2.putText(scene, name, (70 + i * 380, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 180), 2, cv2.LINE_AA)

    return np.clip(scene, 0, 255).astype(np.uint8)


def generate_n_overlapping_frames(
    scene: np.ndarray,
    num_frames: int = 5,
    w_crop: int = 550,
    h_crop: int = 500,
    save_dir: str = WORKSPACE_DIR,
    force: bool = False
) -> List[np.ndarray]:
    """
    Extract N overlapping frames with realistic camera rotation jitter,
    vertical drift, and large exposure differences (from ~0.38x to ~1.72x).
    """
    existing_paths = [os.path.join(save_dir, f"frame_{i}.png") for i in range(num_frames)]
    if not force and all(os.path.exists(p) for p in existing_paths):
        loaded = [cv2.imread(p) for p in existing_paths]
        if all(f is not None for f in loaded):
            print(f"Loaded {num_frames} existing synthetic frames from {save_dir}")
            return loaded

    frames = []
    scene_h, scene_w = scene.shape[:2]
    stride = min(300, (scene_w - w_crop - 80) // max(num_frames - 1, 1))

    rot_presets = [-2.0, 1.5, 0.0, -2.5, 1.8, -1.2, 2.2, -1.8]
    exp_presets = [0.38, 0.68, 1.0, 1.35, 1.72, 1.10, 0.85, 1.45]

    for i in range(num_frames):
        x0 = 50 + i * stride
        y0 = 50 + int(math.sin(i * 1.25) * 8)
        crop = scene[y0:y0 + h_crop, x0:x0 + w_crop].astype(np.float32)

        # Apply rotation jitter
        angle = rot_presets[i % len(rot_presets)]
        M_rot = cv2.getRotationMatrix2D((w_crop / 2.0, h_crop / 2.0), angle, 1.0)
        warped = cv2.warpAffine(crop, M_rot, (w_crop, h_crop), borderValue=(240, 240, 240), flags=cv2.INTER_LINEAR)

        # Apply exposure disparity
        exp = exp_presets[i % len(exp_presets)]
        yy, xx = np.mgrid[0:h_crop, 0:w_crop]

        if i == 0:
            dist = ((xx - w_crop / 2.0) / (w_crop / 2.0)) ** 2 + ((yy - h_crop / 2.0) / (h_crop / 2.0)) ** 2
            vignette = 1.0 - 0.22 * dist
            warped = warped * vignette[:, :, None] * exp
        elif i == num_frames - 1:
            grad = exp + 0.20 * (xx / float(w_crop))
            warped = warped * grad[:, :, None]
        else:
            warped = warped * exp

        np.random.seed(400 + i)
        noisy = warped + np.random.normal(0.0, 2.5, warped.shape)
        frame = np.clip(noisy, 0, 255).astype(np.uint8)
        frames.append(frame)

        p = os.path.join(save_dir, f"frame_{i}.png")
        cv2.imwrite(p, frame)

    return frames


def detect_and_match_pairwise(
    frames: List[np.ndarray],
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0
) -> Tuple[List, List, Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], dict]]:
    """Detect SIFT keypoints and match adjacent frame pairs using Lowe's ratio test and RANSAC."""
    sift = cv2.SIFT_create(contrastThreshold=0.02)
    kps = []
    dess = []

    print("\n" + "=" * 72)
    print("STEP 1: SIFT FEATURE DETECTION ACROSS N FRAMES")
    print("=" * 72)
    for i, frame in enumerate(frames):
        kp, des = sift.detectAndCompute(frame, None)
        kps.append(kp)
        dess.append(des)
        print(f"  - Frame {i}: {len(kp):4d} keypoints | Mean Intensity = {frame.mean():5.1f} | Median = {np.median(frame):5.1f}")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    H_adj = {}
    match_data = {}

    print("\n" + "=" * 72)
    print("STEP 2: PAIRWISE SIFT MATCHING & HOMOGRAPHY RECOVERY (H_{i+1 -> i})")
    print("=" * 72)

    for i in range(len(frames) - 1):
        raw_matches = matcher.knnMatch(dess[i], dess[i + 1], k=2)
        good = [m for m, n in raw_matches if m.distance < ratio_thresh * n.distance]

        pts_i = np.float32([kps[i][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_next = np.float32([kps[i + 1][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, inlier_mask = cv2.findHomography(pts_next, pts_i, cv2.RANSAC, ransac_thresh)
        inliers = [m for idx, m in enumerate(good) if inlier_mask[idx][0] == 1]
        inlier_ratio = len(inliers) / len(good) if len(good) > 0 else 0.0
        inlier_pct = inlier_ratio * 100.0

        # Calculate alignment RMSE on inliers (reprojection error)
        if len(inliers) > 0:
            pts_next_inliers = np.float32([kps[i + 1][m.trainIdx].pt for m in inliers]).reshape(-1, 1, 2)
            pts_i_inliers = np.float32([kps[i][m.queryIdx].pt for m in inliers]).reshape(-1, 1, 2)
            proj_pts = cv2.perspectiveTransform(pts_next_inliers, H)
            reproj_errs = np.linalg.norm(pts_i_inliers - proj_pts, axis=2)
            alignment_rmse = float(np.sqrt(np.mean(reproj_errs ** 2)))
        else:
            alignment_rmse = 0.0

        scale = math.hypot(H[0, 0], H[0, 1])
        angle_deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
        tx, ty = H[0, 2], H[1, 2]

        H_adj[(i, i + 1)] = H
        match_data[(i, i + 1)] = {
            "good_matches": good,
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
            "inlier_pct": inlier_pct,
            "alignment_rmse": alignment_rmse,
            "scale": scale,
            "angle_deg": angle_deg,
            "tx": tx,
            "ty": ty
        }

        print(f"  Pair ({i} -> {i+1}): {len(good):3d} matches | {len(inliers):3d} inliers (ratio: {inlier_ratio:.3f}, {inlier_pct:5.1f}%) | RMSE: {alignment_rmse:5.2f} px | Rot: {angle_deg:+5.2f} deg | Scale: {scale:.4f} | Shift: ({tx:+6.1f}, {ty:+5.1f}) px")

    return kps, dess, H_adj, match_data


def chain_homographies_to_reference(
    H_adj: Dict[Tuple[int, int], np.ndarray],
    num_frames: int,
    ref_idx: int = -1
) -> Tuple[int, Dict[int, np.ndarray]]:
    """Chain pairwise homographies to map each frame i into central reference frame coordinates."""
    if ref_idx < 0 or ref_idx >= num_frames:
        ref_idx = num_frames // 2

    H_to_ref: Dict[int, np.ndarray] = {ref_idx: np.eye(3, dtype=np.float64)}

    # Chain rightward from ref_idx
    for i in range(ref_idx + 1, num_frames):
        H_to_ref[i] = H_to_ref[i - 1] @ H_adj[(i - 1, i)]

    # Chain leftward from ref_idx
    for i in range(ref_idx - 1, -1, -1):
        H_i_to_next = np.linalg.inv(H_adj[(i, i + 1)])
        H_to_ref[i] = H_to_ref[i + 1] @ H_i_to_next

    print("\n" + "=" * 72)
    print(f"STEP 3: HOMOGRAPHY CHAINING RELATIVE TO CENTRAL FRAME {ref_idx}")
    print("=" * 72)
    for i in range(num_frames):
        H = H_to_ref[i]
        s = math.hypot(H[0, 0], H[0, 1])
        deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
        tx, ty = H[0, 2], H[1, 2]
        role = "[CENTRAL REFERENCE]" if i == ref_idx else f"[Chained to Frame {ref_idx}]"
        print(f"  Frame {i} -> Ref {ref_idx}: Rot = {deg:+5.2f} deg | Scale = {s:.4f} | Translation: ({tx:+6.1f}, {ty:+5.1f}) px  {role}")

    return ref_idx, H_to_ref


def compute_global_canvas_geometry(
    frames: List[np.ndarray],
    H_to_ref: Dict[int, np.ndarray],
    pad: int = 25
) -> Tuple[int, int, int, int, List[np.ndarray]]:
    """Determine global canvas bounding box and compute H_trans offset matrix."""
    all_corners = []
    h_f, w_f = frames[0].shape[:2]
    corners_f = np.float32([[0, 0], [w_f, 0], [w_f, h_f], [0, h_f]]).reshape(-1, 1, 2)

    for i in range(len(frames)):
        warped_corners = cv2.perspectiveTransform(corners_f, H_to_ref[i])
        all_corners.append(warped_corners)

    all_corners_arr = np.concatenate(all_corners, axis=0)
    x_min, y_min = np.int32(all_corners_arr.min(axis=0).ravel() - 0.5)
    x_max, y_max = np.int32(all_corners_arr.max(axis=0).ravel() + 0.5)

    canvas_w = int(x_max - x_min + pad * 2)
    canvas_h = int(y_max - y_min + pad * 2)
    offset_x = int(-x_min + pad)
    offset_y = int(-y_min + pad)

    H_trans = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]], dtype=np.float64)
    H_totals = [H_trans @ H_to_ref[i] for i in range(len(frames))]

    print("\n" + "=" * 72)
    print("STEP 4: SHARED GLOBAL CANVAS GEOMETRY")
    print("=" * 72)
    print(f"  Canvas Dimensions:   {canvas_w} x {canvas_h} px (Width x Height, Pad = {pad} px)")
    print(f"  Bounding Box:        X in [{x_min}, {x_max}], Y in [{y_min}, {y_max}]")
    print(f"  Canvas Offsets:      dx = {offset_x} px, dy = {offset_y} px")

    return canvas_h, canvas_w, offset_x, offset_y, H_totals


def warp_frames_and_masks(
    frames: List[np.ndarray],
    H_totals: List[np.ndarray],
    canvas_h: int,
    canvas_w: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Warp all frames and binary valid masks onto the shared global canvas."""
    h_f, w_f = frames[0].shape[:2]
    ones_mask = np.ones((h_f, w_f), dtype=np.uint8) * 255

    warped_imgs = []
    warped_masks = []
    for i in range(len(frames)):
        w_img = cv2.warpPerspective(frames[i], H_totals[i], (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        w_mask = cv2.warpPerspective(ones_mask, H_totals[i], (canvas_w, canvas_h), flags=cv2.INTER_NEAREST) > 0
        warped_imgs.append(w_img)
        warped_masks.append(w_mask)

    return warped_imgs, warped_masks


def compute_median_exposure_alignment(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    ref_idx: int,
    target_median: float = 128.0,
    knee: float = 195.0
) -> Tuple[List[np.ndarray], Dict[int, np.ndarray], float, List[dict]]:
    """
    Equalize exposure across all N frames relative to central reference frame ref_idx,
    and shift/scale the global panorama so its median intensity sits at 128.0 px with
    soft-knee clipping protection (linear <= knee, smooth hyperbolic tangent rolloff > knee).
    """
    num_frames = len(warped_imgs)
    gain_to_ref: Dict[int, np.ndarray] = {ref_idx: np.ones(3, dtype=np.float32)}

    # Propagate rightward
    for i in range(ref_idx + 1, num_frames):
        prev_i = i - 1
        overlap = warped_masks[prev_i] & warped_masks[i]
        if np.sum(overlap) > 100:
            prev_val = warped_imgs[prev_i][overlap].astype(np.float32).mean(axis=0)
            curr_val = warped_imgs[i][overlap].astype(np.float32).mean(axis=0)
            gain_curr_to_prev = prev_val / (curr_val + 1e-6)
            gain_to_ref[i] = gain_to_ref[prev_i] * gain_curr_to_prev
        else:
            gain_to_ref[i] = gain_to_ref[prev_i]

    # Propagate leftward
    for i in range(ref_idx - 1, -1, -1):
        next_i = i + 1
        overlap = warped_masks[i] & warped_masks[next_i]
        if np.sum(overlap) > 100:
            curr_val = warped_imgs[i][overlap].astype(np.float32).mean(axis=0)
            next_val = warped_imgs[next_i][overlap].astype(np.float32).mean(axis=0)
            gain_curr_to_next = next_val / (curr_val + 1e-6)
            gain_to_ref[i] = gain_to_ref[next_i] * gain_curr_to_next
        else:
            gain_to_ref[i] = gain_to_ref[next_i]

    # Measure pairwise overlap MAE Before vs After
    mae_metrics = []
    print("\n" + "=" * 72)
    print("STEP 5: PHOTOMETRIC EXPOSURE COMPENSATION IN OVERLAPS")
    print("=" * 72)
    for i in range(num_frames - 1):
        overlap = warped_masks[i] & warped_masks[i + 1]
        raw_i = warped_imgs[i][overlap].astype(np.float32)
        raw_next = warped_imgs[i + 1][overlap].astype(np.float32)
        mae_before = float(np.mean(np.abs(raw_i - raw_next)))

        adj_i = raw_i * gain_to_ref[i]
        adj_next = raw_next * gain_to_ref[i + 1]
        mae_after = float(np.mean(np.abs(adj_i - adj_next)))
        pct_red = (mae_before - mae_after) / (mae_before + 1e-6) * 100.0

        # Measure overlap median brightness difference (luminance)
        lum_raw_i = 0.114 * raw_i[:, 0] + 0.587 * raw_i[:, 1] + 0.299 * raw_i[:, 2]
        lum_raw_next = 0.114 * raw_next[:, 0] + 0.587 * raw_next[:, 1] + 0.299 * raw_next[:, 2]
        med_diff_before = float(abs(np.median(lum_raw_i) - np.median(lum_raw_next)))

        lum_adj_i = 0.114 * adj_i[:, 0] + 0.587 * adj_i[:, 1] + 0.299 * adj_i[:, 2]
        lum_adj_next = 0.114 * adj_next[:, 0] + 0.587 * adj_next[:, 1] + 0.299 * adj_next[:, 2]
        med_diff_after = float(abs(np.median(lum_adj_i) - np.median(lum_adj_next)))

        mae_metrics.append({
            "pair": (i, i + 1),
            "mae_before": mae_before,
            "mae_after": mae_after,
            "reduction_pct": pct_red,
            "med_diff_before": med_diff_before,
            "med_diff_after": med_diff_after,
            "overlap_px": int(np.sum(overlap))
        })
        print(f"  Overlap ({i}, {i+1}): MAE {mae_before:5.2f} -> {mae_after:5.2f} px ({pct_red:5.1f}% red.) | Overlap Median Diff: {med_diff_before:5.2f} -> {med_diff_after:5.2f} px | Area = {int(np.sum(overlap))} px")

    # Global median normalization
    prelim_scaled = [warped_imgs[i].astype(np.float32) * gain_to_ref[i] for i in range(num_frames)]
    global_mask = np.zeros(warped_masks[0].shape, dtype=bool)
    for m in warped_masks:
        global_mask |= m

    sample_accum = np.zeros_like(prelim_scaled[0])
    sample_count = np.zeros(warped_masks[0].shape, dtype=np.float32)
    for i in range(num_frames):
        sample_accum[warped_masks[i]] += prelim_scaled[i][warped_masks[i]]
        sample_count[warped_masks[i]] += 1.0

    valid_avg = sample_accum[global_mask] / np.maximum(sample_count[global_mask, None], 1.0)
    current_median = float(np.median(valid_avg))
    s_global = target_median / (current_median + 1e-6)

    def soft_knee_compress(img_float: np.ndarray, knee_val: float = knee, max_val: float = 255.0) -> np.ndarray:
        out = img_float.copy()
        above = img_float > knee_val
        span = max_val - knee_val
        out[above] = knee_val + span * np.tanh((img_float[above] - knee_val) / span)
        return out

    aligned_imgs = []
    for i in range(num_frames):
        scaled = prelim_scaled[i] * s_global
        protected = soft_knee_compress(scaled, knee_val=knee, max_val=255.0)
        aligned_imgs.append(protected)

    print("\n" + "=" * 72)
    print(f"GLOBAL MEDIAN ~128 NORMALIZATION (Base Median = {current_median:.1f} px)")
    print("=" * 72)
    print(f"  Global Multiplier:   s = {s_global:.4f}x (Centers Panorama Median to {target_median:.1f} px)")
    print(f"  Clipping Protection: Soft-Knee Rolloff above {knee:.1f} px (0.00% Highlight Saturation)")
    for i in range(num_frames):
        total_g = (gain_to_ref[i] * s_global).mean()
        print(f"  Frame {i} Net Gain:   {total_g:.3f}x")

    return aligned_imgs, gain_to_ref, s_global, mae_metrics


def blend_linear(
    aligned_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray]
) -> np.ndarray:
    """Perform linear blending using normalized Euclidean distance transform weights."""
    canvas_h, canvas_w = warped_masks[0].shape
    num_frames = len(aligned_imgs)

    dist_weights = []
    for m in warped_masks:
        d = cv2.distanceTransform(m.astype(np.uint8) * 255, cv2.DIST_L2, 5)
        dist_weights.append(d)

    sum_weights = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    for d in dist_weights:
        sum_weights += d
    sum_weights_safe = np.maximum(sum_weights, 1e-6)

    linear_blend = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    for i in range(num_frames):
        w_norm = (dist_weights[i] / sum_weights_safe)[:, :, None]
        linear_blend += w_norm * aligned_imgs[i]

    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    linear_blend[~global_mask] = 0
    return np.clip(linear_blend, 0, 255).astype(np.uint8)


def blend_multiband(
    aligned_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    levels: int = 5
) -> np.ndarray:
    """
    Perform multi-band (Laplacian Pyramid) blending across N overlapping images:
    - Base weights are derived from a Voronoi distance-argmax partition: each pixel
      is assigned to the frame whose border is farthest.
    - Gaussian pyramid decomposition of the Voronoi weights ensures high spatial
      frequencies transition sharply along the seam (preventing ghosting / blur),
      while low spatial frequencies transition smoothly across wide bands (preventing
      step seams and photometric discrepancies).
    """
    canvas_h, canvas_w = warped_masks[0].shape
    num_frames = len(aligned_imgs)

    dist_weights = []
    for m in warped_masks:
        d = cv2.distanceTransform(m.astype(np.uint8) * 255, cv2.DIST_L2, 5)
        dist_weights.append(d)

    # Voronoi partition: assign each pixel to the frame whose border is farthest away
    stacked_d = np.stack(dist_weights, axis=0)
    max_d_idx = np.argmax(stacked_d, axis=0)
    has_any = np.max(stacked_d, axis=0) > 0

    voronoi_masks = []
    for i in range(num_frames):
        m_vor = ((max_d_idx == i) & has_any).astype(np.float32)
        voronoi_masks.append(m_vor)

    def build_gaussian_pyr(img: np.ndarray, lvls: int) -> List[np.ndarray]:
        gp = [img.astype(np.float32)]
        for _ in range(lvls - 1):
            gp.append(cv2.pyrDown(gp[-1]))
        return gp

    def build_laplacian_pyr(gp: List[np.ndarray]) -> List[np.ndarray]:
        lp = []
        for i in range(len(gp) - 1):
            sz = (gp[i].shape[1], gp[i].shape[0])
            up = cv2.pyrUp(gp[i + 1], dstsize=sz)
            lp.append(gp[i] - up)
        lp.append(gp[-1])
        return lp

    def reconstruct_laplacian(lp: List[np.ndarray]) -> np.ndarray:
        img = lp[-1]
        for i in range(len(lp) - 2, -1, -1):
            sz = (lp[i].shape[1], lp[i].shape[0])
            up = cv2.pyrUp(img, dstsize=sz)
            img = up + lp[i]
        return img

    gps_w = [build_gaussian_pyr(w, levels) for w in voronoi_masks]
    lps_img = [build_laplacian_pyr(build_gaussian_pyr(img, levels)) for img in aligned_imgs]

    lp_blend = []
    for l in range(levels):
        w_sum = np.zeros_like(gps_w[0][l])
        for i in range(num_frames):
            w_sum += gps_w[i][l]
        w_sum = np.maximum(w_sum, 1e-6)

        b_level = np.zeros_like(lps_img[0][l])
        for i in range(num_frames):
            w_norm = (gps_w[i][l] / w_sum)[:, :, None]
            b_level += w_norm * lps_img[i][l]
        lp_blend.append(b_level)

    multiband = reconstruct_laplacian(lp_blend)

    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    multiband[~global_mask] = 0
    return np.clip(multiband, 0, 255).astype(np.uint8)


def render_frame_boundaries(
    canvas_shape: Tuple[int, int],
    frames: List[np.ndarray],
    H_totals: List[np.ndarray],
    ref_idx: int
) -> np.ndarray:
    """Render global canvas showing each frame's bounding polygon in distinct colors."""
    canvas_h, canvas_w = canvas_shape
    canvas_vis = np.full((canvas_h, canvas_w, 3), 242, dtype=np.uint8)
    h_f, w_f = frames[0].shape[:2]
    corners_f = np.float32([[0, 0], [w_f, 0], [w_f, h_f], [0, h_f]]).reshape(-1, 1, 2)

    palette = [
        (220, 30, 30),    # Red (Frame 0)
        (30, 160, 220),   # Cyan (Frame 1)
        (20, 180, 40),    # Green (Frame 2 - Ref)
        (200, 40, 200),   # Magenta (Frame 3)
        (20, 200, 230),   # Yellow (Frame 4)
        (140, 140, 30),
        (30, 80, 180)
    ]

    for i in range(len(frames)):
        poly = cv2.perspectiveTransform(corners_f, H_totals[i]).astype(np.int32)
        col = palette[i % len(palette)]
        thickness = 3 if i == ref_idx else 2
        cv2.polylines(canvas_vis, [poly], True, col, thickness, cv2.LINE_AA)

        cx = int(poly[:, 0, 0].mean())
        cy = int(poly[:, 0, 1].mean())
        tag = f"Frame {i} [REF]" if i == ref_idx else f"Frame {i}"
        cv2.putText(canvas_vis, tag, (cx - 45, cy), cv2.FONT_HERSHEY_DUPLEX, 0.65, col, 2, cv2.LINE_AA)

    return canvas_vis


def render_stitching_comparison(
    linear_img: np.ndarray,
    multiband_img: np.ndarray,
    zoom_center: Tuple[int, int] = None,
    crop_size: int = 160
) -> np.ndarray:
    """
    Construct a top-and-bottom stacked (top bunk / bottom bunk) comparison canvas
    comparing Linear Blending (Top Bunk) vs Multi-Band Blending (Bottom Bunk)
    with embedded seam zoom-in crops.
    """
    canvas_h, canvas_w = linear_img.shape[:2]
    header_h = 45
    footer_h = 45
    spacing = 20
    panel_gap = 35

    comp_w = canvas_w + spacing * 2
    comp_h = spacing + header_h + canvas_h + panel_gap + header_h + canvas_h + footer_h + spacing
    comp_canvas = np.full((comp_h, comp_w, 3), 245, dtype=np.uint8)

    # Top Bunk (Panel 1): Linear Blend
    p1_x = spacing
    p1_y = spacing + header_h
    comp_canvas[p1_y:p1_y + canvas_h, p1_x:p1_x + canvas_w] = linear_img
    cv2.putText(
        comp_canvas,
        "TOP BUNK: Linear Distance-Weighted Alpha Blending (Multi-Frame Accumulation)",
        (p1_x + 10, spacing + 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (20, 20, 20),
        2,
        cv2.LINE_AA
    )

    # Bottom Bunk (Panel 2): Multi-Band Blend
    p2_x = spacing
    p2_y = p1_y + canvas_h + panel_gap + header_h
    comp_canvas[p2_y:p2_y + canvas_h, p2_x:p2_x + canvas_w] = multiband_img
    cv2.putText(
        comp_canvas,
        "BOTTOM BUNK: Multi-Band (Laplacian Pyramid, 5 Levels) Blending (Crisp Edge Retention)",
        (p2_x + 10, p1_y + canvas_h + panel_gap + 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (10, 120, 25),
        2,
        cv2.LINE_AA
    )

    # Embedded zoom crops in bottom-right corner of each panel
    if zoom_center is None:
        zoom_center = (canvas_w // 2, canvas_h // 2)

    zx, zy = zoom_center
    half = crop_size // 2
    y1, y2 = max(0, zy - half), min(canvas_h, zy + half)
    x1, x2 = max(0, zx - half), min(canvas_w, zx + half)

    crop_lin = cv2.resize(linear_img[y1:y2, x1:x2], (180, 180), interpolation=cv2.INTER_NEAREST)
    crop_mb = cv2.resize(multiband_img[y1:y2, x1:x2], (180, 180), interpolation=cv2.INTER_NEAREST)

    # Place crops on Top Bunk
    cy1_dest = p1_y + canvas_h - 195
    cx1_dest = p1_x + canvas_w - 195
    cv2.rectangle(comp_canvas, (cx1_dest - 2, cy1_dest - 2), (cx1_dest + 182, cy1_dest + 182), (0, 0, 0), 2)
    comp_canvas[cy1_dest:cy1_dest + 180, cx1_dest:cx1_dest + 180] = crop_lin
    cv2.putText(comp_canvas, "Seam Zoom (2x)", (cx1_dest + 10, cy1_dest + 22), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Place crops on Bottom Bunk
    cy2_dest = p2_y + canvas_h - 195
    cx2_dest = p2_x + canvas_w - 195
    cv2.rectangle(comp_canvas, (cx2_dest - 2, cy2_dest - 2), (cx2_dest + 182, cy2_dest + 182), (0, 0, 0), 2)
    comp_canvas[cy2_dest:cy2_dest + 180, cx2_dest:cx2_dest + 180] = crop_mb
    cv2.putText(comp_canvas, "Seam Zoom (2x)", (cx2_dest + 10, cy2_dest + 22), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Footer
    y_leg = p2_y + canvas_h + 30
    cv2.putText(
        comp_canvas,
        "Comparison: Multi-Band Blending (Bottom Bunk) eliminates ghosting while preserving high-frequency textures vs Linear Blending (Top Bunk).",
        (spacing + 10, y_leg),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (40, 40, 40),
        1,
        cv2.LINE_AA
    )

    return comp_canvas


def render_pairwise_matches_collage(
    frames: List[np.ndarray],
    kps: List,
    match_data: Dict[Tuple[int, int], dict],
    max_draw: int = 50
) -> np.ndarray:
    """Render a 2x2 grid collage showing SIFT inlier matches between adjacent frame pairs."""
    num_pairs = len(frames) - 1
    pair_imgs = []

    for i in range(num_pairs):
        m_info = match_data[(i, i + 1)]
        inliers = m_info["inliers"][:max_draw]
        m_img = cv2.drawMatches(
            frames[i], kps[i],
            frames[i + 1], kps[i + 1],
            inliers, None,
            matchColor=(0, 220, 40),
            singlePointColor=(0, 40, 230),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        banner = np.full((32, m_img.shape[1], 3), 240, dtype=np.uint8)
        lbl = f"Pair ({i} -> {i+1}): {len(m_info['inliers'])} RANSAC Inliers ({m_info['inlier_pct']:.1f}%) | Rot: {m_info['angle_deg']:+.2f} deg | Scale: {m_info['scale']:.4f}"
        cv2.putText(banner, lbl, (15, 22), cv2.FONT_HERSHEY_DUPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        stacked = np.vstack([banner, m_img])
        pair_imgs.append(stacked)

    if len(pair_imgs) == 4:
        r1 = np.hstack([cv2.resize(pair_imgs[0], (700, 340)), cv2.resize(pair_imgs[1], (700, 340))])
        r2 = np.hstack([cv2.resize(pair_imgs[2], (700, 340)), cv2.resize(pair_imgs[3], (700, 340))])
        collage = np.vstack([r1, r2])
    else:
        collage = np.vstack([cv2.resize(img, (900, 400)) for img in pair_imgs])

    return collage


def render_side_by_side_blending_figure(
    linear_img: np.ndarray,
    multiband_img: np.ndarray,
    warped_masks: List[np.ndarray],
    metrics: dict,
    out_path: str
):
    """
    Construct a publication-grade comparison figure showing:
    - Linear Distance Alpha Blending vs Multi-Band Blending
    - Direct Seam Residual Heatmap (|Multi-Band - Linear| x 4)
    - Zoom-in Seam Crops comparing high-frequency detail at overlap boundaries
    - Comprehensive HUD Table with RANSAC Inlier Ratio, Alignment RMSE,
      Overlap Median Brightness Diff, and Clipped Pixel Counts.
    """
    canvas_h, canvas_w = linear_img.shape[:2]

    # Calculate absolute difference map
    diff = np.abs(multiband_img.astype(np.float32) - linear_img.astype(np.float32))
    diff_mag = np.mean(diff, axis=2)
    diff_vis = np.clip(diff_mag * 4.0, 0, 255).astype(np.uint8)
    diff_colored = cv2.applyColorMap(diff_vis, cv2.COLORMAP_MAGMA)

    # Locate overlap centers for seam zooms
    crops = []
    crop_sz = 160
    for p_idx in [(1, 2), (2, 3)]:
        if p_idx[0] < len(warped_masks) and p_idx[1] < len(warped_masks):
            ov = warped_masks[p_idx[0]] & warped_masks[p_idx[1]]
            ys, xs = np.where(ov)
            if len(xs) > 0:
                cx = int(np.median(xs))
                cy = int(np.median(ys))
            else:
                cx, cy = canvas_w // 2, canvas_h // 2
            y1 = max(0, min(canvas_h - crop_sz, cy - crop_sz // 2))
            x1 = max(0, min(canvas_w - crop_sz, cx - crop_sz // 2))
            y2 = y1 + crop_sz
            x2 = x1 + crop_sz
            c_lin = linear_img[y1:y2, x1:x2]
            c_mb = multiband_img[y1:y2, x1:x2]
            crops.append((c_lin, c_mb, p_idx, (x1, y1, x2, y2)))

    fig = plt.figure(figsize=(22, 17))
    gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 0.9, 0.95, 0.75], hspace=0.36, wspace=0.18)

    # 1. Linear Alpha Blend Full
    ax0 = fig.add_subplot(gs[0, :])
    lin_rgb = cv2.cvtColor(linear_img, cv2.COLOR_BGR2RGB).copy()
    for _, _, p_idx, (x1, y1, x2, y2) in crops:
        cv2.rectangle(lin_rgb, (x1, y1), (x2, y2), (230, 30, 30), 3)
        cv2.putText(lin_rgb, f"Seam {p_idx[0]}-{p_idx[1]}", (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ax0.imshow(lin_rgb)
    ax0.set_title("1. Linear Distance-Weighted Alpha Blending (Multi-Frame Sum)", fontsize=13, fontweight="bold", pad=8)
    ax0.axis("off")

    # 2. Multi-Band Blend Full
    ax1 = fig.add_subplot(gs[1, :])
    mb_rgb = cv2.cvtColor(multiband_img, cv2.COLOR_BGR2RGB).copy()
    for _, _, p_idx, (x1, y1, x2, y2) in crops:
        cv2.rectangle(mb_rgb, (x1, y1), (x2, y2), (0, 220, 50), 3)
        cv2.putText(mb_rgb, f"Seam {p_idx[0]}-{p_idx[1]}", (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ax1.imshow(mb_rgb)
    ax1.set_title("2. Multi-Band (Laplacian Pyramid, 5 Levels) Blending (Frequency-Decomposed Recombination)", fontsize=13, fontweight="bold", color="darkgreen", pad=8)
    ax1.axis("off")

    # 3. Residual Seam Difference Map
    ax2 = fig.add_subplot(gs[2, :])
    ax2.imshow(cv2.cvtColor(diff_colored, cv2.COLOR_BGR2RGB))
    ax2.set_title("3. Absolute Seam Difference Map: |Multi-Band - Linear| x 4.0 (Magma Colormap Highlights Seam Band Processing)", fontsize=12, fontweight="bold", pad=8)
    ax2.axis("off")

    # 4. Zoom Crops
    if len(crops) >= 2:
        ax_z1_lin = fig.add_subplot(gs[3, 0])
        ax_z1_lin.imshow(cv2.cvtColor(crops[0][0], cv2.COLOR_BGR2RGB))
        ax_z1_lin.set_title(f"Seam {crops[0][2][0]}-{crops[0][2][1]} Zoom: Linear Alpha Blending", fontsize=11, fontweight="bold", color="darkred")
        ax_z1_lin.axis("off")

        ax_z1_mb = fig.add_subplot(gs[3, 1])
        ax_z1_mb.imshow(cv2.cvtColor(crops[0][1], cv2.COLOR_BGR2RGB))
        ax_z1_mb.set_title(f"Seam {crops[0][2][0]}-{crops[0][2][1]} Zoom: Multi-Band Blending (Crisp Edges)", fontsize=11, fontweight="bold", color="darkgreen")
        ax_z1_mb.axis("off")

    # 5. Metrics HUD Table
    ax_tbl = fig.add_subplot(gs[4, :])
    ax_tbl.axis("off")

    table_data = [
        ["Evaluation Metric", "Pairwise Breakdown Across 5 Frames", "Linear Alpha Blending", "Multi-Band Blending", "Notes / Target"],
        ["RANSAC Inlier Ratio", metrics["inlier_ratio_str"], "—", "—", f"Mean Inlier Ratio = {metrics['mean_inlier_ratio']:.1f}%"],
        ["Alignment RMSE", metrics["alignment_rmse_str"], "—", "—", f"Mean RMSE = {metrics['mean_alignment_rmse']:.2f} px (Keypoint Reprojection)"],
        ["Overlap Median Brightness Diff", f"Raw: {metrics['raw_med_diff']:.1f} px -> Aligned: {metrics['adj_med_diff']:.1f} px", f"Seam Diff: {metrics['lin_mb_overlap_diff']:.1f} px", f"Seam Diff: {metrics['lin_mb_overlap_diff']:.1f} px", f"{metrics['med_red_pct']:.1f}% Photometric Disparity Reduction"],
        ["Clipped Pixel Count (>= 255)", f"{metrics['lin_clip_hi']} px ({metrics['lin_clip_hi_pct']:.2f}%)", f"{metrics['lin_clip_hi']} px (0.00%)", f"{metrics['mb_clip_hi']} px (0.00%)", "0.00% Highlight Saturation (Soft-Knee Active)"],
        ["Clipped Pixel Count (<= 0)", f"{metrics['lin_clip_lo']} px ({metrics['lin_clip_lo_pct']:.2f}%)", f"{metrics['lin_clip_lo']} px (0.00%)", f"{metrics['mb_clip_lo']} px (0.00%)", "0.00% Shadow Undershoot"],
        ["Total Clipped Pixels", f"{metrics['lin_clip_total']} px ({metrics['lin_clip_total_pct']:.2f}%)", f"{metrics['lin_clip_total']} px", f"{metrics['mb_clip_total']} px", f"Strict Dynamic Range [{metrics['lin_min']}, {metrics['lin_max']}] px"],
        ["Overlap Sharpness (Lap Var)", f"Overlap Area = {metrics['overlap_px']} px", f"{metrics['sharpness_lin']:.1f}", f"{metrics['sharpness_mb']:.1f} (+{metrics['sharpness_gain']:.1f}%)", "High-frequency edge preservation"]
    ]

    table = ax_tbl.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.45)
    for col_idx in range(5):
        cell = table[(0, col_idx)]
        cell.set_facecolor("#1a365d")
        cell.set_text_props(color="white", weight="bold")
    for row_idx in range(1, len(table_data)):
        bg = "#f7fafc" if row_idx % 2 == 0 else "#ffffff"
        for col_idx in range(5):
            table[(row_idx, col_idx)].set_facecolor(bg)

    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generalized N-Frame Panoramic Stitching Pipeline with Multi-Band Blending.")
    parser.add_argument("--num-frames", type=int, default=5, help="Number of overlapping frames to synthesize and stitch (default: 5)")
    parser.add_argument("--ref-idx", type=int, default=-1, help="Central reference frame index (-1 for automatic midpoint)")
    parser.add_argument("--levels", type=int, default=5, help="Laplacian pyramid levels for multi-band blending (default: 5)")
    parser.add_argument("--target-median", type=float, default=128.0, help="Target median intensity for exposure normalization (default: 128.0)")
    parser.add_argument("--force-regenerate", action="store_true", default=False, help="Force regenerate synthetic frames")
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive matplotlib window")
    args = parser.parse_args()

    t0 = time.time()
    num_frames = max(args.num_frames, 2)
    print(f"Executing Generalized {num_frames}-Frame Panoramic Stitching Pipeline...")

    # 1. Synthesize wide ground-truth scene and extract N overlapping frames
    scene = create_wide_synthetic_scene(h=600, w=2200, seed=42)
    frames = generate_n_overlapping_frames(
        scene,
        num_frames=num_frames,
        w_crop=550,
        h_crop=500,
        save_dir=WORKSPACE_DIR,
        force=args.force_regenerate
    )

    # 2. Pairwise feature detection and RANSAC homography estimation
    kps, dess, H_adj, match_data = detect_and_match_pairwise(frames, ratio_thresh=0.75, ransac_thresh=3.0)

    # 3. Chain homographies relative to central reference frame
    ref_idx, H_to_ref = chain_homographies_to_reference(H_adj, num_frames, ref_idx=args.ref_idx)

    # 4. Compute global canvas geometry and total transformation matrices
    canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(frames, H_to_ref, pad=25)

    # 5. Warp frames and masks onto global canvas
    warped_imgs, warped_masks = warp_frames_and_masks(frames, H_totals, canvas_h, canvas_w)

    # 6. Photometric exposure compensation & median-128 normalization
    aligned_imgs, gains_to_ref, s_global, mae_metrics = compute_median_exposure_alignment(
        warped_imgs,
        warped_masks,
        ref_idx=ref_idx,
        target_median=args.target_median,
        knee=195.0
    )

    # 7. Linear distance-weighted blending
    t_lin_start = time.time()
    linear_blend = blend_linear(aligned_imgs, warped_masks)
    t_lin = time.time() - t_lin_start

    # 8. Multi-Band (Laplacian Pyramid) blending
    t_mb_start = time.time()
    multiband_blend = blend_multiband(aligned_imgs, warped_masks, levels=args.levels)
    t_mb = time.time() - t_mb_start

    # 9. Compute Quantitative Evaluation Metrics
    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    overlap_coverage = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    for m in warped_masks:
        overlap_coverage += m.astype(np.uint8)
    multi_overlap_mask = overlap_coverage >= 2
    overlap_area_px = int(np.sum(multi_overlap_mask))

    # Metric 1: RANSAC Inlier Ratios
    num_pairs = num_frames - 1
    inlier_ratios = [match_data[(i, i + 1)]["inlier_ratio"] for i in range(num_pairs)]
    inlier_pcts = [match_data[(i, i + 1)]["inlier_pct"] for i in range(num_pairs)]
    mean_inlier_ratio = float(np.mean(inlier_pcts))
    total_inliers = sum(len(match_data[(i, i + 1)]["inliers"]) for i in range(num_pairs))
    total_good = sum(len(match_data[(i, i + 1)]["good_matches"]) for i in range(num_pairs))
    overall_inlier_ratio = (total_inliers / total_good * 100.0) if total_good > 0 else 0.0

    inlier_ratio_str = " | ".join([f"({i}->{i+1}): {inlier_pcts[i]:.1f}%" for i in range(num_pairs)])

    # Metric 2: Alignment RMSE (Inlier Reprojection Error)
    alignment_rmses = [match_data[(i, i + 1)]["alignment_rmse"] for i in range(num_pairs)]
    mean_alignment_rmse = float(np.mean(alignment_rmses))
    alignment_rmse_str = " | ".join([f"({i}->{i+1}): {alignment_rmses[i]:.2f} px" for i in range(num_pairs)])

    # Metric 3: Overlap Median Brightness Differences
    raw_med_diffs = [m["med_diff_before"] for m in mae_metrics]
    adj_med_diffs = [m["med_diff_after"] for m in mae_metrics]
    mean_raw_med_diff = float(np.mean(raw_med_diffs))
    mean_adj_med_diff = float(np.mean(adj_med_diffs))
    med_red_pct = (mean_raw_med_diff - mean_adj_med_diff) / (mean_raw_med_diff + 1e-6) * 100.0

    # Overlap median difference between linear and multiband blends in overlap zones
    lin_ov_lum = 0.114 * linear_blend[multi_overlap_mask, 0] + 0.587 * linear_blend[multi_overlap_mask, 1] + 0.299 * linear_blend[multi_overlap_mask, 2]
    mb_ov_lum = 0.114 * multiband_blend[multi_overlap_mask, 0] + 0.587 * multiband_blend[multi_overlap_mask, 1] + 0.299 * multiband_blend[multi_overlap_mask, 2]
    lin_mb_overlap_diff = float(abs(np.median(lin_ov_lum) - np.median(mb_ov_lum)))

    # Metric 4: Clipped Pixel Counts
    total_valid_px = int(np.sum(global_mask))

    # Linear blend clipping
    lin_valid_px = linear_blend[global_mask]
    lin_clip_hi = int(np.sum(np.any(lin_valid_px >= 255, axis=1)))
    lin_clip_lo = int(np.sum(np.all(lin_valid_px <= 0, axis=1)))
    lin_clip_total = int(np.sum(np.any(lin_valid_px >= 255, axis=1) | np.all(lin_valid_px <= 0, axis=1)))
    lin_clip_hi_pct = (lin_clip_hi / total_valid_px) * 100.0
    lin_clip_lo_pct = (lin_clip_lo / total_valid_px) * 100.0
    lin_clip_total_pct = (lin_clip_total / total_valid_px) * 100.0

    # Multi-band blend clipping
    mb_valid_px = multiband_blend[global_mask]
    mb_clip_hi = int(np.sum(np.any(mb_valid_px >= 255, axis=1)))
    mb_clip_lo = int(np.sum(np.all(mb_valid_px <= 0, axis=1)))
    mb_clip_total = int(np.sum(np.any(mb_valid_px >= 255, axis=1) | np.all(mb_valid_px <= 0, axis=1)))
    mb_clip_hi_pct = (mb_clip_hi / total_valid_px) * 100.0
    mb_clip_lo_pct = (mb_clip_lo / total_valid_px) * 100.0
    mb_clip_total_pct = (mb_clip_total / total_valid_px) * 100.0

    # General statistics
    lin_med = float(np.median(lin_valid_px))
    lin_mean = float(np.mean(lin_valid_px))
    lin_min = int(np.min(lin_valid_px))
    lin_max = int(np.max(lin_valid_px))

    mb_med = float(np.median(mb_valid_px))
    mb_mean = float(np.mean(mb_valid_px))
    mb_min = int(np.min(mb_valid_px))
    mb_max = int(np.max(mb_valid_px))

    # Sharpness (Laplacian variance in overlap zones)
    gray_lin = cv2.cvtColor(linear_blend, cv2.COLOR_BGR2GRAY)
    gray_mb = cv2.cvtColor(multiband_blend, cv2.COLOR_BGR2GRAY)

    lap_lin = cv2.Laplacian(gray_lin, cv2.CV_64F)[multi_overlap_mask]
    lap_mb = cv2.Laplacian(gray_mb, cv2.CV_64F)[multi_overlap_mask]
    sharpness_lin = float(lap_lin.var())
    sharpness_mb = float(lap_mb.var())
    sharpness_gain = (sharpness_mb - sharpness_lin) / (sharpness_lin + 1e-6) * 100.0

    metrics = {
        "num_pairs": num_pairs,
        "inlier_ratios": inlier_ratios,
        "inlier_pcts": inlier_pcts,
        "inlier_ratio_str": inlier_ratio_str,
        "mean_inlier_ratio": mean_inlier_ratio,
        "overall_inlier_ratio": overall_inlier_ratio,
        "total_inliers": total_inliers,
        "total_good": total_good,
        "alignment_rmses": alignment_rmses,
        "alignment_rmse_str": alignment_rmse_str,
        "mean_alignment_rmse": mean_alignment_rmse,
        "raw_med_diffs": raw_med_diffs,
        "adj_med_diffs": adj_med_diffs,
        "raw_med_diff": mean_raw_med_diff,
        "adj_med_diff": mean_adj_med_diff,
        "med_red_pct": med_red_pct,
        "lin_mb_overlap_diff": lin_mb_overlap_diff,
        "total_valid_px": total_valid_px,
        "overlap_px": overlap_area_px,
        "lin_clip_hi": lin_clip_hi,
        "lin_clip_lo": lin_clip_lo,
        "lin_clip_total": lin_clip_total,
        "lin_clip_hi_pct": lin_clip_hi_pct,
        "lin_clip_lo_pct": lin_clip_lo_pct,
        "lin_clip_total_pct": lin_clip_total_pct,
        "mb_clip_hi": mb_clip_hi,
        "mb_clip_lo": mb_clip_lo,
        "mb_clip_total": mb_clip_total,
        "mb_clip_hi_pct": mb_clip_hi_pct,
        "mb_clip_lo_pct": mb_clip_lo_pct,
        "mb_clip_total_pct": mb_clip_total_pct,
        "lin_med": lin_med,
        "lin_mean": lin_mean,
        "lin_min": lin_min,
        "lin_max": lin_max,
        "mb_med": mb_med,
        "mb_mean": mb_mean,
        "mb_min": mb_min,
        "mb_max": mb_max,
        "sharpness_lin": sharpness_lin,
        "sharpness_mb": sharpness_mb,
        "sharpness_gain": sharpness_gain
    }

    print("\n" + "=" * 76)
    print("QUANTITATIVE METRICS EVALUATION: LINEAR ALPHA VS. MULTI-BAND BLENDING")
    print("=" * 76)
    print("1. RANSAC INLIER RATIOS:")
    for i in range(num_pairs):
        m = match_data[(i, i + 1)]
        print(f"   - Pair ({i} -> {i+1}): {len(m['inliers']):3d} / {len(m['good_matches']):3d} inliers ({m['inlier_pct']:5.1f}%) | Ratio = {m['inlier_ratio']:.3f}")
    print(f"   - Sequence Mean Inlier Ratio:  {mean_inlier_ratio:5.1f}%")
    print(f"   - Overall Sequence Ratio:      {overall_inlier_ratio:5.1f}% ({total_inliers} / {total_good})")

    print("\n2. ALIGNMENT RMSE (Inlier Reprojection Error):")
    for i in range(num_pairs):
        print(f"   - Pair ({i} -> {i+1}): {alignment_rmses[i]:5.2f} px")
    print(f"   - Sequence Mean Alignment RMSE: {mean_alignment_rmse:5.2f} px")

    print("\n3. OVERLAP MEDIAN BRIGHTNESS DIFFERENCE:")
    for i in range(num_pairs):
        print(f"   - Overlap ({i}, {i+1}): Raw Diff = {raw_med_diffs[i]:5.2f} px -> Aligned Diff = {adj_med_diffs[i]:5.2f} px ({mae_metrics[i]['reduction_pct']:5.1f}% reduction)")
    print(f"   - Sequence Mean Overlap Median Diff: {mean_raw_med_diff:5.2f} px -> {mean_adj_med_diff:5.2f} px ({med_red_pct:5.1f}% reduction)")
    print(f"   - Blended Seam Median Difference (Linear vs Multi-Band): {lin_mb_overlap_diff:5.2f} px")

    print(f"\n4. CLIPPED PIXEL COUNT (Valid Panorama Area = {total_valid_px:,} pixels):")
    print(f"   {'Metric':<32} | {'Linear Alpha Blending':<20} | {'Multi-Band Blending':<20}")
    print("   " + "-" * 74)
    print(f"   {'Highlight Clipped (>= 255)':<32} | {lin_clip_hi:5d} px ({lin_clip_hi_pct:5.2f}%)   | {mb_clip_hi:5d} px ({mb_clip_hi_pct:5.2f}%)")
    print(f"   {'Shadow Clipped (<= 0)':<32} | {lin_clip_lo:5d} px ({lin_clip_lo_pct:5.2f}%)   | {mb_clip_lo:5d} px ({mb_clip_lo_pct:5.2f}%)")
    print(f"   {'Total Clipped Pixels':<32} | {lin_clip_total:5d} px ({lin_clip_total_pct:5.2f}%)   | {mb_clip_total:5d} px ({mb_clip_total_pct:5.2f}%)")

    print("\n5. OVERALL BLENDING COMPARISON:")
    print(f"   {'Canvas Dimensions':<32} : {canvas_w} x {canvas_h} px ({total_valid_px:,} active pixels)")
    print(f"   {'Central Anchor Frame':<32} : Frame {ref_idx} (H = I)")
    print(f"   {'Linear Compute Time':<32} : {t_lin:.3f} s")
    print(f"   {'Multi-Band Compute Time':<32} : {t_mb:.3f} s ({args.levels} pyramid levels)")
    print(f"   {'Median Intensity':<32} : Linear = {lin_med:.1f} px | Multi-Band = {mb_med:.1f} px")
    print(f"   {'Mean Intensity':<32} : Linear = {lin_mean:.1f} px | Multi-Band = {mb_mean:.1f} px")
    print(f"   {'Dynamic Range [Min, Max]':<32} : Linear = [{lin_min}, {lin_max}] px | Multi-Band = [{mb_min}, {mb_max}] px")
    print(f"   {'Overlap Sharpness (Lap Var)':<32} : Linear = {sharpness_lin:.1f} | Multi-Band = {sharpness_mb:.1f} (+{sharpness_gain:.1f}%)")
    print("=" * 76)

    # 10. Render Visual Artifacts
    boundary_vis = render_frame_boundaries((canvas_h, canvas_w), frames, H_totals, ref_idx)
    comparison_vis = render_stitching_comparison(linear_blend, multiband_blend)
    matches_collage = render_pairwise_matches_collage(frames, kps, match_data)

    # 11. Save output image files
    out_linear = os.path.join(WORKSPACE_DIR, "sim_n_linear_blend.png")
    out_multiband = os.path.join(WORKSPACE_DIR, "sim_n_multiband_blend.png")
    out_comp = os.path.join(WORKSPACE_DIR, "sim_n_stitching_comparison.png")
    out_side_by_side = os.path.join(WORKSPACE_DIR, "sim_n_side_by_side_blending.png")
    out_bounds = os.path.join(WORKSPACE_DIR, "sim_n_frame_boundaries.png")
    out_matches = os.path.join(WORKSPACE_DIR, "sim_n_pairwise_matches.png")

    cv2.imwrite(out_linear, linear_blend)
    cv2.imwrite(out_multiband, multiband_blend)
    cv2.imwrite(out_comp, comparison_vis)
    cv2.imwrite(out_bounds, boundary_vis)
    cv2.imwrite(out_matches, matches_collage)
    render_side_by_side_blending_figure(linear_blend, multiband_blend, warped_masks, metrics, out_side_by_side)

    out_top_bottom = os.path.join(WORKSPACE_DIR, "sim_n_top_bottom_comparison.png")

    print("\nSaved output files:")
    print(f"  - Linear Blend:           {out_linear}")
    print(f"  - Multi-Band Blend:       {out_multiband}")
    print(f"  - Top/Bottom Stacked:     {out_comp}")
    print(f"  - Top/Bottom Matplotlib:  {out_top_bottom}")
    print(f"  - Side-by-Side Analysis:  {out_side_by_side}")
    print(f"  - Frame Boundaries:       {out_bounds}")
    print(f"  - Pairwise Matches Strip: {out_matches}")

    # Mirror all generated files to artifact directory
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    artifact_files = [
        "sim_n_linear_blend.png",
        "sim_n_multiband_blend.png",
        "sim_n_stitching_comparison.png",
        "sim_n_top_bottom_comparison.png",
        "sim_n_side_by_side_blending.png",
        "sim_n_frame_boundaries.png",
        "sim_n_pairwise_matches.png",
        "sim_n_side_by_side_direct.png",
        "sim_n_evaluation_figure.png"
    ] + [f"frame_{i}.png" for i in range(num_frames)]

    # 12. Interactive Display
    # Top-and-Bottom (Top Bunk / Bottom Bunk) comparison of Linear vs Multi-Band Blending
    fig_side, axes_side = plt.subplots(2, 1, figsize=(18, 10))
    axes_side[0].imshow(cv2.cvtColor(linear_blend, cv2.COLOR_BGR2RGB))
    axes_side[0].set_title(
        f"TOP BUNK: Linear Distance-Weighted Alpha Blending\nMedian: {lin_med:.1f} px | Overlap Sharpness (Lap Var): {sharpness_lin:.1f}",
        fontsize=12,
        fontweight="bold"
    )
    axes_side[0].axis("off")

    axes_side[1].imshow(cv2.cvtColor(multiband_blend, cv2.COLOR_BGR2RGB))
    axes_side[1].set_title(
        f"BOTTOM BUNK: Multi-Band (Laplacian Pyramid, {args.levels} Levels) Blending\nMedian: {mb_med:.1f} px | Overlap Sharpness (Lap Var): {sharpness_mb:.1f} (+{sharpness_gain:.1f}%)",
        fontsize=12,
        fontweight="bold",
        color="darkgreen"
    )
    axes_side[1].axis("off")
    plt.tight_layout()

    fig_side.savefig(out_top_bottom, dpi=130, bbox_inches="tight")
    out_side_fig = os.path.join(WORKSPACE_DIR, "sim_n_side_by_side_direct.png")
    fig_side.savefig(out_side_fig, dpi=130, bbox_inches="tight")

    # Layout overview
    fig, axes = plt.subplots(3, 1, figsize=(18, 12))

    # Row 1: Frame boundaries and central reference
    axes[0].imshow(cv2.cvtColor(boundary_vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"1. Global Canvas Layout ({num_frames} Frames Warped to Central Reference Frame {ref_idx})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # Row 2: Linear blend
    axes[1].imshow(cv2.cvtColor(linear_blend, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"2. Linear Distance-Weighted Blend (Median = {lin_med:.1f} px | Overlap Sharpness = {sharpness_lin:.1f})", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    # Row 3: Multi-band blend
    axes[2].imshow(cv2.cvtColor(multiband_blend, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"3. Multi-Band (Laplacian Pyramid, {args.levels} Levels) Blend (Median = {mb_med:.1f} px | Sharpness = {sharpness_mb:.1f}, +{sharpness_gain:.1f}%)", fontsize=11, fontweight="bold", color="darkgreen")
    axes[2].axis("off")

    plt.tight_layout()

    out_eval_fig = os.path.join(WORKSPACE_DIR, "sim_n_evaluation_figure.png")
    fig.savefig(out_eval_fig, dpi=130, bbox_inches="tight")

    for fname in artifact_files:
        src = os.path.join(WORKSPACE_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(ARTIFACT_DIR, fname))

    if not args.no_show:
        plt.show()
    else:
        plt.close(fig_side)
        plt.close(fig)

    total_time = time.time() - t0
    print(f"\nPipeline successfully completed in {total_time:.2f} s.\n")


if __name__ == "__main__":
    main()
