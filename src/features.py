"""
Feature Detection and Pairwise Matching Module
==============================================
Extracts scale-invariant feature transform (SIFT) keypoints and descriptors,
matches adjacent frame pairs via Lowe's ratio test, and recovers robust homography
matrices with RANSAC outlier rejection and reprojection RMSE calculation.
"""

import math
from typing import Dict, List, Tuple
import cv2
import numpy as np


def detect_sift_features(
    frames: List[np.ndarray],
    contrast_thresh: float = 0.02,
) -> Tuple[List[List[cv2.KeyPoint]], List[np.ndarray]]:
    """
    Detect SIFT keypoints and compute descriptors across all input frames.

    Args:
        frames: List of BGR input frame images.
        contrast_thresh: SIFT detector contrast threshold.

    Returns:
        kps: List of detected KeyPoint lists per frame.
        dess: List of descriptor matrices per frame.
    """
    sift = cv2.SIFT_create(contrastThreshold=contrast_thresh)
    kps: List[List[cv2.KeyPoint]] = []
    dess: List[np.ndarray] = []

    print("\n" + "=" * 72)
    print("STEP 1: SIFT FEATURE DETECTION ACROSS N FRAMES")
    print("=" * 72)

    for i, frame in enumerate(frames):
        kp, des = sift.detectAndCompute(frame, None)
        kps.append(list(kp))
        dess.append(des)
        print(
            f"  - Frame {i}: {len(kp):4d} keypoints | Mean Intensity = {frame.mean():5.1f} | Median = {np.median(frame):5.1f}"
        )

    return kps, dess


def match_adjacent_pair(
    kps_curr: List[cv2.KeyPoint],
    des_curr: np.ndarray,
    kps_next: List[cv2.KeyPoint],
    des_next: np.ndarray,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
) -> Tuple[np.ndarray, dict]:
    """
    Match features between adjacent frames (curr and next) using Lowe's ratio test,
    estimate the homography H_{next -> curr} with RANSAC, and compute geometric metrics.

    Args:
        kps_curr: Keypoints from current frame i.
        des_curr: Descriptors from current frame i.
        kps_next: Keypoints from next frame i+1.
        des_next: Descriptors from next frame i+1.
        ratio_thresh: Lowe's second-neighbor distance ratio threshold.
        ransac_thresh: Maximum reprojection error to treat a point as an inlier.

    Returns:
        H: 3x3 homography matrix mapping points from frame i+1 to frame i.
        match_info: Dictionary containing matching statistics, inliers, RMSE, and affine decomposition.
    """
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(des_curr, des_next, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    if len(good) < 4:
        # Minimum 4 point correspondences required for 8-DoF homography
        H = np.eye(3, dtype=np.float64)
        return H, {
            "good_matches": good,
            "inliers": [],
            "inlier_ratio": 0.0,
            "inlier_pct": 0.0,
            "alignment_rmse": 999.0,
            "scale": 1.0,
            "angle_deg": 0.0,
            "tx": 0.0,
            "ty": 0.0,
            "status": "insufficient_matches",
        }

    pts_curr = np.float32([kps_curr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_next = np.float32([kps_next[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(pts_next, pts_curr, cv2.RANSAC, ransac_thresh)
    if H is None or inlier_mask is None:
        H = np.eye(3, dtype=np.float64)
        return H, {
            "good_matches": good,
            "inliers": [],
            "inlier_ratio": 0.0,
            "inlier_pct": 0.0,
            "alignment_rmse": 999.0,
            "scale": 1.0,
            "angle_deg": 0.0,
            "tx": 0.0,
            "ty": 0.0,
            "status": "homography_failed",
        }
    inliers = [m for idx, m in enumerate(good) if inlier_mask[idx][0] == 1]
    inlier_ratio = len(inliers) / len(good) if len(good) > 0 else 0.0
    inlier_pct = inlier_ratio * 100.0

    # Calculate alignment RMSE on inliers (reprojection error)
    if len(inliers) > 0:
        pts_next_inliers = np.float32(
            [kps_next[m.trainIdx].pt for m in inliers]
        ).reshape(-1, 1, 2)
        pts_curr_inliers = np.float32(
            [kps_curr[m.queryIdx].pt for m in inliers]
        ).reshape(-1, 1, 2)
        proj_pts = cv2.perspectiveTransform(pts_next_inliers, H)
        reproj_errs = np.linalg.norm(pts_curr_inliers - proj_pts, axis=2)
        alignment_rmse = float(np.sqrt(np.mean(reproj_errs**2)))
    else:
        alignment_rmse = 0.0

    scale = math.hypot(H[0, 0], H[0, 1])
    angle_deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
    tx, ty = float(H[0, 2]), float(H[1, 2])

    match_info = {
        "good_matches": good,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "inlier_pct": inlier_pct,
        "alignment_rmse": alignment_rmse,
        "scale": scale,
        "angle_deg": angle_deg,
        "tx": tx,
        "ty": ty,
    }
    return H, match_info


def detect_and_match_pairwise(
    frames: List[np.ndarray],
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
) -> Tuple[List, List, Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], dict]]:
    """
    End-to-end pairwise feature extraction and homography recovery across a sequential frame list.

    Args:
        frames: List of N input frames.
        ratio_thresh: Lowe's ratio test threshold.
        ransac_thresh: RANSAC inlier threshold in pixels.

    Returns:
        kps: Detected keypoints per frame.
        dess: SIFT descriptor arrays per frame.
        H_adj: Dictionary mapping (i, i+1) to homography H_{i+1 -> i}.
        match_data: Dictionary mapping (i, i+1) to matching statistics and inliers.
    """
    kps, dess = detect_sift_features(frames, contrast_thresh=0.02)

    H_adj: Dict[Tuple[int, int], np.ndarray] = {}
    match_data: Dict[Tuple[int, int], dict] = {}

    print("\n" + "=" * 72)
    print("STEP 2: PAIRWISE SIFT MATCHING & HOMOGRAPHY RECOVERY (H_{i+1 -> i})")
    print("=" * 72)

    for i in range(len(frames) - 1):
        H, info = match_adjacent_pair(
            kps[i],
            dess[i],
            kps[i + 1],
            dess[i + 1],
            ratio_thresh=ratio_thresh,
            ransac_thresh=ransac_thresh,
        )
        H_adj[(i, i + 1)] = H
        match_data[(i, i + 1)] = info

        print(
            f"  Pair ({i} -> {i+1}): {len(info['good_matches']):3d} matches | {len(info['inliers']):3d} inliers "
            f"(ratio: {info['inlier_ratio']:.3f}, {info['inlier_pct']:5.1f}%) | RMSE: {info['alignment_rmse']:5.2f} px | "
            f"Rot: {info['angle_deg']:+5.2f} deg | Scale: {info['scale']:.4f} | Shift: ({info['tx']:+6.1f}, {info['ty']:+5.1f}) px"
        )

    return kps, dess, H_adj, match_data
