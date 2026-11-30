"""
Feature Detection and Pairwise Matching Module
==============================================
Extracts scale-invariant feature transform (SIFT) keypoints and descriptors,
matches adjacent or all-pairs candidate frame pairs via Lowe's ratio test,
and recovers robust transformation matrices (Homography and Similarity)
with RANSAC outlier rejection and reprojection RMSE calculation.
"""

import math
from typing import Dict, List, Optional, Tuple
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


def match_frame_pair(
    kps_a: List[cv2.KeyPoint],
    des_a: np.ndarray,
    kps_b: List[cv2.KeyPoint],
    des_b: np.ndarray,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
    transform_model: str = "auto",
) -> Tuple[np.ndarray, dict]:
    """
    Match features between frame a and frame b using Lowe's ratio test,
    estimate the transformation H_{b -> a} with RANSAC, and compute geometric metrics.

    Args:
        kps_a: Keypoints from target frame a.
        des_a: Descriptors from target frame a.
        kps_b: Keypoints from source frame b.
        des_b: Descriptors from source frame b.
        ratio_thresh: Lowe's second-neighbor distance ratio threshold.
        ransac_thresh: Maximum reprojection error to treat a point as an inlier.
        transform_model: 'auto', 'homography', or 'similarity'.

    Returns:
        H: 3x3 transformation matrix mapping points from frame b to frame a.
        match_info: Dictionary containing matching statistics, inliers, RMSE, and decomposition.
    """
    if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
        H = np.eye(3, dtype=np.float64)
        return H, {
            "good_matches": [],
            "inliers": [],
            "inlier_ratio": 0.0,
            "inlier_pct": 0.0,
            "alignment_rmse": 999.0,
            "scale": 1.0,
            "angle_deg": 0.0,
            "tx": 0.0,
            "ty": 0.0,
            "H_homography": H.copy(),
            "H_similarity": H.copy(),
            "status": "insufficient_descriptors",
        }

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    if len(good) < 4:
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
            "H_homography": H.copy(),
            "H_similarity": H.copy(),
            "status": "insufficient_matches",
        }

    pts_a = np.float32([kps_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_b = np.float32([kps_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # Estimate 8-DoF homography
    H_homo, inlier_mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, ransac_thresh)
    if H_homo is None or inlier_mask is None:
        H_homo = np.eye(3, dtype=np.float64)
        inlier_mask = np.zeros((len(good), 1), dtype=np.uint8)

    # Also estimate 4-DoF similarity transform (rotation + uniform scale + translation)
    M_sim, sim_inliers = cv2.estimateAffinePartial2D(
        pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh
    )
    H_sim = np.eye(3, dtype=np.float64)
    if M_sim is not None:
        H_sim[:2, :] = M_sim

    inliers = [m for idx, m in enumerate(good) if inlier_mask[idx][0] == 1]
    inlier_ratio = len(inliers) / len(good) if len(good) > 0 else 0.0
    inlier_pct = inlier_ratio * 100.0

    # Select primary H based on transform_model
    if transform_model == "similarity":
        H = H_sim.copy()
    else:
        H = H_homo.copy()

    # Calculate alignment RMSE on inliers (reprojection error)
    if len(inliers) > 0:
        pts_b_inliers = np.float32([kps_b[m.trainIdx].pt for m in inliers]).reshape(-1, 1, 2)
        pts_a_inliers = np.float32([kps_a[m.queryIdx].pt for m in inliers]).reshape(-1, 1, 2)
        proj_pts = cv2.perspectiveTransform(pts_b_inliers, H)
        reproj_errs = np.linalg.norm(pts_a_inliers - proj_pts, axis=2)
        alignment_rmse = float(np.sqrt(np.mean(reproj_errs**2)))
    else:
        alignment_rmse = 999.0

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
        "H_homography": H_homo,
        "H_similarity": H_sim,
        "status": "success" if len(inliers) >= 4 else "low_inliers",
    }
    return H, match_info


def match_adjacent_pair(
    kps_curr: List[cv2.KeyPoint],
    des_curr: np.ndarray,
    kps_next: List[cv2.KeyPoint],
    des_next: np.ndarray,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
    transform_model: str = "auto",
) -> Tuple[np.ndarray, dict]:
    """
    Backwards-compatible wrapper matching adjacent frames (curr and next).
    Returns H_{next -> curr} mapping next frame into current frame coordinates.
    """
    return match_frame_pair(
        kps_a=kps_curr,
        des_a=des_curr,
        kps_b=kps_next,
        des_b=des_next,
        ratio_thresh=ratio_thresh,
        ransac_thresh=ransac_thresh,
        transform_model=transform_model,
    )


def detect_and_match_pairwise(
    frames: List[np.ndarray],
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
    transform_model: str = "auto",
) -> Tuple[List, List, Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], dict]]:
    """
    Pairwise feature extraction and homography recovery across a sequential frame list (0 -> 1 -> ...).

    Args:
        frames: List of N input frames.
        ratio_thresh: Lowe's ratio test threshold.
        ransac_thresh: RANSAC inlier threshold in pixels.
        transform_model: Transformation model ('auto', 'homography', 'similarity').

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
    print("STEP 2: SEQUENTIAL SIFT MATCHING & HOMOGRAPHY RECOVERY (H_{i+1 -> i})")
    print("=" * 72)

    for i in range(len(frames) - 1):
        H, info = match_adjacent_pair(
            kps[i],
            dess[i],
            kps[i + 1],
            dess[i + 1],
            ratio_thresh=ratio_thresh,
            ransac_thresh=ransac_thresh,
            transform_model=transform_model,
        )
        H_adj[(i, i + 1)] = H
        match_data[(i, i + 1)] = info

        print(
            f"  Pair ({i} -> {i+1}): {len(info['good_matches']):3d} matches | {len(info['inliers']):3d} inliers "
            f"(ratio: {info['inlier_ratio']:.3f}, {info['inlier_pct']:5.1f}%) | RMSE: {info['alignment_rmse']:5.2f} px | "
            f"Rot: {info['angle_deg']:+5.2f} deg | Scale: {info['scale']:.4f} | Shift: ({info['tx']:+6.1f}, {info['ty']:+5.1f}) px"
        )

    return kps, dess, H_adj, match_data


def match_all_candidate_pairs(
    frames: List[np.ndarray],
    kps: Optional[List[List[cv2.KeyPoint]]] = None,
    dess: Optional[List[np.ndarray]] = None,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
    min_inliers: int = 15,
    min_ratio: float = 0.25,
    transform_model: str = "auto",
) -> Tuple[
    List[List[cv2.KeyPoint]],
    List[np.ndarray],
    Dict[Tuple[int, int], np.ndarray],
    Dict[Tuple[int, int], dict],
    List[Tuple[int, int, int, float]],
]:
    """
    Exhaustively match all candidate frame pairs (i, j) with i < j to construct the
    complete visual overlap graph without assuming sequential order.

    Args:
        frames: List of N input frames.
        kps: Precomputed keypoints (or None to compute).
        dess: Precomputed descriptors (or None to compute).
        ratio_thresh: Lowe's ratio test threshold.
        ransac_thresh: RANSAC threshold in pixels.
        min_inliers: Minimum inliers required to verify a graph edge.
        min_ratio: Minimum inlier ratio required to verify a graph edge.
        transform_model: Transformation model ('auto', 'homography', 'similarity').

    Returns:
        kps: Keypoints per frame.
        dess: Descriptors per frame.
        H_pairs: Dict mapping (i, j) to H_{j -> i}.
        match_data: Dict mapping (i, j) to match details.
        verified_edges: List of tuples (i, j, inlier_count, inlier_ratio) for verified graph edges.
    """
    n = len(frames)
    if kps is None or dess is None:
        kps, dess = detect_sift_features(frames, contrast_thresh=0.02)

    total_pairs = n * (n - 1) // 2
    print("\n" + "=" * 72)
    print(f"STEP 2: ALL-PAIRS GRAPH MATCHING ({n} Frames, {total_pairs} Candidate Pairs)")
    print("=" * 72)

    H_pairs: Dict[Tuple[int, int], np.ndarray] = {}
    match_data: Dict[Tuple[int, int], dict] = {}
    verified_edges: List[Tuple[int, int, int, float]] = []

    for i in range(n):
        for j in range(i + 1, n):
            # Compute H_{j -> i}
            H, info = match_frame_pair(
                kps_a=kps[i],
                des_a=dess[i],
                kps_b=kps[j],
                des_b=dess[j],
                ratio_thresh=ratio_thresh,
                ransac_thresh=ransac_thresh,
                transform_model=transform_model,
            )
            H_pairs[(i, j)] = H
            match_data[(i, j)] = info

            n_inliers = len(info["inliers"])
            ratio = info["inlier_ratio"]

            if n_inliers >= min_inliers and ratio >= min_ratio:
                verified_edges.append((i, j, n_inliers, ratio))
                is_endpoint = (i == 0 and j == n - 1)
                is_non_adjacent = (j > i + 1)
                tag = ""
                if is_endpoint:
                    tag = " *** LOOP CLOSURE (ENDPOINT OVERLAP) ***"
                elif is_non_adjacent:
                    tag = f" [CHORD / MULTI-HOP OVERLAP ({j - i} hops)]"

                print(
                    f"  Verified Edge ({i:2d} <-> {j:2d}): {len(info['good_matches']):3d} matches | "
                    f"{n_inliers:3d} inliers ({ratio * 100:5.1f}%) | RMSE: {info['alignment_rmse']:5.2f} px | "
                    f"Rot: {info['angle_deg']:+5.2f} deg | Shift: ({info['tx']:+6.1f}, {info['ty']:+5.1f}) px{tag}"
                )

    print("-" * 72)
    print(f"Graph Summary: {len(verified_edges)} verified overlap edges discovered out of {total_pairs} candidates.")
    return kps, dess, H_pairs, match_data, verified_edges
