import math
from typing import Dict, List, Tuple
import cv2
import numpy as np


def detect_and_match_pairwise(
    frames: List[np.ndarray],
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 3.0,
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
        print(
            f"  - Frame {i}: {len(kp):4d} keypoints | Mean Intensity = {frame.mean():5.1f} | Median = {np.median(frame):5.1f}"
        )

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
            pts_next_inliers = np.float32(
                [kps[i + 1][m.trainIdx].pt for m in inliers]
            ).reshape(-1, 1, 2)
            pts_i_inliers = np.float32(
                [kps[i][m.queryIdx].pt for m in inliers]
            ).reshape(-1, 1, 2)
            proj_pts = cv2.perspectiveTransform(pts_next_inliers, H)
            reproj_errs = np.linalg.norm(pts_i_inliers - proj_pts, axis=2)
            alignment_rmse = float(np.sqrt(np.mean(reproj_errs**2)))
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
            "ty": ty,
        }

        print(
            f"  Pair ({i} -> {i+1}): {len(good):3d} matches | {len(inliers):3d} inliers "
            f"(ratio: {inlier_ratio:.3f}, {inlier_pct:5.1f}%) | RMSE: {alignment_rmse:5.2f} px | "
            f"Rot: {angle_deg:+5.2f} deg | Scale: {scale:.4f} | Shift: ({tx:+6.1f}, {ty:+5.1f}) px"
        )

    return kps, dess, H_adj, match_data
