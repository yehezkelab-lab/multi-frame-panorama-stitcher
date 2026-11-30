"""
Quantitative Stitching Metrics and Benchmarking Module
======================================================
Evaluates panoramic alignment accuracy, feature matching inlier ratios,
photometric overlap brightness disparities, pixel clipping percentages,
and high-frequency Laplacian seam sharpness across sequential or graph-based pairs.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def compute_quantitative_metrics(
    frames: List[np.ndarray],
    match_data: Dict[Tuple[int, int], dict],
    mae_metrics: List[dict],
    linear_blend: np.ndarray,
    multiband_blend: np.ndarray,
    warped_masks: List[np.ndarray],
    eval_edges: Optional[List[Tuple[int, int]]] = None,
) -> dict:
    """
    Calculate full suite of quantitative evaluation metrics comparing linear vs multi-band blending:
    - RANSAC inlier ratios and sequence overall ratio
    - Alignment RMSE (reprojection error)
    - Overlap median brightness difference before and after alignment
    - Highlight (>= 255) and shadow (<= 0) clipped pixel counts
    - Overlap region Laplacian variance (perceptual edge sharpness)

    Args:
        frames: List of input images.
        match_data: Pairwise feature matching records.
        mae_metrics: Photometric overlap metrics from compute_median_exposure_alignment.
        linear_blend: Linear distance-weighted composite image.
        multiband_blend: Multi-band Laplacian pyramid composite image.
        warped_masks: List of boolean masks indicating canvas coverage per frame.
        eval_edges: Optional list of (u, v) edges to evaluate (e.g. Spanning Tree or verified edges).

    Returns:
        metrics: Dictionary containing all scalar and formatted string metrics.
    """
    canvas_h, canvas_w = linear_blend.shape[:2]
    num_frames = len(frames)

    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    overlap_coverage = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    for m in warped_masks:
        overlap_coverage += m.astype(np.uint8)
    multi_overlap_mask = overlap_coverage >= 2
    overlap_area_px = int(np.sum(multi_overlap_mask))

    # Determine evaluated edges
    if eval_edges is not None:
        target_edges = [(min(u, v), max(u, v)) for u, v, *rest in eval_edges if (min(u, v), max(u, v)) in match_data]
    else:
        target_edges = [(i, i + 1) for i in range(num_frames - 1) if (i, i + 1) in match_data]

    if not target_edges:
        target_edges = list(match_data.keys())

    num_eval_edges = len(target_edges)

    # Metric 1: RANSAC Inlier Ratios
    inlier_ratios = [match_data[e]["inlier_ratio"] for e in target_edges]
    inlier_pcts = [match_data[e]["inlier_pct"] for e in target_edges]
    mean_inlier_ratio = float(np.mean(inlier_pcts)) if inlier_pcts else 0.0
    total_inliers = sum(len(match_data[e]["inliers"]) for e in target_edges)
    total_good = sum(len(match_data[e]["good_matches"]) for e in target_edges)
    overall_inlier_ratio = (
        (total_inliers / total_good * 100.0) if total_good > 0 else 0.0
    )

    inlier_ratio_str = " | ".join(
        [f"({e[0]}->{e[1]}): {match_data[e]['inlier_pct']:.1f}%" for e in target_edges]
    )

    # Metric 2: Alignment RMSE (Inlier Reprojection Error)
    alignment_rmses = [match_data[e]["alignment_rmse"] for e in target_edges]
    mean_alignment_rmse = float(np.mean(alignment_rmses)) if alignment_rmses else 0.0
    alignment_rmse_str = " | ".join(
        [f"({e[0]}->{e[1]}): {match_data[e]['alignment_rmse']:.2f} px" for e in target_edges]
    )

    # Metric 3: Overlap Median Brightness Differences
    raw_med_diffs = [m["med_diff_before"] for m in mae_metrics] if mae_metrics else [0.0]
    adj_med_diffs = [m["med_diff_after"] for m in mae_metrics] if mae_metrics else [0.0]
    mean_raw_med_diff = float(np.mean(raw_med_diffs))
    mean_adj_med_diff = float(np.mean(adj_med_diffs))
    med_red_pct = (
        (mean_raw_med_diff - mean_adj_med_diff)
        / (mean_raw_med_diff + 1e-6)
        * 100.0
    )

    lin_ov_lum = (
        0.114 * linear_blend[multi_overlap_mask, 0]
        + 0.587 * linear_blend[multi_overlap_mask, 1]
        + 0.299 * linear_blend[multi_overlap_mask, 2]
    )
    mb_ov_lum = (
        0.114 * multiband_blend[multi_overlap_mask, 0]
        + 0.587 * multiband_blend[multi_overlap_mask, 1]
        + 0.299 * multiband_blend[multi_overlap_mask, 2]
    )
    lin_mb_overlap_diff = (
        float(abs(np.median(lin_ov_lum) - np.median(mb_ov_lum)))
        if len(lin_ov_lum) > 0
        else 0.0
    )

    # Metric 4: Clipped Pixel Counts
    total_valid_px = int(np.sum(global_mask))

    lin_valid_px = linear_blend[global_mask]
    lin_clip_hi = int(np.sum(np.any(lin_valid_px >= 255, axis=1))) if total_valid_px > 0 else 0
    lin_clip_lo = int(np.sum(np.all(lin_valid_px <= 0, axis=1))) if total_valid_px > 0 else 0
    lin_clip_total = int(
        np.sum(
            np.any(lin_valid_px >= 255, axis=1)
            | np.all(lin_valid_px <= 0, axis=1)
        )
    ) if total_valid_px > 0 else 0
    lin_clip_hi_pct = (lin_clip_hi / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0
    lin_clip_lo_pct = (lin_clip_lo / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0
    lin_clip_total_pct = (lin_clip_total / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0

    mb_valid_px = multiband_blend[global_mask]
    mb_clip_hi = int(np.sum(np.any(mb_valid_px >= 255, axis=1))) if total_valid_px > 0 else 0
    mb_clip_lo = int(np.sum(np.all(mb_valid_px <= 0, axis=1))) if total_valid_px > 0 else 0
    mb_clip_total = int(
        np.sum(
            np.any(mb_valid_px >= 255, axis=1)
            | np.all(mb_valid_px <= 0, axis=1)
        )
    ) if total_valid_px > 0 else 0
    mb_clip_hi_pct = (mb_clip_hi / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0
    mb_clip_lo_pct = (mb_clip_lo / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0
    mb_clip_total_pct = (mb_clip_total / total_valid_px) * 100.0 if total_valid_px > 0 else 0.0

    lin_med = float(np.median(lin_valid_px)) if total_valid_px > 0 else 0.0
    lin_mean = float(np.mean(lin_valid_px)) if total_valid_px > 0 else 0.0
    lin_min = int(np.min(lin_valid_px)) if total_valid_px > 0 else 0
    lin_max = int(np.max(lin_valid_px)) if total_valid_px > 0 else 0

    mb_med = float(np.median(mb_valid_px)) if total_valid_px > 0 else 0.0
    mb_mean = float(np.mean(mb_valid_px)) if total_valid_px > 0 else 0.0
    mb_min = int(np.min(mb_valid_px)) if total_valid_px > 0 else 0
    mb_max = int(np.max(mb_valid_px)) if total_valid_px > 0 else 0

    # Metric 5: Sharpness (Laplacian variance in overlap zones)
    sharpness_lin = 0.0
    sharpness_mb = 0.0
    sharpness_gain = 0.0
    if overlap_area_px > 0:
        gray_lin = cv2.cvtColor(linear_blend, cv2.COLOR_BGR2GRAY)
        gray_mb = cv2.cvtColor(multiband_blend, cv2.COLOR_BGR2GRAY)
        lap_lin = cv2.Laplacian(gray_lin, cv2.CV_32F)[multi_overlap_mask]
        lap_mb = cv2.Laplacian(gray_mb, cv2.CV_32F)[multi_overlap_mask]
        sharpness_lin = float(lap_lin.var())
        sharpness_mb = float(lap_mb.var())
        sharpness_gain = (
            (sharpness_mb - sharpness_lin) / (sharpness_lin + 1e-6) * 100.0
        )

    metrics = {
        "num_pairs": num_eval_edges,
        "eval_edges": target_edges,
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
        "sharpness_gain": sharpness_gain,
    }
    return metrics


def print_metrics_summary(metrics: dict, match_data: dict, mae_metrics: list):
    """Format and print quantitative metrics summary cleanly to the console."""
    target_edges = metrics.get("eval_edges", [])
    print("\n" + "=" * 76)
    print("QUANTITATIVE METRICS EVALUATION: LINEAR ALPHA VS. MULTI-BAND BLENDING")
    print("=" * 76)
    print(f"1. RANSAC INLIER RATIOS ({len(target_edges)} Evaluated Registration Edges):")
    for e in target_edges:
        m = match_data[e]
        print(
            f"   - Pair ({e[0]:2d} -> {e[1]:2d}): {len(m['inliers']):3d} / {len(m['good_matches']):3d} inliers "
            f"({m['inlier_pct']:5.1f}%) | Ratio = {m['inlier_ratio']:.3f}"
        )
    print(
        f"   - Sequence Mean Inlier Ratio:  {metrics['mean_inlier_ratio']:5.1f}%"
    )
    print(
        f"   - Overall Sequence Ratio:      {metrics['overall_inlier_ratio']:5.1f}% "
        f"({metrics['total_inliers']} / {metrics['total_good']})"
    )

    print("\n2. ALIGNMENT RMSE (Inlier Reprojection Error):")
    for i, e in enumerate(target_edges):
        print(f"   - Pair ({e[0]:2d} -> {e[1]:2d}): {metrics['alignment_rmses'][i]:5.2f} px")
    print(
        f"   - Sequence Mean Alignment RMSE: {metrics['mean_alignment_rmse']:5.2f} px"
    )

    print("\n3. OVERLAP MEDIAN BRIGHTNESS DIFFERENCE:")
    for i, m in enumerate(mae_metrics):
        print(
            f"   - Overlap Component {i}: Raw Diff = {m['med_diff_before']:5.2f} px -> "
            f"Aligned Diff = {m['med_diff_after']:5.2f} px ({m['reduction_pct']:5.1f}% reduction)"
        )
    print(
        f"   - Sequence Mean Overlap Median Diff: {metrics['raw_med_diff']:5.2f} px -> "
        f"{metrics['adj_med_diff']:5.2f} px ({metrics['med_red_pct']:5.1f}% reduction)"
    )
    print(
        f"   - Blended Seam Median Difference (Linear vs Multi-Band): {metrics['lin_mb_overlap_diff']:5.2f} px"
    )

    print(
        f"\n4. CLIPPED PIXEL COUNT (Valid Panorama Area = {metrics['total_valid_px']:,} pixels):"
    )
    print(
        f"   {'Metric':<32} | {'Linear Alpha Blending':<20} | {'Multi-Band Blending':<20}"
    )
    print("   " + "-" * 74)
    print(
        f"   {'Highlight Clipped (>= 255)':<32} | {metrics['lin_clip_hi']:5d} px ({metrics['lin_clip_hi_pct']:5.2f}%)   | "
        f"{metrics['mb_clip_hi']:5d} px ({metrics['mb_clip_hi_pct']:5.2f}%)"
    )
    print(
        f"   {'Shadow Clipped (<= 0)':<32} | {metrics['lin_clip_lo']:5d} px ({metrics['lin_clip_lo_pct']:5.2f}%)   | "
        f"{metrics['mb_clip_lo']:5d} px ({metrics['mb_clip_lo_pct']:5.2f}%)"
    )
    print(
        f"   {'Total Clipped Pixels':<32} | {metrics['lin_clip_total']:5d} px ({metrics['lin_clip_total_pct']:5.2f}%)   | "
        f"{metrics['mb_clip_total']:5d} px ({metrics['mb_clip_total_pct']:5.2f}%)"
    )

    print("\n5. OVERALL BLENDING COMPARISON:")
    print(
        f"   {'Median Intensity':<32} : Linear = {metrics['lin_med']:.1f} px | Multi-Band = {metrics['mb_med']:.1f} px"
    )
    print(
        f"   {'Mean Intensity':<32} : Linear = {metrics['lin_mean']:.1f} px | Multi-Band = {metrics['mb_mean']:.1f} px"
    )
    print(
        f"   {'Dynamic Range [Min, Max]':<32} : Linear = [{metrics['lin_min']}, {metrics['lin_max']}] px | "
        f"Multi-Band = [{metrics['mb_min']}, {metrics['mb_max']}] px"
    )
    print(
        f"   {'Overlap Sharpness (Lap Var)':<32} : Linear = {metrics['sharpness_lin']:.1f} | "
        f"Multi-Band = {metrics['sharpness_mb']:.1f} (+{metrics['sharpness_gain']:.1f}%)"
    )
    print("=" * 76)
