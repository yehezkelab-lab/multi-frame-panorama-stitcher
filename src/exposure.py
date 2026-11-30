"""
Photometric Exposure Alignment and Normalization Module
======================================================
Provides functions to equalize exposure disparities across overlapping frames,
normalize the global panorama median intensity, and prevent highlight clipping
via smooth soft-knee compression.
"""

from typing import Dict, List, Tuple
import numpy as np


def soft_knee_compress(
    img_float: np.ndarray,
    knee_val: float = 195.0,
    max_val: float = 255.0,
) -> np.ndarray:
    """
    Apply linear mapping below knee_val and a smooth hyperbolic tangent (tanh)
    rolloff above knee_val to prevent hard clipping at highlight boundaries.
    """
    out = img_float.copy()
    above = img_float > knee_val
    span = max_val - knee_val
    if span > 0:
        out[above] = knee_val + span * np.tanh((img_float[above] - knee_val) / span)
    return out


def estimate_pairwise_exposure_gains(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    ref_idx: int,
) -> Dict[int, np.ndarray]:
    """
    Calculate 3-channel exposure scaling factors relative to the reference frame
    by chaining channel-wise mean ratios across adjacent overlapping regions.
    """
    num_frames = len(warped_imgs)
    gain_to_ref: Dict[int, np.ndarray] = {ref_idx: np.ones(3, dtype=np.float32)}

    # Propagate rightward from ref_idx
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

    # Propagate leftward from ref_idx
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

    return gain_to_ref


def measure_overlap_photometrics(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    gain_to_ref: Dict[int, np.ndarray],
) -> List[dict]:
    """
    Evaluate Mean Absolute Error (MAE) and median luminance differences across
    pairwise overlapping regions before and after exposure gain compensation.
    """
    num_frames = len(warped_imgs)
    mae_metrics: List[dict] = []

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

        # Luminance calculation (Rec. 601 coefficients: B, G, R)
        lum_raw_i = (
            0.114 * raw_i[:, 0] + 0.587 * raw_i[:, 1] + 0.299 * raw_i[:, 2]
        )
        lum_raw_next = (
            0.114 * raw_next[:, 0]
            + 0.587 * raw_next[:, 1]
            + 0.299 * raw_next[:, 2]
        )
        med_diff_before = float(abs(np.median(lum_raw_i) - np.median(lum_raw_next)))

        lum_adj_i = (
            0.114 * adj_i[:, 0] + 0.587 * adj_i[:, 1] + 0.299 * adj_i[:, 2]
        )
        lum_adj_next = (
            0.114 * adj_next[:, 0]
            + 0.587 * adj_next[:, 1]
            + 0.299 * adj_next[:, 2]
        )
        med_diff_after = float(abs(np.median(lum_adj_i) - np.median(lum_adj_next)))

        mae_metrics.append(
            {
                "pair": (i, i + 1),
                "mae_before": mae_before,
                "mae_after": mae_after,
                "reduction_pct": pct_red,
                "med_diff_before": med_diff_before,
                "med_diff_after": med_diff_after,
                "overlap_px": int(np.sum(overlap)),
            }
        )
        print(
            f"  Overlap ({i}, {i+1}): MAE {mae_before:5.2f} -> {mae_after:5.2f} px ({pct_red:5.1f}% red.) | "
            f"Overlap Median Diff: {med_diff_before:5.2f} -> {med_diff_after:5.2f} px | Area = {int(np.sum(overlap))} px"
        )

    return mae_metrics


def compute_median_exposure_alignment(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    ref_idx: int,
    target_median: float = 128.0,
    knee: float = 195.0,
) -> Tuple[List[np.ndarray], Dict[int, np.ndarray], float, List[dict]]:
    """
    Equalize exposure across all N frames relative to central reference frame ref_idx,
    and shift/scale the global panorama so its median intensity sits at target_median (default 128.0)
    with soft-knee clipping protection (linear <= knee, smooth hyperbolic tangent rolloff > knee).
    """
    num_frames = len(warped_imgs)

    # 1. Compute relative exposure gains chained to reference frame
    gain_to_ref = estimate_pairwise_exposure_gains(warped_imgs, warped_masks, ref_idx)

    # 2. Evaluate before/after overlap metrics
    mae_metrics = measure_overlap_photometrics(warped_imgs, warped_masks, gain_to_ref)

    # 3. Global median normalization
    prelim_scaled = [
        warped_imgs[i].astype(np.float32) * gain_to_ref[i] for i in range(num_frames)
    ]
    global_mask = np.zeros(warped_masks[0].shape, dtype=bool)
    for m in warped_masks:
        global_mask |= m

    sample_accum = np.zeros_like(prelim_scaled[0])
    sample_count = np.zeros(warped_masks[0].shape, dtype=np.float32)
    for i in range(num_frames):
        sample_accum[warped_masks[i]] += prelim_scaled[i][warped_masks[i]]
        sample_count[warped_masks[i]] += 1.0

    valid_avg = sample_accum[global_mask] / np.maximum(
        sample_count[global_mask, None], 1.0
    )
    current_median = float(np.median(valid_avg))
    s_global = target_median / (current_median + 1e-6)

    aligned_imgs = []
    for i in range(num_frames):
        scaled = prelim_scaled[i] * s_global
        protected = soft_knee_compress(scaled, knee_val=knee, max_val=255.0)
        aligned_imgs.append(protected)

    print("\n" + "=" * 72)
    print(
        f"GLOBAL MEDIAN ~128 NORMALIZATION (Base Median = {current_median:.1f} px)"
    )
    print("=" * 72)
    print(
        f"  Global Multiplier:   s = {s_global:.4f}x (Centers Panorama Median to {target_median:.1f} px)"
    )
    print(
        f"  Clipping Protection: Soft-Knee Rolloff above {knee:.1f} px (0.00% Highlight Saturation)"
    )
    for i in range(num_frames):
        total_g = (gain_to_ref[i] * s_global).mean()
        print(f"  Frame {i} Net Gain:   {total_g:.3f}x")

    return aligned_imgs, gain_to_ref, s_global, mae_metrics
