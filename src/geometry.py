"""
Geometric Registration and Canvas Warping Module
================================================
Chains pairwise homographies to an anchor reference coordinate frame, determines
the global bounding canvas geometry, and projects frames and binary masks onto
the shared panorama coordinate space via perspective warping.
"""

import math
from typing import Dict, List, Tuple
import cv2
import numpy as np


def chain_homographies_to_reference(
    H_adj: Dict[Tuple[int, int], np.ndarray],
    num_frames: int,
    ref_idx: int = -1,
) -> Tuple[int, Dict[int, np.ndarray]]:
    """
    Chain pairwise homographies H_{i+1 -> i} to map each frame i into the coordinate
    space of central reference frame ref_idx.

    Args:
        H_adj: Dictionary of adjacent pairwise homographies mapping (i+1) -> i.
        num_frames: Total number of frames in sequence.
        ref_idx: Central anchor frame index (-1 for automatic midpoint).

    Returns:
        ref_idx: Resolved anchor frame index.
        H_to_ref: Mapping from frame index i to 3x3 homography matrix H_{i -> ref}.
    """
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
        tx, ty = float(H[0, 2]), float(H[1, 2])
        role = (
            "[CENTRAL REFERENCE]"
            if i == ref_idx
            else f"[Chained to Frame {ref_idx}]"
        )
        print(
            f"  Frame {i} -> Ref {ref_idx}: Rot = {deg:+5.2f} deg | Scale = {s:.4f} | "
            f"Translation: ({tx:+6.1f}, {ty:+5.1f}) px  {role}"
        )

    return ref_idx, H_to_ref


def compute_global_canvas_geometry(
    frames: List[np.ndarray],
    H_to_ref: Dict[int, np.ndarray],
    pad: int = 25,
) -> Tuple[int, int, int, int, List[np.ndarray]]:
    """
    Project frame boundary corners through H_to_ref to determine the global canvas bounding box
    and synthesize offset transformation matrices.

    Args:
        frames: List of input frame arrays.
        H_to_ref: Homographies mapping each frame to the reference frame.
        pad: Padding in pixels added around canvas perimeter.

    Returns:
        canvas_h: Total canvas height in pixels.
        canvas_w: Total canvas width in pixels.
        offset_x: Translation offset applied in x (dx).
        offset_y: Translation offset applied in y (dy).
        H_totals: List of 3x3 transformation matrices mapping each frame to the canvas.
    """
    all_corners = []
    h_f, w_f = frames[0].shape[:2]
    corners_f = np.float32(
        [[0, 0], [w_f, 0], [w_f, h_f], [0, h_f]]
    ).reshape(-1, 1, 2)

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

    H_trans = np.array(
        [[1.0, 0.0, float(offset_x)], [0.0, 1.0, float(offset_y)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_totals = [H_trans @ H_to_ref[i] for i in range(len(frames))]

    print("\n" + "=" * 72)
    print("STEP 4: SHARED GLOBAL CANVAS GEOMETRY")
    print("=" * 72)
    print(
        f"  Canvas Dimensions:   {canvas_w} x {canvas_h} px (Width x Height, Pad = {pad} px)"
    )
    print(f"  Bounding Box:        X in [{x_min}, {x_max}], Y in [{y_min}, {y_max}]")
    print(f"  Canvas Offsets:      dx = {offset_x} px, dy = {offset_y} px")

    return canvas_h, canvas_w, offset_x, offset_y, H_totals


def warp_frames_and_masks(
    frames: List[np.ndarray],
    H_totals: List[np.ndarray],
    canvas_h: int,
    canvas_w: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Warp all frames and binary valid masks onto the shared global canvas.

    Args:
        frames: List of input images.
        H_totals: Composite transformation matrices mapping frames to the canvas.
        canvas_h: Target canvas height.
        canvas_w: Target canvas width.

    Returns:
        warped_imgs: List of warped image arrays on the canvas.
        warped_masks: List of boolean masks indicating valid non-border pixels per frame.
    """
    h_f, w_f = frames[0].shape[:2]
    ones_mask = np.ones((h_f, w_f), dtype=np.uint8) * 255

    warped_imgs = []
    warped_masks = []
    for i in range(len(frames)):
        w_img = cv2.warpPerspective(
            frames[i],
            H_totals[i],
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )
        w_mask = (
            cv2.warpPerspective(
                ones_mask,
                H_totals[i],
                (canvas_w, canvas_h),
                flags=cv2.INTER_NEAREST,
            )
            > 0
        )
        warped_imgs.append(w_img)
        warped_masks.append(w_mask)

    return warped_imgs, warped_masks
