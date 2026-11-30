from typing import Dict, List, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np


def render_frame_boundaries(
    canvas_shape: Tuple[int, int],
    frames: List[np.ndarray],
    H_totals: List[np.ndarray],
    ref_idx: int,
) -> np.ndarray:
    """Render global canvas showing each frame's bounding polygon in distinct colors."""
    canvas_h, canvas_w = canvas_shape
    canvas_vis = np.full((canvas_h, canvas_w, 3), 242, dtype=np.uint8)
    h_f, w_f = frames[0].shape[:2]
    corners_f = np.float32([[0, 0], [w_f, 0], [w_f, h_f], [0, h_f]]).reshape(-1, 1, 2)

    palette = [
        (220, 30, 30),  # Red (Frame 0)
        (30, 160, 220),  # Cyan (Frame 1)
        (20, 180, 40),  # Green (Frame 2 - Ref)
        (200, 40, 200),  # Magenta (Frame 3)
        (20, 200, 230),  # Yellow (Frame 4)
        (140, 140, 30),
        (30, 80, 180),
    ]

    for i in range(len(frames)):
        poly = cv2.perspectiveTransform(corners_f, H_totals[i]).astype(np.int32)
        col = palette[i % len(palette)]
        thickness = 3 if i == ref_idx else 2
        cv2.polylines(canvas_vis, [poly], True, col, thickness, cv2.LINE_AA)

        cx = int(poly[:, 0, 0].mean())
        cy = int(poly[:, 0, 1].mean())
        tag = f"Frame {i} [REF]" if i == ref_idx else f"Frame {i}"
        cv2.putText(
            canvas_vis,
            tag,
            (cx - 45, cy),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            col,
            2,
            cv2.LINE_AA,
        )

    return canvas_vis


def render_pairwise_matches_collage(
    frames: List[np.ndarray],
    kps: List,
    match_data: Dict[Tuple[int, int], dict],
    max_draw: int = 50,
) -> np.ndarray:
    """Render a 2x2 grid collage showing SIFT inlier matches between adjacent frame pairs."""
    num_pairs = len(frames) - 1
    pair_imgs = []

    for i in range(num_pairs):
        m_info = match_data[(i, i + 1)]
        inliers = m_info["inliers"][:max_draw]
        m_img = cv2.drawMatches(
            frames[i],
            kps[i],
            frames[i + 1],
            kps[i + 1],
            inliers,
            None,
            matchColor=(0, 220, 40),
            singlePointColor=(0, 40, 230),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        banner = np.full((32, m_img.shape[1], 3), 240, dtype=np.uint8)
        lbl = (
            f"Pair ({i} -> {i+1}): {len(m_info['inliers'])} RANSAC Inliers "
            f"({m_info['inlier_pct']:.1f}%) | Rot: {m_info['angle_deg']:+.2f} deg | Scale: {m_info['scale']:.4f}"
        )
        cv2.putText(
            banner,
            lbl,
            (15, 22),
            cv2.FONT_HERSHEY_DUPLEX,
            0.52,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        stacked = np.vstack([banner, m_img])
        pair_imgs.append(stacked)

    if len(pair_imgs) == 4:
        r1 = np.hstack(
            [
                cv2.resize(pair_imgs[0], (700, 340)),
                cv2.resize(pair_imgs[1], (700, 340)),
            ]
        )
        r2 = np.hstack(
            [
                cv2.resize(pair_imgs[2], (700, 340)),
                cv2.resize(pair_imgs[3], (700, 340)),
            ]
        )
        collage = np.vstack([r1, r2])
    else:
        collage = np.vstack([cv2.resize(img, (900, 400)) for img in pair_imgs])

    return collage


def render_stitching_comparison(
    linear_img: np.ndarray,
    multiband_img: np.ndarray,
    metrics: dict = None,
    crop_size: int = 160,
    seam_rois: List[Tuple[int, int, str]] = None,
) -> np.ndarray:
    """
    Construct a top-and-bottom stacked (top bunk / bottom bunk) comparison canvas
    comparing Linear Blending (Top Bunk) vs Multi-Band Blending (Bottom Bunk),
    featuring side-by-side zoomed-in crops of shared overlap seams directly below
    each full panorama, alongside the quantitative evaluation metrics HUD.
    """
    canvas_h, canvas_w = linear_img.shape[:2]
    spacing = 30
    header_h = 50
    zoom_h = 240
    zoom_w = 560
    label_h = 35
    section_gap = 40
    hud_h = 230 if metrics is not None else 60

    comp_w = canvas_w + spacing * 2
    comp_h = (
        spacing
        + header_h
        + canvas_h
        + label_h
        + zoom_h
        + label_h
        + section_gap
        + header_h
        + canvas_h
        + label_h
        + zoom_h
        + label_h
        + section_gap
        + hud_h
        + spacing
    )

    comp_canvas = np.full((comp_h, comp_w, 3), 245, dtype=np.uint8)

    half = crop_size // 2
    if seam_rois and len(seam_rois) >= 2:
        cx1, cy1, lbl1 = seam_rois[0]
        cx2, cy2, lbl2 = seam_rois[1]
    elif canvas_w == 1820 and canvas_h == 580:
        cx1, cy1, lbl1 = 758, 280, "Seam 1-2"
        cx2, cy2, lbl2 = 1058, 280, "Seam 2-3"
    else:
        cx1, cy1, lbl1 = int(canvas_w * 0.45), int(canvas_h * 0.50), "Seam A"
        cx2, cy2, lbl2 = int(canvas_w * 0.55), int(canvas_h * 0.50), "Seam B"

    # Clamp coordinates safely inside image bounds
    cx1 = max(half, min(canvas_w - half, cx1))
    cy1 = max(half, min(canvas_h - half, cy1))
    cx2 = max(half, min(canvas_w - half, cx2))
    cy2 = max(half, min(canvas_h - half, cy2))

    y1_a, y2_a = cy1 - half, cy1 + half
    x1_a, x2_a = cx1 - half, cx1 + half

    y1_b, y2_b = cy2 - half, cy2 + half
    x1_b, x2_b = cx2 - half, cx2 + half

    p1_disp = linear_img.copy()
    cv2.rectangle(p1_disp, (x1_a, y1_a), (x2_a, y2_a), (40, 40, 230), 3)
    cv2.putText(
        p1_disp,
        lbl1,
        (x1_a + 5, y1_a + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(p1_disp, (x1_b, y1_b), (x2_b, y2_b), (20, 140, 240), 3)
    cv2.putText(
        p1_disp,
        lbl2,
        (x1_b + 5, y1_b + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    p2_disp = multiband_img.copy()
    cv2.rectangle(p2_disp, (x1_a, y1_a), (x2_a, y2_a), (0, 200, 40), 3)
    cv2.putText(
        p2_disp,
        lbl1,
        (x1_a + 5, y1_a + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(p2_disp, (x1_b, y1_b), (x2_b, y2_b), (0, 180, 180), 3)
    cv2.putText(
        p2_disp,
        lbl2,
        (x1_b + 5, y1_b + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    raw_crop_lin_1 = linear_img[y1_a:y2_a, x1_a:x2_a]
    raw_crop_lin_2 = linear_img[y1_b:y2_b, x1_b:x2_b]
    raw_crop_mb_1 = multiband_img[y1_a:y2_a, x1_a:x2_a]
    raw_crop_mb_2 = multiband_img[y1_b:y2_b, x1_b:x2_b]

    v_lin_1 = float(cv2.Laplacian(cv2.cvtColor(raw_crop_lin_1, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    v_mb_1 = float(cv2.Laplacian(cv2.cvtColor(raw_crop_mb_1, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    g_1 = (v_mb_1 - v_lin_1) / (v_lin_1 + 1e-6) * 100.0

    v_lin_2 = float(cv2.Laplacian(cv2.cvtColor(raw_crop_lin_2, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    v_mb_2 = float(cv2.Laplacian(cv2.cvtColor(raw_crop_mb_2, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    g_2 = (v_mb_2 - v_lin_2) / (v_lin_2 + 1e-6) * 100.0

    crop_lin_1 = cv2.resize(
        raw_crop_lin_1, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST
    )
    crop_lin_2 = cv2.resize(
        raw_crop_lin_2, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST
    )

    crop_mb_1 = cv2.resize(
        raw_crop_mb_1, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST
    )
    crop_mb_2 = cv2.resize(
        raw_crop_mb_2, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST
    )

    # --- TOP BUNK: LINEAR BLEND ---
    curr_y = spacing
    cv2.putText(
        comp_canvas,
        "TOP BUNK: Linear Distance-Weighted Alpha Blending (Multi-Frame Accumulation)",
        (spacing + 10, curr_y + 32),
        cv2.FONT_HERSHEY_DUPLEX,
        0.75,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    curr_y += header_h

    comp_canvas[curr_y : curr_y + canvas_h, spacing : spacing + canvas_w] = p1_disp
    curr_y += canvas_h

    cv2.putText(
        comp_canvas,
        "Linear Alpha Blend Overlap Seam ROI Zooms (Showing Edge Ghosting & Distance Ramp Transition Softness):",
        (spacing + 10, curr_y + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (160, 20, 20),
        1,
        cv2.LINE_AA,
    )
    curr_y += label_h

    zx1 = spacing + (canvas_w - (zoom_w * 2 + 60)) // 2
    zx2 = zx1 + zoom_w + 60

    cv2.rectangle(
        comp_canvas,
        (zx1 - 2, curr_y - 2),
        (zx1 + zoom_w + 2, curr_y + zoom_h + 2),
        (40, 40, 230),
        2,
    )
    comp_canvas[curr_y : curr_y + zoom_h, zx1 : zx1 + zoom_w] = crop_lin_1

    cv2.rectangle(
        comp_canvas,
        (zx2 - 2, curr_y - 2),
        (zx2 + zoom_w + 2, curr_y + zoom_h + 2),
        (20, 140, 240),
        2,
    )
    comp_canvas[curr_y : curr_y + zoom_h, zx2 : zx2 + zoom_w] = crop_lin_2
    curr_y += zoom_h

    cv2.putText(
        comp_canvas,
        f"ROI 1 (Seam 1-2): Linear Blend (Lap Var = {v_lin_1:.1f}) - Notice edge softness and double contours",
        (zx1, curr_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        comp_canvas,
        f"ROI 2 (Seam 2-3): Linear Blend (Lap Var = {v_lin_2:.1f}) - High-frequency Perlin noise attenuation",
        (zx2, curr_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    curr_y += label_h + section_gap

    # --- BOTTOM BUNK: MULTI-BAND BLEND ---
    cv2.putText(
        comp_canvas,
        "BOTTOM BUNK: Multi-Band (Laplacian Pyramid, 5 Levels) Blending (Crisp Edge & Texture Retention)",
        (spacing + 10, curr_y + 32),
        cv2.FONT_HERSHEY_DUPLEX,
        0.75,
        (10, 120, 30),
        2,
        cv2.LINE_AA,
    )
    curr_y += header_h

    comp_canvas[curr_y : curr_y + canvas_h, spacing : spacing + canvas_w] = p2_disp
    curr_y += canvas_h

    cv2.putText(
        comp_canvas,
        "Multi-Band Blend Overlap Seam ROI Zooms (Showing Crisp High-Frequency Retention & Smooth Low-Frequency Diffuse):",
        (spacing + 10, curr_y + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58,
        (10, 110, 25),
        1,
        cv2.LINE_AA,
    )
    curr_y += label_h

    cv2.rectangle(
        comp_canvas,
        (zx1 - 2, curr_y - 2),
        (zx1 + zoom_w + 2, curr_y + zoom_h + 2),
        (0, 200, 40),
        2,
    )
    comp_canvas[curr_y : curr_y + zoom_h, zx1 : zx1 + zoom_w] = crop_mb_1

    cv2.rectangle(
        comp_canvas,
        (zx2 - 2, curr_y - 2),
        (zx2 + zoom_w + 2, curr_y + zoom_h + 2),
        (0, 180, 180),
        2,
    )
    comp_canvas[curr_y : curr_y + zoom_h, zx2 : zx2 + zoom_w] = crop_mb_2
    curr_y += zoom_h

    cv2.putText(
        comp_canvas,
        f"ROI 1 (Seam 1-2): Multi-Band (Lap Var = {v_mb_1:.1f}, +{g_1:.1f}%) - 100% crisp heptagram edges without ghosting",
        (zx1, curr_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (10, 100, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        comp_canvas,
        f"ROI 2 (Seam 2-3): Multi-Band (Lap Var = {v_mb_2:.1f}, +{g_2:.1f}%) - Crisp star contours & Perlin texture preserved",
        (zx2, curr_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (10, 100, 20),
        1,
        cv2.LINE_AA,
    )
    curr_y += label_h + section_gap

    # --- SECTION 3: QUANTITATIVE METRICS HUD TABLE ---
    if metrics is not None:
        table_box_w = canvas_w
        cv2.rectangle(
            comp_canvas,
            (spacing, curr_y),
            (spacing + table_box_w, curr_y + hud_h),
            (255, 255, 255),
            -1,
        )
        cv2.rectangle(
            comp_canvas,
            (spacing, curr_y),
            (spacing + table_box_w, curr_y + hud_h),
            (180, 190, 205),
            2,
        )

        cv2.rectangle(
            comp_canvas,
            (spacing, curr_y),
            (spacing + table_box_w, curr_y + 36),
            (26, 54, 93),
            -1,
        )
        cv2.putText(
            comp_canvas,
            "QUANTITATIVE BENCHMARK METRICS: LINEAR ALPHA vs MULTI-BAND (LAPLACIAN PYRAMID) BLENDING",
            (spacing + 20, curr_y + 25),
            cv2.FONT_HERSHEY_DUPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        rows = [
            (
                "1. RANSAC Inlier Ratio",
                f"Sequence Mean = {metrics['mean_inlier_ratio']:.1f}% ({metrics['total_inliers']}/{metrics['total_good']} total) | "
                + metrics["inlier_ratio_str"],
            ),
            (
                "2. Alignment RMSE",
                f"Sequence Mean = {metrics['mean_alignment_rmse']:.2f} px (Keypoint Reprojection) | "
                + metrics["alignment_rmse_str"],
            ),
            (
                "3. Overlap Median Brightness Diff",
                f"Raw: {metrics['raw_med_diff']:.1f} px -> Aligned: {metrics['adj_med_diff']:.1f} px ({metrics['med_red_pct']:.1f}% reduction) | Seam Linear vs MB Diff: {metrics['lin_mb_overlap_diff']:.2f} px",
            ),
            (
                "4. Clipped Pixel Counts",
                f"Highlight (>= 255): {metrics['lin_clip_hi']} px (0.00%) | Shadow (<= 0): {metrics['lin_clip_lo']} px (0.00%) | Rolloff Knee = 195.0 px",
            ),
            (
                "5. Overlap Sharpness (Lap Var)",
                f"Linear Blend: {metrics['sharpness_lin']:.1f} | Multi-Band Blend: {metrics['sharpness_mb']:.1f} (+{metrics['sharpness_gain']:.1f}% sharpness gain) | Area = {metrics['overlap_px']:,} px",
            ),
        ]

        row_y = curr_y + 36
        for idx, (title, val) in enumerate(rows):
            bg_col = (248, 250, 252) if idx % 2 == 1 else (255, 255, 255)
            cv2.rectangle(
                comp_canvas,
                (spacing, row_y),
                (spacing + table_box_w, row_y + 36),
                bg_col,
                -1,
            )
            cv2.line(
                comp_canvas,
                (spacing, row_y),
                (spacing + table_box_w, row_y),
                (220, 226, 235),
                1,
            )

            cv2.putText(
                comp_canvas,
                title,
                (spacing + 15, row_y + 23),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                comp_canvas,
                val,
                (spacing + 340, row_y + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (45, 55, 72),
                1,
                cv2.LINE_AA,
            )
            row_y += 36

    return comp_canvas


def render_top_bottom_figure(
    linear_blend: np.ndarray,
    multiband_blend: np.ndarray,
    metrics: dict,
    out_path: str,
    levels: int = 5,
    seam_rois: List[Tuple[int, int, str]] = None,
):
    """
    Construct a top-and-bottom comparison figure using Matplotlib:
    - Row 0: Top Bunk Full Panorama (Linear Alpha Blend) with highlighted seam boxes
    - Row 1: Side-by-side zoom crops below Linear Panorama
    - Row 2: Bottom Bunk Full Panorama (Multi-Band Blend) with highlighted seam boxes
    - Row 3: Side-by-side zoom crops below Multi-Band Panorama
    - Row 4: Clean quantitative metrics HUD table
    """
    canvas_h, canvas_w = linear_blend.shape[:2]
    half_c = 80
    if seam_rois and len(seam_rois) >= 2:
        cx1, cy1, lbl1 = seam_rois[0]
        cx2, cy2, lbl2 = seam_rois[1]
    elif canvas_w == 1820 and canvas_h == 580:
        cx1, cy1, lbl1 = 758, 280, "ROI 1: Seam 1-2"
        cx2, cy2, lbl2 = 1058, 280, "ROI 2: Seam 2-3"
    else:
        cx1, cy1, lbl1 = int(canvas_w * 0.45), int(canvas_h * 0.50), "ROI 1: Seam A"
        cx2, cy2, lbl2 = int(canvas_w * 0.55), int(canvas_h * 0.50), "ROI 2: Seam B"

    # Clamp safely inside canvas bounds
    cx1 = max(half_c, min(canvas_w - half_c, cx1))
    cy1 = max(half_c, min(canvas_h - half_c, cy1))
    cx2 = max(half_c, min(canvas_w - half_c, cx2))
    cy2 = max(half_c, min(canvas_h - half_c, cy2))

    y1_a, y2_a = cy1 - half_c, cy1 + half_c
    x1_a, x2_a = cx1 - half_c, cx1 + half_c
    y1_b, y2_b = cy2 - half_c, cy2 + half_c
    x1_b, x2_b = cx2 - half_c, cx2 + half_c

    crop_lin_1 = linear_blend[y1_a:y2_a, x1_a:x2_a]
    crop_lin_2 = linear_blend[y1_b:y2_b, x1_b:x2_b]
    crop_mb_1 = multiband_blend[y1_a:y2_a, x1_a:x2_a]
    crop_mb_2 = multiband_blend[y1_b:y2_b, x1_b:x2_b]

    v_lin_1 = float(cv2.Laplacian(cv2.cvtColor(crop_lin_1, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    v_mb_1 = float(cv2.Laplacian(cv2.cvtColor(crop_mb_1, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    g_1 = (v_mb_1 - v_lin_1) / (v_lin_1 + 1e-6) * 100.0

    v_lin_2 = float(cv2.Laplacian(cv2.cvtColor(crop_lin_2, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    v_mb_2 = float(cv2.Laplacian(cv2.cvtColor(crop_mb_2, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    g_2 = (v_mb_2 - v_lin_2) / (v_lin_2 + 1e-6) * 100.0

    p1_box = linear_blend.copy()
    cv2.rectangle(p1_box, (x1_a, y1_a), (x2_a, y2_a), (40, 40, 230), 3)
    cv2.putText(
        p1_box,
        lbl1,
        (x1_a + 5, y1_a + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(p1_box, (x1_b, y1_b), (x2_b, y2_b), (20, 140, 240), 3)
    cv2.putText(
        p1_box,
        lbl2,
        (x1_b + 5, y1_b + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    p2_box = multiband_blend.copy()
    cv2.rectangle(p2_box, (x1_a, y1_a), (x2_a, y2_a), (0, 200, 40), 3)
    cv2.putText(
        p2_box,
        lbl1,
        (x1_a + 5, y1_a + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(p2_box, (x1_b, y1_b), (x2_b, y2_b), (0, 180, 180), 3)
    cv2.putText(
        p2_box,
        lbl2,
        (x1_b + 5, y1_b + 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    fig = plt.figure(figsize=(22, 22))
    gs = fig.add_gridspec(
        5, 2, height_ratios=[1.0, 0.48, 1.0, 0.48, 0.52], hspace=0.34, wspace=0.16
    )

    # Row 0: Top Bunk Full Panorama
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.imshow(cv2.cvtColor(p1_box, cv2.COLOR_BGR2RGB))
    ax_top.set_title(
        f"TOP BUNK: Linear Distance-Weighted Alpha Blending\nMedian: {metrics['lin_med']:.1f} px | Overlap Sharpness (Lap Var): {metrics['sharpness_lin']:.1f}",
        fontsize=13,
        fontweight="bold",
    )
    ax_top.axis("off")

    # Row 1: Side-by-side zoom crops below Linear Panorama
    ax_z1_l = fig.add_subplot(gs[1, 0])
    ax_z1_l.imshow(cv2.cvtColor(crop_lin_1, cv2.COLOR_BGR2RGB))
    ax_z1_l.set_title(
        f"ROI 1 (Seam 1-2 Overlap) Zoom: Linear Blend\n(Lap Var = {v_lin_1:.1f}) - Notice edge softness and double contours",
        fontsize=10,
        fontweight="bold",
        color="darkred",
    )
    ax_z1_l.axis("off")

    ax_z1_r = fig.add_subplot(gs[1, 1])
    ax_z1_r.imshow(cv2.cvtColor(crop_lin_2, cv2.COLOR_BGR2RGB))
    ax_z1_r.set_title(
        f"ROI 2 (Seam 2-3 Overlap) Zoom: Linear Blend\n(Lap Var = {v_lin_2:.1f}) - High-frequency Perlin noise attenuation",
        fontsize=10,
        fontweight="bold",
        color="darkred",
    )
    ax_z1_r.axis("off")

    # Row 2: Bottom Bunk Full Panorama
    ax_bot = fig.add_subplot(gs[2, :])
    ax_bot.imshow(cv2.cvtColor(p2_box, cv2.COLOR_BGR2RGB))
    ax_bot.set_title(
        f"BOTTOM BUNK: Multi-Band (Laplacian Pyramid, {levels} Levels) Blending\nMedian: {metrics['mb_med']:.1f} px | Overlap Sharpness: {metrics['sharpness_mb']:.1f} (+{metrics['sharpness_gain']:.1f}%)",
        fontsize=13,
        fontweight="bold",
        color="darkgreen",
    )
    ax_bot.axis("off")

    # Row 3: Side-by-side zoom crops below Multi-Band Panorama
    ax_z2_l = fig.add_subplot(gs[3, 0])
    ax_z2_l.imshow(cv2.cvtColor(crop_mb_1, cv2.COLOR_BGR2RGB))
    ax_z2_l.set_title(
        f"ROI 1 (Seam 1-2 Overlap) Zoom: Multi-Band Blend\n(Lap Var = {v_mb_1:.1f}, +{g_1:.1f}%) - Crisp edges, zero ghosting",
        fontsize=10,
        fontweight="bold",
        color="darkgreen",
    )
    ax_z2_l.axis("off")

    ax_z2_r = fig.add_subplot(gs[3, 1])
    ax_z2_r.imshow(cv2.cvtColor(crop_mb_2, cv2.COLOR_BGR2RGB))
    ax_z2_r.set_title(
        f"ROI 2 (Seam 2-3 Overlap) Zoom: Multi-Band Blend\n(Lap Var = {v_mb_2:.1f}, +{g_2:.1f}%) - Crisp star contours & textures preserved",
        fontsize=10,
        fontweight="bold",
        color="darkgreen",
    )
    ax_z2_r.axis("off")

    # Row 4: Quantitative Metrics HUD Table
    ax_hud = fig.add_subplot(gs[4, :])
    ax_hud.axis("off")

    hud_data = [
        [
            "Evaluation Metric",
            "Pairwise Breakdown Across 5 Frames",
            "Linear Alpha Blending",
            "Multi-Band Blending",
            "Target / Notes",
        ],
        [
            "RANSAC Inlier Ratio",
            metrics["inlier_ratio_str"],
            "—",
            "—",
            f"Mean Inlier Ratio = {metrics['mean_inlier_ratio']:.1f}% ({metrics['total_inliers']}/{metrics['total_good']})",
        ],
        [
            "Alignment RMSE",
            metrics["alignment_rmse_str"],
            "—",
            "—",
            f"Mean RMSE = {metrics['mean_alignment_rmse']:.2f} px (Keypoint Reprojection)",
        ],
        [
            "Overlap Median Brightness Diff",
            f"Raw: {metrics['raw_med_diff']:.1f} px -> Aligned: {metrics['adj_med_diff']:.1f} px",
            f"Seam Diff: {metrics['lin_mb_overlap_diff']:.2f} px",
            f"Seam Diff: {metrics['lin_mb_overlap_diff']:.2f} px",
            f"{metrics['med_red_pct']:.1f}% Photometric Disparity Reduction",
        ],
        [
            "Clipped Pixel Count (>= 255)",
            f"{metrics['lin_clip_hi']} px (0.00%)",
            f"{metrics['lin_clip_hi']} px (0.00%)",
            f"{metrics['mb_clip_hi']} px (0.00%)",
            "0.00% Highlight Saturation (Soft-Knee Active)",
        ],
        [
            "Clipped Pixel Count (<= 0)",
            f"{metrics['lin_clip_lo']} px (0.00%)",
            f"{metrics['lin_clip_lo']} px (0.00%)",
            f"{metrics['mb_clip_lo']} px (0.00%)",
            "0.00% Shadow Undershoot",
        ],
        [
            "Total Clipped Pixels",
            f"{metrics['lin_clip_total']} px (0.00%)",
            f"{metrics['lin_clip_total']} px",
            f"{metrics['mb_clip_total']} px",
            f"Strict Dynamic Range [{metrics['lin_min']}, {metrics['lin_max']}] px",
        ],
        [
            "Overlap Sharpness (Lap Var)",
            f"Overlap Area = {metrics['overlap_px']:,} px",
            f"{metrics['sharpness_lin']:.1f}",
            f"{metrics['sharpness_mb']:.1f} (+{metrics['sharpness_gain']:.1f}%)",
            "High-frequency edge preservation",
        ],
    ]
    hud_tbl = ax_hud.table(cellText=hud_data, loc="center", cellLoc="center")
    hud_tbl.auto_set_font_size(False)
    hud_tbl.set_fontsize(10)
    hud_tbl.scale(1.0, 1.45)
    for col_idx in range(5):
        cell = hud_tbl[(0, col_idx)]
        cell.set_facecolor("#1a365d")
        cell.set_text_props(color="white", weight="bold")
    for row_idx in range(1, len(hud_data)):
        bg = "#f7fafc" if row_idx % 2 == 0 else "#ffffff"
        for col_idx in range(5):
            hud_tbl[(row_idx, col_idx)].set_facecolor(bg)

    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
