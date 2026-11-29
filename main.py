import argparse
import os
import shutil
import time
import cv2
import matplotlib.pyplot as plt

from src.synthetic import create_wide_synthetic_scene, generate_n_overlapping_frames
from src.features import detect_and_match_pairwise
from src.geometry import (
    chain_homographies_to_reference,
    compute_global_canvas_geometry,
    warp_frames_and_masks,
)
from src.photometrics import compute_median_exposure_alignment
from src.blending import blend_linear, blend_multiband
from src.metrics import compute_quantitative_metrics, print_metrics_summary
from src.visualization import (
    render_stitching_comparison,
    render_top_bottom_figure,
    render_frame_boundaries,
    render_pairwise_matches_collage,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
ARTIFACT_DIR = r"C:\Users\1chiz\.gemini\antigravity-cli\brain\cc24af4a-77cd-4df5-b9a7-5f24ae3c2b9a"


def main():
    parser = argparse.ArgumentParser(
        description="N-Frame Panoramic Stitching Pipeline with Multi-Band Blending and Quantitative Evaluation."
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=5,
        help="Number of overlapping frames to synthesize and stitch (default: 5)",
    )
    parser.add_argument(
        "--ref-idx",
        type=int,
        default=-1,
        help="Central reference frame index (-1 for automatic midpoint)",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=5,
        help="Laplacian pyramid levels for multi-band blending (default: 5)",
    )
    parser.add_argument(
        "--target-median",
        type=float,
        default=128.0,
        help="Target median intensity for exposure normalization (default: 128.0)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DATA_DIR,
        help=f"Directory to load/store input frames (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=ASSETS_DIR,
        help=f"Directory to store output images and figures (default: {ASSETS_DIR})",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        default=False,
        help="Force regenerate synthetic frames in data directory",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display interactive matplotlib window",
    )
    args = parser.parse_args()

    t0 = time.time()
    num_frames = max(args.num_frames, 2)
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.assets_dir, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print(f"Executing Generalized {num_frames}-Frame Panoramic Stitching Pipeline...")

    # 1. Synthesize wide ground-truth scene and load/extract N overlapping frames
    scene = create_wide_synthetic_scene(h=600, w=2200, seed=42)
    frames = generate_n_overlapping_frames(
        scene,
        num_frames=num_frames,
        w_crop=550,
        h_crop=500,
        save_dir=args.data_dir,
        force=args.force_regenerate,
    )

    # 2. Pairwise feature detection and RANSAC homography estimation
    kps, dess, H_adj, match_data = detect_and_match_pairwise(
        frames, ratio_thresh=0.75, ransac_thresh=3.0
    )

    # 3. Chain homographies relative to central reference frame
    ref_idx, H_to_ref = chain_homographies_to_reference(
        H_adj, num_frames, ref_idx=args.ref_idx
    )

    # 4. Compute global canvas geometry and total transformation matrices
    canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
        frames, H_to_ref, pad=25
    )

    # 5. Warp frames and masks onto global canvas
    warped_imgs, warped_masks = warp_frames_and_masks(
        frames, H_totals, canvas_h, canvas_w
    )

    # 6. Photometric exposure compensation & median-128 normalization
    aligned_imgs, gains_to_ref, s_global, mae_metrics = compute_median_exposure_alignment(
        warped_imgs,
        warped_masks,
        ref_idx=ref_idx,
        target_median=args.target_median,
        knee=195.0,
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
    metrics = compute_quantitative_metrics(
        frames, match_data, mae_metrics, linear_blend, multiband_blend, warped_masks
    )
    metrics["time_linear"] = t_lin
    metrics["time_multiband"] = t_mb

    print_metrics_summary(metrics, match_data, mae_metrics)

    # 10. Render Visual Artifacts
    boundary_vis = render_frame_boundaries(
        (canvas_h, canvas_w), frames, H_totals, ref_idx
    )
    comparison_vis = render_stitching_comparison(
        linear_blend, multiband_blend, metrics=metrics
    )
    matches_collage = render_pairwise_matches_collage(frames, kps, match_data)

    # 11. Save output image files to assets/
    out_linear = os.path.join(args.assets_dir, "sim_n_linear_blend.png")
    out_multiband = os.path.join(args.assets_dir, "sim_n_multiband_blend.png")
    out_comp = os.path.join(args.assets_dir, "sim_n_stitching_comparison.png")
    out_clean_comp = os.path.join(args.assets_dir, "blending_comparison.png")
    out_top_bottom = os.path.join(args.assets_dir, "sim_n_top_bottom_comparison.png")
    out_bounds = os.path.join(args.assets_dir, "sim_n_frame_boundaries.png")
    out_matches = os.path.join(args.assets_dir, "sim_n_pairwise_matches.png")

    cv2.imwrite(out_linear, linear_blend)
    cv2.imwrite(out_multiband, multiband_blend)
    cv2.imwrite(out_comp, comparison_vis)
    cv2.imwrite(out_clean_comp, comparison_vis)
    cv2.imwrite(out_bounds, boundary_vis)
    cv2.imwrite(out_matches, matches_collage)

    render_top_bottom_figure(
        linear_blend, multiband_blend, metrics, out_top_bottom, levels=args.levels
    )

    print("\nSaved output files to assets/:")
    print(f"  - Linear Blend:           {out_linear}")
    print(f"  - Multi-Band Blend:       {out_multiband}")
    print(f"  - Top/Bottom Canvas:      {out_comp}")
    print(f"  - Clean Comparison Image: {out_clean_comp}")
    print(f"  - Top/Bottom Figure:      {out_top_bottom}")
    print(f"  - Frame Boundaries:       {out_bounds}")
    print(f"  - Pairwise Matches Strip: {out_matches}")

    # Mirror generated visual artifacts to artifact directory
    artifact_files = [
        "sim_n_linear_blend.png",
        "sim_n_multiband_blend.png",
        "sim_n_stitching_comparison.png",
        "blending_comparison.png",
        "sim_n_top_bottom_comparison.png",
        "sim_n_frame_boundaries.png",
        "sim_n_pairwise_matches.png",
    ]
    for fname in artifact_files:
        src_path = os.path.join(args.assets_dir, fname)
        if os.path.exists(src_path):
            shutil.copy2(src_path, os.path.join(ARTIFACT_DIR, fname))

    for i in range(num_frames):
        src_f = os.path.join(args.data_dir, f"frame_{i}.png")
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(ARTIFACT_DIR, f"frame_{i}.png"))

    total_time = time.time() - t0
    print(f"\nPipeline successfully completed in {total_time:.2f} s.\n")

    if not args.no_show:
        fig_disp = cv2.imread(out_comp)
        if fig_disp is not None:
            plt.figure(figsize=(16, 18))
            plt.imshow(cv2.cvtColor(fig_disp, cv2.COLOR_BGR2RGB))
            plt.title("5-Frame Panorama Stitching Comparison", fontsize=14, fontweight="bold")
            plt.axis("off")
            plt.tight_layout()
            plt.show()


if __name__ == "__main__":
    main()
