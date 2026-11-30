"""
Main Command-Line Interface for Panorama Stitcher
================================================
Parses command-line arguments, configures the modular stitching pipeline,
and executes the multi-frame panoramic image registration and blending.
"""

import argparse
import os
import sys

from src.pipeline import PipelineConfig, StitchingPipeline

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")


def parse_args(args=None):
    """Parse command-line options for panorama stitching pipeline."""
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
        "--knee",
        type=float,
        default=195.0,
        help="Soft-knee threshold above which tanh compression applies (default: 195.0)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DATA_DIR,
        help=f"Directory to load/store input frames (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Filename pattern to load custom images (e.g. 'medium*.jpg')",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Scale factor for loading input images (default: 1.0)",
    )
    parser.add_argument(
        "--transform-model",
        type=str,
        default="auto",
        choices=["auto", "homography", "similarity"],
        help="Transformation model: 'auto', 'homography', or 'similarity' (default: auto)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="graph",
        choices=["linear", "graph"],
        help="Matching mode: 'graph' (all-pairs MST, default) or 'linear' (sequential chaining)",
    )
    parser.add_argument(
        "--min-inliers",
        type=int,
        default=15,
        help="Graph mode: minimum RANSAC inliers to verify an overlap edge (default: 15)",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.25,
        help="Graph mode: minimum inlier ratio to verify an overlap edge (default: 0.25)",
    )
    parser.add_argument(
        "--anchor-frame",
        type=int,
        default=-1,
        help="Graph mode: force a specific anchor frame index (-1 = auto via graph centrality)",
    )
    parser.add_argument(
        "--canvas-center-frame",
        type=int,
        default=-1,
        help="Graph mode: shift canvas so this frame is at the visual centre (-1 = same as anchor)",
    )
    parser.add_argument(
        "--no-drift-correction",
        action="store_true",
        default=False,
        help="Graph mode: disable polynomial vertical drift/smile correction (default: enabled)",
    )
    parser.add_argument(
        "--drift-poly-degree",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Graph mode: polynomial degree for vertical drift fit (1=tilt, 2=smile arc, default: 2)",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="sim_n",
        help="Prefix for saved output images in assets/ (default: 'sim_n')",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=ASSETS_DIR,
        help=f"Directory to store output images and figures (default: {ASSETS_DIR})",
    )
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default=None,
        help="Optional external artifact directory to mirror output assets into",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        default=False,
        help="Force regenerate synthetic frames in data directory",
    )
    parser.add_argument(
        "--no-prefer-linear-layout",
        action="store_true",
        default=False,
        help=(
            "Graph mode: allow the (0, N-1) loop-closure edge to enter the MST "
            "(default: excluded to prevent frames at sequence ends from being routed via the loop shortcut)"
        ),
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        default=False,
        help="Do not display interactive matplotlib window",
    )
    return parser.parse_args(args)


def main():
    """CLI entry point for the panoramic stitching pipeline."""
    args = parse_args()
    config = PipelineConfig(
        num_frames=args.num_frames,
        ref_idx=args.ref_idx,
        levels=args.levels,
        target_median=args.target_median,
        knee=args.knee,
        data_dir=args.data_dir,
        image_pattern=args.pattern,
        scale=args.scale,
        transform_model=args.transform_model,
        mode=args.mode,
        min_inliers=args.min_inliers,
        min_ratio=args.min_ratio,
        anchor_frame=args.anchor_frame,
        canvas_center_frame=args.canvas_center_frame,
        drift_correction=not args.no_drift_correction,
        drift_poly_degree=args.drift_poly_degree,
        prefer_linear_layout=not args.no_prefer_linear_layout,
        out_prefix=args.out_prefix,
        assets_dir=args.assets_dir,
        artifact_dir=args.artifact_dir,
        force_regenerate=args.force_regenerate,
        no_show=args.no_show,
    )
    pipeline = StitchingPipeline(config)
    result = pipeline.run()
    return 0 if result is not None else 1


if __name__ == "__main__":
    sys.exit(main())
