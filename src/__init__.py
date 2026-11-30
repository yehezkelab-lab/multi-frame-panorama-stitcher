"""
Multi-Frame Panorama Stitcher Package
====================================
Modular pipeline for N-frame panoramic image stitching with multi-band
(Laplacian pyramid) and linear distance-weighted blending, photometric
exposure compensation, geometric registration, and quantitative evaluation.
"""

from .synthetic import create_wide_synthetic_scene, generate_n_overlapping_frames
from .features import (
    detect_sift_features,
    match_adjacent_pair,
    detect_and_match_pairwise,
)
from .geometry import (
    chain_homographies_to_reference,
    compute_global_canvas_geometry,
    warp_frames_and_masks,
)
from .exposure import (
    soft_knee_compress,
    estimate_pairwise_exposure_gains,
    measure_overlap_photometrics,
    compute_median_exposure_alignment,
)
from .blending import (
    compute_distance_weights,
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    reconstruct_laplacian_pyramid,
    blend_linear,
    blend_multiband,
)
from .metrics import compute_quantitative_metrics, print_metrics_summary
from .visualization import (
    render_stitching_comparison,
    render_top_bottom_figure,
    render_frame_boundaries,
    render_pairwise_matches_collage,
)
from .pipeline import (
    PipelineConfig,
    PipelineResult,
    StitchingPipeline,
    run_stitching_pipeline,
)

__all__ = [
    "create_wide_synthetic_scene",
    "generate_n_overlapping_frames",
    "detect_sift_features",
    "match_adjacent_pair",
    "detect_and_match_pairwise",
    "chain_homographies_to_reference",
    "compute_global_canvas_geometry",
    "warp_frames_and_masks",
    "soft_knee_compress",
    "estimate_pairwise_exposure_gains",
    "measure_overlap_photometrics",
    "compute_median_exposure_alignment",
    "compute_distance_weights",
    "build_gaussian_pyramid",
    "build_laplacian_pyramid",
    "reconstruct_laplacian_pyramid",
    "blend_linear",
    "blend_multiband",
    "compute_quantitative_metrics",
    "print_metrics_summary",
    "render_stitching_comparison",
    "render_top_bottom_figure",
    "render_frame_boundaries",
    "render_pairwise_matches_collage",
    "PipelineConfig",
    "PipelineResult",
    "StitchingPipeline",
    "run_stitching_pipeline",
]
