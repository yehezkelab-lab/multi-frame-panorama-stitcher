"""
Multi-Frame Panorama Stitcher Package
====================================
Modular pipeline for N-frame panoramic image stitching with multi-band
(Laplacian pyramid) and linear distance-weighted blending, photometric
compensation, and quantitative metric evaluation.
"""

from .synthetic import create_wide_synthetic_scene, generate_n_overlapping_frames
from .features import detect_and_match_pairwise
from .geometry import (
    chain_homographies_to_reference,
    compute_global_canvas_geometry,
    warp_frames_and_masks,
)
from .photometrics import compute_median_exposure_alignment
from .blending import blend_linear, blend_multiband
from .metrics import compute_quantitative_metrics
from .visualization import (
    render_stitching_comparison,
    render_top_bottom_figure,
    render_frame_boundaries,
    render_pairwise_matches_collage,
)

__all__ = [
    "create_wide_synthetic_scene",
    "generate_n_overlapping_frames",
    "detect_and_match_pairwise",
    "chain_homographies_to_reference",
    "compute_global_canvas_geometry",
    "warp_frames_and_masks",
    "compute_median_exposure_alignment",
    "blend_linear",
    "blend_multiband",
    "compute_quantitative_metrics",
    "render_stitching_comparison",
    "render_top_bottom_figure",
    "render_frame_boundaries",
    "render_pairwise_matches_collage",
]
