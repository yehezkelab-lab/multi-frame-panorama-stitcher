"""
Panorama Stitching Pipeline Orchestrator
=======================================
Coordinates end-to-end execution of the multi-frame panoramic stitching system:
synthetic scene synthesis, feature matching, geometric registration, photometric
exposure equalization, linear and multi-band blending, metrics evaluation,
and visualization rendering.
"""

from dataclasses import dataclass, field
import os
import shutil
import time
from typing import Dict, List, Optional, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np

from .synthetic import create_wide_synthetic_scene, generate_n_overlapping_frames
from .features import detect_and_match_pairwise
from .geometry import (
    chain_homographies_to_reference,
    compute_global_canvas_geometry,
    warp_frames_and_masks,
)
from .exposure import compute_median_exposure_alignment
from .blending import blend_linear, blend_multiband
from .metrics import compute_quantitative_metrics, print_metrics_summary
from .visualization import (
    render_stitching_comparison,
    render_top_bottom_figure,
    render_frame_boundaries,
    render_pairwise_matches_collage,
)


@dataclass
class PipelineConfig:
    """Configuration parameters for the panoramic stitching pipeline."""

    num_frames: int = 5
    ref_idx: int = -1
    levels: int = 5
    target_median: float = 128.0
    knee: float = 195.0
    pad: int = 25
    ratio_thresh: float = 0.75
    ransac_thresh: float = 3.0
    data_dir: str = "data"
    assets_dir: str = "assets"
    artifact_dir: Optional[str] = None
    force_regenerate: bool = False
    no_show: bool = False


@dataclass
class PipelineResult:
    """Execution output artifacts, images, and benchmark metrics."""

    frames: List[np.ndarray]
    canvas_h: int
    canvas_w: int
    ref_idx: int
    warped_imgs: List[np.ndarray]
    warped_masks: List[np.ndarray]
    aligned_imgs: List[np.ndarray]
    linear_blend: np.ndarray
    multiband_blend: np.ndarray
    metrics: dict
    match_data: dict
    mae_metrics: list
    saved_paths: Dict[str, str] = field(default_factory=dict)
    total_time: float = 0.0


class StitchingPipeline:
    """
    Modular execution engine for N-frame panoramic stitching with
    Laplacian pyramid multi-band blending and quantitative benchmarking.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.config.num_frames = max(self.config.num_frames, 2)

    def load_or_generate_frames(self) -> List[np.ndarray]:
        """Generate wide synthetic scene and extract or load N overlapping frames."""
        os.makedirs(self.config.data_dir, exist_ok=True)
        scene = create_wide_synthetic_scene(h=600, w=2200, seed=42)
        frames = generate_n_overlapping_frames(
            scene,
            num_frames=self.config.num_frames,
            w_crop=550,
            h_crop=500,
            save_dir=self.config.data_dir,
            force=self.config.force_regenerate,
        )
        return frames

    def detect_and_match(
        self, frames: List[np.ndarray]
    ) -> Tuple[List, List, Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], dict]]:
        """Detect SIFT keypoints and estimate pairwise RANSAC homographies."""
        return detect_and_match_pairwise(
            frames,
            ratio_thresh=self.config.ratio_thresh,
            ransac_thresh=self.config.ransac_thresh,
        )

    def align_geometry(
        self,
        frames: List[np.ndarray],
        H_adj: Dict[Tuple[int, int], np.ndarray],
    ) -> Tuple[int, int, int, int, int, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Chain pairwise homographies to reference frame and warp frames and masks
        onto the global shared canvas.
        """
        ref_idx, H_to_ref = chain_homographies_to_reference(
            H_adj, self.config.num_frames, ref_idx=self.config.ref_idx
        )
        canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
            frames, H_to_ref, pad=self.config.pad
        )
        warped_imgs, warped_masks = warp_frames_and_masks(
            frames, H_totals, canvas_h, canvas_w
        )
        return ref_idx, canvas_h, canvas_w, offset_x, offset_y, H_totals, warped_imgs, warped_masks

    def equalize_exposure(
        self,
        warped_imgs: List[np.ndarray],
        warped_masks: List[np.ndarray],
        ref_idx: int,
    ) -> Tuple[List[np.ndarray], Dict[int, np.ndarray], float, List[dict]]:
        """Compensate exposure disparities across overlaps and apply soft-knee rolloff."""
        return compute_median_exposure_alignment(
            warped_imgs,
            warped_masks,
            ref_idx=ref_idx,
            target_median=self.config.target_median,
            knee=self.config.knee,
        )

    def blend(
        self,
        aligned_imgs: List[np.ndarray],
        warped_masks: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Compute linear distance-weighted blend and multi-band Laplacian pyramid blend."""
        t_lin_start = time.time()
        linear_blend = blend_linear(aligned_imgs, warped_masks)
        t_lin = time.time() - t_lin_start

        t_mb_start = time.time()
        multiband_blend = blend_multiband(
            aligned_imgs, warped_masks, levels=self.config.levels
        )
        t_mb = time.time() - t_mb_start

        return linear_blend, multiband_blend, t_lin, t_mb

    def evaluate(
        self,
        frames: List[np.ndarray],
        match_data: dict,
        mae_metrics: list,
        linear_blend: np.ndarray,
        multiband_blend: np.ndarray,
        warped_masks: List[np.ndarray],
        t_lin: float,
        t_mb: float,
    ) -> dict:
        """Compute full quantitative benchmarking suite and print summary."""
        metrics = compute_quantitative_metrics(
            frames, match_data, mae_metrics, linear_blend, multiband_blend, warped_masks
        )
        metrics["time_linear"] = t_lin
        metrics["time_multiband"] = t_mb
        print_metrics_summary(metrics, match_data, mae_metrics)
        return metrics

    def render_and_save(
        self,
        frames: List[np.ndarray],
        kps: List,
        match_data: dict,
        H_totals: List[np.ndarray],
        ref_idx: int,
        canvas_h: int,
        canvas_w: int,
        linear_blend: np.ndarray,
        multiband_blend: np.ndarray,
        metrics: dict,
    ) -> Dict[str, str]:
        """Render visualization composites and persist all benchmark output assets."""
        os.makedirs(self.config.assets_dir, exist_ok=True)

        boundary_vis = render_frame_boundaries(
            (canvas_h, canvas_w), frames, H_totals, ref_idx
        )
        comparison_vis = render_stitching_comparison(
            linear_blend, multiband_blend, metrics=metrics
        )
        matches_collage = render_pairwise_matches_collage(frames, kps, match_data)

        out_linear = os.path.join(self.config.assets_dir, "sim_n_linear_blend.png")
        out_multiband = os.path.join(self.config.assets_dir, "sim_n_multiband_blend.png")
        out_comp = os.path.join(self.config.assets_dir, "sim_n_stitching_comparison.png")
        out_clean_comp = os.path.join(self.config.assets_dir, "blending_comparison.png")
        out_top_bottom = os.path.join(self.config.assets_dir, "sim_n_top_bottom_comparison.png")
        out_bounds = os.path.join(self.config.assets_dir, "sim_n_frame_boundaries.png")
        out_matches = os.path.join(self.config.assets_dir, "sim_n_pairwise_matches.png")

        cv2.imwrite(out_linear, linear_blend)
        cv2.imwrite(out_multiband, multiband_blend)
        cv2.imwrite(out_comp, comparison_vis)
        cv2.imwrite(out_clean_comp, comparison_vis)
        cv2.imwrite(out_bounds, boundary_vis)
        cv2.imwrite(out_matches, matches_collage)

        render_top_bottom_figure(
            linear_blend,
            multiband_blend,
            metrics,
            out_top_bottom,
            levels=self.config.levels,
        )

        saved_paths = {
            "linear_blend": out_linear,
            "multiband_blend": out_multiband,
            "comparison": out_comp,
            "clean_comparison": out_clean_comp,
            "top_bottom_figure": out_top_bottom,
            "frame_boundaries": out_bounds,
            "pairwise_matches": out_matches,
        }

        print("\nSaved output files to assets/:")
        print(f"  - Linear Blend:           {out_linear}")
        print(f"  - Multi-Band Blend:       {out_multiband}")
        print(f"  - Top/Bottom Canvas:      {out_comp}")
        print(f"  - Clean Comparison Image: {out_clean_comp}")
        print(f"  - Top/Bottom Figure:      {out_top_bottom}")
        print(f"  - Frame Boundaries:       {out_bounds}")
        print(f"  - Pairwise Matches Strip: {out_matches}")

        if self.config.artifact_dir:
            try:
                os.makedirs(self.config.artifact_dir, exist_ok=True)
                for fname in [
                    "sim_n_linear_blend.png",
                    "sim_n_multiband_blend.png",
                    "sim_n_stitching_comparison.png",
                    "blending_comparison.png",
                    "sim_n_top_bottom_comparison.png",
                    "sim_n_frame_boundaries.png",
                    "sim_n_pairwise_matches.png",
                ]:
                    src_f = os.path.join(self.config.assets_dir, fname)
                    if os.path.exists(src_f):
                        shutil.copy2(src_f, os.path.join(self.config.artifact_dir, fname))

                for i in range(self.config.num_frames):
                    src_f = os.path.join(self.config.data_dir, f"frame_{i}.png")
                    if os.path.exists(src_f):
                        shutil.copy2(src_f, os.path.join(self.config.artifact_dir, f"frame_{i}.png"))
            except Exception as e:
                print(f"Warning: Failed to mirror to artifact dir {self.config.artifact_dir}: {e}")

        return saved_paths

    def run(self) -> PipelineResult:
        """Execute the full stitching pipeline and return all resulting assets and metrics."""
        t0 = time.time()
        print(
            f"Executing Generalized {self.config.num_frames}-Frame Panoramic Stitching Pipeline..."
        )

        # 1. Load / synthesize frames
        frames = self.load_or_generate_frames()

        # 2. Pairwise feature detection and matching
        kps, dess, H_adj, match_data = self.detect_and_match(frames)

        # 3. Geometric registration & warping
        (
            ref_idx,
            canvas_h,
            canvas_w,
            offset_x,
            offset_y,
            H_totals,
            warped_imgs,
            warped_masks,
        ) = self.align_geometry(frames, H_adj)

        # 4. Photometric exposure compensation
        aligned_imgs, gains_to_ref, s_global, mae_metrics = self.equalize_exposure(
            warped_imgs, warped_masks, ref_idx
        )

        # 5. Linear and Multi-Band Blending
        linear_blend, multiband_blend, t_lin, t_mb = self.blend(
            aligned_imgs, warped_masks
        )

        # 6. Evaluation metrics
        metrics = self.evaluate(
            frames,
            match_data,
            mae_metrics,
            linear_blend,
            multiband_blend,
            warped_masks,
            t_lin,
            t_mb,
        )

        # 7. Rendering & saving assets
        saved_paths = self.render_and_save(
            frames,
            kps,
            match_data,
            H_totals,
            ref_idx,
            canvas_h,
            canvas_w,
            linear_blend,
            multiband_blend,
            metrics,
        )

        total_time = time.time() - t0
        print(f"\nPipeline successfully completed in {total_time:.2f} s.\n")

        if not self.config.no_show:
            comp_path = saved_paths.get("comparison")
            if comp_path and os.path.exists(comp_path):
                fig_disp = cv2.imread(comp_path)
                if fig_disp is not None:
                    plt.figure(figsize=(16, 18))
                    plt.imshow(cv2.cvtColor(fig_disp, cv2.COLOR_BGR2RGB))
                    plt.title(
                        f"{self.config.num_frames}-Frame Panorama Stitching Comparison",
                        fontsize=14,
                        fontweight="bold",
                    )
                    plt.axis("off")
                    plt.tight_layout()
                    plt.show()

        return PipelineResult(
            frames=frames,
            canvas_h=canvas_h,
            canvas_w=canvas_w,
            ref_idx=ref_idx,
            warped_imgs=warped_imgs,
            warped_masks=warped_masks,
            aligned_imgs=aligned_imgs,
            linear_blend=linear_blend,
            multiband_blend=multiband_blend,
            metrics=metrics,
            match_data=match_data,
            mae_metrics=mae_metrics,
            saved_paths=saved_paths,
            total_time=total_time,
        )


def run_stitching_pipeline(
    config: Optional[PipelineConfig] = None, **kwargs
) -> PipelineResult:
    """Convenience function to configure and execute the stitching pipeline."""
    if config is None:
        config = PipelineConfig(**kwargs)
    elif kwargs:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
    pipeline = StitchingPipeline(config)
    return pipeline.run()
