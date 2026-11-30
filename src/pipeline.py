"""
Panorama Stitching Pipeline Orchestrator
=======================================
Coordinates end-to-end execution of the multi-frame panoramic stitching system:
scene synthesis or custom image sequence loading, feature matching (sequential or
graph-based all-pairs), geometric registration via Maximum Spanning Tree chaining,
photometric exposure equalization, linear and multi-band blending, metrics evaluation,
and visualization rendering.

Modes:
  linear: Legacy sequential 0->1->2->...->N-1 pairwise matching and chaining.
  graph:  All-pairs overlap graph construction, MST-based chaining, loop closure detection.
"""

from dataclasses import dataclass, field
import glob
import os
import shutil
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .synthetic import create_wide_synthetic_scene, generate_n_overlapping_frames
from .features import detect_and_match_pairwise, detect_sift_features, match_all_candidate_pairs
from .geometry import (
    build_maximum_spanning_tree,
    find_graph_anchor_frame,
    chain_transforms_via_tree,
    analyze_drift_and_curvature,
    flatten_vertical_drift,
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
    image_pattern: Optional[str] = None
    scale: float = 1.0
    transform_model: str = "auto"   # "auto", "homography", "similarity"
    mode: str = "graph"             # "linear" or "graph"
    min_inliers: int = 15           # Minimum inliers to verify a graph edge
    min_ratio: float = 0.25         # Minimum inlier ratio to verify a graph edge
    anchor_frame: int = -1          # Manual anchor frame override (-1 = auto via graph centrality)
    drift_correction: bool = True   # Flatten vertical smile/pitch arc after MST chaining
    drift_poly_degree: int = 2      # Polynomial degree: 1=linear tilt, 2=parabolic smile
    canvas_center_frame: int = -1   # Shift canvas so this frame appears at visual centre (-1 = off)
    prefer_linear_layout: bool = True  # Exclude (0, N-1) loop-closure from MST to preserve natural left→right chain
    assets_dir: str = "assets"
    out_prefix: str = "sim_n"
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
    # Graph-mode extras
    verified_edges: Optional[list] = None
    mst_edges: Optional[list] = None
    drift_analysis: Optional[dict] = None


class StitchingPipeline:
    """
    Modular execution engine for N-frame panoramic stitching with
    Laplacian pyramid multi-band blending, graph-based topology discovery,
    MST chaining, loop closure detection, and quantitative benchmarking.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.config.num_frames = max(self.config.num_frames, 2)

    def load_or_generate_frames(self) -> List[np.ndarray]:
        """Generate wide synthetic scene or load existing image sequence files."""
        os.makedirs(self.config.data_dir, exist_ok=True)

        if self.config.image_pattern:
            pattern = os.path.join(self.config.data_dir, self.config.image_pattern)
            paths = sorted(glob.glob(pattern))
            if paths:
                print(f"Loaded {len(paths)} frames matching '{self.config.image_pattern}' from {self.config.data_dir}")
                frames = [cv2.imread(p) for p in paths]
                frames = [f for f in frames if f is not None]
                if self.config.scale != 1.0 and self.config.scale > 0:
                    frames = [
                        cv2.resize(f, (0, 0), fx=self.config.scale, fy=self.config.scale, interpolation=cv2.INTER_AREA)
                        for f in frames
                    ]
                self.config.num_frames = len(frames)
                return frames
            else:
                print(f"Warning: No files matched '{self.config.image_pattern}', falling back to default loader.")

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

    # ------------------------------------------------------------------
    # LINEAR mode: sequential pairwise matching → midpoint chain
    # ------------------------------------------------------------------
    def _run_linear_mode(
        self, frames: List[np.ndarray]
    ) -> Tuple[int, dict, dict, List[Tuple], List[Tuple], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Legacy sequential matching and linear homography chaining.
        Returns (ref_idx, H_adj, match_data, [], [], H_totals, warped_imgs, warped_masks).
        """
        kps, dess, H_adj, match_data = detect_and_match_pairwise(
            frames,
            ratio_thresh=self.config.ratio_thresh,
            ransac_thresh=self.config.ransac_thresh,
            transform_model=self.config.transform_model,
        )

        ref_idx = self.config.ref_idx
        if ref_idx < 0 or ref_idx >= len(frames):
            ref_idx = len(frames) // 2

        ref_idx, H_to_ref = chain_homographies_to_reference(H_adj, len(frames), ref_idx=ref_idx)
        canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
            frames, H_to_ref, pad=self.config.pad
        )

        # Auto fallback for runaway perspective expansion
        if self.config.transform_model == "auto" and (
            canvas_w > 15000 or canvas_h > 15000 or canvas_w * canvas_h > 35_000_000
        ):
            print("\n" + "!" * 72)
            print("[OBSERVATION: PROJECTIVE SINGULARITY DETECTED]")
            print(f"  Canvas exploded to {canvas_w} x {canvas_h} px. Falling back to Similarity model.")
            print("!" * 72)

            H_adj_sim = {}
            for i in range(len(frames) - 1):
                good = match_data[(i, i + 1)]["good_matches"]
                pts_curr = np.float32([kps[i][m.queryIdx].pt for m in good])
                pts_next = np.float32([kps[i + 1][m.trainIdx].pt for m in good])
                M, _ = cv2.estimateAffinePartial2D(pts_next, pts_curr, method=cv2.RANSAC)
                H_sim = np.eye(3, dtype=np.float64)
                if M is not None:
                    H_sim[:2, :] = M
                H_adj_sim[(i, i + 1)] = H_sim

            ref_idx, H_to_ref = chain_homographies_to_reference(H_adj_sim, len(frames), ref_idx=ref_idx)
            canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
                frames, H_to_ref, pad=self.config.pad
            )

        warped_imgs, warped_masks = warp_frames_and_masks(frames, H_totals, canvas_h, canvas_w)
        return ref_idx, match_data, kps, [], [], H_totals, warped_imgs, warped_masks, 0.0, 0.0

    # ------------------------------------------------------------------
    # GRAPH mode: all-pairs matching → MST → tree chaining
    # ------------------------------------------------------------------
    def _run_graph_mode(
        self, frames: List[np.ndarray]
    ) -> Tuple[int, dict, list, List[Tuple], List[Tuple], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Graph-based matching across all candidate pairs, MST construction,
        graph-centrality anchor selection, and tree-chained transformation.
        Returns (anchor_idx, match_data, kps, verified_edges, mst_edges, H_totals, warped_imgs, warped_masks).
        """
        kps, dess, H_pairwise, match_data, verified_edges = match_all_candidate_pairs(
            frames,
            ratio_thresh=self.config.ratio_thresh,
            ransac_thresh=self.config.ransac_thresh,
            min_inliers=self.config.min_inliers,
            min_ratio=self.config.min_ratio,
            transform_model=self.config.transform_model,
        )

        if not verified_edges:
            print("[Warning: No verified edges found. Falling back to linear mode.]")
            return self._run_linear_mode(frames)

        mst_edges = build_maximum_spanning_tree(
            len(frames), verified_edges, match_data,
            exclude_loop_endpoints=self.config.prefer_linear_layout,
        )

        print("\n" + "=" * 72)
        print("MAXIMUM SPANNING TREE EDGES (Kruskal, by Inlier Count)")
        print("=" * 72)
        for u, v, inliers, ratio in sorted(mst_edges, key=lambda e: e[2], reverse=True):
            tag = " *** LOOP CLOSURE ***" if (u == 0 and v == len(frames) - 1) else (
                f" [chord: {v - u} hops]" if v > u + 1 else ""
            )
            print(f"  ({u:2d} <-> {v:2d}): {inliers:3d} inliers ({ratio*100:5.1f}%){tag}")

        # Manual anchor override takes precedence over graph centrality
        if 0 <= self.config.anchor_frame < len(frames):
            anchor_idx = self.config.anchor_frame
            print(f"\n  [Anchor Override: Frame {anchor_idx} forced via --anchor-frame]")
        else:
            anchor_idx = find_graph_anchor_frame(len(frames), mst_edges, verified_edges)

        # Determine transform model per MST edge (use similarity if homography ran away)
        H_to_anchor = chain_transforms_via_tree(len(frames), mst_edges, H_pairwise, anchor_idx)

        canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
            frames, H_to_anchor, pad=self.config.pad
        )

        # Fallback if canvas still runaway
        if self.config.transform_model == "auto" and (
            canvas_w > 15000 or canvas_h > 15000 or canvas_w * canvas_h > 35_000_000
        ):
            print("\n" + "!" * 72)
            print("[GRAPH MODE: PROJECTIVE SINGULARITY DETECTED – switching to Similarity per edge]")
            print(f"  Canvas was {canvas_w} x {canvas_h} px. Re-running with Similarity transforms.")
            print("!" * 72)

            # Rebuild using stored H_similarity per pair
            H_pairwise_sim = {}
            for key, info in match_data.items():
                H_pairwise_sim[key] = info.get("H_similarity", np.eye(3, dtype=np.float64))

            H_to_anchor = chain_transforms_via_tree(len(frames), mst_edges, H_pairwise_sim, anchor_idx)
            # Update match_data main H with similarity
            for key in match_data:
                match_data[key]["H_homography"] = match_data[key].get("H_similarity", np.eye(3))

        # ----------------------------------------------------------------
        # Vertical drift correction: flatten the smile/pitch arc
        # ----------------------------------------------------------------
        drift_before = drift_after = 0.0
        if self.config.drift_correction:
            H_to_anchor, drift_before, drift_after = flatten_vertical_drift(
                H_to_anchor, frames, degree=self.config.drift_poly_degree
            )

        # ----------------------------------------------------------------
        # Canvas geometry — only centre if explicitly requested
        # ----------------------------------------------------------------
        visual_center = self.config.canvas_center_frame  # -1 = no centering shift

        canvas_h, canvas_w, offset_x, offset_y, H_totals = compute_global_canvas_geometry(
            frames, H_to_anchor, pad=self.config.pad,
            canvas_center_frame=visual_center if visual_center >= 0 else None,
        )

        warped_imgs, warped_masks = warp_frames_and_masks(frames, H_totals, canvas_h, canvas_w)
        return anchor_idx, match_data, kps, verified_edges, mst_edges, H_totals, warped_imgs, warped_masks, drift_before, drift_after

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
        mst_edges: Optional[list] = None,
    ) -> dict:
        """Compute full quantitative benchmarking suite and print summary."""
        # For graph mode: evaluate only MST edges; for linear: sequential pairs
        eval_edges = None
        if mst_edges:
            eval_edges = [(min(u, v), max(u, v)) for u, v, *_ in mst_edges]

        metrics = compute_quantitative_metrics(
            frames, match_data, mae_metrics, linear_blend, multiband_blend, warped_masks,
            eval_edges=eval_edges,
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
        warped_masks: List[np.ndarray],
        ref_idx: int,
        canvas_h: int,
        canvas_w: int,
        linear_blend: np.ndarray,
        multiband_blend: np.ndarray,
        metrics: dict,
        mst_edges: Optional[list] = None,
    ) -> Dict[str, str]:
        """Render visualization composites and persist all benchmark output assets."""
        os.makedirs(self.config.assets_dir, exist_ok=True)
        prefix = self.config.out_prefix

        # Determine seam ROI centers from warped masks
        seam_rois = []
        if len(frames) > 2:
            idx_a = max(0, ref_idx - 1)
            idx_b = min(len(frames) - 2, ref_idx)
            ov_a = warped_masks[idx_a] & warped_masks[idx_a + 1]
            ov_b = warped_masks[idx_b] & warped_masks[idx_b + 1]
            ys_a, xs_a = np.where(ov_a)
            ys_b, xs_b = np.where(ov_b)
            if len(xs_a) > 0 and len(xs_b) > 0:
                seam_rois = [
                    (int(np.mean(xs_a)), int(np.mean(ys_a)), f"ROI 1: Seam {idx_a}-{idx_a+1}"),
                    (int(np.mean(xs_b)), int(np.mean(ys_b)), f"ROI 2: Seam {idx_b}-{idx_b+1}"),
                ]

        boundary_vis = render_frame_boundaries(
            (canvas_h, canvas_w), frames, H_totals, ref_idx
        )
        comparison_vis = render_stitching_comparison(
            linear_blend, multiband_blend, metrics=metrics, seam_rois=seam_rois
        )

        # For the matches collage, draw MST edges (or first 4 sequential)
        if mst_edges and len(mst_edges) > 0:
            # Draw the top-weight MST edges (up to 4 for the collage)
            top_edges = sorted(mst_edges, key=lambda e: e[2], reverse=True)[:4]
            matches_collage = _render_graph_matches_collage(frames, kps, match_data, top_edges)
        else:
            matches_collage = render_pairwise_matches_collage(frames, kps, match_data)

        out_linear    = os.path.join(self.config.assets_dir, f"{prefix}_linear_blend.png")
        out_multiband = os.path.join(self.config.assets_dir, f"{prefix}_multiband_blend.png")
        out_comp      = os.path.join(self.config.assets_dir, f"{prefix}_stitching_comparison.png")
        out_top_bottom = os.path.join(self.config.assets_dir, f"{prefix}_top_bottom_comparison.png")
        out_bounds    = os.path.join(self.config.assets_dir, f"{prefix}_frame_boundaries.png")
        out_matches   = os.path.join(self.config.assets_dir, f"{prefix}_pairwise_matches.png")
        out_clean_comp = os.path.join(self.config.assets_dir, "blending_comparison.png") if prefix == "sim_n" else out_comp

        cv2.imwrite(out_linear, linear_blend)
        cv2.imwrite(out_multiband, multiband_blend)
        cv2.imwrite(out_comp, comparison_vis)
        if prefix == "sim_n":
            cv2.imwrite(out_clean_comp, comparison_vis)
        cv2.imwrite(out_bounds, boundary_vis)
        cv2.imwrite(out_matches, matches_collage)

        render_top_bottom_figure(
            linear_blend,
            multiband_blend,
            metrics,
            out_top_bottom,
            levels=self.config.levels,
            seam_rois=seam_rois,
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
        print(f"  - Stitching Comparison:   {out_comp}")
        print(f"  - Top/Bottom Figure:      {out_top_bottom}")
        print(f"  - Frame Boundaries:       {out_bounds}")
        print(f"  - Match Collage:          {out_matches}")

        if self.config.artifact_dir:
            try:
                os.makedirs(self.config.artifact_dir, exist_ok=True)
                for k, p in saved_paths.items():
                    if p and os.path.exists(p):
                        shutil.copy2(p, os.path.join(self.config.artifact_dir, os.path.basename(p)))
            except Exception as e:
                print(f"Warning: Failed to mirror to artifact dir {self.config.artifact_dir}: {e}")

        return saved_paths

    def run(self) -> PipelineResult:
        """Execute the full stitching pipeline and return all resulting assets and metrics."""
        t0 = time.time()
        mode = self.config.mode.lower()
        print(
            f"\nExecuting {self.config.num_frames}-Frame Panoramic Stitching Pipeline "
            f"[mode={mode}, transform={self.config.transform_model}]..."
        )

        # 1. Load / synthesize frames
        frames = self.load_or_generate_frames()
        self.config.num_frames = len(frames)

        # 2. Feature matching & registration
        verified_edges: list = []
        mst_edges: list = []
        drift_analysis: Optional[dict] = None

        if mode == "graph":
            anchor_idx, match_data, kps, verified_edges, mst_edges, H_totals, warped_imgs, warped_masks, drift_before, drift_after = (
                self._run_graph_mode(frames)
            )
            ref_idx = anchor_idx

            # Curvature analysis uses the pre-correction pairwise transforms
            if mst_edges:
                try:
                    H_pairwise_stored = {}
                    for key, info in match_data.items():
                        H_pairwise_stored[key] = info.get("H_homography", np.eye(3, dtype=np.float64))
                    H_to_anchor_raw = chain_transforms_via_tree(len(frames), mst_edges, H_pairwise_stored, anchor_idx)
                    drift_analysis = analyze_drift_and_curvature(
                        frames, H_to_anchor_raw, anchor_idx, mst_edges, verified_edges, H_pairwise_stored
                    )
                except Exception as exc:
                    print(f"[Warning: Drift analysis failed: {exc}]")

        else:
            ref_idx, match_data, kps, verified_edges, mst_edges, H_totals, warped_imgs, warped_masks, _db, _da = (
                self._run_linear_mode(frames)
            )

        canvas_h, canvas_w = warped_imgs[0].shape[:2]

        # 3. Photometric exposure compensation
        aligned_imgs, gains_to_ref, s_global, mae_metrics = self.equalize_exposure(
            warped_imgs, warped_masks, ref_idx
        )

        # 4. Linear and Multi-Band Blending
        linear_blend, multiband_blend, t_lin, t_mb = self.blend(aligned_imgs, warped_masks)

        # 5. Evaluation metrics
        metrics = self.evaluate(
            frames, match_data, mae_metrics,
            linear_blend, multiband_blend, warped_masks,
            t_lin, t_mb,
            mst_edges=mst_edges if mst_edges else None,
        )

        # Print graph topology summary if graph mode
        if mode == "graph" and verified_edges:
            _print_graph_summary(verified_edges, mst_edges, len(frames))

        # 6. Rendering & saving assets
        saved_paths = self.render_and_save(
            frames, kps, match_data, H_totals, warped_masks,
            ref_idx, canvas_h, canvas_w,
            linear_blend, multiband_blend, metrics,
            mst_edges=mst_edges,
        )

        total_time = time.time() - t0
        print(f"\nPipeline completed in {total_time:.2f} s.  [mode={mode}]\n")

        if not self.config.no_show:
            comp_path = saved_paths.get("comparison")
            if comp_path and os.path.exists(comp_path):
                fig_disp = cv2.imread(comp_path)
                if fig_disp is not None:
                    plt.figure(figsize=(16, 18))
                    plt.imshow(cv2.cvtColor(fig_disp, cv2.COLOR_BGR2RGB))
                    plt.title(
                        f"{self.config.num_frames}-Frame Panorama  [mode={mode}]",
                        fontsize=14, fontweight="bold",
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
            verified_edges=verified_edges,
            mst_edges=mst_edges,
            drift_analysis=drift_analysis,
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _render_graph_matches_collage(
    frames: List[np.ndarray],
    kps: List,
    match_data: Dict,
    top_edges: List[Tuple],
    max_draw: int = 50,
) -> np.ndarray:
    """Render a collage of match visualizations for the top MST edges."""
    pair_imgs = []
    for u, v, inliers_count, ratio in top_edges:
        key = (min(u, v), max(u, v))
        if key not in match_data:
            continue
        m_info = match_data[key]
        drawn = m_info["inliers"][:max_draw]
        m_img = cv2.drawMatches(
            frames[u], kps[u],
            frames[v], kps[v],
            drawn, None,
            matchColor=(0, 220, 40),
            singlePointColor=(0, 40, 230),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        is_loop = u == 0 and v == len(frames) - 1
        is_chord = v > u + 1
        tag = " [LOOP CLOSURE]" if is_loop else (f" [+{v-u} hops]" if is_chord else "")
        banner = np.full((32, m_img.shape[1], 3), 240, dtype=np.uint8)
        lbl = (
            f"MST Edge ({u} <-> {v}){tag}: {len(m_info['inliers'])} inliers "
            f"({m_info['inlier_pct']:.1f}%) | RMSE: {m_info['alignment_rmse']:.2f} px"
        )
        cv2.putText(banner, lbl, (15, 22), cv2.FONT_HERSHEY_DUPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        pair_imgs.append(np.vstack([banner, m_img]))

    if not pair_imgs:
        return np.full((200, 400, 3), 220, dtype=np.uint8)
    if len(pair_imgs) == 4:
        r1 = np.hstack([cv2.resize(pair_imgs[0], (700, 340)), cv2.resize(pair_imgs[1], (700, 340))])
        r2 = np.hstack([cv2.resize(pair_imgs[2], (700, 340)), cv2.resize(pair_imgs[3], (700, 340))])
        return np.vstack([r1, r2])
    return np.vstack([cv2.resize(img, (900, 400)) for img in pair_imgs])


def _print_graph_summary(
    verified_edges: List[Tuple],
    mst_edges: List[Tuple],
    num_frames: int,
):
    """Print the final graph topology report."""
    mst_set = set((min(u, v), max(u, v)) for u, v, *_ in mst_edges)
    chord_edges = [(u, v, inl, r) for u, v, inl, r in verified_edges if (min(u, v), max(u, v)) not in mst_set]
    loop_edges = [(u, v, inl, r) for u, v, inl, r in verified_edges if u == 0 and v == num_frames - 1]

    print("\n" + "=" * 72)
    print("GRAPH TOPOLOGY REPORT")
    print("=" * 72)
    print(f"  Total Frames:            {num_frames}")
    print(f"  Candidate Pairs:         {num_frames * (num_frames - 1) // 2}")
    print(f"  Verified Overlap Edges:  {len(verified_edges)}")
    print(f"  MST Edges:               {len(mst_edges)}")
    print(f"  Non-Tree Chords:         {len(chord_edges)}")

    non_adj = [(u, v, inl, r) for u, v, inl, r in verified_edges if v > u + 1]
    if non_adj:
        print(f"\n  Non-Adjacent Overlaps ({len(non_adj)}):")
        for u, v, inl, r in sorted(non_adj, key=lambda e: e[2], reverse=True):
            tag = "  *** LOOP CLOSURE ***" if (u == 0 and v == num_frames - 1) else f"  [{v-u} hops]"
            in_mst = "✓ MST" if (min(u, v), max(u, v)) in mst_set else "  chord"
            print(f"    ({u:2d} <-> {v:2d}): {inl:3d} inliers ({r*100:5.1f}%)  {in_mst}{tag}")

    if loop_edges:
        u, v, inl, r = loop_edges[0]
        print(f"\n  360° Loop Closure: Frame 0 <-> Frame {num_frames-1}: {inl} inliers ({r*100:.1f}%)")
    print("=" * 72)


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
