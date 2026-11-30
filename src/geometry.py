"""
Geometric Registration and Canvas Warping Module
================================================
Constructs match graphs, computes Maximum Spanning Trees (MST) to determine
optimal registration topology without assuming sequential order, selects
graph-central anchor frames, chains transformations along tree paths,
and projects frames onto the shared panorama coordinate space.
"""

from collections import deque
import math
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np


class UnionFind:
    """Disjoint Set Union (DSU) with path compression and union by rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.num_components = n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1
        self.num_components -= 1
        return True


def build_maximum_spanning_tree(
    num_frames: int,
    verified_edges: List[Tuple[int, int, int, float]],
    match_data: Optional[Dict[Tuple[int, int], dict]] = None,
    exclude_loop_endpoints: bool = False,
) -> List[Tuple[int, int, int, float]]:
    """
    Construct a Maximum Spanning Tree (MST) from verified graph edges using Kruskal's algorithm.
    Weights edges by inlier count (and optionally inlier ratio) to prioritize the most reliable registrations.

    Args:
        num_frames: Total number of frames in graph.
        verified_edges: List of tuples (i, j, inliers, inlier_ratio) with i < j.
        match_data: Optional dictionary containing pairwise match details for fallback scoring.
        exclude_loop_endpoints: If True, remove the (0, N-1) loop-closure edge before Kruskal
            selection, preventing frames at the ends of a linear sweep from being routed via
            the loop-closure shortcut rather than their natural sequential neighbours.

    Returns:
        mst_edges: List of chosen spanning tree edges (u, v, inliers, ratio).
    """
    # Optionally strip long-range chord edges that would cause sequential frames
    # to be routed via far-away cross-sequence shortcuts rather than their natural neighbours.
    # Specifically: exclude any edge spanning >= half the sequence length in hop count.
    if exclude_loop_endpoints:
        n_half = num_frames // 2
        long_range = [(u, v, inl, r) for u, v, inl, r in verified_edges if (v - u) >= n_half]
        if long_range:
            verified_edges = [e for e in verified_edges if (e[1] - e[0]) < n_half]
            print(
                f"  [MST] Excluded {len(long_range)} long-range chord(s) spanning "
                f">= {n_half} hops (prefer_linear_layout=True). "
                f"Excluded: {[(u, v, inl) for u, v, inl, _ in long_range]}"
            )
        else:
            print(f"  [MST] exclude_loop_endpoints=True but no long-range chords found — no-op.")

    # Sort edges descending by inlier count
    sorted_edges = sorted(verified_edges, key=lambda e: (e[2], e[3]), reverse=True)
    uf = UnionFind(num_frames)
    mst_edges: List[Tuple[int, int, int, float]] = []

    for u, v, inliers, ratio in sorted_edges:
        if uf.union(u, v):
            mst_edges.append((u, v, inliers, ratio))
            if len(mst_edges) == num_frames - 1:
                break

    # If the graph was not fully connected by verified edges, connect remaining components
    if uf.num_components > 1:
        print(
            f"  [Warning: Graph has {uf.num_components} disconnected components. Connecting with best available edges.]"
        )
        if match_data:
            all_pairs = sorted(
                match_data.keys(),
                key=lambda k: len(match_data[k].get("inliers", [])),
                reverse=True,
            )
            for u, v in all_pairs:
                if uf.union(u, v):
                    info = match_data[(u, v)]
                    mst_edges.append(
                        (u, v, len(info.get("inliers", [])), info.get("inlier_ratio", 0.0))
                    )
                    if len(mst_edges) == num_frames - 1:
                        break

    return mst_edges


def find_graph_anchor_frame(
    num_frames: int,
    mst_edges: List[Tuple[int, int, int, float]],
    verified_edges: Optional[List[Tuple[int, int, int, float]]] = None,
) -> int:
    """
    Determine the optimal anchor frame based on graph centrality:
    computes tree eccentricity (maximum hop distance to any leaf) and total inlier weight,
    selecting the topological center that minimizes tree depth and cumulative warping error.

    Args:
        num_frames: Total number of frames.
        mst_edges: Edges in the spanning tree.
        verified_edges: Optional full list of verified overlap edges.

    Returns:
        anchor_idx: Frame index to serve as the global coordinate anchor.
    """
    # Build tree adjacency
    adj: Dict[int, List[int]] = {i: [] for i in range(num_frames)}
    for u, v, _, _ in mst_edges:
        adj[u].append(v)
        adj[v].append(u)

    # Compute inlier degree weights in the full graph
    weights: Dict[int, int] = {i: 0 for i in range(num_frames)}
    edges_for_weights = verified_edges if verified_edges else mst_edges
    for u, v, inliers, _ in edges_for_weights:
        weights[u] += inliers
        weights[v] += inliers

    # Compute maximum tree depth (eccentricity) from each node
    eccentricity: Dict[int, int] = {}
    avg_depth: Dict[int, float] = {}

    for start_node in range(num_frames):
        visited = {start_node: 0}
        q = deque([start_node])
        while q:
            curr = q.popleft()
            curr_dist = visited[curr]
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited[nxt] = curr_dist + 1
                    q.append(nxt)
        eccentricity[start_node] = max(visited.values()) if visited else 0
        avg_depth[start_node] = sum(visited.values()) / max(1, len(visited) - 1)

    min_ecc = min(eccentricity.values()) if eccentricity else 0
    center_candidates = [node for node, ecc in eccentricity.items() if ecc == min_ecc]

    # Break ties among center candidates by minimizing average depth, then maximizing inlier weight
    anchor_idx = min(
        center_candidates,
        key=lambda n: (avg_depth[n], -weights[n]),
    )

    print("\n" + "-" * 72)
    print("GRAPH TOPOLOGY & ANCHOR SELECTION SUMMARY")
    print("-" * 72)
    print(f"  Spanning Tree Edges:      {len(mst_edges)}")
    print(f"  Tree Center Candidates:   {center_candidates} (Tree Radius / Max Depth = {min_ecc})")
    print(f"  Selected Anchor Frame:    Frame {anchor_idx} (Avg Tree Depth: {avg_depth[anchor_idx]:.2f}, Total Inliers: {weights[anchor_idx]})")
    print("-" * 72)

    return anchor_idx


def chain_transforms_via_tree(
    num_frames: int,
    mst_edges: List[Tuple[int, int, int, float]],
    H_pairwise: Dict[Tuple[int, int], np.ndarray],
    anchor_idx: int,
) -> Dict[int, np.ndarray]:
    """
    Chain pairwise transformations along the Maximum Spanning Tree from the anchor frame
    to map every frame into the anchor's coordinate system.

    Convention:
        H_pairwise[(u, v)] (with u < v) maps points from frame v to frame u (i.e. x_u ~ H @ x_v).
        H_to_anchor[i] maps points from frame i to anchor_idx (i.e. x_anchor ~ H_to_anchor[i] @ x_i).

    Args:
        num_frames: Total number of frames.
        mst_edges: List of tree edges (u, v, inliers, ratio).
        H_pairwise: Dictionary of pairwise transformations mapping j -> i for (i, j).
        anchor_idx: Root anchor frame.

    Returns:
        H_to_anchor: Dictionary mapping frame index i to 3x3 transformation matrix H_{i -> anchor}.
    """
    adj: Dict[int, List[int]] = {i: [] for i in range(num_frames)}
    for u, v, _, _ in mst_edges:
        adj[u].append(v)
        adj[v].append(u)

    def get_step_transform(src: int, dst: int) -> np.ndarray:
        """Return H_{src -> dst} mapping points from frame src to frame dst."""
        if src == dst:
            return np.eye(3, dtype=np.float64)
        if (dst, src) in H_pairwise:
            # Stored as (dst, src) with dst < src -> H_{src -> dst}
            return H_pairwise[(dst, src)]
        elif (src, dst) in H_pairwise:
            # Stored as (src, dst) with src < dst -> H_{dst -> src}, so invert
            return np.linalg.inv(H_pairwise[(src, dst)])
        else:
            raise KeyError(f"No pairwise transformation found between frame {src} and {dst}")

    H_to_anchor: Dict[int, np.ndarray] = {anchor_idx: np.eye(3, dtype=np.float64)}
    visited: Set[int] = {anchor_idx}
    q = deque([anchor_idx])

    print("\n" + "=" * 72)
    print(f"STEP 3: MAXIMUM SPANNING TREE TRANSFORMATION CHAINING (Anchor = Frame {anchor_idx})")
    print("=" * 72)

    while q:
        curr = q.popleft()
        for neighbor in adj[curr]:
            if neighbor not in visited:
                visited.add(neighbor)
                # We need H_{neighbor -> anchor} = H_{curr -> anchor} @ H_{neighbor -> curr}
                H_step = get_step_transform(src=neighbor, dst=curr)
                H_to_anchor[neighbor] = H_to_anchor[curr] @ H_step
                q.append(neighbor)

    for i in range(num_frames):
        H = H_to_anchor[i]
        s = math.hypot(H[0, 0], H[0, 1])
        deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
        tx, ty = float(H[0, 2]), float(H[1, 2])
        role = "[GLOBAL ANCHOR]" if i == anchor_idx else f"[MST Path -> Frame {anchor_idx}]"
        print(
            f"  Frame {i:2d} -> Anchor {anchor_idx:2d}: Rot = {deg:+6.2f} deg | Scale = {s:.4f} | "
            f"Translation: ({tx:+7.1f}, {ty:+6.1f}) px  {role}"
        )

    return H_to_anchor


def chain_homographies_to_reference(
    H_adj: Dict[Tuple[int, int], np.ndarray],
    num_frames: int,
    ref_idx: int = -1,
) -> Tuple[int, Dict[int, np.ndarray]]:
    """
    Backwards-compatible linear chaining across sequential pairs (0 -> 1 -> 2 ...).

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
    print(f"STEP 3: LINEAR HOMOGRAPHY CHAINING RELATIVE TO MIDPOINT FRAME {ref_idx}")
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
            f"  Frame {i:2d} -> Ref {ref_idx:2d}: Rot = {deg:+6.2f} deg | Scale = {s:.4f} | "
            f"Translation: ({tx:+7.1f}, {ty:+6.1f}) px  {role}"
        )

    return ref_idx, H_to_ref


def flatten_vertical_drift(
    H_to_anchor: Dict[int, np.ndarray],
    frames: List[np.ndarray],
    degree: int = 2,
) -> Tuple[Dict[int, np.ndarray], float, float]:
    """
    Post-MST polynomial vertical drift correction.

    Fits a polynomial (default degree 2 for smile/parabolic arcs) to the Y-trajectory of
    projected frame centers as a function of their X-position, then subtracts that fitted
    curve from every frame's transform — levelling the arc while preserving all horizontal
    registration and the anchor frame's native rotation/scale intact.

    Root cause:
        Chained Similarity transforms propagate camera pitch at each tree hop. With a deep
        MST branch (up to 10 hops from anchor to frames 11-12 via the loop closure edge),
        small per-step Y-shifts accumulate into a visually concave 'smile' arc.

    Args:
        H_to_anchor: Per-frame transforms mapping frame i -> anchor coords.
        frames: Input frame list (used for frame size only).
        degree: Polynomial fit degree. 1 = linear tilt, 2 = smile/frown arc (default).

    Returns:
        H_corrected: Drift-corrected per-frame transforms.
        delta_y_before: Vertical span (px) before correction.
        delta_y_after: Vertical span (px) after correction.
    """
    n = len(frames)
    h_f, w_f = frames[0].shape[:2]
    center_pt = np.float32([[[w_f / 2.0, h_f / 2.0]]])

    xs = np.zeros(n)
    ys = np.zeros(n)
    for i in range(n):
        pt = cv2.perspectiveTransform(center_pt, H_to_anchor[i])[0, 0]
        xs[i] = float(pt[0])
        ys[i] = float(pt[1])

    delta_y_before = float(ys.max() - ys.min())

    # Fit polynomial to y vs x in spatial left-to-right order
    coeffs = np.polyfit(xs, ys, degree)
    y_fitted = np.polyval(coeffs, xs)

    # Preserve mean Y so the panorama stays vertically centred in the canvas
    mean_y = float(ys.mean())

    H_corrected: Dict[int, np.ndarray] = {}
    for i in range(n):
        y_correction = mean_y - y_fitted[i]
        H_shift = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, y_correction], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_corrected[i] = H_shift @ H_to_anchor[i]

    ys_after = np.zeros(n)
    for i in range(n):
        pt = cv2.perspectiveTransform(center_pt, H_corrected[i])[0, 0]
        ys_after[i] = float(pt[1])
    delta_y_after = float(ys_after.max() - ys_after.min())

    print("\n" + "-" * 72)
    print(f"VERTICAL DRIFT CORRECTION (Polynomial degree {degree})")
    print("-" * 72)
    print(f"  ΔY Before: {delta_y_before:6.1f} px  ->  ΔY After: {delta_y_after:6.1f} px  "
          f"(reduction: {(1 - delta_y_after / max(delta_y_before, 1e-6)) * 100:.1f}%)")
    print(f"  Poly coeffs: {[f'{c:.4f}' for c in coeffs]}")
    print("-" * 72)

    return H_corrected, delta_y_before, delta_y_after


def compute_global_canvas_geometry(
    frames: List[np.ndarray],
    H_to_ref: Dict[int, np.ndarray],
    pad: int = 25,
    canvas_center_frame: Optional[int] = None,
) -> Tuple[int, int, int, int, List[np.ndarray]]:
    """
    Project frame boundary corners through H_to_ref to determine the global canvas bounding box
    and synthesize offset transformation matrices.

    If canvas_center_frame is specified, an additional translation is applied so that frame's
    centre point lands at the horizontal (and vertical) midpoint of the final canvas — placing
    the building (or any chosen frame) at the visual centre of the panorama output.

    Args:
        frames: List of input frame arrays.
        H_to_ref: Homographies mapping each frame to the reference frame.
        pad: Padding in pixels added around canvas perimeter.
        canvas_center_frame: If >= 0, shift canvas so this frame's centre is at canvas_w/2.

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

    # Optional: shift canvas so the building/anchor frame centre is at canvas_w/2
    center_shift_x = 0
    center_shift_y = 0
    if canvas_center_frame is not None and 0 <= canvas_center_frame < len(frames):
        center_pt = np.float32([[[w_f / 2.0, h_f / 2.0]]])
        frame_center_on_canvas = cv2.perspectiveTransform(
            center_pt, H_totals[canvas_center_frame]
        )[0, 0]
        center_shift_x = int(canvas_w / 2.0 - frame_center_on_canvas[0])
        center_shift_y = int(canvas_h / 2.0 - frame_center_on_canvas[1])
        H_extra = np.array(
            [[1.0, 0.0, float(center_shift_x)],
             [0.0, 1.0, float(center_shift_y)],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_totals = [H_extra @ H for H in H_totals]

    print("\n" + "=" * 72)
    print("STEP 4: SHARED GLOBAL CANVAS GEOMETRY")
    print("=" * 72)
    print(
        f"  Canvas Dimensions:   {canvas_w} x {canvas_h} px (Width x Height, Pad = {pad} px)"
    )
    print(f"  Bounding Box:        X in [{x_min}, {x_max}], Y in [{y_min}, {y_max}]")
    print(f"  Canvas Offsets:      dx = {offset_x} px, dy = {offset_y} px")
    if canvas_center_frame is not None and 0 <= canvas_center_frame < len(frames):
        print(f"  Visual Centre:       Frame {canvas_center_frame} shifted to canvas midpoint "
              f"(extra dx={center_shift_x:+d}, dy={center_shift_y:+d} px)")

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


def analyze_drift_and_curvature(
    frames: List[np.ndarray],
    H_to_anchor: Dict[int, np.ndarray],
    anchor_idx: int,
    mst_edges: List[Tuple[int, int, int, float]],
    verified_edges: List[Tuple[int, int, int, float]],
    H_pairwise: Dict[Tuple[int, int], np.ndarray],
) -> dict:
    """
    Compute quantitative drift, smile/pitch curvature, and loop closure chord residuals.

    Args:
        frames: List of input frames.
        H_to_anchor: Transformations to the anchor frame.
        anchor_idx: Root anchor frame index.
        mst_edges: Spanning tree edges.
        verified_edges: All verified edges in graph.
        H_pairwise: Pairwise transformations.

    Returns:
        analysis: Dictionary of quantitative metrics and observations.
    """
    h_f, w_f = frames[0].shape[:2]
    center_pt = np.float32([[[w_f / 2.0, h_f / 2.0]]])  # (1, 1, 2)

    centers: Dict[int, Tuple[float, float]] = {}
    rotations: Dict[int, float] = {}

    for i in range(len(frames)):
        warped_c = cv2.perspectiveTransform(center_pt, H_to_anchor[i])[0, 0]
        centers[i] = (float(warped_c[0]), float(warped_c[1]))
        H = H_to_anchor[i]
        rotations[i] = math.degrees(math.atan2(H[1, 0], H[0, 0]))

    # Analyze vertical pitch / smile arc
    y_coords = [centers[i][1] for i in range(len(frames))]
    x_coords = [centers[i][0] for i in range(len(frames))]
    min_y, max_y = min(y_coords), max(y_coords)
    vertical_drift_span = max_y - min_y
    horizontal_span = max(x_coords) - min(x_coords)
    rot_span = max(rotations.values()) - min(rotations.values())

    # Endpoint loop closure residual analysis
    # If edge (0, n-1) is in verified edges, compare direct transform with tree chained transform
    n = len(frames)
    loop_closure_info = None
    chord_residuals = []

    mst_edge_set = set()
    for u, v, _, _ in mst_edges:
        mst_edge_set.add((min(u, v), max(u, v)))

    for u, v, inliers, ratio in verified_edges:
        edge_key = (min(u, v), max(u, v))
        if edge_key not in mst_edge_set:
            # Non-tree chord edge: compare direct H_{v -> u} with H_tree_{v -> u} = inv(H_u) @ H_v
            H_direct = H_pairwise.get(edge_key)
            if H_direct is not None:
                H_tree = np.linalg.inv(H_to_anchor[u]) @ H_to_anchor[v]
                # Compare center projection residual
                pt_direct = cv2.perspectiveTransform(center_pt, H_direct)[0, 0]
                pt_tree = cv2.perspectiveTransform(center_pt, H_tree)[0, 0]
                residual_px = float(np.linalg.norm(pt_direct - pt_tree))
                chord_entry = {
                    "edge": (u, v),
                    "inliers": inliers,
                    "ratio": ratio,
                    "residual_px": residual_px,
                    "is_endpoint_loop": (u == 0 and v == n - 1),
                }
                chord_residuals.append(chord_entry)
                if u == 0 and v == n - 1:
                    loop_closure_info = chord_entry

    print("\n" + "=" * 72)
    print("QUANTITATIVE CURVATURE, DRIFT & LOOP CLOSURE ANALYSIS")
    print("=" * 72)
    print(f"  Horizontal Canvas Trajectory Span: {horizontal_span:.1f} px")
    print(f"  Vertical Drift / Smile Arc (ΔY):   {vertical_drift_span:.1f} px (Y in [{min_y:.1f}, {max_y:.1f}])")
    print(f"  Total Angular Sweep:               {rot_span:.2f} deg (Min: {min(rotations.values()):+.2f}°, Max: {max(rotations.values()):+.2f}°)")

    if loop_closure_info:
        print("\n  [ENDPOINT 360° LOOP CLOSURE]")
        print(f"    Direct Overlap: Frame 0 <-> Frame {n-1} ({loop_closure_info['inliers']} inliers, {loop_closure_info['ratio']*100:.1f}%)")
        print(f"    Tree vs Direct Center Discrepancy: {loop_closure_info['residual_px']:.2f} px")

    if chord_residuals:
        print(f"\n  [NON-TREE CHORD RESIDUALS ({len(chord_residuals)} chords)]")
        for c in chord_residuals[:6]:
            print(f"    Chord {c['edge'][0]:2d} <-> {c['edge'][1]:2d}: {c['inliers']:3d} inliers | Tree Discrepancy = {c['residual_px']:6.2f} px")

    return {
        "centers": centers,
        "rotations": rotations,
        "vertical_drift_span_px": vertical_drift_span,
        "horizontal_span_px": horizontal_span,
        "rotational_span_deg": rot_span,
        "loop_closure": loop_closure_info,
        "chord_residuals": chord_residuals,
    }
