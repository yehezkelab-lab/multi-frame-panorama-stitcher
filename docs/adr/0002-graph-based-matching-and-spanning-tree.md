# 2. Graph-Based Match Topology and Maximum Spanning Tree Chaining

Date: 2026-11-30
Status: Accepted
Deciders: Engineering Team
Tags: architecture, computer-vision, graph-theory, panorama-stitching

## Context
The panorama stitching pipeline previously assumed strict sequential ordering of input frames ($0 \to 1 \to 2 \dots N-1$) with linear adjacency chaining relative to a predetermined midpoint frame ($N // 2$). In real-world multi-image capture:
1. Input images may be unordered, shuffled, or multi-row.
2. Non-adjacent frames frequently have strong overlap (e.g. frame $i$ overlaps with $i+2$, or loop-closure between $0$ and $N-1$ in full $360^\circ$ sweeps).
3. Linear chaining propagates errors sequentially: if any adjacent pair has low inliers or noisy geometry, all downstream frames suffer compounding drift.
4. Linear chains cannot discover the true central anchor frame based on topological connectivity.

## Decision
1. **All-Pairs Feature Matching**:
   Compute pairwise feature matches across all candidate frame pairs $(i, j)$ with $i < j$.
2. **Match Graph Construction**:
   Construct an undirected weighted graph $G = (V, E)$ where nodes represent frames and edges represent verified image pairs with sufficient RANSAC inliers ($N_{\text{inliers}} \ge N_{\text{min}}$) and inlier ratio $\ge \tau$. Edge weights represent matching strength (e.g., inlier count $N_{\text{inliers}}$).
3. **Graph-Theoretic Anchor Selection**:
   Select the central anchor frame automatically via graph centrality (highest total inlier weight or node degree centrality).
4. **Maximum Spanning Tree (MST) Chaining**:
   Construct a Maximum Spanning Tree (MST) using Kruskal's or Prim's algorithm rooted at the anchor frame. Chain homographies along optimal tree paths to minimize cumulative alignment error and drift.
5. **Non-Adjacent Overlap & Loop Closure Detection**:
   Inspect chords (non-tree edges in $G$) to detect multi-hop overlaps (e.g. $i \leftrightarrow i+2$) and potential loop closures between endpoints ($0 \leftrightarrow N-1$).

```mermaid
graph TD
    subgraph MatchGraph [All-Pairs Overlap Graph]
        F0((Frame 0)) --- F1((Frame 1))
        F1 --- F2((Frame 2))
        F0 -.- F2
        F1 -.- F3((Frame 3))
        F2 --- F3
        F3 --- F4((Frame 4))
        F0 -. Loop Closure? .- F4
    end
    subgraph MST [Maximum Spanning Tree]
        Anchor((Anchor Frame)) ==> BranchA((Frame Left))
        Anchor ==> BranchB((Frame Right))
    end
```

## Alternatives Considered
- **Strict Linear Chain**: Fails on unordered sequences, accumulates sequential error, ignores loop closures.
- **Full Bundle Adjustment (Global Non-Linear Optimization)**: Optimal but complex, requiring camera intrinsic calibration matrices ($K$) and non-linear Levenberg-Marquardt solvers over 3D rotations, whereas an MST provides robust, deterministic planar/similarity registration without camera calibration.

## Consequences
### Positive
- Works on unordered, shuffled, or arbitrary image collections.
- Optimal anchor frame chosen based on empirical topological connectivity.
- Minimizes drift by prioritizing highest-confidence pairwise transformations.
- Discovers non-adjacent overlaps and endpoint loop closures.

### Negative / Trade-offs
- Feature matching complexity scales as $O(N^2)$ instead of $O(N)$, but for typical panorama sequences ($N \le 30$) this takes mere seconds.

## Compliance & Follow-up
- Validate all-pairs matching on `medium00.jpg` to `medium12.jpg`.
- Report non-adjacent overlaps, loop closure, pitch/smile curvature, and save updated visualization.
