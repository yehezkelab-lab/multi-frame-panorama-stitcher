# 1. Modular Architecture for Panoramic Stitching Pipeline

Date: 2026-11-30
Status: Accepted
Deciders: Engineering Team
Tags: architecture, computer-vision, refactoring, python

## Context
The panorama stitching pipeline previously implemented all orchestration logic directly inside `main.py`, tightly coupling command-line parsing, synthetic data loading, feature extraction, homography chaining, exposure compensation, multi-band pyramid blending, metrics computation, and visualization rendering. Additionally, the photometric exposure alignment was named `photometrics.py`, whereas standard terminology and developer conventions favor `exposure.py`.

To improve modularity, reusability, testability, and code organization, the pipeline needs to be decomposed into decoupled domain modules (`features.py`, `geometry.py`, `exposure.py`, `blending.py`, `metrics.py`, `visualization.py`, `synthetic.py`, and `pipeline.py`), while ensuring that all quantitative metrics, mathematical algorithms, and CLI behaviors remain intact.

## Decision
1. **Decompose Pipeline into Distinct Domain Modules**:
   - `src/features.py`: Feature detection (SIFT) and robust pairwise matching with Lowe's ratio test and RANSAC homography estimation.
   - `src/geometry.py`: Global homography chaining relative to an anchor frame, global canvas coordinate bounding box calculation, and perspective warping of frames and masks.
   - `src/exposure.py`: Overlap luminance disparity estimation, exposure gain propagation, global median normalization, and soft-knee hyperbolic tangent rolloff. Re-export via `src/photometrics.py` for backward compatibility.
   - `src/blending.py`: Distance-weighted linear alpha blending and multi-band Laplacian pyramid blending with Voronoi distance partitioning.
   - `src/metrics.py`: Calculation of RANSAC inlier ratios, alignment RMSE, overlap median difference, clipping counts, and Laplacian overlap sharpness.
   - `src/pipeline.py`: A unified `StitchingPipeline` orchestrator and typed `PipelineConfig` dataclass encapsulating end-to-end execution.
   - `main.py`: A thin CLI entry point that parses arguments and delegates execution to `StitchingPipeline`.

```mermaid
flowchart TD
    CLI[main.py CLI] --> Config[PipelineConfig]
    Config --> Pipe[StitchingPipeline in src/pipeline.py]
    Pipe --> Synth[src/synthetic.py]
    Pipe --> Feat[src/features.py]
    Pipe --> Geom[src/geometry.py]
    Pipe --> Exp[src/exposure.py]
    Pipe --> Blend[src/blending.py]
    Pipe --> Met[src/metrics.py]
    Pipe --> Vis[src/visualization.py]
```

## Alternatives Considered
- **Keep everything in `main.py`**: Simpler single-script setup, but unmaintainable and impossible to import or reuse programmatically in other applications or test suites.
- **Micro-class hierarchy per stage**: Excessive OOP overhead for numerical computer vision functions that are inherently functional and transformation-based.

## Consequences
### Positive
- High cohesion: Each module has a single responsibility.
- Reusable API: `StitchingPipeline` and individual stage functions can be imported and executed programmatically.
- Zero regression: All algorithmic steps, mathematical outputs, and quantitative metrics are preserved.
- Backward compatibility: `src/photometrics.py` forwards to `src/exposure.py`.

### Negative / Trade-offs
- File count increases in `src/`, requiring synchronized `__init__.py` exports.

## Compliance & Follow-up
- Validate that running `python main.py --no-show` produces identical numerical metrics (RMSE 0.34 px, Inlier Ratio 55.3%, 0 clipped pixels).
- Verify all exports in `src/__init__.py`.
