# Multi-Frame Panorama Stitcher

A generalized, high-performance $N$-frame panoramic image stitching pipeline featuring **Multi-Band (Laplacian Pyramid, 5 Levels) Blending** alongside **Linear Distance-Weighted Alpha Blending**, automatic photometric exposure equalization, and sub-pixel geometric registration.

![5-Frame Panorama Stitching Comparison](assets/sim_n_stitching_comparison.png)

---

## Key Features

- **Multi-Band (Laplacian Pyramid) Blending**: Decomposes aligned images into spatial frequency bands. High spatial frequencies are blended along narrow seam boundaries (eliminating double-edge ghosting and texture blur), while low frequencies are blended over wide regions (preventing seam steps and brightness banding).
- **Sub-Pixel Geometric Registration**: Robust SIFT keypoint detection paired with Lowe's ratio test and RANSAC homography estimation, chained relative to an optimal central reference frame.
- **Photometric Exposure Compensation**: Seamlessly equalizes severe exposure disparities (from $\sim 0.38\times$ to $\sim 1.72\times$) across adjacent overlaps, centered at median $128.0\text{ px}$ with a hyperbolic tangent soft-knee rolloff preventing highlight clipping.
- **Quantitative Quality Metrics**: Real-time evaluation of RANSAC inlier ratio, alignment RMSE, overlap median brightness difference, highlight/shadow clipping counts, and Laplacian overlap sharpness.
- **Top-and-Bottom Inspection Visuals**: Full horizontal resolution layout with side-by-side zoomed-in ROI crops (ROI 1: Seam 1-2, ROI 2: Seam 2-3) directly beneath each panorama and an embedded metrics HUD.

---

## Project Structure

```
panorama/
├── assets/                          # Comparison canvases and benchmark visuals
│   ├── blending_comparison.png          # High-res top/bottom comparison canvas with seam ROI zooms & HUD
│   ├── sim_n_stitching_comparison.png   # Full top/bottom composite with seam zooms & metrics HUD
│   ├── sim_n_top_bottom_comparison.png  # Matplotlib publication figure
│   ├── sim_n_frame_boundaries.png       # Global canvas layout & frame boundary polygons
│   ├── sim_n_pairwise_matches.png       # SIFT pairwise RANSAC inlier match collages
│   ├── sim_n_linear_blend.png           # Standalone linear blend panorama
│   └── sim_n_multiband_blend.png        # Standalone multi-band blend panorama
├── data/                            # Input overlapping frames
│   ├── frame_0.png                      # Underexposed frame with radial vignetting
│   ├── frame_1.png                      # Left-center overlap frame
│   ├── frame_2.png                      # Central reference anchor frame
│   ├── frame_3.png                      # Right-center overlap frame
│   └── frame_4.png                      # Overexposed frame with directional lighting gradient
├── src/                             # Core modular computer vision package
│   ├── __init__.py                      # Package exports & clean public API
│   ├── blending.py                      # Linear & Multi-Band Laplacian pyramid blending
│   ├── exposure.py                      # Overlap exposure compensation & soft-knee rolloff
│   ├── features.py                      # SIFT feature detection & RANSAC homography estimation
│   ├── geometry.py                      # Homography chaining, canvas bounds, & perspective warping
│   ├── metrics.py                       # Quantitative metrics calculation & CLI reporting
│   ├── photometrics.py                  # Backward-compatibility alias forwarding to exposure.py
│   ├── pipeline.py                      # Unified StitchingPipeline engine & PipelineConfig
│   ├── synthetic.py                     # Synthetic multi-sector ground truth generator
│   └── visualization.py                 # Top-and-bottom comparison canvases & HUD tables
├── .gitignore                       # Ignored cache, virtual environments, and temp files
├── main.py                          # Main entry point script
└── README.md                        # Documentation
```

---

## Quantitative Evaluation Benchmark

Evaluated on the 5-frame sequence across an active panorama area of $886,910\text{ pixels}$:

| Metric Category | Metric | Linear Alpha Blending | Multi-Band Blending | Pipeline Target / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Feature Matching** | **RANSAC Inlier Ratio** | $55.3\%$ Mean | $55.3\%$ Mean | $490 / 879$ inliers across 4 pairs ($59.1\%$, $65.1\%$, $58.4\%$, $38.6\%$) |
| **Geometric Accuracy** | **Alignment RMSE** | **$0.34\text{ px}$** | **$0.34\text{ px}$** | Keypoint reprojection error ($0.33$, $0.29$, $0.37$, $0.38\text{ px}$) |
| **Photometric Quality** | **Overlap Median Diff** | $44.4\text{ px} \to \mathbf{1.67\text{ px}}$ | $44.4\text{ px} \to \mathbf{1.67\text{ px}}$ | **$96.2\%$ disparity reduction**; Seam difference: $\mathbf{0.03\text{ px}}$ |
| **Dynamic Range** | **Highlight Clipped ($\ge 255$)**| **$0\text{ px}~(0.00\%)$** | **$0\text{ px}~(0.00\%)$** | Soft-knee rolloff active above $195.0\text{ px}$ |
| **Dynamic Range** | **Shadow Clipped ($\le 0$)** | **$0\text{ px}~(0.00\%)$** | **$0\text{ px}~(0.00\%)$** | Clean dynamic range $[0, 246]\text{ px}$ |
| **Image Sharpness** | **Overlap Laplacian Var** | $225.3$ | **$265.1$** | **$+17.7\%$ sharpness boost** (high-frequency edge retention) |
| **Efficiency** | **Blending Compute Time** | $0.069\text{ s}$ | $0.207\text{ s}$ | Real-time multi-resolution spline execution |

---

## Quickstart & Usage

### 1. Requirements
Ensure you have Python 3.9+ and the required scientific packages installed:
```bash
pip install opencv-python numpy matplotlib
```

### 2. Run the Stitching Pipeline
Execute the main entry script:
```bash
python main.py
```

### 3. Command Line Arguments
```
python main.py [OPTIONS]

Options:
  --num-frames INT       Number of overlapping frames to stitch (default: 5)
  --ref-idx INT          Central reference frame index (-1 for automatic midpoint)
  --levels INT           Laplacian pyramid levels for multi-band blending (default: 5)
  --target-median FLOAT  Target median intensity for exposure normalization (default: 128.0)
  --data-dir PATH        Path to input frame directory (default: data/)
  --assets-dir PATH      Path to output assets directory (default: assets/)
  --force-regenerate     Force regenerate synthetic input frames
  --no-show              Run in headless mode without opening GUI window
```

To run in headless / CI mode:
```bash
python main.py --no-show
```
