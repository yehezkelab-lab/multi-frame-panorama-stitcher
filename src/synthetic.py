import math
import os
from typing import List
import cv2
import numpy as np


def create_wide_synthetic_scene(h: int = 600, w: int = 2200, seed: int = 42) -> np.ndarray:
    """
    Generate a high-frequency textured synthetic ground truth panorama
    with multi-scale Perlin turbulence, brick grids, and unique non-repeating
    geometric landmarks and typography across each sector.
    """
    np.random.seed(seed)
    scene = np.zeros((h, w, 3), dtype=np.float32)

    # 1. Multi-scale turbulence noise
    for scale in [200, 100, 50, 25, 10]:
        noise = np.random.randn(h // scale + 2, w // scale + 2, 3)
        scene += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * (scale / 45.0)

    # Normalize base texture intensity to [30, 220]
    scene = (scene - scene.min()) / (scene.max() - scene.min()) * 190.0 + 30.0

    # 2. Structural brick grid texture
    grid = np.zeros((h, w, 3), dtype=np.float32)
    for y in range(0, h, 30):
        cv2.line(grid, (0, y), (w, y), (25, 25, 25), 1)
    for x in range(0, w, 40):
        offset = 15 if (x // 40) % 2 == 1 else 0
        for y in range(offset, h, 30):
            cv2.line(grid, (x, y), (x, min(y + 30, h)), (25, 25, 25), 1)
    scene = np.clip(scene - grid, 0, 255)

    # 3. Sector 1: 5-pointed Gold Star & Cyan Ripples
    pts_star5 = []
    for i in range(10):
        ang = i * math.pi / 5 - math.pi / 2
        r = 50 if i % 2 == 0 else 22
        pts_star5.append([int(220 + r * math.cos(ang)), int(180 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star5, np.int32)], (30, 210, 240))
    cv2.polylines(scene, [np.array(pts_star5, np.int32)], True, (10, 140, 180), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (420, 320), r, (220, 180, 40), 2, cv2.LINE_AA)

    # 4. Sector 2: 7-pointed Green Heptagram & Red Ripples
    pts_star7 = []
    for i in range(14):
        ang = i * math.pi / 7 - math.pi / 2
        r = 52 if i % 2 == 0 else 24
        pts_star7.append([int(580 + r * math.cos(ang)), int(340 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star7, np.int32)], (40, 190, 60))
    cv2.polylines(scene, [np.array(pts_star7, np.int32)], True, (20, 120, 30), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (780, 170), r, (40, 40, 220), 2, cv2.LINE_AA)

    # 5. Sector 3: 8-pointed Purple Octagram & Blue Ripples (Central Region)
    pts_star8 = []
    for i in range(16):
        ang = i * math.pi / 8 - math.pi / 2
        r = 55 if i % 2 == 0 else 25
        pts_star8.append([int(980 + r * math.cos(ang)), int(190 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star8, np.int32)], (200, 50, 180))
    cv2.polylines(scene, [np.array(pts_star8, np.int32)], True, (130, 20, 120), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1160, 350), r, (220, 120, 30), 2, cv2.LINE_AA)

    # 6. Sector 4: 6-pointed Orange Hexagram & Magenta Ripples
    pts_star6 = []
    for i in range(12):
        ang = i * math.pi / 6 - math.pi / 2
        r = 50 if i % 2 == 0 else 22
        pts_star6.append([int(1360 + r * math.cos(ang)), int(330 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star6, np.int32)], (30, 140, 240))
    cv2.polylines(scene, [np.array(pts_star6, np.int32)], True, (10, 80, 180), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1540, 180), r, (180, 40, 180), 2, cv2.LINE_AA)

    # 7. Sector 5: 10-pointed Turquoise Decagram & Yellow Ripples
    pts_star10 = []
    for i in range(20):
        ang = i * math.pi / 10 - math.pi / 2
        r = 54 if i % 2 == 0 else 26
        pts_star10.append([int(1750 + r * math.cos(ang)), int(200 + r * math.sin(ang))])
    cv2.fillPoly(scene, [np.array(pts_star10, np.int32)], (180, 200, 30))
    cv2.polylines(scene, [np.array(pts_star10, np.int32)], True, (110, 130, 10), 2)
    for r in range(12, 75, 12):
        cv2.circle(scene, (1920, 340), r, (30, 210, 230), 2, cv2.LINE_AA)

    # 8. Distinct typography labels across sectors
    cv2.putText(
        scene,
        "N-FRAME PANORAMA BENCHMARK: MULTI-BAND vs LINEAR BLENDING",
        (70, 540),
        cv2.FONT_HERSHEY_DUPLEX,
        0.85,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    sector_tags = [
        "[ZONE-A: 5-STAR]",
        "[ZONE-B: 7-STAR]",
        "[ZONE-C: 8-STAR (REF)]",
        "[ZONE-D: 6-STAR]",
        "[ZONE-E: 10-STAR]",
    ]
    for i, name in enumerate(sector_tags):
        cv2.putText(
            scene,
            name,
            (70 + i * 380, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (30, 30, 180),
            2,
            cv2.LINE_AA,
        )

    return np.clip(scene, 0, 255).astype(np.uint8)


def generate_n_overlapping_frames(
    scene: np.ndarray,
    num_frames: int = 5,
    w_crop: int = 550,
    h_crop: int = 500,
    save_dir: str = "data",
    force: bool = False,
) -> List[np.ndarray]:
    """
    Extract N overlapping frames with realistic camera rotation jitter,
    vertical drift, and large exposure differences (from ~0.38x to ~1.72x).
    """
    os.makedirs(save_dir, exist_ok=True)
    existing_paths = [os.path.join(save_dir, f"frame_{i}.png") for i in range(num_frames)]
    if not force and all(os.path.exists(p) for p in existing_paths):
        loaded = [cv2.imread(p) for p in existing_paths]
        if all(f is not None for f in loaded):
            print(f"Loaded {num_frames} existing synthetic frames from {save_dir}")
            return loaded

    frames = []
    scene_h, scene_w = scene.shape[:2]
    stride = min(300, (scene_w - w_crop - 80) // max(num_frames - 1, 1))

    rot_presets = [-2.0, 1.5, 0.0, -2.5, 1.8, -1.2, 2.2, -1.8]
    exp_presets = [0.38, 0.68, 1.0, 1.35, 1.72, 1.10, 0.85, 1.45]

    for i in range(num_frames):
        x0 = 50 + i * stride
        y0 = 50 + int(math.sin(i * 1.25) * 8)
        crop = scene[y0 : y0 + h_crop, x0 : x0 + w_crop].astype(np.float32)

        # Apply rotation jitter
        angle = rot_presets[i % len(rot_presets)]
        M_rot = cv2.getRotationMatrix2D((w_crop / 2.0, h_crop / 2.0), angle, 1.0)
        warped = cv2.warpAffine(
            crop,
            M_rot,
            (w_crop, h_crop),
            borderValue=(240, 240, 240),
            flags=cv2.INTER_LINEAR,
        )

        # Apply exposure disparity
        exp = exp_presets[i % len(exp_presets)]
        yy, xx = np.mgrid[0:h_crop, 0:w_crop]

        if i == 0:
            dist = (
                ((xx - w_crop / 2.0) / (w_crop / 2.0)) ** 2
                + ((yy - h_crop / 2.0) / (h_crop / 2.0)) ** 2
            )
            vignette = 1.0 - 0.22 * dist
            warped = warped * vignette[:, :, None] * exp
        elif i == num_frames - 1:
            grad = exp + 0.20 * (xx / float(w_crop))
            warped = warped * grad[:, :, None]
        else:
            warped = warped * exp

        np.random.seed(400 + i)
        noisy = warped + np.random.normal(0.0, 2.5, warped.shape)
        frame = np.clip(noisy, 0, 255).astype(np.uint8)
        frames.append(frame)

        p = os.path.join(save_dir, f"frame_{i}.png")
        cv2.imwrite(p, frame)

    return frames
