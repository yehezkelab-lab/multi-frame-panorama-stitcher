from typing import List
import cv2
import numpy as np


def blend_linear(
    aligned_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
) -> np.ndarray:
    """Perform linear blending using normalized Euclidean distance transform weights."""
    canvas_h, canvas_w = warped_masks[0].shape
    num_frames = len(aligned_imgs)

    dist_weights = []
    for m in warped_masks:
        d = cv2.distanceTransform(m.astype(np.uint8) * 255, cv2.DIST_L2, 5)
        dist_weights.append(d)

    sum_weights = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    for d in dist_weights:
        sum_weights += d
    sum_weights_safe = np.maximum(sum_weights, 1e-6)

    linear_blend = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    for i in range(num_frames):
        w_norm = (dist_weights[i] / sum_weights_safe)[:, :, None]
        linear_blend += w_norm * aligned_imgs[i]

    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    linear_blend[~global_mask] = 0
    return np.clip(linear_blend, 0, 255).astype(np.uint8)


def blend_multiband(
    aligned_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    levels: int = 5,
) -> np.ndarray:
    """
    Perform multi-band (Laplacian Pyramid) blending across N overlapping images:
    - Base weights are derived from a Voronoi distance-argmax partition: each pixel
      is assigned to the frame whose border is farthest.
    - Gaussian pyramid decomposition of the Voronoi weights ensures high spatial
      frequencies transition sharply along the seam (preventing ghosting / blur),
      while low spatial frequencies transition smoothly across wide bands (preventing
      step seams and photometric discrepancies).
    """
    canvas_h, canvas_w = warped_masks[0].shape
    num_frames = len(aligned_imgs)

    dist_weights = []
    for m in warped_masks:
        d = cv2.distanceTransform(m.astype(np.uint8) * 255, cv2.DIST_L2, 5)
        dist_weights.append(d)

    # Voronoi partition: assign each pixel to the frame whose border is farthest away
    stacked_d = np.stack(dist_weights, axis=0)
    max_d_idx = np.argmax(stacked_d, axis=0)
    has_any = np.max(stacked_d, axis=0) > 0

    voronoi_masks = []
    for i in range(num_frames):
        m_vor = ((max_d_idx == i) & has_any).astype(np.float32)
        voronoi_masks.append(m_vor)

    def build_gaussian_pyr(img: np.ndarray, lvls: int) -> List[np.ndarray]:
        gp = [img.astype(np.float32)]
        for _ in range(lvls - 1):
            gp.append(cv2.pyrDown(gp[-1]))
        return gp

    def build_laplacian_pyr(gp: List[np.ndarray]) -> List[np.ndarray]:
        lp = []
        for i in range(len(gp) - 1):
            sz = (gp[i].shape[1], gp[i].shape[0])
            up = cv2.pyrUp(gp[i + 1], dstsize=sz)
            lp.append(gp[i] - up)
        lp.append(gp[-1])
        return lp

    def reconstruct_laplacian(lp: List[np.ndarray]) -> np.ndarray:
        img = lp[-1]
        for i in range(len(lp) - 2, -1, -1):
            sz = (lp[i].shape[1], lp[i].shape[0])
            up = cv2.pyrUp(img, dstsize=sz)
            img = up + lp[i]
        return img

    gps_w = [build_gaussian_pyr(w, levels) for w in voronoi_masks]
    lps_img = [build_laplacian_pyr(build_gaussian_pyr(img, levels)) for img in aligned_imgs]

    lp_blend = []
    for l in range(levels):
        w_sum = np.zeros_like(gps_w[0][l])
        for i in range(num_frames):
            w_sum += gps_w[i][l]
        w_sum = np.maximum(w_sum, 1e-6)

        b_level = np.zeros_like(lps_img[0][l])
        for i in range(num_frames):
            w_norm = (gps_w[i][l] / w_sum)[:, :, None]
            b_level += w_norm * lps_img[i][l]
        lp_blend.append(b_level)

    multiband = reconstruct_laplacian(lp_blend)

    global_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for m in warped_masks:
        global_mask |= m

    multiband[~global_mask] = 0
    return np.clip(multiband, 0, 255).astype(np.uint8)
