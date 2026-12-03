from __future__ import annotations

import cv2
import numpy as np


def create_sobel_edge_masks(
    image: np.ndarray,
    threshold_ratio: float,
    *,
    include_combined: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Create Sobel X and Y masks and optionally their combined magnitude mask."""
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    gradient_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    abs_gradient_x = np.abs(gradient_x)
    abs_gradient_y = np.abs(gradient_y)

    edge_x = _threshold_gradient(abs_gradient_x, threshold_ratio)
    edge_y = _threshold_gradient(abs_gradient_y, threshold_ratio)

    cleanup_kernel = np.ones((3, 3), dtype=np.uint8)
    combined = None
    if include_combined:
        magnitude = cv2.magnitude(gradient_x, gradient_y)
        combined = cv2.morphologyEx(
            _threshold_gradient(magnitude, threshold_ratio), cv2.MORPH_CLOSE, cleanup_kernel
        )
    return (
        cv2.morphologyEx(edge_x, cv2.MORPH_CLOSE, cleanup_kernel),
        cv2.morphologyEx(edge_y, cv2.MORPH_CLOSE, cleanup_kernel),
        combined,
    )


def thicken_edge_for_display(edge_mask: np.ndarray, thickness: int) -> np.ndarray:
    """Thicken saved edge images for readability without changing measurement."""
    if thickness <= 1:
        return edge_mask
    kernel = np.ones((thickness, thickness), dtype=np.uint8)
    return cv2.dilate(edge_mask, kernel, iterations=1)


def _threshold_gradient(gradient: np.ndarray, threshold_ratio: float) -> np.ndarray:
    max_gradient = float(gradient.max())
    if max_gradient == 0:
        return np.zeros(gradient.shape, dtype=np.uint8)
    return np.where(gradient >= max_gradient * threshold_ratio, 255, 0).astype(np.uint8)
