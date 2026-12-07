"""Canonical geometry for version-1 QR codes in the photographed crops."""

import cv2
import numpy as np


MODULES = 21
BORDER = 4
GRID = MODULES + 2 * BORDER


def read_with_corners(detector, image):
    try:
        payload, corners, _ = detector.detectAndDecode(image)
    except (cv2.error, UnicodeDecodeError):
        payload, corners = "", None
    if corners is None:
        try:
            found, points = detector.detect(image)
            if found:
                corners = points
        except cv2.error:
            pass
    if corners is None:
        return payload, None
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or not cv2.isContourConvex(points) or cv2.contourArea(points) < 1):
        return payload, None
    # The photographs of the printed sheet are already upright.
    if cv2.contourArea(points, oriented=True) < 0:
        points = points[::-1]
    return payload, np.roll(points, -int(points.sum(axis=1).argmin()), axis=0)


def normalize_qr(image, points, resolution, interpolation=cv2.INTER_LINEAR):
    box = resolution // GRID
    origin = (resolution - GRID * box) // 2
    lo = origin + BORDER * box - 0.5
    hi = lo + MODULES * box
    target = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    matrix = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(
        image, matrix, (resolution, resolution), flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
