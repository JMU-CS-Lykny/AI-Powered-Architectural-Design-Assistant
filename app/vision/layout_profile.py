"""Shared heuristics for floor-plan sheet layout (dual CAD vs single)."""

from __future__ import annotations

import cv2
import numpy as np


def find_dual_plan_split(gray: np.ndarray) -> int | None:
    """Return gutter x between two CAD sheets, or None for a single plan.

    Open living rooms often create a low-ink column; require both halves to
    look like dense line drawings (typical of side-by-side plan sheets).
    """
    h, w = gray.shape[:2]
    if w < h * 1.15:
        return None

    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    col = np.mean(ink > 0, axis=0)
    lo, hi = int(w * 0.35), int(w * 0.65)
    band = col[lo:hi]
    if band.size == 0:
        return None

    idx = int(np.argmin(band)) + lo
    if float(col[idx]) > 0.045:
        return None

    thr = 0.08
    left = idx
    while left > lo and float(col[left]) < thr:
        left -= 1
    right = idx
    while right < hi - 1 and float(col[right]) < thr:
        right += 1
    if right - left < max(10, int(w * 0.012)):
        return None

    margin = max(6, int(w * 0.01))
    left_ink = float(np.mean(col[: max(idx - margin, 1)]))
    right_ink = float(np.mean(col[min(idx + margin, w - 1) :]))
    # Dual CAD sheets are ink-heavy; furnished open plans are not.
    if left_ink < 0.14 or right_ink < 0.14:
        return None
    ratio = left_ink / max(right_ink, 1e-6)
    if ratio < 0.5 or ratio > 2.0:
        return None
    return idx


def looks_like_dual_sheets(gray: np.ndarray) -> bool:
    return find_dual_plan_split(gray) is not None
