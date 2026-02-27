"""
RSNA Lumbar Spine - Slice Sorter
Phase 1: Preprocessing Backbone

Sorts DICOM slices correctly within a series.

Sorting priority:
1. ImagePositionPatient (z-axis)
2. SliceLocation
3. InstanceNumber
4. Filename (last fallback)
"""

from typing import List, Tuple
import numpy as np


MIN_VALID_RATIO = 0.7  # 70% threshold for trusting a metadata field


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def sort_slices(
    slices: List[Tuple[np.ndarray, dict]]
) -> List[Tuple[np.ndarray, dict]]:
    """
    Sort loaded DICOM slices in anatomically correct order.

    Parameters
    ----------
    slices : List of tuples
        Each element is (pixel_array, metadata)

    Returns
    -------
    sorted_slices : List of tuples
        Sorted list of (pixel_array, metadata)

    Raises
    ------
    ValueError
        If input list is empty
    """

    if len(slices) == 0:
        raise ValueError("No slices provided for sorting.")

    if len(slices) == 1:
        return slices

    total = len(slices)

    # ----------------------------------------
    # Priority 1: ImagePositionPatient (Z-axis)
    # ----------------------------------------
    z_positions = []
    for _, meta in slices:
        ipp = meta.get("ImagePositionPatient")
        if ipp and len(ipp) >= 3:
            z_positions.append(_safe_float(ipp[2]))
        else:
            z_positions.append(None)

    valid_z = [z for z in z_positions if z is not None]

    if len(valid_z) / total >= MIN_VALID_RATIO:
        return sorted(
            slices,
            key=lambda x: _safe_float(
                x[1].get("ImagePositionPatient", [None, None, None])[2]
            )
            if x[1].get("ImagePositionPatient") and
               len(x[1]["ImagePositionPatient"]) >= 3
            else float("inf")
        )

    # ----------------------------------------
    # Priority 2: SliceLocation
    # ----------------------------------------
    slice_locations = [
        _safe_float(meta.get("SliceLocation"))
        for _, meta in slices
    ]

    valid_sl = [sl for sl in slice_locations if sl is not None]

    if len(valid_sl) / total >= MIN_VALID_RATIO:
        return sorted(
            slices,
            key=lambda x: _safe_float(x[1].get("SliceLocation"))
            if _safe_float(x[1].get("SliceLocation")) is not None
            else float("inf")
        )

    # ----------------------------------------
    # Priority 3: InstanceNumber
    # ----------------------------------------
    instance_numbers = [
        _safe_int(meta.get("InstanceNumber"))
        for _, meta in slices
    ]

    valid_inst = [num for num in instance_numbers if num is not None]

    if len(valid_inst) / total >= MIN_VALID_RATIO:
        return sorted(
            slices,
            key=lambda x: _safe_int(x[1].get("InstanceNumber"))
            if _safe_int(x[1].get("InstanceNumber")) is not None
            else float("inf")
        )

    # ----------------------------------------
    # Priority 4: Filename (last resort)
    # ----------------------------------------
    return sorted(
        slices,
        key=lambda x: x[1].get("Filename", "")
    )


def validate_slice_spacing(
    slices: List[Tuple[np.ndarray, dict]]
) -> bool:
    """
    Validate that slices are evenly spaced.

    Returns
    -------
    bool
        True if spacing appears consistent, False otherwise.
    """

    if len(slices) < 3:
        return True

    positions = []

    for _, meta in slices:
        ipp = meta.get("ImagePositionPatient")
        if ipp and len(ipp) >= 3:
            z = _safe_float(ipp[2])
            if z is not None:
                positions.append(z)
                continue

        sl = _safe_float(meta.get("SliceLocation"))
        if sl is not None:
            positions.append(sl)

    if len(positions) < len(slices) * MIN_VALID_RATIO:
        return False

    spacings = [
        abs(positions[i + 1] - positions[i])
        for i in range(len(positions) - 1)
    ]

    if not spacings:
        return True

    avg_spacing = np.mean(spacings)
    if avg_spacing == 0:
        return False

    max_variance = 0.1 * avg_spacing  # allow 10% variation

    inconsistent = [
        s for s in spacings
        if abs(s - avg_spacing) > max_variance
    ]

    return len(inconsistent) == 0