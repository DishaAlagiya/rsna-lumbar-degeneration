"""
RSNA Lumbar Spine - Preprocessing Pipeline
Phase 1: Series-Level Volume Builder

Orchestrates:
1. DICOM loading
2. Slice sorting
3. Spacing validation
4. Volume stacking


"""

from pathlib import Path
from typing import Tuple, List
import numpy as np

from .dicom_loader import load_dicom_safe
from .slice_sorter import sort_slices, validate_slice_spacing


def build_volume_from_series(
    series_path: Path
) -> Tuple[np.ndarray, List[dict]]:
    """
    Build a 3D volume from a single DICOM series folder.

    Parameters
    ----------
    series_path : Path
        Path to series folder containing .dcm files

    Returns
    -------
    volume : np.ndarray
        3D array with shape (num_slices, H, W)
    metadata_list : List[dict]
        Sorted metadata corresponding to each slice

    Raises
    ------
    ValueError
        If no valid slices are found
    """

    dicom_files = sorted(series_path.glob("*.dcm"))

    loaded_slices = []

    for dcm_path in dicom_files:
        img, meta = load_dicom_safe(dcm_path)
        if img is not None:
            loaded_slices.append((img, meta))

    if len(loaded_slices) == 0:
        raise ValueError(f"No valid DICOM slices found in {series_path}")

    # Sort slices
    sorted_slices = sort_slices(loaded_slices)

    # Validate spacing (does not crash pipeline)
    _ = validate_slice_spacing(sorted_slices)

    # Stack into 3D volume
    volume = np.stack([img for img, _ in sorted_slices], axis=0)

    metadata_list = [meta for _, meta in sorted_slices]

    return volume, metadata_list

