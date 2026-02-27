"""
RSNA Lumbar Spine - Series Grouper
Phase 1: Preprocessing Backbone

Handles grouping of DICOM series within a study.
For RSNA 2024, each study folder contains multiple series subfolders.
"""

from pathlib import Path
from typing import List


def get_series_folders(study_path: str) -> List[Path]:
    """
    Given a study directory, return all valid series subfolders.

    Parameters
    ----------
    study_path : str
        Path to study folder (contains series folders).

    Returns
    -------
    series_paths : List[Path]
        List of series folder paths containing DICOM files.

    Raises
    ------
    FileNotFoundError
        If study folder does not exist.
    ValueError
        If no valid series folders are found.
    """

    study_path = Path(study_path)

    if not study_path.exists():
        raise FileNotFoundError(f"Study path not found: {study_path}")

    if not study_path.is_dir():
        raise ValueError(f"Study path is not a directory: {study_path}")

    series_paths = []

    for item in study_path.iterdir():
        if item.is_dir():
            # Ensure folder contains at least one DICOM file
            dcm_files = list(item.glob("*.dcm"))
            if len(dcm_files) > 0:
                series_paths.append(item)

    if len(series_paths) == 0:
        raise ValueError(f"No valid series folders found in study: {study_path}")

    return sorted(series_paths)