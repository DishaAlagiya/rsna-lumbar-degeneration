"""Load DICOM file
Extract pixel array
Extract essential metadata
Apply rescale slope/intercept correctly"""
"""
RSNA Lumbar Spine - DICOM Loader
Phase 1: Preprocessing Backbone

Safely loads DICOM files and extracts essential metadata.
"""

from pathlib import Path
import numpy as np
import pydicom


def load_dicom(dicom_path: str):
    """
    Load a single DICOM file safely.

    Parameters
    ----------
    dicom_path : str
        Path to the DICOM file.

    Returns
    -------
    pixel_array : np.ndarray (float32)
        Image data after applying RescaleSlope and RescaleIntercept.
    metadata : dict
        Essential metadata required for sorting and geometry handling.

    Raises
    ------
    FileNotFoundError
        If DICOM file doesn't exist.
    ValueError
        If DICOM cannot be read or pixel data is missing.
    """

    dicom_path = Path(dicom_path)

    if not dicom_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {dicom_path}")

    # -----------------------------
    # Read DICOM (strict by default)
    # -----------------------------
    try:
        ds = pydicom.dcmread(str(dicom_path))
    except Exception as e:
        raise ValueError(f"Failed to read DICOM file {dicom_path}: {e}")

    # -----------------------------
    # Validate Pixel Data
    # -----------------------------
    if "PixelData" not in ds:
        raise ValueError(f"No PixelData found in DICOM file: {dicom_path}")

    try:
        pixel_array = ds.pixel_array.astype(np.float32)
    except Exception as e:
        raise ValueError(f"Failed to extract pixel data from {dicom_path}: {e}")

    # -----------------------------
    # Apply Rescale Slope & Intercept
    # -----------------------------
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    pixel_array = pixel_array * slope + intercept

    # -----------------------------
    # Extract Essential Metadata
    # -----------------------------
    metadata = {
        # Sorting
        "InstanceNumber": getattr(ds, "InstanceNumber", None),
        "ImagePositionPatient": getattr(ds, "ImagePositionPatient", None),
        "SliceLocation": getattr(ds, "SliceLocation", None),

        # Geometry
        "PixelSpacing": getattr(ds, "PixelSpacing", None),
        "SliceThickness": getattr(ds, "SliceThickness", None),
        "ImageOrientationPatient": getattr(ds, "ImageOrientationPatient", None),

        # Series / Study Identification
        "SeriesInstanceUID": getattr(ds, "SeriesInstanceUID", None),
        "SeriesDescription": getattr(ds, "SeriesDescription", None),
        "StudyInstanceUID": getattr(ds, "StudyInstanceUID", None),
        "SeriesNumber": getattr(ds, "SeriesNumber", None),

        # Image Dimensions
        "Rows": int(ds.Rows) if hasattr(ds, "Rows") else None,
        "Columns": int(ds.Columns) if hasattr(ds, "Columns") else None,

        # Debug
        "Filename": dicom_path.name,
    }

    return pixel_array, metadata


def load_dicom_safe(dicom_path: str):
    """
    Safe wrapper around load_dicom.
    Returns (None, None) instead of raising exception.
    Useful for batch loading where some files may be corrupted.
    """

    try:
        return load_dicom(dicom_path)
    except Exception as e:
        print(f"[WARNING] Failed to load {dicom_path}: {e}")
        return None, None


def get_series_info(dicom_path: str):
    """
    Extract series-level metadata without loading pixel data.
    Used for fast grouping and filtering.

    Parameters
    ----------
    dicom_path : str

    Returns
    -------
    info : dict
    """

    dicom_path = Path(dicom_path)

    if not dicom_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {dicom_path}")

    ds = pydicom.dcmread(str(dicom_path), stop_before_pixels=True)

    return {
        "SeriesInstanceUID": getattr(ds, "SeriesInstanceUID", None),
        "SeriesDescription": getattr(ds, "SeriesDescription", None),
        "StudyInstanceUID": getattr(ds, "StudyInstanceUID", None),
        "SeriesNumber": getattr(ds, "SeriesNumber", None),
    }