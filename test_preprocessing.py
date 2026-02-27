from pathlib import Path

from src.preprocessing.dicom_loader import load_dicom_safe
from src.preprocessing.series_grouper import get_series_folders
from src.preprocessing.slice_sorter import sort_slices, validate_slice_spacing
from src.preprocessing.preprocessing_pipeline import build_volume_from_series

# ---- CHANGE THIS ----
STUDY_PATH = Path("data/raw/train_images/4003253")  # use one real study folder


# 1️⃣ Test series grouping
print("Testing Series Grouper...")
series_folders = get_series_folders(STUDY_PATH)
print(f"Found {len(series_folders)} series")

for s in series_folders:
    print(" -", s.name)


# 2️⃣ Test DICOM loading on first slice
print("\nTesting DICOM Loader...")

if series_folders:
    first_series = series_folders[0]
    dicoms = sorted(first_series.glob("*.dcm"))

    if dicoms:
        img, meta = load_dicom_safe(dicoms[0])
        print("Loaded image shape:", None if img is None else img.shape)
        print("Metadata keys:", None if meta is None else meta.keys())
    else:
        print("No DICOM files found in first series.")


# 3️⃣ Test Full Series Loading + Sorting
print("\nTesting Full Series Loading & Sorting...")

if series_folders:
    first_series = series_folders[0]
    dicoms = sorted(first_series.glob("*.dcm"))

    loaded_slices = []

    for dcm in dicoms:
        img, meta = load_dicom_safe(dcm)
        if img is not None:
            loaded_slices.append((img, meta))

    print(f"Total slices loaded: {len(loaded_slices)}")

    if len(loaded_slices) > 0:
        sorted_slices = sort_slices(loaded_slices)
        print("Sorting completed.")

        first_meta = sorted_slices[0][1]
        last_meta = sorted_slices[-1][1]

        print("\nFirst slice:")
        print("  ImagePositionPatient:", first_meta.get("ImagePositionPatient"))
        print("  SliceLocation:", first_meta.get("SliceLocation"))
        print("  InstanceNumber:", first_meta.get("InstanceNumber"))

        print("\nLast slice:")
        print("  ImagePositionPatient:", last_meta.get("ImagePositionPatient"))
        print("  SliceLocation:", last_meta.get("SliceLocation"))
        print("  InstanceNumber:", last_meta.get("InstanceNumber"))

        # Validate spacing
        spacing_valid = validate_slice_spacing(sorted_slices)
        print(f"\nSpacing validation result: {spacing_valid}")
        
print("\nTesting Volume Building...")

if series_folders:
    first_series = series_folders[0]
    volume, metadata = build_volume_from_series(first_series)

    print("Volume shape:", volume.shape)
    print("Metadata entries:", len(metadata))