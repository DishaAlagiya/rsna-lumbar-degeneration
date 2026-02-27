rsna-lumbar-degeneration/
│
├── data/
│   ├── raw/                         # Original Kaggle DICOM (never modify)
│   ├── interim/                     # Temporary preprocessing outputs
│   ├── processed/                   # Model-ready arrays (if cached)
│   └── external/                    # Extra files (if ever used)
│
├── notebooks/                       # EDA / Kaggle exploration only
│
├── src/
│   │
│   ├── preprocessing/
│   │   ├── dicom_loader.py
│   │   ├── series_grouper.py
│   │   ├── slice_sorter.py
│   │   ├── intensity_normalization.py
│   │   ├── geometry_transforms.py
│   │   ├── slice_sampling.py
│   │   ├── roi.py
│   │   ├── visualization.py
│   │   └── preprocessing_pipeline.py
│   │
│   ├── datasets/
│   │   ├── rsna_slice_dataset.py        # 2D baseline
│   │   ├── rsna_2p5d_dataset.py         # 2.5D
│   │   ├── rsna_3d_dataset.py           # 3D
│   │   └── study_aggregator.py
│   │
│   ├── models/
│   │   ├── baseline_2d_cnn.py
│   │   ├── cnn_2p5d.py
│   │   ├── cnn_3d.py
│   │   └── model_factory.py
│   │
│   ├── losses/
│   │   ├── weighted_ce.py
│   │   └── focal_loss.py
│   │
│   ├── training/
│   │   ├── engine.py
│   │   ├── trainer.py
│   │   └── callbacks.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── competition_metric.py
│   │   └── validation.py
│   │
│   ├── inference/
│   │   ├── predict.py
│   │   └── submission.py
│   │
│   ├── configs/
│   │   ├── base_config.py
│   │   ├── preprocessing_config.py
│   │   ├── model_config.py
│   │   └── training_config.py
│   │
│   └── utils/
│       ├── io_utils.py
│       ├── logging_utils.py
│       ├── seed.py
│       └── path_utils.py
│
├── experiments/
│   ├── exp_001_baseline_2d/
│   ├── exp_002_2p5d/
│   └── exp_003_3d/
│
├── outputs/
│   ├── logs/
│   ├── checkpoints/
│   ├── predictions/
│   └── figures/
│
├── Pipeline.md
├── README.md
├── requirements.txt
└── main.py

KAGGLE SETUP TIP:
cfg = SliceDatasetConfig(
    data_root=Path("/kaggle/input/rsna-2024-lumbar-spine-degenerative-classification"),
    splits_path=Path("/kaggle/working/splits.json"),  # copy your splits.json here
    split="train",
    target_size=(256, 256),
    normalize="percentile",
    cache_mode="disk",
    cache_dir=Path("/kaggle/working/volumes_cache"),
)


How to use losses/ multiweight_ce:
from src.losses.multi_target_ce import multi_target_ce_loss

loss = multi_target_ce_loss(outputs, targets, class_weights)