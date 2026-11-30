"""The experiments behind the results table. Each one changes ONE thing, so the effect is measurable.

    E1 baseline   pretrained YOLO11n-seg, no augmentation, all training images
    E2 augmented  same + standard augmentation (mosaic, flips, colour, scale)
    E3 half-data  E2 settings with half the training images (how much does data size matter?)
"""
NO_AUG = {"mosaic": 0.0, "fliplr": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "scale": 0.0,
          "translate": 0.0, "erasing": 0.0, "auto_augment": None}
AUG = {"mosaic": 1.0, "fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.5, "hsv_v": 0.4, "scale": 0.5,
       "translate": 0.1, "degrees": 5.0}

COMMON = {"model": "yolo11n-seg.pt", "epochs": 60, "imgsz": 512, "batch": 8, "patience": 25, "seed": 42,
          "deterministic": True, "workers": 0, "device": "cpu", "close_mosaic": 10, "plots": True}

EXPERIMENTS = {
    "E1_baseline": {"train_fraction": 1.0, "hyp": NO_AUG},
    "E2_augmented": {"train_fraction": 1.0, "hyp": AUG},
    "E3_half_data": {"train_fraction": 0.5, "hyp": AUG},
}
