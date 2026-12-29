import shutil
from pathlib import Path
import fiftyone as fo
import fiftyone.zoo as foz
import yaml

DATA_DIR      = Path("data")
TRAIN_SAMPLES = 5000
VAL_SAMPLES   = 500

def download_and_export(split, max_samples):
    print(f"\nDownloading COCO 2017 {split} — {max_samples} person images …")
    ds = foz.load_zoo_dataset("coco-2017", split=split, classes=["person"],
                               label_types=["detections"], max_samples=max_samples,
                               only_matching=True)
    out_img = DATA_DIR / "images" / split
    out_lbl = DATA_DIR / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    tmp = DATA_DIR / f"_tmp_{split}"
    ds.export(export_dir=str(tmp), dataset_type=fo.types.YOLOv5Dataset,
              label_field="ground_truth", classes=["person"], overwrite=True)

    for f in (tmp/"images").glob("*"): shutil.move(str(f), out_img/f.name)
    for f in (tmp/"labels").glob("*"): shutil.move(str(f), out_lbl/f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  {split}: {len(list(out_img.glob('*')))} images")

if __name__ == "__main__":
    download_and_export("train",      TRAIN_SAMPLES)
    download_and_export("validation", VAL_SAMPLES)

    cfg = {"path": str(DATA_DIR.resolve()), "train": "images/train",
           "val": "images/val", "nc": 1, "names": {0: "person"}}
    with open(DATA_DIR/"dataset.yaml","w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    print(f"\n✓ Dataset ready at {DATA_DIR.resolve()}")
    print(f"  Run: python train.py --data {DATA_DIR/'dataset.yaml'}")
