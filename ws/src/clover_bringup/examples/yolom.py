import random
import shutil
import zipfile
from pathlib import Path

import yaml
from ultralytics import YOLO

DATASET_SOURCE = "roboflow"

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ZIP_PATH = BASE_DIR / "data.zip"

BASE_MODEL = "yolo26s.pt"
EPOCHS = 60
IMGSZ = 320

OUTPUT_DIR = BASE_DIR / "output"
RUNS_DIR = BASE_DIR / "runs" / "detect"


def prepare_roboflow_dataset() -> Path:
    #вставь_сюда
                                

    dataset_dir = Path(dataset.location).resolve()
    yaml_path = dataset_dir / "data.yaml"

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_img_dir = dataset_dir / "train" / "images"
    valid_img_dir = dataset_dir / "valid" / "images"

    if not valid_img_dir.exists() or not any(valid_img_dir.iterdir()):
        valid_img_dir = train_img_dir

    cfg["path"] = str(dataset_dir)
    cfg["train"] = str(train_img_dir)
    cfg["val"] = str(valid_img_dir)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, sort_keys=False, allow_unicode=True)

    names = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else cfg["names"]
    print(f"CLASS_NAMES = {names}")
    return yaml_path


def prepare_zip_dataset(zip_path: Path) -> Path:
    if not zip_path.exists():
        raise FileNotFoundError(str(zip_path))

    raw_dir = BASE_DIR / "dataset_raw"
    dataset_dir = BASE_DIR / "dataset_zip"

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(dataset_dir, ignore_errors=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    classes_files = list(raw_dir.rglob("classes.txt"))
    if not classes_files:
        raise FileNotFoundError("classes.txt")

    src_root = classes_files[0].parent
    src_images_dir = src_root / "images"
    src_labels_dir = src_root / "labels"

    with open(classes_files[0], "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = [
        p for p in src_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in img_exts
    ]

    if not all_images:
        raise RuntimeError("images")

    random.seed(42)
    random.shuffle(all_images)

    val_count = max(1, int(len(all_images) * 0.2)) if len(all_images) >= 5 else 0
    val_images = all_images[:val_count]
    train_images = all_images[val_count:]

    for split, img_list in [("train", train_images), ("val", val_images)]:
        img_out = dataset_dir / split / "images"
        lbl_out = dataset_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in img_list:
            shutil.copy2(img_path, img_out / img_path.name)
            lbl_path = src_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_out / lbl_path.name)

    train_img_dir = (dataset_dir / "train" / "images").resolve()
    val_img_dir = (dataset_dir / "val" / "images").resolve() if val_images else train_img_dir

    yaml_path = dataset_dir / "data.yaml"
    cfg = {
        "path": str(dataset_dir.resolve()),
        "train": str(train_img_dir),
        "val": str(val_img_dir),
        "names": {i: name for i, name in enumerate(class_names)},
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, sort_keys=False, allow_unicode=True)

    print(f"CLASS_NAMES = {class_names}")
    return yaml_path


def train_and_export(yaml_path: Path) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(BASE_MODEL)
    model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        project=str(RUNS_DIR),
        name="train",
        exist_ok=True,
    )

    best_pt_path = Path(model.trainer.best)
    out_pt = OUTPUT_DIR / "my_model.pt"
    shutil.copy2(best_pt_path, out_pt)
    print(out_pt)

    best_model = YOLO(str(best_pt_path))
    try:
        exported_file = best_model.export(format="litert", imgsz=IMGSZ)
    except Exception:
        exported_file = best_model.export(format="tflite", imgsz=IMGSZ)

    if exported_file and Path(str(exported_file)).is_file() and str(exported_file).endswith(".tflite"):
        tflite_src = Path(str(exported_file))
    else:
        save_dir = Path(model.trainer.save_dir)
        found = list(save_dir.rglob("*.tflite"))
        if not found:
            raise FileNotFoundError("*.tflite")
        tflite_src = found[0]

    out_tflite = OUTPUT_DIR / "my_model.tflite"
    shutil.copy2(tflite_src, out_tflite)
    print(out_tflite)


def main() -> None:
    if DATASET_SOURCE == "roboflow":
        yaml_path = prepare_roboflow_dataset()
    elif DATASET_SOURCE == "zip":
        yaml_path = prepare_zip_dataset(ZIP_PATH)
    else:
        raise ValueError(DATASET_SOURCE)

    train_and_export(yaml_path)


if __name__ == "__main__":
    main()
