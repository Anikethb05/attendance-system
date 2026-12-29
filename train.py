import argparse
from ultralytics import YOLO

def train(data_yaml, base_model="yolov8m.pt", epochs=50, imgsz=640, batch=16, device=0):
    model = YOLO(base_model)
    results = model.train(
        data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=device,
        project="runs/train", name="attendance",
        optimizer="AdamW", lr0=0.001, weight_decay=0.0005,
        warmup_epochs=3, patience=20, save=True,
    )
    import pathlib
    best = pathlib.Path("runs/train/attendance/weights/best.pt")
    print(f"\nBest weights: {best}")
    return str(best)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",   required=True)
    ap.add_argument("--model",  default="yolov8m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch",  type=int, default=16)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    train(args.data, args.model, args.epochs, 640, args.batch, args.device)
