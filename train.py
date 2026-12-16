"""Run on a Colab/Kaggle GPU after prepare_data.py."""
import shutil
from ultralytics import YOLO

r = YOLO("yolov8s-seg.pt").train(data="data.yaml", epochs=80, patience=20, imgsz=640, batch=16,
    seed=42, fliplr=0.5, mosaic=1.0, close_mosaic=10, hsv_v=0.4, hsv_s=0.5, scale=0.5, degrees=5)
best = f"{r.save_dir}/weights/best.pt"
m = YOLO(best).val(data="data.yaml", split="test")
for i, c in enumerate(m.seg.ap_class_index):
    print(f"TEST {m.names[int(c)]}: mask mAP50={m.seg.ap50[i]:.3f} mAP50-95={m.seg.ap[i]:.3f}")
shutil.copy(best, "best.pt")
for f in ["results.png", "confusion_matrix.png"]: shutil.copy(f"{r.save_dir}/{f}", f)
shutil.copy(f"{m.save_dir}/val_batch0_pred.jpg", "val_predictions.jpg")   # these are TEST images
