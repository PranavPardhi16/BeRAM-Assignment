import glob, random, cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

m = YOLO("best.pt")
v = m.val(data="data.yaml", split="val", plots=True)
cm = v.confusion_matrix.matrix.astype(int)
names = ["pothole", "crack", "background"]
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(3), names); plt.yticks(range(3), names)
plt.xlabel("True"); plt.ylabel("Predicted"); plt.title("Confusion matrix (validation)")
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)

random.seed(42)
picks = [f for p in ("p_", "c_") for f in random.sample(sorted(glob.glob(f"data/images/test/{p}*.jpg")), 4)]
tiles = [cv2.resize(m.predict(f, conf=0.4, verbose=False)[0].plot(), (480, 480)) for f in picks]
cv2.imwrite("val_predictions.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
print("Done")
