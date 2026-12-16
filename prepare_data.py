"""Build data/{images,labels}/{train,val,test}. Class 0 = pothole, 1 = crack."""
import json, random, shutil, glob, zipfile, urllib.request
from pathlib import Path
import cv2, numpy as np

RAW, OUT = Path("raw"), Path("data")
HF = "https://huggingface.co/datasets/keremberke/pothole-segmentation/resolve/main/data/"
DC = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"

def fetch(url, dest):
    dest.mkdir(parents=True, exist_ok=True)
    z = dest / url.split("/")[-1]
    urllib.request.urlretrieve(url, z)
    zipfile.ZipFile(z).extractall(dest)

def potholes():
    items = []
    for s in ["train", "valid", "test"]:
        d = RAW / "pothole" / s
        fetch(HF + s + ".zip", d)
        c = json.loads((d / "_annotations.coco.json").read_text())
        anns = {}
        for a in c["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in c["images"]:
            w, h, lines = im["width"], im["height"], []
            for a in anns.get(im["id"], []):
                if not isinstance(a["segmentation"], list): continue
                for p in a["segmentation"]:
                    if len(p) >= 6:
                        xy = np.clip(np.array(p, float).reshape(-1, 2) / [w, h], 0, 1)
                        lines.append("0 " + " ".join(f"{v:.6f}" for v in xy.ravel()))
            # Roboflow copies of one photo share the text before ".rf." -> same split
            items.append((d / im["file_name"], lines, "p_" + im["file_name"].split(".rf.")[0]))
    return items

def roboflow():
    items = []
    for img in sorted(Path("raw_rf").glob("*/images/*.jpg")):
        lab = img.parent.parent / "labels" / (img.stem + ".txt")
        rows = [r.split() for r in lab.read_text().splitlines()] if lab.exists() else []
        lines = ["0 " + " ".join(r[1:]) for r in rows if len(r) >= 7]
        if rows and not lines: continue
        items.append((img, lines, "p_" + img.name.split(".rf.")[0]))
    return items

def cracks():
    d = RAW / "crack"
    fetch(DC, d)
    items = []
    for img in sorted(glob.glob(str(d / "**/*_img/*.jpg"), recursive=True)):
        img = Path(img)
        mp = img.parent.parent / img.parent.name.replace("_img", "_lab") / (img.stem + ".png")
        m = cv2.imread(str(mp), 0)
        if m is None: continue
        h, w = m.shape
        m = cv2.dilate((m > 127).astype(np.uint8), np.ones((3, 3), np.uint8))  # thicken thin cracks
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = ["1 " + " ".join(f"{v:.6f}" for v in (c.reshape(-1, 2) / [w, h]).ravel())
                 for c in cs if cv2.contourArea(c) > 30 and len(c) >= 3]
        items.append((img, lines, "c_" + img.stem))
    return items

def motion_blur(img):
    k = random.choice([5, 7, 9])
    kern = np.zeros((k, k), np.float32); kern[k // 2] = 1 / k
    R = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), random.uniform(0, 180), 1)
    kern = cv2.warpAffine(kern, R, (k, k))
    return cv2.filter2D(img, -1, kern / kern.sum())

random.seed(42)
shutil.rmtree(OUT, ignore_errors=True)
for source in (potholes() + roboflow(), cracks()):          # split each source separately: 70/20/10
    groups = {}
    for it in source: groups.setdefault(it[2], []).append(it)
    keys = sorted(groups); random.shuffle(keys)
    a, b = int(.7 * len(keys)), int(.9 * len(keys))
    for split, ks in (("train", keys[:a]), ("val", keys[a:b]), ("test", keys[b:])):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for k in ks:
            for path, lines, _ in groups[k]:
                name = f"{k[:60]}_{n}"; n += 1
                img = cv2.imread(str(path))
                variants = [(name, img)]
                if split == "train" and random.random() < .25:   # train only
                    variants.append((name + "_blur", motion_blur(img)))
                for nm, im in variants:
                    cv2.imwrite(str(OUT / "images" / split / f"{nm}.jpg"), im)
                    (OUT / "labels" / split / f"{nm}.txt").write_text("\n".join(lines))
        print(split, n)
Path("data.yaml").write_text(f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [pothole, crack]\n")
