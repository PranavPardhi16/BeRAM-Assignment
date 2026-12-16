import os, time, math, sqlite3, uuid
import cv2, numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ultralytics import YOLO

model = YOLO(os.getenv("MODEL", "best.pt"))
IMGSZ, CONF = int(os.getenv("IMGSZ", 416)), float(os.getenv("CONF", 0.4))
DEDUP_M = float(os.getenv("DEDUP_M", 8))
os.makedirs("photos", exist_ok=True)
db = sqlite3.connect("reports.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY, type TEXT, severity TEXT, confidence REAL, lat REAL, lon REAL, ts REAL, photo TEXT)")
seen = {}   # (client, type) -> time last seen
app = FastAPI()

def severity(frac):   # share of the frame covered by the mask
    return "minor" if frac < 0.02 else "moderate" if frac < 0.08 else "severe"

def metres(a, b, c, d):
    x = math.radians(d - b) * math.cos(math.radians((a + c) / 2))
    return 6371000 * math.hypot(x, math.radians(c - a))

# async on purpose: requests run one at a time, so no race on the model or dedup
@app.post("/predict")
async def predict(image: UploadFile = File(...), lat: float | None = Form(None),
                  lon: float | None = Form(None), live: bool = Form(False), client: str = Form("")):
    img = cv2.imdecode(np.frombuffer(await image.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "Not a readable image")
    r = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    dets = []
    if r.masks is not None:
        for poly, polyn, box in zip(r.masks.xy, r.masks.xyn, r.boxes):
            if len(poly) < 3: continue
            frac = cv2.contourArea(poly.astype(np.float32)) / (img.shape[0] * img.shape[1])
            dets.append(dict(type=model.names[int(box.cls)], confidence=round(float(box.conf), 3),
                             severity=severity(frac), polygon=polyn.round(4).tolist(), area=round(frac, 4)))
    new = []
    if live and lat is not None and lon is not None:
        now = time.time()
        for kind in {d["type"] for d in dets}:
            last = seen.get((client, kind), 0); seen[(client, kind)] = now
            if now - last > 2: continue          # need two sightings within 2 s (cuts flicker)
            near = any(metres(lat, lon, a, b) < DEDUP_M for a, b in
                       db.execute("SELECT lat,lon FROM reports WHERE type=?", (kind,)))
            if near: continue                    # already reported at this spot
            d = max((x for x in dets if x["type"] == kind), key=lambda x: x["area"])
            photo = f"{uuid.uuid4().hex}.jpg"
            cv2.imwrite(f"photos/{photo}", r.plot())
            db.execute("INSERT INTO reports(type,severity,confidence,lat,lon,ts,photo) VALUES(?,?,?,?,?,?,?)",
                       (kind, d["severity"], d["confidence"], lat, lon, now, photo))
            db.commit(); new.append(kind)
    return {"detections": dets, "reported": new, "latitude": lat, "longitude": lon}

@app.get("/reports")
async def reports():
    cur = db.execute("SELECT * FROM reports ORDER BY id")
    return [dict(zip([c[0] for c in cur.description], row)) for row in cur]

@app.get("/phone")
def phone(): return FileResponse("static/phone.html")

app.mount("/photos", StaticFiles(directory="photos"))
app.mount("/", StaticFiles(directory="static", html=True))
