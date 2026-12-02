"""
web_app.py  -  AgriDoctor AI
----------------------------
Upload a leaf photo -> disease prediction from YOUR trained model, plus
live weather (Open-Meteo), historical climate (NASA POWER), a disease
library, saved detection history and simple analytics.

Model files (made by train_dataset.py) are read from runs/model_run:
    model.onnx (if present) else best.pt
    class_names.json

Run:
    python -m uvicorn web_app:app --host 0.0.0.0 --port 8000
Open:
    http://localhost:8000
Phone on the same Wi-Fi:
    http://<your-pc-ip>:8000

Needs no new packages (uses sqlite3 + urllib from the standard library).
Optional: put a knowledge_base.json (made by make_knowledge_base.py) next to
this file, in the project root, or inside runs/model_run to show symptoms,
treatment, prevention in the result and library pages.
"""

import io
import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

MODEL_DIR = Path("runs/model_run")   # change if you used another --out-dir
UPLOAD_DIR = Path("uploads")         # saved photos (for history)
DB_PATH = Path("agridoctor.db")      # saved detections
MAX_UPLOAD_MB = 10
LOW_CONFIDENCE = 0.50

UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="AgriDoctor AI")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
model = {}   # filled when the server starts
kb = {}      # optional knowledge base, label (lowercase) -> info dict


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def split_label(label: str):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')"""
    parts = label.replace("___", "_").split("_")
    crop = parts[0].capitalize()
    rest = " ".join(parts[1:]).strip()
    return crop, rest


def pretty(label: str) -> str:
    crop, rest = split_label(label)
    return f"{crop} - {rest}" if rest else crop


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with db() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT NOT NULL,
                image TEXT,
                label TEXT NOT NULL,
                name TEXT NOT NULL,
                crop TEXT,
                confidence REAL NOT NULL,
                healthy INTEGER NOT NULL,
                low_confidence INTEGER NOT NULL,
                lat REAL,
                lon REAL,
                place TEXT
            )"""
        )


def load_kb():
    """Optional: read a knowledge base json if one exists."""
    candidates = []
    if os.environ.get("KB_PATH"):
        candidates.append(Path(os.environ["KB_PATH"]))
    candidates += [
        Path("knowledge_base.json"),
        Path(__file__).resolve().parent / "knowledge_base.json",
        MODEL_DIR / "knowledge_base.json",
        MODEL_DIR.parent / "knowledge_base.json",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Could not read {p}: {e}")
            continue
        if isinstance(data, dict) and "diseases" in data and isinstance(data["diseases"], (list, dict)):
            data = data["diseases"]
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    kb[str(k).lower()] = v
        elif isinstance(data, list):
            for v in data:
                if isinstance(v, dict):
                    key = v.get("label") or v.get("class") or v.get("key") or v.get("id") or v.get("name")
                    if key:
                        kb[str(key).lower()] = v
        print(f"Loaded knowledge base from {p} ({len(kb)} entries)")
        return
    print("No knowledge_base.json found (disease guidance will be hidden).")


def load_model():
    labels = json.loads((MODEL_DIR / "class_names.json").read_text(encoding="utf-8"))
    model["labels"] = labels
    model["size"] = 224
    model["mean"] = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    model["std"] = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    onnx_path = MODEL_DIR / "model.onnx"
    if onnx_path.is_file():
        import onnxruntime as ort
        model["session"] = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        model["input_name"] = model["session"].get_inputs()[0].name
        print(f"Loaded ONNX model with {len(labels)} classes")
    else:
        import timm
        import torch
        ckpt = torch.load(MODEL_DIR / "best.pt", map_location="cpu", weights_only=False)
        net = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(labels))
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        model["torch"] = torch
        model["net"] = net
        print(f"Loaded best.pt with {len(labels)} classes")


def run_model(img: Image.Image, top_k: int = 3):
    size = model["size"]
    arr = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    arr = (arr - model["mean"]) / model["std"]
    batch = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

    if "session" in model:
        logits = model["session"].run(None, {model["input_name"]: batch})[0][0]
    else:
        torch = model["torch"]
        with torch.no_grad():
            logits = model["net"](torch.from_numpy(batch))[0].numpy()

    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    best = np.argsort(probs)[::-1][:top_k]
    return [{"label": model["labels"][i], "name": pretty(model["labels"][i]),
             "confidence": float(probs[i])} for i in best]


# ----------------------------------------------------------------------------
# External data (Open-Meteo, NASA POWER) with a small in-memory cache
# ----------------------------------------------------------------------------
_cache = {}


class UpstreamError(Exception):
    pass


def fetch_json(url: str, ttl: int = 600):
    """Return (json, fetched_at_epoch). Raises UpstreamError on failure."""
    now = time.time()
    hit = _cache.get(url)
    if hit and now - hit[0] < ttl:
        return hit[1], hit[0]
    req = urllib.request.Request(url, headers={"User-Agent": "AgriDoctorAI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        raise UpstreamError(str(e))
    _cache[url] = (now, data)
    return data, now


def utc_from_epoch(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="seconds")


@app.get("/api/geocode")
def geocode(q: str = Query(..., min_length=2, max_length=80)):
    url = ("https://geocoding-api.open-meteo.com/v1/search?"
           + urllib.parse.urlencode({"name": q, "count": 6, "language": "en", "format": "json"}))
    try:
        data, _ = fetch_json(url, ttl=86400)
    except UpstreamError as e:
        return JSONResponse({"error": f"Place search is unavailable right now ({e})."}, status_code=502)
    out = []
    for r in data.get("results", []) or []:
        bits = [r.get("name"), r.get("admin1"), r.get("country")]
        out.append({"name": ", ".join(b for b in bits if b),
                    "lat": r.get("latitude"), "lon": r.get("longitude")})
    return {"results": out, "source": "Open-Meteo Geocoding"}


@app.get("/api/weather")
def weather(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    params = {
        "latitude": round(lat, 4), "longitude": round(lon, 4),
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,"
                   "cloud_cover,wind_speed_10m,wind_direction_10m",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability,"
                  "wind_speed_10m,soil_temperature_0cm,soil_moisture_0_to_1cm",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,uv_index_max,et0_fao_evapotranspiration,"
                 "wind_speed_10m_max,sunrise,sunset",
        "timezone": "auto",
        "forecast_days": 7,
    }
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    try:
        data, t = fetch_json(url, ttl=600)
    except UpstreamError as e:
        return JSONResponse({"error": f"Weather service is unavailable right now ({e})."}, status_code=502)
    return {"source": "Open-Meteo (open-meteo.com)", "fetched_at": utc_from_epoch(t),
            "kind": "live forecast", "data": data}


MONTH_DAYS = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


@app.get("/api/climate")
def climate(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
            years: int = Query(10, ge=3, le=30)):
    end = datetime.now(timezone.utc).year - 1
    start = end - years + 1
    params = {
        "parameters": "T2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN",
        "community": "AG", "latitude": round(lat, 4), "longitude": round(lon, 4),
        "start": start, "end": end, "format": "JSON",
    }
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point?" + urllib.parse.urlencode(params)
    try:
        data, t = fetch_json(url, ttl=86400)
        series = data["properties"]["parameter"]
    except (UpstreamError, KeyError, TypeError) as e:
        return JSONResponse({"error": f"Climate history is unavailable right now ({e})."}, status_code=502)

    def monthly_mean(name):
        buckets = [[] for _ in range(12)]
        for key, v in (series.get(name) or {}).items():
            try:
                m = int(key[4:])
            except ValueError:
                continue
            if 1 <= m <= 12 and isinstance(v, (int, float)) and v > -900:   # -999 = missing
                buckets[m - 1].append(v)
        return [round(sum(b) / len(b), 2) if b else None for b in buckets]

    temp = monthly_mean("T2M")
    rain_day = monthly_mean("PRECTOTCORR")
    solar = monthly_mean("ALLSKY_SFC_SW_DWN")
    rain_month = [round(v * MONTH_DAYS[i], 1) if v is not None else None for i, v in enumerate(rain_day)]
    annual_rain = round(sum(v for v in rain_month if v is not None), 0) if any(v is not None for v in rain_month) else None

    # per-year annual rainfall for the trend chart
    yearly = {}
    for key, v in (series.get("PRECTOTCORR") or {}).items():
        try:
            y, m = int(key[:4]), int(key[4:])
        except ValueError:
            continue
        if 1 <= m <= 12 and isinstance(v, (int, float)) and v > -900:
            yearly.setdefault(y, 0.0)
            yearly[y] += v * MONTH_DAYS[m - 1]
    rain_by_year = [{"year": y, "mm": round(v, 0)} for y, v in sorted(yearly.items())]

    return {
        "source": "NASA POWER (power.larc.nasa.gov), AG community, monthly",
        "kind": "historical climate (not a forecast)",
        "fetched_at": utc_from_epoch(t),
        "years": [start, end],
        "temp_c": temp, "rain_mm_month": rain_month, "solar_kwh_m2_day": solar,
        "annual_rain_mm": annual_rain, "rain_by_year": rain_by_year,
        "units": {"temp": "deg C (mean air temperature at 2 m)",
                  "rain": "mm per month (daily mean x days)",
                  "solar": "kWh/m2/day (all-sky surface shortwave)"},
    }

def make_farmer_advice(label: str, weather_data=None):
    """Create general crop-care advice from the predicted disease and weather."""
    text = label.lower().replace("_", " ").replace("___", " ")
    crop, disease = split_label(label)
    healthy = "healthy" in text

    if healthy:
        causes = ["No disease was identified by the model."]
        actions = [
            "Continue regular crop monitoring.",
            "Maintain balanced irrigation and nutrition.",
            "Inspect new leaves regularly for changes."
        ]
    elif any(x in text for x in ["late blight", "early blight", "leaf spot", "mildew", "rust", "fungal"]):
        causes = [
            "The predicted condition may be associated with fungal infection.",
            "Wet leaves and humid conditions can encourage some fungal diseases."
        ]
        actions = [
            "Remove severely affected leaves where practical.",
            "Avoid overhead irrigation and improve airflow around plants.",
            "Avoid working among wet plants.",
            "Confirm the diagnosis with a local agricultural expert before treatment."
        ]
    elif any(x in text for x in ["bacterial", "bacterial spot", "bacterial blight"]):
        causes = [
            "The predicted condition may be associated with bacterial infection.",
            "Splashing water and contaminated tools can spread some bacterial diseases."
        ]
        actions = [
            "Remove badly affected plant material where practical.",
            "Clean tools between plants.",
            "Avoid overhead watering.",
            "Seek local agricultural advice before applying any treatment."
        ]
    elif any(x in text for x in ["mosaic", "virus", "viral"]):
        causes = [
            "The predicted condition may be associated with a plant virus.",
            "Some plant viruses are spread by insect vectors or infected planting material."
        ]
        actions = [
            "Separate suspected infected plants where practical.",
            "Check plants for aphids, whiteflies and other insect vectors.",
            "Use healthy planting material.",
            "Ask a local agricultural expert to confirm the diagnosis."
        ]
    else:
        causes = [
            "The AI model has identified a possible plant health problem.",
            "A photograph alone cannot confirm the exact cause."
        ]
        actions = [
            "Inspect the whole plant, including the underside of leaves.",
            "Check watering, drainage and recent fertilizer use.",
            "Remove severely affected material where practical.",
            "Get confirmation from a local agricultural expert."
        ]

    weather_factors = []
    if isinstance(weather_data, dict):
        current = weather_data.get("current") or {}
        humidity = current.get("relative_humidity_2m")
        temperature = current.get("temperature_2m")
        rain = current.get("precipitation")
        wind = current.get("wind_speed_10m")

        if humidity is not None and humidity >= 80:
            weather_factors.append(
                f"High humidity ({humidity}%). This may favour some fungal diseases."
            )
        if temperature is not None and temperature >= 35:
            weather_factors.append(
                f"High temperature ({temperature} °C). Monitor plants for heat stress."
            )
        if rain is not None and rain >= 2:
            weather_factors.append(
                f"Current precipitation is {rain} mm. Check drainage and avoid unnecessary irrigation."
            )
        if wind is not None and wind >= 30:
            weather_factors.append(
                f"Wind speed is {wind} km/h. Avoid spraying in strong wind."
            )

    if not weather_factors:
        weather_factors.append("No significant weather warning was identified from the available current weather data.")

    return {
        "crop": crop,
        "disease": disease or "Healthy",
        "healthy": healthy,
        "causes": causes,
        "actions": actions,
        "weather_factors": weather_factors,
        "next_steps": [
            "Check several leaves and more than one plant.",
            "Compare symptoms with a trusted crop disease guide.",
            "Recheck the crop over the next 2–3 days.",
            "Confirm treatment and pesticide use with your local agriculture extension office."
        ],
        "sources": [
            {"name": "TNAU Agritech Portal", "url": "https://agritech.tnau.ac.in/"},
            {"name": "ICAR", "url": "https://icar.org.in/"}
        ]
    }
    


# ----------------------------------------------------------------------------
# Disease endpoints
# ----------------------------------------------------------------------------
@app.on_event("startup")
def startup():
    init_db()
    load_kb()
    try:
        load_model()
    except Exception as e:
        print(f"COULD NOT LOAD MODEL from {MODEL_DIR.resolve()}: {e}")


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  lat: Optional[float] = Form(None),
                  lon: Optional[float] = Form(None),
                  place: Optional[str] = Form(None)):
    if not model:
        return JSONResponse({"error": "Model is not loaded. Check the server window."}, status_code=500)
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"error": f"Photo is too big (max {MAX_UPLOAD_MB} MB)."}, status_code=400)
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return JSONResponse({"error": "This file is not a readable photo."}, status_code=400)

    results = run_model(img)
    top = results[0]
    healthy = "healthy" in top["label"].lower()
    low = top["confidence"] < LOW_CONFIDENCE

    # save the photo + a history row
    fname = f"{uuid.uuid4().hex}.jpg"
    try:
        small = img.convert("RGB")
        small.thumbnail((1280, 1280))
        small.save(UPLOAD_DIR / fname, "JPEG", quality=85)
    except Exception:
        fname = None
    rid = None
    try:
        with db() as con:
            cur = con.execute(
                "INSERT INTO detections (created,image,label,name,crop,confidence,healthy,low_confidence,lat,lon,place)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (now_iso(), fname, top["label"], top["name"], split_label(top["label"])[0],
                 top["confidence"], int(healthy), int(low), lat, lon, (place or "")[:120] or None))
            rid = cur.lastrowid
    except Exception as e:
        print(f"Could not save history: {e}")

    return {
        "id": rid,
        "image_url": f"/uploads/{fname}" if fname else None,
        "top": top,
        "others": results[1:],
        "healthy": healthy,
        "low_confidence": low,
    }


@app.get("/api/classes")
def classes():
    out = []
    for label in model.get("labels", []):
        crop, rest = split_label(label)
        out.append({"label": label, "crop": crop, "disease": rest or "-",
                    "healthy": "healthy" in label.lower(), "has_info": label.lower() in kb})
    return {"classes": out, "knowledge_base": bool(kb)}


@app.get("/api/info")
def info(label: str = Query(..., max_length=200)):
    entry = kb.get(label.lower())
    return {"found": entry is not None, "info": entry}

@app.get("/api/advice")
def farmer_advice(
    label: str = Query(..., max_length=200),
    lat: Optional[float] = Query(None, ge=-90, le=90),
    lon: Optional[float] = Query(None, ge=-180, le=180)
):
    wx = None

    if lat is not None and lon is not None:
        try:
            result = weather(lat, lon)
            if isinstance(result, dict) and "data" in result:
                wx = result["data"]
        except Exception as e:
            print("Could not load weather for advice:", e)

    return make_farmer_advice(label, wx)



@app.get("/api/history")
def history(limit: int = Query(60, ge=1, le=500)):
    with db() as con:
        rows = con.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"items": [{**dict(r), "image_url": f"/uploads/{r['image']}" if r["image"] else None} for r in rows]}


@app.delete("/api/history/{rid}")
def delete_history(rid: int):
    with db() as con:
        row = con.execute("SELECT image FROM detections WHERE id=?", (rid,)).fetchone()
        if not row:
            return JSONResponse({"error": "Not found."}, status_code=404)
        con.execute("DELETE FROM detections WHERE id=?", (rid,))
    if row["image"]:
        try:
            (UPLOAD_DIR / row["image"]).unlink()
        except OSError:
            pass
    return {"ok": True}


@app.get("/api/stats")
def stats():
    with db() as con:
        rows = con.execute("SELECT label, name, healthy, created FROM detections").fetchall()
    total = len(rows)
    healthy = sum(r["healthy"] for r in rows)
    by_name = Counter(r["name"] for r in rows if not r["healthy"])
    days = [(datetime.now(timezone.utc) - timedelta(days=i)).date().isoformat() for i in range(13, -1, -1)]
    per_day = Counter(r["created"][:10] for r in rows)
    return {
        "total": total, "healthy": healthy, "diseased": total - healthy,
        "top_diseases": [{"name": n, "count": c} for n, c in by_name.most_common(8)],
        "per_day": [{"day": d, "count": per_day.get(d, 0)} for d in days],
    }


# ----------------------------------------------------------------------------
# Front end (single page, hash routes: #/dashboard #/detect #/weather ...)
# ----------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#123D2A">
<title>AgriDoctor AI | Smart Farm Intelligence</title>
<style>
  :root {
    --forest:#14532D; --leaf:#22C55E; --lime:#84CC16;
    --bg:#F8FAF7; --card:#FFFFFF; --text:#1F2933; --muted:#5F6B66; --line:#E3EAE3;
    --bad:#B42318; --warn:#B45309; --ok:#15803D; --soft:#EAF5EC;
  }
  [data-theme="dark"] {
    --bg:#0F1A13; --card:#16241B; --text:#E6EFE8; --muted:#9DB0A3; --line:#26382C;
    --soft:#1B3123; --bad:#F87171; --warn:#FBBF24; --ok:#4ADE80;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: Inter, Poppins, "Segoe UI", Arial, sans-serif; background:var(--bg); color:var(--text); }
  button { font-family: inherit; }
  .app { display:grid; grid-template-columns: 220px 1fr; min-height:100vh; }
  aside { background:var(--forest); color:#fff; padding:18px 12px; position:sticky; top:0; height:100vh; }
  .brand { font-weight:700; font-size:19px; padding:4px 10px 2px; }
  .tag { font-size:11px; opacity:.8; padding:0 10px 18px; line-height:1.3; }
  aside a { display:flex; gap:10px; align-items:center; color:#E6F4EA; text-decoration:none; padding:10px 12px;
            border-radius:10px; margin-bottom:4px; font-size:15px; }
  aside a.on, aside a:hover { background:rgba(255,255,255,.14); color:#fff; }
  .main { min-width:0; }
  .top { display:flex; gap:8px; align-items:center; flex-wrap:wrap; padding:12px 20px; background:var(--card);
         border-bottom:1px solid var(--line); position:sticky; top:0; z-index:5; }
  .top input[type=text] { flex:1 1 180px; min-width:0; padding:9px 12px; border:1px solid var(--line); border-radius:10px;
         background:var(--bg); color:var(--text); font-size:15px; }
  .btn { padding:9px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card); color:var(--text);
         cursor:pointer; font-size:14px; }
  .btn.pri { background:var(--forest); color:#fff; border-color:var(--forest); }
  .btn.pri:disabled { opacity:.5; }
  .btn.danger { color:var(--bad); }
  #locList { position:absolute; top:100%; left:20px; right:20px; background:var(--card); border:1px solid var(--line);
         border-radius:10px; box-shadow:0 6px 20px rgba(0,0,0,.15); display:none; max-height:260px; overflow:auto; }
  #locList div { padding:10px 14px; cursor:pointer; border-bottom:1px solid var(--line); }
  #locList div:hover { background:var(--soft); }
  #view { padding:20px; max-width:1100px; }
  h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:0 0 10px; }
  .sub { color:var(--muted); margin:0 0 16px; font-size:14px; }
  .grid { display:grid; gap:14px; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px;
          box-shadow:0 1px 3px rgba(0,0,0,.06); margin-bottom:14px; }
  .grid .card { margin-bottom:0; }
  .stat { font-size:30px; font-weight:700; color:var(--forest); } [data-theme="dark"] .stat { color:var(--leaf); }
  .muted { color:var(--muted); } .small { font-size:12px; }
  .ok { color:var(--ok); } .bad { color:var(--bad); } .warn { color:var(--warn); }
  .pill { display:inline-block; padding:2px 10px; border-radius:20px; font-size:12px; background:var(--soft); }
  .bar { background:var(--soft); border-radius:6px; height:10px; margin:6px 0 10px; }
  .fill { background:var(--leaf); height:10px; border-radius:6px; }
  .chart { display:flex; align-items:flex-end; gap:4px; height:170px; padding-top:6px; }
  .col { flex:1; min-width:0; height:100%; display:flex; flex-direction:column; justify-content:flex-end; align-items:center; font-size:10px; }
  .col .b { width:100%; background:var(--leaf); border-radius:4px 4px 0 0; }
  .col em { font-style:normal; color:var(--muted); }
  .col span { color:var(--muted); margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:clip; max-width:100%; }
  .adv { border-left:4px solid var(--lime); background:var(--soft); padding:10px 12px; border-radius:8px; margin-bottom:8px; font-size:14px; }
  .adv.hot { border-color:var(--warn); }
  table { width:100%; border-collapse:collapse; font-size:14px; }
  th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); }
  .scroll { overflow-x:auto; }
  .row { display:flex; gap:12px; align-items:center; padding:10px 0; border-bottom:1px solid var(--line); }
  .row img { width:56px; height:56px; object-fit:cover; border-radius:8px; background:var(--soft); }
  .row .grow { flex:1; min-width:0; }
  #preview { width:100%; max-height:320px; object-fit:contain; border-radius:10px; display:none; margin:12px 0; background:var(--soft); }
  .res-img { width:100%; max-height:300px; object-fit:contain; border-radius:10px; background:var(--soft); }
  .libitem { display:block; width:100%; text-align:left; padding:9px 10px; border:0; border-bottom:1px solid var(--line);
         background:transparent; color:var(--text); cursor:pointer; font-size:14px; }
  .libitem:hover { background:var(--soft); }
  .kv { margin:8px 0; } .kv b { display:block; font-size:13px; color:var(--muted); text-transform:capitalize; }
  .kv ul { margin:4px 0 0 18px; padding:0; }
  .note { font-size:12px; color:var(--muted); margin-top:10px; }
  section { scroll-margin-top:72px; margin-bottom:30px; }
  nav.bottom { display:none; }
  @media (max-width: 820px) {
    .app { grid-template-columns: 1fr; }
    aside { display:none; }
    #view { padding:14px 14px 90px; }
    nav.bottom { display:flex; position:fixed; bottom:0; left:0; right:0; background:var(--forest); z-index:6;
                 padding-bottom:env(safe-area-inset-bottom, 0px); }
    nav.bottom a { flex:1; text-align:center; color:#E6F4EA; text-decoration:none; font-size:11px; padding:8px 2px; }
    nav.bottom a span { display:block; font-size:19px; }
    nav.bottom a.on { background:rgba(255,255,255,.16); color:#fff; }
    .top { padding:10px 14px; } #locList { left:14px; right:14px; }
  }

  /* AgriDoctor AI — premium visual refresh (keeps the existing API and workflows) */
  :root {
    --forest:#123D2A; --leaf:#36A66B; --lime:#A7D66D;
    --bg:#F3F7F2; --card:#FFFFFF; --text:#17251D; --muted:#718078; --line:#E2EAE3;
    --bad:#B42318; --warn:#A86612; --ok:#218653; --soft:#EAF4EC;
    --shadow:0 12px 34px rgba(24,55,35,.07);
  }
  [data-theme="dark"] {
    --forest:#10291E; --leaf:#5CC889; --lime:#B5DF79;
    --bg:#0C1711; --card:#14231A; --text:#E8F1EA; --muted:#A0B2A5; --line:#293B30;
    --soft:#1B3324; --bad:#FF8585; --warn:#F2BE68; --ok:#68D69A;
    --shadow:0 14px 34px rgba(0,0,0,.22);
  }
  html { scroll-behavior:smooth; }
  body { font-family:Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         letter-spacing:-.012em; background:
         radial-gradient(ellipse at 82% 0%, rgba(125,184,116,.10), transparent 34%), var(--bg); }
  .app { grid-template-columns:258px minmax(0,1fr); }
  aside { background:linear-gradient(165deg,#153F2D 0%,#0E3021 58%,#0A261B 100%);
          padding:26px 16px; box-shadow:8px 0 30px rgba(12,42,27,.08); }
  .brand { font-size:21px; letter-spacing:-.045em; padding:6px 12px 4px; }
  .brand:before { content:"✦"; display:inline-grid; place-items:center; width:29px; height:29px;
                  margin-right:9px; border-radius:9px; color:#163C29; background:#B8E28B; font-size:17px; }
  .tag { color:#D3E7D8; font-size:11px; padding:0 12px 28px; line-height:1.55; }
  aside a { color:#D7E9DC; padding:11px 13px; border-radius:11px; margin:3px 0; font-size:13px;
            font-weight:550; transition:background .18s ease, transform .18s ease; }
  aside a:hover { background:rgba(255,255,255,.10); transform:translateX(2px); }
  aside a.on { background:rgba(183,226,139,.17); color:#D8F4B8; box-shadow:inset 3px 0 #B8E28B; }
  .top { min-height:72px; gap:10px; padding:13px clamp(16px,3vw,34px);
         background:color-mix(in srgb,var(--card) 91%,transparent); backdrop-filter:blur(16px);
         border-bottom:1px solid var(--line); box-shadow:0 5px 22px rgba(20,50,30,.025); }
  .top input[type=text] { max-width:560px; padding:12px 15px; border-radius:12px; font-size:13px;
         border-color:var(--line); transition:border .2s,box-shadow .2s; }
  input, button { outline-offset:3px; }
  input:focus { border-color:var(--leaf)!important; box-shadow:0 0 0 3px rgba(54,166,107,.13); }
  .btn { padding:10px 15px; border-radius:11px; font-size:12px; font-weight:650;
         transition:transform .18s ease,box-shadow .18s ease,background .18s ease; }
  .btn:hover { transform:translateY(-1px); box-shadow:0 7px 16px rgba(20,55,32,.10); }
  .btn.pri { background:linear-gradient(135deg,#1C7048,#155638); border-color:#1C7048; }
  #view { max-width:1440px; padding:clamp(20px,3.2vw,42px); }
  section { scroll-margin-top:92px; margin-bottom:38px; }
  h1 { font-size:clamp(26px,3vw,34px); font-weight:760; letter-spacing:-.055em; line-height:1.12; margin:0 0 8px; }
  h2 { font-size:16px; font-weight:720; letter-spacing:-.025em; margin:0 0 13px; }
  .sub { font-size:13px; line-height:1.6; margin-bottom:22px; color:var(--muted); }
  .grid { gap:16px; margin-bottom:16px; grid-template-columns:repeat(auto-fit,minmax(225px,1fr)); }
  .card { border:1px solid var(--line); border-radius:18px; padding:20px;
          box-shadow:var(--shadow); margin-bottom:16px; transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease; }
  .grid .card:hover { transform:translateY(-3px); border-color:color-mix(in srgb,var(--leaf) 34%,var(--line)); }
  .stat { font-size:36px; line-height:1.15; letter-spacing:-.055em; font-weight:780; margin-top:8px; }
  .muted { color:var(--muted); }
  .pill { padding:4px 10px; border-radius:999px; font-size:11px; font-weight:650; }
  .bar { height:8px; border-radius:999px; overflow:hidden; }
  .fill { background:linear-gradient(90deg,#2C9560,#9ACD68); border-radius:999px; }
  .chart { height:190px; gap:7px; padding:12px 2px 0; }
  .col .b { background:linear-gradient(180deg,#83C96D,#27935C); border-radius:7px 7px 2px 2px; min-height:2px; }
  .adv { border:1px solid color-mix(in srgb,var(--lime) 42%,var(--line)); border-left:4px solid var(--lime);
         border-radius:12px; padding:13px 15px; line-height:1.55; }
  .adv.hot { border-left-color:var(--warn); }
  table { font-size:13px; }
  th { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.07em; }
  th,td { padding:11px 9px; }
  .row { padding:13px 0; }
  .row img { width:62px; height:62px; border-radius:12px; }
  #preview,.res-img { border:1px solid var(--line); border-radius:14px; }
  .libitem { padding:12px 13px; border-radius:9px; }
  .libitem:hover { border-radius:9px; }
  .note { line-height:1.55; }
  #locList { border-radius:14px; box-shadow:0 18px 45px rgba(0,0,0,.16); overflow:hidden; }
  #locList div { padding:12px 15px; font-size:13px; }
  button:focus-visible,a:focus-visible { outline:3px solid rgba(91,181,115,.55); outline-offset:2px; }
  @media (prefers-reduced-motion:reduce) {
    *,*::before,*::after { scroll-behavior:auto!important; transition:none!important; animation:none!important; }
  }
  @media (max-width:820px) {
    .app { grid-template-columns:1fr; }
    #view { padding:22px 15px 100px; }
    .top { padding:10px 13px; }
    .top input[type=text] { flex-basis:100%; max-width:none; }
    nav.bottom { background:rgba(16,48,33,.97); backdrop-filter:blur(16px);
                 box-shadow:0 -8px 28px rgba(0,0,0,.12); border-top:1px solid rgba(255,255,255,.12); }
    nav.bottom a { padding:9px 2px; font-weight:600; }
    nav.bottom a.on { color:#D8F4B8; background:rgba(183,226,139,.14); }
    .grid { grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:11px; }
    .card { padding:16px; border-radius:15px; }
    .stat { font-size:30px; }
  }

</style>
</head>
<body>
<div class="app">
  <aside>
    <div class="brand">AgriDoctor AI</div>
    <div class="tag">Smart Farming. Healthier Crops. Better Tomorrow.</div>
    <div id="sideNav"></div>
  </aside>
  <div class="main">
    <div class="top">
      <input type="text" id="locInput" placeholder="Search city, or type lat, lon (e.g. 28.61, 77.20)">
      <button class="btn pri" id="locGo">Search</button>
      <button class="btn" id="locGps" title="Uses your location only if you allow it">Use my location</button>
      <button class="btn" id="theme" title="Light / dark">Theme</button>
      <div id="locList"></div>
    </div>
    <div id="view"></div>
  </div>
</div>
<nav class="bottom" id="botNav"></nav>

<script>
(function () {
  var NAV = [
    ["dashboard", "\uD83C\uDFE0", "Dashboard"],
    ["detect", "\uD83D\uDD2C", "Detect"],
    ["weather", "\u2600\uFE0F", "Weather"],
    ["climate", "\uD83D\uDCC8", "Climate"],
    ["library", "\uD83D\uDCDA", "Library"],
    ["history", "\uD83D\uDD52", "History"]
  ];
  var WX = {0:"Clear",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",45:"Fog",48:"Fog",51:"Light drizzle",53:"Drizzle",
    55:"Heavy drizzle",56:"Freezing drizzle",57:"Freezing drizzle",61:"Light rain",63:"Rain",65:"Heavy rain",66:"Freezing rain",
    67:"Freezing rain",71:"Light snow",73:"Snow",75:"Heavy snow",77:"Snow grains",80:"Rain showers",81:"Rain showers",
    82:"Violent showers",85:"Snow showers",86:"Snow showers",95:"Thunderstorm",96:"Thunderstorm, hail",99:"Thunderstorm, hail"};
  var MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  var view = document.getElementById("view");

  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]; }); }
  function api(url, opts) {
    return fetch(url, opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error(j.error || j.detail || ("Error " + r.status));
        return j; });
    });
  }
  function fmtDate(s) { try { return new Date(s).toLocaleString(); } catch (e) { return s; } }
  function pct(x) { return (x * 100).toFixed(1) + "%"; }
  function errBox(e) { return "<div class='card'><p class='bad'>" + esc(e.message || e) +
    "</p><p class='muted small'>The rest of the app still works. Try again in a moment.</p></div>"; }

  // ---- location ----
  var loc = null;
  try { loc = JSON.parse(localStorage.getItem("loc") || "null"); } catch (e) { loc = null; }
  function setLoc(l) {
    loc = l;
    try { localStorage.setItem("loc", JSON.stringify(l)); } catch (e) {}
    document.getElementById("locInput").value = "";
    document.getElementById("locList").style.display = "none";
    refreshLoc();
  }
  function needLoc() {
    return "<div class='card'><h2>Choose a farm location</h2><p class='muted'>Search a city above, type latitude and longitude, " +
      "or tap \"Use my location\" (your browser will ask permission first).</p></div>";
  }
  var list = document.getElementById("locList");
  document.getElementById("locGo").onclick = function () {
    var q = document.getElementById("locInput").value.trim();
    if (!q) return;
    var m = q.match(/^(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)$/);
    if (m) {
      var la = parseFloat(m[1]), lo = parseFloat(m[2]);
      if (Math.abs(la) > 90 || Math.abs(lo) > 180) { alert("Latitude must be -90..90 and longitude -180..180."); return; }
      setLoc({name: la.toFixed(3) + ", " + lo.toFixed(3), lat: la, lon: lo}); return;
    }
    list.style.display = "block"; list.innerHTML = "<div>Searching...</div>";
    api("/api/geocode?q=" + encodeURIComponent(q)).then(function (j) {
      if (!j.results.length) { list.innerHTML = "<div>No places found.</div>"; return; }
      list.innerHTML = "";
      j.results.forEach(function (r) {
        var d = document.createElement("div"); d.textContent = r.name;
        d.onclick = function () { setLoc({name: r.name, lat: r.lat, lon: r.lon}); };
        list.appendChild(d);
      });
    }).catch(function (e) { list.innerHTML = "<div class='bad'>" + esc(e.message) + "</div>"; });
  };
  document.getElementById("locInput").onkeydown = function (e) { if (e.key === "Enter") document.getElementById("locGo").click(); };
  document.getElementById("locGps").onclick = function () {
    if (!navigator.geolocation) { alert("This browser has no location support."); return; }
    navigator.geolocation.getCurrentPosition(function (p) {
      setLoc({name: "My location (" + p.coords.latitude.toFixed(3) + ", " + p.coords.longitude.toFixed(3) + ")",
              lat: p.coords.latitude, lon: p.coords.longitude});
    }, function () { alert("Location permission was not given. You can search a city instead."); });
  };
  document.addEventListener("click", function (e) { if (!list.contains(e.target) && e.target.id !== "locGo") list.style.display = "none"; });

  // ---- theme ----
  var theme = localStorage.getItem("theme") || (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  function applyTheme() { document.documentElement.setAttribute("data-theme", theme); }
  applyTheme();
  document.getElementById("theme").onclick = function () {
    theme = theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", theme); } catch (e) {}
    applyTheme();
  };

  // ---- nav ----
  var lastNav = "";
  function drawNav(cur) {
    if (cur === lastNav) return;
    lastNav = cur;
    document.getElementById("sideNav").innerHTML = NAV.map(function (n) {
      return "<a href='#sec-" + n[0] + "' data-s='" + n[0] + "' class='" + (n[0] === cur ? "on" : "") + "'><span>" + n[1] + "</span> " + n[2] + "</a>"; }).join("");
    document.getElementById("botNav").innerHTML = NAV.map(function (n) {
      return "<a href='#sec-" + n[0] + "' data-s='" + n[0] + "' class='" + (n[0] === cur ? "on" : "") + "'><span>" + n[1] + "</span>" + n[2] + "</a>"; }).join("");
  }

  // ---- charts (plain HTML, no libraries) ----
  function bars(vals, labels, unit) {
    var nums = vals.filter(function (v) { return v != null; });
    if (!nums.length) return "<p class='muted'>No data.</p>";
    var lo = Math.min(0, Math.min.apply(null, nums)), hi = Math.max(0, Math.max.apply(null, nums)), span = (hi - lo) || 1;
    var showVals = vals.length <= 14;
    var h = vals.map(function (v, i) {
      if (v == null) return "<div class='col'><div class='b' style='height:0'></div><span>" + esc(labels[i]) + "</span></div>";
      var p = Math.max(3, (v - lo) / span * 100);
      return "<div class='col' title='" + esc(labels[i] + ": " + v + " " + unit) + "'>" + (showVals ? "<em>" + v + "</em>" : "") +
        "<div class='b' style='height:" + p + "%'></div><span>" + esc(labels[i]) + "</span></div>";
    });
    return "<div class='chart'>" + h.join("") + "</div><p class='muted small'>" + esc(unit) + "</p>";
  }

  function lineChart(vals, labels, unit) {
    var valid = vals.map(function (v, i) { return v == null || !isFinite(Number(v)) ? null : {v:Number(v), i:i}; })
      .filter(function (x) { return x !== null; });
    if (!valid.length) return "<p class='muted'>No data returned by the weather provider.</p>";
    var min = Math.min.apply(null, valid.map(function (x) { return x.v; }));
    var max = Math.max.apply(null, valid.map(function (x) { return x.v; }));
    var span = max - min || 1, width = 720, height = 190, left = 34, right = 12, top = 18, bottom = 30;
    var plotW = width-left-right, plotH = height-top-bottom;
    var pts = valid.map(function (x) {
      var px = left + (valid.length === 1 ? plotW/2 : x.i/(vals.length-1)*plotW);
      var py = top + (max-x.v)/span*plotH;
      return {x:px,y:py,v:x.v,i:x.i};
    });
    var poly = pts.map(function (p) { return p.x.toFixed(1)+","+p.y.toFixed(1); }).join(" ");
    var area = left+","+ (top+plotH) +" "+poly+" "+(left+plotW)+","+(top+plotH);
    var grid = [0,1,2,3].map(function (n) {
      var y = top+n*plotH/3, value = (max-n*span/3);
      return "<line x1='"+left+"' y1='"+y+"' x2='"+(left+plotW)+"' y2='"+y+"' stroke='var(--line)' stroke-dasharray='3 5'/>"+
        "<text x='3' y='"+(y+4)+"' fill='var(--muted)' font-size='10'>"+esc(value.toFixed(1))+"</text>";
    }).join("");
    var step = Math.max(1, Math.ceil(labels.length/8));
    var ticks = labels.map(function (lab,i) {
      if (i % step && i !== labels.length-1) return "";
      var x = left+(labels.length===1?plotW/2:i/(labels.length-1)*plotW);
      return "<text x='"+x+"' y='"+(height-7)+"' text-anchor='middle' fill='var(--muted)' font-size='10'>"+esc(lab)+"</text>";
    }).join("");
    var dots = pts.map(function (p) {
      return "<circle cx='"+p.x+"' cy='"+p.y+"' r='3.2' fill='var(--leaf)'><title>"+esc(labels[p.i]+": "+p.v.toFixed(1)+" "+unit)+"</title></circle>";
    }).join("");
    return "<div style='width:100%;overflow-x:auto'><svg viewBox='0 0 "+width+" "+height+"' role='img' aria-label='"+esc(unit)+" trend chart' style='width:100%;min-width:320px;height:auto;overflow:visible'>"+
      grid+"<polygon points='"+area+"' fill='var(--leaf)' opacity='.10'/>"+
      "<polyline points='"+poly+"' fill='none' stroke='var(--leaf)' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/>"+
      dots+ticks+"</svg></div><p class='muted small'>"+esc(unit)+" · values supplied by the selected online data source</p>";
  }

  // ---- weather helpers ----
  function nextHours(w, n) {
    var cur = w.current.time.slice(0, 13) + ":00", t = w.hourly.time, i = 0;
    while (i < t.length && t[i] < cur) i++;
    return {from: i, to: Math.min(t.length, i + n)};
  }
  function avg(a) { var s = 0, c = 0; a.forEach(function (v) { if (v != null) { s += v; c++; } }); return c ? s / c : null; }
  function mx(a) { var m = null; a.forEach(function (v) { if (v != null && (m == null || v > m)) m = v; }); return m; }
  function advisories(w) {
    var out = [], r = nextHours(w, 24), h = w.hourly, d = w.daily;
    var rh = avg(h.relative_humidity_2m.slice(r.from, r.to)), tmp = avg(h.temperature_2m.slice(r.from, r.to));
    var pp = mx(h.precipitation_probability.slice(r.from, r.to));
    if (rh != null && tmp != null && rh >= 80 && tmp >= 15 && tmp <= 30)
      out.push(["Warm, humid weather ahead (about " + rh.toFixed(0) + "% humidity). Conditions like this can favour fungal diseases; inspect leaves regularly.", false]);
    if ((pp != null && pp >= 60) || (d.precipitation_sum[0] != null && d.precipitation_sum[0] >= 10))
      out.push(["Rain is likely in the next 24 hours (up to " + (pp == null ? "?" : pp) + "% chance). Consider postponing irrigation and spraying.", false]);
    if (d.temperature_2m_max[0] != null && d.temperature_2m_max[0] >= 38)
      out.push(["High temperature today (" + d.temperature_2m_max[0] + " \u00B0C). Watch for heat stress and check irrigation needs.", true]);
    if (d.temperature_2m_min[0] != null && d.temperature_2m_min[0] <= 2)
      out.push(["Low temperature today (" + d.temperature_2m_min[0] + " \u00B0C). Frost risk for sensitive crops.", true]);
    if (w.current.wind_speed_10m >= 30)
      out.push(["Strong wind now (" + w.current.wind_speed_10m + " km/h). Avoid spraying until it calms down.", true]);
    var rain7 = d.precipitation_sum.reduce(function (a, b) { return a + (b || 0); }, 0);
    if (rain7 < 1) out.push(["Almost no rain in the 7-day forecast. Check soil moisture and plan irrigation.", false]);
    if (!out.length) out.push(["No weather warnings from the current forecast.", false]);
    return out;
  }
  function weatherCard(res) {
    var w = res.data, c = w.current, u = w.current_units || {};
    return "<div class='card'><h2>Weather now</h2>" +
      "<div class='stat'>" + c.temperature_2m + " " + esc(u.temperature_2m || "\u00B0C") + "</div>" +
      "<p>" + esc(WX[c.weather_code] || "Unknown") + "</p>" +
      "<p class='muted'>Humidity " + c.relative_humidity_2m + esc(u.relative_humidity_2m || "%") +
      " &middot; Rain " + c.precipitation + " " + esc(u.precipitation || "mm") +
      " &middot; Wind " + c.wind_speed_10m + " " + esc(u.wind_speed_10m || "km/h") +
      " &middot; Cloud " + c.cloud_cover + esc(u.cloud_cover || "%") + "</p>" + srcLine(res) + "</div>";
  }
  function srcLine(res) {
    return "<p class='note'>Source: " + esc(res.source) + " &middot; " + esc(res.kind) + " &middot; data time " +
      esc(res.data && res.data.current ? res.data.current.time : "-") + " &middot; fetched " + esc(fmtDate(res.fetched_at)) + "</p>";
  }

  // ---- disease info rendering ----
  function infoHtml(info) {
    var skip = {label:1, "class":1, key:1, id:1, name:1};
    var h = "";
    Object.keys(info).forEach(function (k) {
      if (skip[k]) return;
      var v = info[k];
      h += "<div class='kv'><b>" + esc(k.replace(/_/g, " ")) + "</b>";
      if (Array.isArray(v)) h += "<ul>" + v.map(function (x) { return "<li>" + esc(typeof x === "object" ? JSON.stringify(x) : x) + "</li>"; }).join("") + "</ul>";
      else if (typeof v === "object") h += "<div>" + esc(JSON.stringify(v)) + "</div>";
      else h += "<div>" + esc(v) + "</div>";
      h += "</div>";
    });
    return h + "<p class='note'>Guidance comes from your project's knowledge base. For pesticides and doses, follow your local agriculture extension office or the product label.</p>";
  }

  // ---- pages ----
  function pageDashboard() {
    var hour = new Date().getHours(), g = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
    view.innerHTML = "<h1>" + g + "</h1><p class='sub'>" + (loc ? "Farm location: " + esc(loc.name) : "No farm location chosen yet") +
      " &middot; " + new Date().toLocaleDateString(undefined, {weekday:"long", day:"numeric", month:"long", year:"numeric"}) + "</p>" +
      "<div class='grid' id='st'></div><div id='wx'></div><div id='rec'></div>";
    api("/api/stats").then(function (s) {
      document.getElementById("st").innerHTML =
        "<div class='card'><div class='muted'>Total detections</div><div class='stat'>" + s.total + "</div></div>" +
        "<div class='card'><div class='muted'>Healthy plants</div><div class='stat ok'>" + s.healthy + "</div></div>" +
        "<div class='card'><div class='muted'>Diseased plants</div><div class='stat bad'>" + s.diseased + "</div></div>";
      var extra = "<div class='card'><h2>Detections, last 14 days</h2>" +
        bars(s.per_day.map(function (d) { return d.count; }), s.per_day.map(function (d) { return d.day.slice(8); }), "photos checked per day") + "</div>";
      if (s.top_diseases.length) {
        var mxc = s.top_diseases[0].count;
        extra += "<div class='card'><h2>Most detected diseases</h2>" + s.top_diseases.map(function (d) {
          return "<div>" + esc(d.name) + " <span class='muted'>(" + d.count + ")</span><div class='bar'><div class='fill' style='width:" +
            (d.count / mxc * 100) + "%'></div></div></div>"; }).join("") + "</div>";
      }
      document.getElementById("rec").innerHTML = extra;
    }).catch(function (e) { document.getElementById("st").innerHTML = errBox(e); });
    if (!loc) { document.getElementById("wx").innerHTML = needLoc(); return; }
    document.getElementById("wx").innerHTML = "<div class='card muted'>Loading weather...</div>";
    api("/api/weather?lat=" + loc.lat + "&lon=" + loc.lon).then(function (res) {
      var adv = advisories(res.data).map(function (a) { return "<div class='adv" + (a[1] ? " hot" : "") + "'>" + esc(a[0]) + "</div>"; }).join("");
      document.getElementById("wx").innerHTML = weatherCard(res) +
        "<div class='card'><h2>Farming advisories</h2>" + adv +
        "<p class='note'>Advisory suggestions from the forecast only. They are not a diagnosis and not guaranteed outcomes.</p></div>";
    }).catch(function (e) { document.getElementById("wx").innerHTML = errBox(e); });
  }

  function pageDetect() {
    view.innerHTML = "<h1>Plant disease detection</h1><p class='sub'>One leaf, close up, in good light.</p>" +
      "<div class='card'>" +
      "<input type='file' id='cam' accept='image/*' capture='environment' style='display:none'>" +
      "<input type='file' id='pick' accept='image/*' style='display:none'>" +
      "<button class='btn' id='camBtn'>Take a photo</button> <button class='btn' id='pickBtn'>Choose a photo</button>" +
      "<img id='preview' alt='Your photo'>" +
      "<p><button class='btn pri' id='go' disabled>Find the disease</button></p></div>" +
      "<div id='result'></div>";
    var file = null, prev = document.getElementById("preview"), go = document.getElementById("go");
    function chosen(f) {
      if (!f) return;
      file = f; prev.src = URL.createObjectURL(f); prev.style.display = "block"; go.disabled = false;
      document.getElementById("result").innerHTML = "";
    }
    document.getElementById("camBtn").onclick = function () { document.getElementById("cam").click(); };
    document.getElementById("pickBtn").onclick = function () { document.getElementById("pick").click(); };
    document.getElementById("cam").onchange = function () { chosen(this.files[0]); };
    document.getElementById("pick").onchange = function () { chosen(this.files[0]); };
    go.onclick = function () {
      if (!file) return;
      go.disabled = true; go.textContent = "Checking...";
      var form = new FormData(); form.append("file", file);
      if (loc) { form.append("lat", loc.lat); form.append("lon", loc.lon); form.append("place", loc.name); }
      api("/predict", {method: "POST", body: form}).then(function (d) {
        var box = document.getElementById("result");
        var p = d.top.confidence * 100;
        var h = "<div class='card'><h2>Result</h2>" + (d.image_url ? "<img class='res-img' src='" + esc(d.image_url) + "' alt='Uploaded leaf'>" : "") +
          "<p style='font-size:22px;font-weight:700;margin:10px 0 2px' class='" + (d.healthy ? "ok" : "bad") + "'>" + esc(d.top.name) + "</p>" +
          "<p class='" + (d.healthy ? "ok" : "bad") + "'>" + (d.healthy ? "The plant looks healthy." : "Disease found.") + "</p>" +
          "<p>" + p.toFixed(1) + "% confidence</p><div class='bar'><div class='fill' style='width:" + p + "%'></div></div>";
        if (d.low_confidence) h += "<p class='warn'>The model is not sure. Take a clearer photo: one leaf, good light, close up. Treat this result as uncertain.</p>";
        if (d.others.length) {
          h += "<p class='muted small'>Other possibilities</p>" + d.others.map(function (o) {
            return "<div>" + pct(o.confidence) + " &nbsp; " + esc(o.name) + "</div>"; }).join("");
        }
        h += "<p class='note'>This is an AI estimate from one photo, not a lab diagnosis. " + (d.id ? "Saved to History." : "") + "</p></div>";
        box.innerHTML = h;
        renderSection("history"); renderSection("dashboard");
        
Promise.all([
    api("/api/info?label=" + encodeURIComponent(d.top.label)),
    api("/api/advice?label=" + encodeURIComponent(d.top.label) +
        (loc ? "&lat=" + encodeURIComponent(loc.lat) +
        "&lon=" + encodeURIComponent(loc.lon) : ""))
]).then(function (results) {
    var info = results[0];
    var advice = results[1];

    if (info.found) {
        box.innerHTML +=
            "<div class='card'><h2>About this condition</h2>" +
            infoHtml(info.info) + "</div>";
    }

    var causes = (advice.causes || []).map(function (x) {
        return "<li>" + esc(x) + "</li>";
    }).join("");

    var actions = (advice.actions || []).map(function (x) {
        return "<li>" + esc(x) + "</li>";
    }).join("");

    var weatherFactors = (advice.weather_factors || []).map(function (x) {
        return "<div class='adv'>" + esc(x) + "</div>";
    }).join("");

    var nextSteps = (advice.next_steps || []).map(function (x) {
        return "<li>" + esc(x) + "</li>";
    }).join("");

    var sources = (advice.sources || []).map(function (s) {
        return "<li><a href='" + esc(s.url) +
            "' target='_blank' rel='noopener noreferrer'>" +
            esc(s.name) + "</a></li>";
    }).join("");

    box.innerHTML +=
        "<div class='card'>" +
        "<h2>Farmer Action Plan</h2>" +
        "<p><b>Crop:</b> " + esc(advice.crop) + "</p>" +
        "<p><b>Detected condition:</b> " + esc(advice.disease) + "</p>" +
        "<h3>Possible causes</h3><ul>" + causes + "</ul>" +
        "<h3>Recommended actions</h3><ul>" + actions + "</ul>" +
        "<h3>Weather factors</h3>" + weatherFactors +
        "<h3>Next steps</h3><ul>" + nextSteps + "</ul>" +
        "<h3>Useful resources</h3><ul>" + sources + "</ul>" +
        "<p class='note'>AI-generated general guidance. Confirm the diagnosis locally before applying treatments.</p>" +
        "</div>";
}).catch(function (e) {
    box.innerHTML +=
        "<div class='card'><h2>Farmer Action Plan</h2>" +
        "<p class='muted'>Advice could not be loaded: " +
        esc(e.message) + "</p></div>";
});

      }).catch(function (e) { document.getElementById("result").innerHTML = errBox(e); })
        .then(function () { go.disabled = false; go.textContent = "Find the disease"; });
    };
  }

  function pageWeather() {
    view.innerHTML = "<h1>Weather</h1><p class='sub'>" + (loc ? esc(loc.name) : "") +
      " · Live conditions and the next seven days</p><div id='w'></div>";
    var box = document.getElementById("w");
    if (!loc) { box.innerHTML = "<div class='card muted'>Choose a farm location at the top to see the forecast.</div>"; return; }
    box.innerHTML = "<div class='card muted'>Fetching live weather from Open-Meteo...</div>";
    api("/api/weather?lat=" + loc.lat + "&lon=" + loc.lon).then(function (res) {
      var w = res.data, c = w.current, h = w.hourly, d = w.daily, du = w.daily_units || {};
      var r = nextHours(w, 24);
      var hours = h.time.slice(r.from, r.to);
      var lab = hours.map(function (t) { return new Date(t).toLocaleTimeString([], {hour:"numeric"}); });
      function metric(label, value, unit, hint) {
        return "<div class='card'><div class='muted'>" + esc(label) + "</div><div class='stat'>" +
          (value == null ? "—" : esc(value)) + "<span style='font-size:15px;font-weight:600'> " + esc(unit || "") +
          "</span></div><p class='muted small'>" + esc(hint || "Current conditions") + "</p></div>";
      }
      var rows = d.time.map(function (day, i) {
        return "<tr><td>" + esc(new Date(day).toLocaleDateString(undefined, {weekday:"short", day:"numeric", month:"short"})) + "</td><td>" +
          esc(WX[d.weather_code[i]] || "-") + "</td><td>" + d.temperature_2m_min[i] + " / " + d.temperature_2m_max[i] + "</td><td>" +
          d.precipitation_sum[i] + "</td><td>" + (d.precipitation_probability_max[i] == null ? "-" : d.precipitation_probability_max[i] + "%") +
          "</td><td>" + (d.wind_speed_10m_max[i] == null ? "-" : d.wind_speed_10m_max[i]) + "</td></tr>";
      }).join("");
      var dayLabels = d.time.map(function (day) { return new Date(day).toLocaleDateString(undefined,{weekday:"short"}); });
      var adv = advisories(w).map(function (a) { return "<div class='adv" + (a[1] ? " hot" : "") + "'>" + esc(a[0]) + "</div>"; }).join("");
      box.innerHTML =
        "<div class='grid'>" +
          metric("Temperature", c.temperature_2m, (w.current_units || {}).temperature_2m || "°C", WX[c.weather_code] || "Current weather") +
          metric("Humidity", c.relative_humidity_2m, (w.current_units || {}).relative_humidity_2m || "%", "Relative humidity") +
          metric("Rainfall now", c.precipitation, (w.current_units || {}).precipitation || "mm", "Observed / modelled current precipitation") +
          metric("Wind", c.wind_speed_10m, (w.current_units || {}).wind_speed_10m || "km/h", "Wind at 10 metres") +
        "</div>" +
        "<div class='card'><h2>Temperature · next 24 hours</h2>" + lineChart(h.temperature_2m.slice(r.from,r.to),lab,"°C") + "</div>" +
        "<div class='card'><h2>Humidity · next 24 hours</h2>" + lineChart(h.relative_humidity_2m.slice(r.from,r.to),lab,"% relative humidity") + "</div>" +
        "<div class='card'><h2>Rain chance · next 24 hours</h2>" + lineChart(h.precipitation_probability.slice(r.from,r.to),lab,"% probability") + "</div>" +
        "<div class='card'><h2>Wind · next 24 hours</h2>" + lineChart(h.wind_speed_10m.slice(r.from,r.to),lab,"km/h") + "</div>" +
        "<div class='card'><h2>7-day temperature outlook</h2>" +
          "<p class='muted small'>Daily minimum and maximum temperature, °C</p>" +
          lineChart(d.temperature_2m_max,dayLabels,"°C maximum temperature") +
          lineChart(d.temperature_2m_min,dayLabels,"°C minimum temperature") + "</div>" +
        "<div class='card'><h2>7-day forecast</h2><div class='scroll'><table><tr><th>Day</th><th>Sky</th><th>Min / Max (" +
          esc(du.temperature_2m_max || "°C") + ")</th><th>Rain (" + esc(du.precipitation_sum || "mm") +
          ")</th><th>Rain chance</th><th>Max wind (" + esc(du.wind_speed_10m_max || "km/h") + ")</th></tr>" + rows +
        "</table></div>" + srcLine(res) + "</div>" +
        "<div class='card'><h2>Farm weather advisories</h2>" + adv +
          "<p class='note'>Advisories are based on forecast conditions, not a plant-disease diagnosis.</p></div>";
    }).catch(function (e) { box.innerHTML = errBox(e); });
  }

  function pageClimate() {
    view.innerHTML = "<h1>Climate history</h1><p class='sub'>" + (loc ? esc(loc.name) :
      "Choose a farm location to load local historical climate") + "</p><div id='c'></div>";
    var box = document.getElementById("c");
    if (!loc) { box.innerHTML = "<div class='card muted'>Choose a farm location at the top to see climate history.</div>"; return; }
    box.innerHTML = "<div class='card muted'>Loading historical climate from NASA POWER...</div>";
    api("/api/climate?lat=" + loc.lat + "&lon=" + loc.lon + "&years=10").then(function (c) {
      var yr = c.rain_by_year || [];
      var yearlyLabels = yr.map(function (y) { return String(y.year); });
      box.innerHTML =
        "<div class='card'><p class='muted'>Historical monthly climate averages · " + c.years[0] + "–" + c.years[1] +
        " · not a forecast</p>" +
        (c.annual_rain_mm != null ? "<div class='stat'>" + c.annual_rain_mm + " mm</div><p class='muted'>Average annual rainfall across available monthly records</p>" : "") +
        "<p class='note'>NASA POWER provides gridded, model-derived climate estimates for the selected coordinates. These are not direct measurements from a farm weather station.</p></div>" +
        "<div class='card'><h2>Mean temperature by month</h2>" + lineChart(c.temp_c, MONTHS, c.units.temp) + "</div>" +
        "<div class='card'><h2>Rainfall by month</h2>" + lineChart(c.rain_mm_month, MONTHS, c.units.rain) + "</div>" +
        "<div class='card'><h2>Solar radiation by month</h2>" + lineChart(c.solar_kwh_m2_day, MONTHS, c.units.solar) + "</div>" +
        "<div class='card'><h2>Rainfall each year</h2>" + lineChart(yr.map(function (y) { return y.mm; }), yearlyLabels, "mm per year") +
          "<p class='note'>Annual totals are calculated by summing NASA POWER monthly daily-mean precipitation estimates multiplied by the number of days in each month.</p></div>" +
        "<div class='card'><p class='note'>Source: " + esc(c.source) + " · retrieved " + esc(fmtDate(c.fetched_at)) +
          ". Monthly mean temperature, rainfall and all-sky surface shortwave radiation. Historical estimates may differ from local station observations.</p></div>";
    }).catch(function (e) { box.innerHTML = errBox(e); });
  }

  function pageLibrary() {
    view.innerHTML = "<h1>Disease library</h1><p class='sub'>Everything your model can recognise.</p>" +
      "<div class='card'><input type='text' id='q' placeholder='Search crop or disease' style='width:100%;padding:10px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--text);font-size:15px'></div>" +
      "<div id='libInfo'></div><div id='lib'></div>";
    api("/api/classes").then(function (j) {
      var all = j.classes;
      function draw() {
        var q = document.getElementById("q").value.toLowerCase().trim(), groups = {};
        all.forEach(function (c) { if (!q || c.label.toLowerCase().indexOf(q) >= 0) (groups[c.crop] = groups[c.crop] || []).push(c); });
        var keys = Object.keys(groups).sort();
        document.getElementById("lib").innerHTML = keys.length ? keys.map(function (k) {
          return "<div class='card'><h2>" + esc(k) + " <span class='pill'>" + groups[k].length + "</span></h2>" + groups[k].map(function (c) {
            return "<button class='libitem' data-l='" + esc(c.label) + "'>" + esc(c.disease) + (c.healthy ? " <span class='pill ok'>healthy</span>" : "") +
              (c.has_info ? "" : " <span class='muted small'>(no guidance saved)</span>") + "</button>"; }).join("") + "</div>"; }).join("")
          : "<div class='card muted'>Nothing matches.</div>";
        Array.prototype.forEach.call(document.querySelectorAll(".libitem"), function (b) {
          b.onclick = function () {
            var l = b.getAttribute("data-l");
            api("/api/info?label=" + encodeURIComponent(l)).then(function (r) {
              document.getElementById("libInfo").innerHTML = "<div class='card'><h2>" + esc(l.replace(/_+/g, " ")) + "</h2>" +
                (r.found ? infoHtml(r.info) : "<p class='muted'>No guidance saved for this class yet. Run make_knowledge_base.py or add knowledge_base.json to your project.</p>") + "</div>";
              window.scrollTo(0, 0);
            });
          };
        });
      }
      document.getElementById("q").oninput = draw; draw();
    }).catch(function (e) { document.getElementById("lib").innerHTML = errBox(e); });
  }

  function pageHistory() {
    view.innerHTML = "<h1>Detection history</h1><p class='sub'>Saved on this computer in agridoctor.db</p><div id='h'></div>";
    var box = document.getElementById("h");
    function load() {
      api("/api/history").then(function (j) {
        if (!j.items.length) { box.innerHTML = "<div class='card muted'>No detections yet. Try the Detect page.</div>"; return; }
        box.innerHTML = "<div class='card'>" + j.items.map(function (r) {
          return "<div class='row'>" + (r.image_url ? "<img src='" + esc(r.image_url) + "' alt=''>" : "<img alt=''>") +
            "<div class='grow'><b class='" + (r.healthy ? "ok" : "bad") + "'>" + esc(r.name) + "</b> <span class='pill'>" + pct(r.confidence) + "</span>" +
            (r.low_confidence ? " <span class='warn small'>uncertain</span>" : "") +
            "<div class='muted small'>" + esc(fmtDate(r.created)) + (r.place ? " &middot; " + esc(r.place) : "") + "</div></div>" +
            "<button class='btn danger' data-id='" + r.id + "'>Delete</button></div>"; }).join("") + "</div>";
        Array.prototype.forEach.call(box.querySelectorAll("button[data-id]"), function (b) {
          b.onclick = function () {
            if (!confirm("Delete this detection?")) return;
            api("/api/history/" + b.getAttribute("data-id"), {method: "DELETE"}).then(load).catch(function (e) { alert(e.message); });
          };
        });
      }).catch(function (e) { box.innerHTML = errBox(e); });
    }
    load();
  }

  var PAGES = {dashboard: pageDashboard, detect: pageDetect, weather: pageWeather, climate: pageClimate, library: pageLibrary, history: pageHistory};
  var SECTIONS = ["dashboard", "detect", "weather", "climate", "library", "history"];
  function renderSection(name) { view = document.getElementById("sec-" + name); PAGES[name](); }
  function refreshLoc() { ["dashboard", "weather", "climate"].forEach(renderSection); }
  function setActive() {
    var cur = SECTIONS[0];
    SECTIONS.forEach(function (n) {
      var el = document.getElementById("sec-" + n);
      if (el && el.getBoundingClientRect().top <= 130) cur = n;
    });
    drawNav(cur);
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest ? e.target.closest("a[data-s]") : null;
    if (!a) return;
    e.preventDefault();
    var el = document.getElementById("sec-" + a.getAttribute("data-s"));
    if (el) el.scrollIntoView({behavior: "smooth", block: "start"});
  });
  window.addEventListener("scroll", setActive);

  var main = document.getElementById("view");
  main.innerHTML = SECTIONS.map(function (n) { return "<section id='sec-" + n + "'></section>"; }).join("");
  SECTIONS.forEach(renderSection);
  drawNav(SECTIONS[0]);
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
