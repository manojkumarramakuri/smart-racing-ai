"""Small companion API: safely appends completed Smart F1 races to data/gameplay.csv."""
from pathlib import Path
from datetime import datetime, timezone
import csv, json, os, tempfile
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, confloat, conint

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CSV_PATH = DATA / "gameplay.csv"
DATA.mkdir(exist_ok=True)
FIELDS = ["date", "score", "survival_seconds", "speed", "moves", "best_lap_seconds", "lap_times", "collisions", "brake_events", "steering_activity", "weather", "telemetry_json"]
app = FastAPI(title="Smart F1 Telemetry API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Race statistics are physical quantities or event counts. A zero lap time
# remains valid because the browser uses it when no completed lap is recorded.
NonNegativeFloat = confloat(ge=0, allow_inf_nan=False)
NonNegativeInt = conint(ge=0)
FiniteFloat = confloat(allow_inf_nan=False)

class Race(BaseModel):
    date: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    score: FiniteFloat = 0
    survival_seconds: NonNegativeFloat = 0
    speed: NonNegativeFloat = 0
    moves: NonNegativeInt = 0
    best_lap_seconds: NonNegativeFloat = 0
    lap_times: list[NonNegativeFloat] = Field(default_factory=list)
    collisions: NonNegativeInt = 0
    brake_events: NonNegativeInt = 0
    steering_activity: NonNegativeFloat = 0
    weather: str = "clear"
    telemetry: list[dict] = Field(default_factory=list)

@app.get("/api/health")
def health():
    return {"status": "ok", "csv": str(CSV_PATH), "exists": CSV_PATH.exists()}

@app.post("/api/race")
def save_race(race: Race):
    try:
        existing = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
        # Upgrade older gameplay.csv schemas without losing existing race rows.
        if existing:
            with CSV_PATH.open("r", newline="", encoding="utf-8") as src:
                reader = csv.DictReader(src)
                old_fields = reader.fieldnames or []
                old_rows = list(reader)
            if old_fields != FIELDS:
                fd, tmp_name = tempfile.mkstemp(prefix="gameplay_", suffix=".csv", dir=str(DATA))
                os.close(fd)
                with open(tmp_name, "w", newline="", encoding="utf-8") as dst:
                    writer = csv.DictWriter(dst, fieldnames=FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    for old in old_rows:
                        migrated = {key: old.get(key, "") for key in FIELDS}
                        writer.writerow(migrated)
                os.replace(tmp_name, CSV_PATH)
        row = race.model_dump() if hasattr(race, "model_dump") else race.dict()
        row["lap_times"] = json.dumps(row.get("lap_times", []))
        row["telemetry_json"] = json.dumps(row.pop("telemetry", []), separators=(",", ":"))
        with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if not existing:
                writer.writeheader()
            writer.writerow(row)
        return {"saved": True, "message": "Race appended to gameplay.csv", "score": race.score}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
