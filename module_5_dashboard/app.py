import pathlib, subprocess, sys, sqlite3
import imageio_ffmpeg
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "module_4_conversational"))
from text_to_sql import ask_database
from spectra_orchestrator import main as run_pipeline

DB_PATH = str(ROOT / "module_3_automation" / "spectra_events.db")
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

def to_browser_h264(src_mp4: pathlib.Path) -> str:
    h264_mp4 = src_mp4.with_name(src_mp4.stem + "_web.mp4")
    if src_mp4.exists() and (not h264_mp4.exists() or src_mp4.stat().st_mtime > h264_mp4.stat().st_mtime):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-i", str(src_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(h264_mp4)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return h264_mp4.name if h264_mp4.exists() else src_mp4.name

app = FastAPI(title="Spectra Safety Command Center")
app.mount("/outputs", StaticFiles(directory=str(OUT_DIR)), name="outputs")

class ChatReq(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
def home():
    return (pathlib.Path(__file__).parent / "index.html").read_text(encoding="utf-8")

@app.get("/api/overview")
def overview():
    with sqlite3.connect(DB_PATH) as c:
        c.row_factory = sqlite3.Row
        obs = c.execute("SELECT COUNT(*) AS n FROM observations").fetchone()["n"]
        alerts = [dict(r) for r in c.execute("SELECT alert_id, timestamp, rule_name, severity, camera_id, zone_id, message FROM alerts ORDER BY timestamp DESC LIMIT 15").fetchall()]
    try:
        clip_name = to_browser_h264(OUT_DIR / "evidence_breach_cam01.mp4")
    except Exception:
        clip_name = "evidence_breach_cam01.mp4"
    return {"observations": obs, "alert_count": len(alerts), "alerts": alerts, "latest_clip": f"/outputs/{clip_name}"}

@app.post("/api/chat")
def chat(req: ChatReq):
    return ask_database(req.question, db_path=DB_PATH)

@app.post("/api/scan")
def scan():
    run_pipeline()
    return {"status": "ok"}
