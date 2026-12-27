from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

try:
    from backend.detector import (
        DEMO_EXPLANATION,
        DEMO_MODE,
        HEATMAP_DIR,
        analyze_media,
        get_detector_status,
        load_detector,
    )
except ImportError:
    from detector import (
        DEMO_EXPLANATION,
        DEMO_MODE,
        HEATMAP_DIR,
        analyze_media,
        get_detector_status,
        load_detector,
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("deepguard.api")

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "database" / "uploads"
DB_PATH = ROOT / "database" / "deepguard.db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_MIME_TYPES = {
    "image/jpeg": "image",
    "image/jpg": "image",
    "image/png": "image",
    "video/mp4": "video",
    "video/quicktime": "video",
    "video/x-msvideo": "video",
    "video/avi": "video",
}

ALLOWED_EXTENSIONS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".mp4": "video",
    ".mov": "video",
    ".avi": "video",
}


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_and_migrate_db() -> None:
    """Ensure the analyses table and XAI/breakdown columns exist while preserving existing rows."""
    with db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                filename TEXT,
                uploaded_at TEXT,
                media_type TEXT,
                result TEXT,
                confidence REAL,
                mode TEXT,
                explanation TEXT,
                file_path TEXT,
                heatmap_path TEXT,
                regions_json TEXT,
                frame_analysis_json TEXT,
                model_breakdown_json TEXT
            )"""
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
        }
        migrations = {
            "heatmap_path": "TEXT",
            "regions_json": "TEXT",
            "frame_analysis_json": "TEXT",
            "model_breakdown_json": "TEXT",
        }
        for col, col_type in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE analyses ADD COLUMN {col} {col_type}")
                logger.info("Migrated analyses table: added column '%s'", col)

        conn.execute(
            "UPDATE analyses SET result=?, confidence=NULL, explanation=? WHERE mode=?",
            ("INCONCLUSIVE", DEMO_EXPLANATION, DEMO_MODE),
        )


init_and_migrate_db()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload both forensic detector models on startup without failing if offline."""
    await run_in_threadpool(load_detector)
    yield


app = FastAPI(title="DeepGuard AI API", version="2.1", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=str(UPLOAD_DIR)), name="media")


def _parse_json(raw: str | None, fallback: list | dict | None):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def _unlink_media_url(media_url: str | None, expected_dir: Path) -> None:
    """Safely remove a stored upload or heatmap file referenced by a /media/... URL."""
    if not media_url:
        return
    filename = Path(media_url).name
    if not filename:
        return
    target = (expected_dir / filename).resolve()
    base = expected_dir.resolve()
    if target.parent == base and target.exists() and target.is_file():
        target.unlink()


def _serialize_row(row: sqlite3.Row, include_details: bool = False) -> dict:
    item = {
        "id": row["id"],
        "filename": row["filename"],
        "uploaded_at": row["uploaded_at"],
        "media_type": row["media_type"],
        "result": row["result"],
        "confidence": row["confidence"],
        "mode": row["mode"],
        "preview_url": row["file_path"],
        "heatmap": row["heatmap_path"],
    }
    if include_details:
        item.update(
            {
                "file_path": row["file_path"],
                "explanation": row["explanation"],
                "regions": _parse_json(row["regions_json"], []),
                "frame_analysis": _parse_json(row["frame_analysis_json"], []),
                "model_breakdown": _parse_json(row["model_breakdown_json"], None),
            }
        )
    return item


@app.get("/api/health")
def health():
    status = get_detector_status()
    if status["model_mode"] == "live":
        return {
            "status": "online",
            "model_mode": "live",
            "model_name": status["model_name"],
            "general_model": status["general_model"],
            "face_model": status["face_model"],
            "device": status["device"],
            "message": f"Live ensemble ready ({status['model_name']})",
        }
    return {
        "status": "online",
        "model_mode": "demo",
        "model_name": status["model_name"],
        "general_model": status["general_model"],
        "face_model": status["face_model"],
        "device": status["device"],
        "message": "Pretrained models unavailable — running in safe demo fallback mode",
        "detail": status["error"],
    }


@app.post("/api/auth/login")
def login(payload: dict):
    email = (payload.get("email") or "").strip()
    password = payload.get("password") or ""
    if not email or not password:
        raise HTTPException(400, "Email and password are required")
    display_name = email.split("@")[0].replace(".", " ").replace("_", " ").title()
    return {
        "token": "demo-session-token",
        "user": {"name": display_name, "email": email},
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    original_name = file.filename or "upload"
    ext = Path(original_name).suffix.lower()
    content_type = (file.content_type or "").lower()

    media_type = ALLOWED_MIME_TYPES.get(content_type)
    if not media_type and content_type in ("", "application/octet-stream"):
        media_type = ALLOWED_EXTENSIONS.get(ext)
    if not media_type:
        raise HTTPException(400, "Unsupported format. Upload JPG, PNG, MP4, MOV or AVI.")

    if ext not in ALLOWED_EXTENSIONS:
        ext = ".jpg" if media_type == "image" else ".mp4"

    safe_name = f"{uuid.uuid4().hex}{ext}"
    path = UPLOAD_DIR / safe_name

    # Stream file with strict server-side 100 MB limit enforcement
    total_bytes = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    out.close()
                    if path.exists():
                        path.unlink()
                    raise HTTPException(413, "File exceeds the 100 MB upload limit.")
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise HTTPException(500, f"Failed to save uploaded media: {exc}") from exc

    if total_bytes == 0:
        if path.exists():
            path.unlink()
        raise HTTPException(400, "Uploaded file is empty.")

    analysis = await run_in_threadpool(analyze_media, path, media_type)

    record_id = uuid.uuid4().hex
    uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    file_url = f"/media/{safe_name}"
    heatmap_url = analysis.get("heatmap")
    regions = analysis.get("regions") or []
    frame_analysis = analysis.get("frame_analysis") or []
    model_breakdown = analysis.get("model_breakdown")

    with db() as conn:
        conn.execute(
            """INSERT INTO analyses (
                id, filename, uploaded_at, media_type, result, confidence,
                mode, explanation, file_path, heatmap_path, regions_json,
                frame_analysis_json, model_breakdown_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record_id,
                original_name,
                uploaded_at,
                media_type,
                analysis["result"],
                analysis["confidence"],
                analysis["mode"],
                analysis["explanation"],
                file_url,
                heatmap_url,
                json.dumps(regions),
                json.dumps(frame_analysis),
                json.dumps(model_breakdown) if model_breakdown is not None else None,
            ),
        )

    return {
        "id": record_id,
        "filename": original_name,
        "uploaded_at": uploaded_at,
        "media_type": media_type,
        "result": analysis["result"],
        "confidence": analysis["confidence"],
        "mode": analysis["mode"],
        "explanation": analysis["explanation"],
        "file_path": file_url,
        "preview_url": file_url,
        "heatmap": heatmap_url,
        "regions": regions,
        "frame_analysis": frame_analysis,
        "model_breakdown": model_breakdown,
    }


@app.get("/api/history")
def history():
    with db() as conn:
        rows = conn.execute("SELECT * FROM analyses ORDER BY uploaded_at DESC").fetchall()
    return [_serialize_row(r, include_details=False) for r in rows]


@app.get("/api/history/{record_id}")
def get_history_record(record_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id=?", (record_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Analysis record not found")
    return _serialize_row(row, include_details=True)


@app.post("/api/history/{record_id}/reanalyze")
async def reanalyze_record(record_id: str):
    """Re-run an existing stored upload through the current multi-model forensic ensemble."""
    with db() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id=?", (record_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Analysis record not found")

    media_filename = Path(row["file_path"]).name if row["file_path"] else ""
    disk_path = (UPLOAD_DIR / media_filename).resolve()
    if not media_filename or disk_path.parent != UPLOAD_DIR.resolve() or not disk_path.exists():
        raise HTTPException(404, "Stored media file not found on disk")

    media_type = row["media_type"] or (
        "video" if disk_path.suffix.lower() in (".mp4", ".mov", ".avi") else "image"
    )
    analysis = await run_in_threadpool(analyze_media, disk_path, media_type)

    old_heatmap = row["heatmap_path"]
    new_heatmap = analysis.get("heatmap")
    if old_heatmap and old_heatmap != new_heatmap:
        _unlink_media_url(old_heatmap, HEATMAP_DIR)

    regions = analysis.get("regions") or []
    frame_analysis = analysis.get("frame_analysis") or []
    model_breakdown = analysis.get("model_breakdown")
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    with db() as conn:
        conn.execute(
            """UPDATE analyses SET
                uploaded_at=?, media_type=?, result=?, confidence=?, mode=?,
                explanation=?, heatmap_path=?, regions_json=?,
                frame_analysis_json=?, model_breakdown_json=?
               WHERE id=?""",
            (
                updated_at,
                media_type,
                analysis["result"],
                analysis["confidence"],
                analysis["mode"],
                analysis["explanation"],
                new_heatmap,
                json.dumps(regions),
                json.dumps(frame_analysis),
                json.dumps(model_breakdown) if model_breakdown is not None else None,
                record_id,
            ),
        )
        updated_row = conn.execute("SELECT * FROM analyses WHERE id=?", (record_id,)).fetchone()

    return _serialize_row(updated_row, include_details=True)


@app.delete("/api/history/{record_id}")
def delete_record(record_id: str):
    with db() as conn:
        row = conn.execute(
            "SELECT file_path, heatmap_path FROM analyses WHERE id=?",
            (record_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Analysis record not found")
        _unlink_media_url(row["file_path"], UPLOAD_DIR)
        _unlink_media_url(row["heatmap_path"], HEATMAP_DIR)
        conn.execute("DELETE FROM analyses WHERE id=?", (record_id,))
    return {"success": True}


@app.get("/api/stats")
def stats():
    with db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
        real = conn.execute("SELECT COUNT(*) FROM analyses WHERE result='REAL'").fetchone()[0]
        fake = conn.execute("SELECT COUNT(*) FROM analyses WHERE result='FAKE'").fetchone()[0]
        inconclusive = conn.execute(
            "SELECT COUNT(*) FROM analyses WHERE result='INCONCLUSIVE'"
        ).fetchone()[0]
        avg = conn.execute(
            "SELECT AVG(confidence) FROM analyses WHERE confidence IS NOT NULL"
        ).fetchone()[0]
    status = get_detector_status()
    return {
        "total": total,
        "real": real,
        "fake": fake,
        "inconclusive": inconclusive,
        "accuracy": round(avg, 1) if avg is not None else None,
        "model_mode": status["model_mode"],
    }
