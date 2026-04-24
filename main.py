# HOW TO RUN
# ----------
#   python main.py                          # default: http://localhost:8000
#   uvicorn main:app --reload --port 8000   # dev mode with auto-reload
#
# Then open:  http://localhost:8000
# API docs:   http://localhost:8000/docs

"""RefCut AI — FastAPI server."""
from dotenv import load_dotenv
load_dotenv()  # must run before any Anthropic client is created

import os
import uuid
import asyncio
import tempfile
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from refcut.pipeline import RefCutPipeline

app = FastAPI(
    title="RefCut AI",
    description="Intelligent video editing agent — apply a reference video's style to your raw clips.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# In-memory job store  {job_id: job_dict}
jobs: dict[str, dict] = {}

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Models ──────────────────────────────────────────────────────────────────

class JobStatus(BaseModel):
    job_id: str
    status: str          # pending | running | done | error
    message: Optional[str] = None
    output_url: Optional[str] = None


# ── Helpers ──────────────────────────────────────────────────────────────────

async def _save_upload(upload: UploadFile, dest_dir: Path) -> Path:
    suffix = Path(upload.filename or "video.mp4").suffix or ".mp4"
    dest = dest_dir / f"{uuid.uuid4()}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _run_pipeline(
    job_id: str,
    reference_path: str,
    clip_paths: list[str],
    output_path: str,
) -> None:
    jobs[job_id]["status"] = "running"
    try:
        pipeline = RefCutPipeline()
        pipeline.run(
            reference_video=reference_path,
            raw_clips=clip_paths,
            output_path=output_path,
        )
        jobs[job_id]["status"] = "done"
        jobs[job_id]["output_path"] = output_path
        jobs[job_id]["output_url"] = f"/jobs/{job_id}/download"
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = str(e)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["Info"])
def root():
    return FileResponse("static/index.html")


@app.post("/edit", response_model=JobStatus, status_code=202, tags=["Edit"])
async def create_edit_job(
    background_tasks: BackgroundTasks,
    reference_video: UploadFile = File(..., description="Reference video to extract style from"),
    raw_clips: list[UploadFile] = File(..., description="Raw clips to apply style to"),
):
    """
    Upload a reference video and one or more raw clips.
    Returns a job_id you can poll at GET /jobs/{job_id}.
    Download the result at GET /jobs/{job_id}/download once status is 'done'.
    """
    if not raw_clips:
        raise HTTPException(status_code=422, detail="At least one raw clip is required")

    job_id = str(uuid.uuid4())
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir()

    # Save uploads
    ref_path = await _save_upload(reference_video, job_dir)
    clip_paths = []
    for clip in raw_clips:
        p = await _save_upload(clip, job_dir)
        clip_paths.append(str(p))

    output_path = str(OUTPUT_DIR / f"{job_id}.mp4")

    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "message": None,
        "output_path": None,
        "output_url": None,
    }

    background_tasks.add_task(
        _run_pipeline, job_id, str(ref_path), clip_paths, output_path
    )

    return JobStatus(job_id=job_id, status="pending")


@app.get("/jobs/{job_id}", response_model=JobStatus, tags=["Edit"])
def get_job_status(job_id: str):
    """Poll the status of an edit job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        message=job.get("message"),
        output_url=job.get("output_url"),
    )


@app.get("/jobs/{job_id}/download", tags=["Edit"])
def download_result(job_id: str):
    """Download the rendered output video."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not ready — status: {job['status']}")
    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    fname = f"refcut_{job_id[:8]}.mp4"
    return FileResponse(
        output_path,
        media_type="video/mp4",
        headers={
            # inline allows phones to play in-browser; attachment forces download
            "Content-Disposition": f'inline; filename="{fname}"',
            # Required for video seeking on iOS Safari
            "Accept-Ranges": "bytes",
        },
    )


@app.get("/jobs", tags=["Edit"])
def list_jobs():
    """List all jobs and their statuses."""
    return [
        {"job_id": jid, "status": j["status"]}
        for jid, j in jobs.items()
    ]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
