"""FastAPI route definitions."""

import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.config import UPLOAD_DIR
from app.database import get_db
from app.models import Job, AgentOutput, Image as ImageModel
from app.schemas import JobResponse, JobSummary
from app.agents.pipeline import run_pipeline

router = APIRouter()


def _run_job(job_id: str, user_prompt: str, image_path: str):
    """Background task that runs the full agent pipeline and persists results."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.id == job_id).first()
        job.status = "processing"
        db.commit()

        result = run_pipeline(job_id, user_prompt, image_path)

        # Save agent outputs
        for log in result["agent_logs"]:
            db.add(AgentOutput(
                job_id=job_id,
                agent_name=log["agent_name"],
                output_text=log["output_text"],
            ))

        # Save edited image reference
        if result.get("edited_image_path"):
            db.add(ImageModel(
                job_id=job_id,
                image_type="edited",
                file_path=result["edited_image_path"],
            ))

        job.status = result["status"]
        db.commit()

    except Exception as e:
        job = db.query(Job).filter(Job.id == job_id).first()
        if job:
            job.status = "failed"
            db.add(AgentOutput(
                job_id=job_id,
                agent_name="system",
                output_text=f"Error: {str(e)}",
            ))
            db.commit()
    finally:
        db.close()


@router.post("/edit", response_model=JobSummary)
async def create_edit_job(
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload an image and a text prompt to start an agentic editing pipeline."""
    job_id = str(uuid.uuid4())

    # Save uploaded file
    ext = Path(image.filename).suffix or ".png"
    upload_path = str(UPLOAD_DIR / f"{job_id}{ext}")
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # Create DB records
    job = Job(id=job_id, user_prompt=prompt, status="pending")
    db.add(job)
    db.add(ImageModel(job_id=job_id, image_type="original", file_path=upload_path))
    db.commit()
    db.refresh(job)

    # Run pipeline in background
    background_tasks.add_task(_run_job, job_id, prompt, upload_path)

    return job


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str, db: Session = Depends(get_db)):
    """Get full details of a specific job including agent outputs and images."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/history", response_model=list[JobSummary])
def list_jobs(skip: int = 0, limit: int = 20, db: Session = Depends(get_db)):
    """List all past editing jobs."""
    return db.query(Job).order_by(Job.created_at.desc()).offset(skip).limit(limit).all()
