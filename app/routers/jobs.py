"""Routes for reading jobs: GET /jobs and GET /jobs/{id} (the poll endpoint)."""

from fastapi import APIRouter, HTTPException

from services.training import Job, get_job, list_jobs

router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
)


@router.get("", response_model=list[Job])
def read_jobs() -> list[Job]:
    """List all jobs, most recent first."""
    return list_jobs()


@router.get("/{job_id}", response_model=Job)
def read_job(job_id: str) -> Job:
    """Poll a single job's status and captured output."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return job
