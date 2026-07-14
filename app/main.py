"""
Training-as-a-Service — FastAPI application entry point.

Creates the app and wires up the routers. Milestone A is now in place:
  - POST /train        (routers/train.py)  — start a run on the C++ Step 0 binary
  - GET  /jobs         (routers/jobs.py)   — list jobs
  - GET  /jobs/{id}    (routers/jobs.py)   — poll one job's status/output
  - GET  /health                            — liveness probe

The actual job store and training logic live in the service layer
(services/training.py). Later milestones (a real queue, a separate worker, a
database, S3 artifacts) build on this. See BUSINESS_LOGIC.md for the plan.

Run locally with:
    source .venv/bin/activate
    uvicorn main:app --reload

Then open http://localhost:8000/docs
"""

from routers.jobs import router as jobs_router
from routers.train import router as train_router

from fastapi import FastAPI



app = FastAPI(
    title="Neural Computing — Training as a Service",
    description="API to launch and track training runs on the C++ neural models.",
    version="0.1.0",
)

app.include_router(train_router)
app.include_router(jobs_router)


@app.get("/health")
def health():
    """Liveness probe. Returns 200 while the service is running."""
    return {"status": "ok"}
