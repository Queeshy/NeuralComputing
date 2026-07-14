"""Route for starting a training run: POST /train."""

from fastapi import APIRouter

from services.training import Job, TrainRequest, start_training

router = APIRouter(tags=["train"])


@router.post("/train", response_model=Job, status_code=201)
def train(req: TrainRequest) -> Job:
    """Start a training run.

    Milestone A: creates the job and runs the C++ binary synchronously, so the
    returned job is already `succeeded`/`failed`. (In Milestone B this returns
    immediately with status `queued` and a worker does the run — the client then
    polls GET /jobs/{id}.)
    """
    return start_training(req)
