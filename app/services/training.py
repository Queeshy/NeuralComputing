"""
Training service — Step 0, now with real parameters.

The "service layer": it owns the job store and the logic that actually runs a
training run. Routers call into here; they never touch the C++ binary or the
store directly. This is the seam where later milestones swap pieces out:
  - Milestone B moves the run onto a separate worker (this returns immediately).
  - Milestone C swaps the in-memory dict for a database.

Everything here is deliberately synchronous for now: `start_training` runs the
C++ binary inline and only returns once it's `succeeded`/`failed`.

The request params now DRIVE the run: they're passed to the binary as CLI flags
(`--dataset/--lr/--epochs/--seed`), and the binary's final `RESULT {...}` line is
parsed back into `job.metrics`. Note: `xor` is not linearly separable, so a single
neuron tops out around ~50% accuracy on it — that's the expected Rung 0 result,
not a bug. Use `blobs` to see accuracy actually climb with more epochs.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

# The Step 0 binary lives at <repo>/Step0/nn. Resolve it relative to THIS file
# (app/services/training.py -> parents[2] is the repo root) so it works no matter
# what directory uvicorn is started from.
BINARY_PATH = Path(__file__).resolve().parents[2] / "Step0" / "nn"

# How long we let a training run go before giving up (seconds).
TRAIN_TIMEOUT = 120


def _now() -> datetime:
    return datetime.now(timezone.utc)


class TrainRequest(BaseModel):
    """Parameters a caller submits to start a training run.

    `dataset` is validated by the binary (unknown names fail the job with a clear
    error) — the service stays model-agnostic and doesn't hardcode the list.
    """

    dataset: str = "xor"  # xor | tiny | blobs
    learning_rate: float = 0.5
    epochs: int = 500
    seed: int = 42


class Job(BaseModel):
    """The one object the whole system revolves around.

    `status` is the heart of it: it moves queued -> running -> succeeded/failed,
    and it's what a client polls to know when the result is ready.
    """

    id: str
    status: str  # queued | running | succeeded | failed
    params: TrainRequest
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    metrics: dict | None = None  # parsed from the binary's RESULT line
    output: str | None = None  # captured stdout — the "artifact" for now
    error: str | None = None


# In-memory job store. Milestone C replaces this with a database.
_JOBS: dict[str, Job] = {}


def _parse_result(stdout: str) -> dict | None:
    """Pull the machine-readable metrics out of the binary's stdout.

    The binary prints one `RESULT {...json...}` line at the end. We scan from the
    bottom and take the last match (robust habit — nothing else uses that prefix).
    """
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT "):
            try:
                return json.loads(line[len("RESULT ") :])
            except json.JSONDecodeError:
                return None
    return None


def start_training(req: TrainRequest) -> Job:
    """Create a job, run the C++ binary synchronously, and return the finished job.

    In Milestone B this would enqueue the job and return immediately with status
    `queued`, and a separate worker would do the run.
    """
    job = Job(id=str(uuid.uuid4()), status="queued", params=req, created_at=_now())
    _JOBS[job.id] = job

    # --- the "worker" work, done inline for now ---
    job.status = "running"
    job.started_at = _now()
    cmd = [
        str(BINARY_PATH),
        "--dataset", req.dataset,
        "--lr", str(req.learning_rate),
        "--epochs", str(req.epochs),
        "--seed", str(req.seed),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TRAIN_TIMEOUT,
        )
        job.exit_code = result.returncode
        job.output = result.stdout
        if result.returncode == 0:
            job.metrics = _parse_result(result.stdout)
            job.status = "succeeded"
        else:
            job.status = "failed"
            # the binary writes a helpful reason to stderr for bad config
            job.error = result.stderr.strip() or f"binary exited with code {result.returncode}"
    except FileNotFoundError:
        job.status = "failed"
        job.error = f"training binary not found at {BINARY_PATH}"
    except subprocess.TimeoutExpired:
        job.status = "failed"
        job.error = f"training timed out after {TRAIN_TIMEOUT}s"
    finally:
        job.finished_at = _now()

    return job


def get_job(job_id: str) -> Job | None:
    """Look up a job by id, or None if it doesn't exist."""
    return _JOBS.get(job_id)


def list_jobs() -> list[Job]:
    """All jobs, most recent first."""
    return sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)
