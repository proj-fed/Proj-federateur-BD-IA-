"""Ingestion jobs started from the API (POST /api/v1/ingest).

Indexing the corpus takes minutes, so the request returns 202 immediately with a job id and
the work runs in the background: `scripts/ingest.py` in a child process (its own memory for the
models, and it cannot block the event loop). One job at a time; the status and the last lines
of its output are kept in memory and the start/end are written to the audit log.
"""
from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from app.schemas import IngestJob, IngestRequest

log = logging.getLogger("app.ingest")

REPO_ROOT = Path(__file__).resolve().parents[3]
INGEST_SCRIPT = REPO_ROOT / "scripts" / "ingest.py"

_jobs: dict[str, IngestJob] = {}
_tasks: set[asyncio.Task] = set()          # keep references so tasks are not garbage collected


class IngestBusy(Exception):
    pass


def command(req: IngestRequest) -> list[str]:
    cmd = [sys.executable, str(INGEST_SCRIPT), "--collection", req.collection,
           "--chunk-size", str(req.chunk_size), "--overlap", str(req.overlap)]
    if req.recreate:
        cmd.append("--recreate")
    if req.limit_pages:
        cmd += ["--limit-pages", str(req.limit_pages)]
    return cmd


def running() -> Optional[IngestJob]:
    return next((j for j in _jobs.values() if j.status == "running"), None)


def get(job_id: str) -> Optional[IngestJob]:
    return _jobs.get(job_id)


def _run(cmd: list[str]) -> tuple[int, list[str]]:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    lines = (proc.stdout + proc.stderr).splitlines()
    return proc.returncode, [ln for ln in lines if ln.strip()][-20:]


async def _execute(job: IngestJob) -> None:
    from app.db import repository
    from app.db.database import session_factory
    try:
        code, tail = await asyncio.to_thread(_run, command(job.request))
    except Exception as exc:                      # script missing, interpreter error...
        code, tail = -1, [type(exc).__name__]
    job.return_code, job.log_tail = code, tail
    job.status = "succeeded" if code == 0 else "failed"
    job.finished_at = datetime.now(UTC)
    try:
        async with session_factory()() as db:
            await repository.audit(db, f"ingest_{job.status}",
                                   {"job_id": job.job_id, "return_code": code, "tail": tail[-5:]})
    except Exception as exc:
        log.warning("audit log not written: %s", exc)


def start(req: IngestRequest) -> IngestJob:
    if running():
        raise IngestBusy()
    job = IngestJob(job_id=uuid.uuid4().hex[:12], status="running", request=req,
                    started_at=datetime.now(UTC))
    _jobs[job.job_id] = job
    task = asyncio.create_task(_execute(job))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return job
