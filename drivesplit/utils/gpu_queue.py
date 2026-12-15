"""Sequential Workstation GPU Job Queue (Integration Rule 2).

Daytime slots are for coding and short unit tests (5-20 cached frames).
Long PPO training runs, CUDA profiling sweeps, and multi-seed CARLA rollouts
run sequentially on the shared 24 GB+ GPU workstation through this file-locked
FIFO queue so concurrent jobs never crash VRAM.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union


@dataclass
class GPUJob:
    job_id: str
    member: str
    job_type: str  # "train_ppo" | "carla_eval" | "profile" | "causal_audit" | "other"
    command: List[str]
    status: str = "queued"  # queued | running | completed | failed | cancelled
    created_utc: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    exit_code: Optional[int] = None
    log_file: str = ""
    notes: str = ""


class WorkstationGPUQueue:
    """File-locked sequential FIFO queue for the shared workstation GPU."""

    def __init__(self, queue_dir: Union[str, Path] = ".gpu_queue") -> None:
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_file = self.queue_dir / "jobs.json"
        self.lock_file = self.queue_dir / "queue.lock"
        self.logs_dir = self.queue_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _read_jobs_unlocked(self) -> List[GPUJob]:
        if not self.jobs_file.exists():
            return []
        raw = json.loads(self.jobs_file.read_text(encoding="utf-8"))
        return [GPUJob(**item) for item in raw]

    def _write_jobs_unlocked(self, jobs: List[GPUJob]) -> None:
        tmp = self.jobs_file.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(j) for j in jobs], indent=2), encoding="utf-8")
        tmp.replace(self.jobs_file)

    def submit(
        self,
        *,
        member: str,
        job_type: str,
        command: List[str],
        notes: str = "",
    ) -> GPUJob:
        """Append a job to the workstation FIFO queue."""
        if not command:
            raise ValueError("Job command cannot be empty.")
        job_id = f"{member.lower()}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = GPUJob(
            job_id=job_id,
            member=member.upper(),
            job_type=job_type,
            command=list(command),
            status="queued",
            created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            log_file=str(self.logs_dir / f"{job_id}.log"),
            notes=notes,
        )
        with self.lock_file.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                jobs = self._read_jobs_unlocked()
                jobs.append(job)
                self._write_jobs_unlocked(jobs)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        return job

    def list_jobs(self, status: Optional[str] = None) -> List[GPUJob]:
        with self.lock_file.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
            try:
                jobs = self._read_jobs_unlocked()
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        if status is not None:
            return [j for j in jobs if j.status == status]
        return jobs

    def cancel(self, job_id: str) -> bool:
        with self.lock_file.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                jobs = self._read_jobs_unlocked()
                for j in jobs:
                    if j.job_id == job_id and j.status == "queued":
                        j.status = "cancelled"
                        j.finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        self._write_jobs_unlocked(jobs)
                        return True
                return False
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def run_next(self, *, gpu_id: int = 0, cwd: Optional[Union[str, Path]] = None) -> Optional[GPUJob]:
        """Claim and sequentially execute the oldest queued job under an exclusive GPU lock."""
        exec_lock_path = self.queue_dir / f"gpu_{gpu_id}.exec.lock"
        with exec_lock_path.open("a+", encoding="utf-8") as gpu_lock:
            # Exclusive lock guarantees only ONE GPU job runs at a time on this workstation.
            fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX)
            try:
                selected: Optional[GPUJob] = None
                with self.lock_file.open("a+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                    try:
                        jobs = self._read_jobs_unlocked()
                        for j in jobs:
                            if j.status == "queued":
                                j.status = "running"
                                j.started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                selected = j
                                self._write_jobs_unlocked(jobs)
                                break
                    finally:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

                if selected is None:
                    return None

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                log_path = Path(selected.log_file)
                log_path.parent.mkdir(parents=True, exist_ok=True)

                with log_path.open("w", encoding="utf-8") as log_fh:
                    proc = subprocess.run(
                        selected.command,
                        cwd=str(cwd) if cwd is not None else None,
                        env=env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                exit_code = int(proc.returncode)

                with self.lock_file.open("a+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                    try:
                        jobs = self._read_jobs_unlocked()
                        for j in jobs:
                            if j.job_id == selected.job_id:
                                j.exit_code = exit_code
                                j.status = "completed" if exit_code == 0 else "failed"
                                j.finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                selected = j
                                break
                        self._write_jobs_unlocked(jobs)
                    finally:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                return selected
            finally:
                fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_UN)

    def drain(self, *, gpu_id: int = 0, cwd: Optional[Union[str, Path]] = None) -> List[GPUJob]:
        """Sequentially run all queued jobs until the queue is empty."""
        finished: List[GPUJob] = []
        while True:
            job = self.run_next(gpu_id=gpu_id, cwd=cwd)
            if job is None:
                break
            finished.append(job)
        return finished
