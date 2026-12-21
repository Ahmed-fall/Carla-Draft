"""Live mode (``DEMO_MODE=live``, stretch goal of #19): one inference job at a time.

* a single worker thread; ``submit`` rejects a new job while one is queued or running (HTTP 409)
* a job that has not finished after ``timeout_s`` (60 s) is reported as ``timeout``; the worker stays
  busy until the model call returns (a running GPU call cannot be interrupted safely)
* the runner writes its result into the database (``predictions``, ``source="live"``), so a second
  request for the same (frame, method, rho) is served from the cache

The runner is ``precompute.LivePredictor`` on a GPU machine; tests inject a fake one.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

Runner = Callable[[str, str, float], None]  # (frame_id, method, rho) -> writes the prediction row


class Busy(RuntimeError):
    pass


@dataclass
class Job:
    job_id: str
    frame_id: str
    method: str
    rho: float
    created: float = field(default_factory=time.monotonic)
    started: Optional[float] = None
    future: Optional[Future] = None
    cached: bool = False


class LiveQueue:
    def __init__(self, runner_factory: Callable[[], Runner], *, timeout_s: float = 60.0) -> None:
        self._runner_factory = runner_factory
        self._runner: Optional[Runner] = None
        self.timeout_s = float(timeout_s)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="demo-live")
        self._lock = threading.Lock()
        self.jobs: Dict[str, Job] = {}

    def busy(self) -> bool:
        return any(j.future is not None and not j.future.done() for j in self.jobs.values())

    def _run(self, job: Job) -> None:
        job.started = time.monotonic()
        if self._runner is None:
            self._runner = self._runner_factory()  # loads SimLingo once, on the worker thread
        self._runner(job.frame_id, job.method, job.rho)

    def submit(self, frame_id: str, method: str, rho: float, *, cached: bool = False) -> Job:
        with self._lock:
            job = Job(uuid.uuid4().hex[:12], frame_id, method, rho, cached=cached)
            if not cached:
                if self.busy():
                    raise Busy("a live inference job is already running; retry when it finishes")
                job.future = self._pool.submit(self._run, job)
            self.jobs[job.job_id] = job
            return job

    def status(self, job: Job) -> str:
        if job.cached:
            return "done"
        fut = job.future
        assert fut is not None
        if fut.done():
            return "error" if fut.exception() is not None else "done"
        if job.started is None:
            return "queued"
        return "timeout" if time.monotonic() - job.started > self.timeout_s else "running"

    def error(self, job: Job) -> Optional[str]:
        if job.future is not None and job.future.done() and job.future.exception() is not None:
            return f"{type(job.future.exception()).__name__}: {job.future.exception()}"
        if self.status(job) == "timeout":
            return f"no result after {self.timeout_s:.0f} s"
        return None

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
