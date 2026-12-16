"""Resumable runs: per-frame rows are saved in parts so a crash loses at most ``flush_every`` frames.

Layout under ``<results_dir>/<run_id>/``: ``parts/meta.json`` (the run settings) and
``parts/part_00000.parquet`` ... While parts exist the run is unfinished; rerunning with the same
run_id skips the frames already saved, after checking that the settings in meta.json are the same.
``finalize`` writes ``frames.parquet`` from all parts and removes ``parts/``; a finished run is never
reopened.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

from drivesplit.causal.io import FRAME_FIELDS, write_frames

_NUMERIC = {"ade_p", "fde_p", "ade_w", "fde_w", "ms_per_frame", "rho_target", "rho_vit_realized",
            "rho_llm_realized", "donor_speed"}


def _jsonable(meta: Mapping[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(meta, sort_keys=True, default=str))


def _clean(value: Any, key: str) -> Any:
    """Parquet round trip: NaN in non-numeric columns back to None, arrays back to lists."""
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
        if isinstance(value, list):
            value = [v.tolist() if hasattr(v, "tolist") else v for v in value]
    if key not in _NUMERIC and isinstance(value, float) and math.isnan(value):
        return None
    return value


def read_parquet_rows(paths):
    import pandas as pd

    df = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    return [{k: _clean(v, k) for k, v in row.items()} for row in df.to_dict("records")]


def checkpoint_identity(path):
    """Record file identity so an overwritten checkpoint invalidates an audit resume."""
    if not path or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class RunParts:
    def __init__(self, results_dir: Union[str, Path], run_id: str, meta: Mapping[str, Any], *,
                 flush_every: int = 25, required_fields: Sequence[str] = FRAME_FIELDS):
        self.run_dir = Path(results_dir) / run_id
        self.parts = self.run_dir / "parts"
        self.run_id = run_id
        self.flush_every = max(1, int(flush_every))
        self.required_fields = tuple(required_fields)
        if (self.run_dir / "frames.parquet").exists():
            raise FileExistsError(f"{self.run_dir / 'frames.parquet'} exists: run {run_id} is finished; use a new run_id")
        self.parts.mkdir(parents=True, exist_ok=True)
        meta = _jsonable(meta)
        meta_path = self.parts / "meta.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            diff = sorted(k for k in set(old) | set(meta) if old.get(k) != meta.get(k))
            if diff:
                raise ValueError(f"cannot resume {run_id}: settings changed ({', '.join(diff)}); use a new run_id")
        else:
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        self._buffer: List[Dict[str, Any]] = []
        self._buffer_ids: List[str] = []
        self._done = self._saved_ids()

    def _part_files(self) -> List[Path]:
        return sorted(self.parts.glob("part_*.parquet"))

    def _saved_ids(self) -> Set[str]:
        import pandas as pd

        ids: Set[str] = set()
        for f in self._part_files():
            ids |= set(pd.read_parquet(f, columns=["frame_id"])["frame_id"])
        return ids

    def done_ids(self) -> Set[str]:
        return set(self._done) | set(self._buffer_ids)

    def add(self, frame_id: str, rows: Iterable[Mapping[str, Any]]) -> None:
        if frame_id in self.done_ids():
            raise ValueError(f"frame {frame_id} is already saved in run {self.run_id}")
        self._buffer += [dict(r) for r in rows]
        self._buffer_ids.append(frame_id)
        if len(self._buffer_ids) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        import pandas as pd

        path = self.parts / f"part_{len(self._part_files()):05d}.parquet"
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(self._buffer).to_parquet(tmp, index=False)
        tmp.replace(path)  # a crash mid-write never leaves a half part
        self._done |= set(self._buffer_ids)
        self._buffer, self._buffer_ids = [], []

    def load_rows(self) -> List[Dict[str, Any]]:
        self.flush()
        files = self._part_files()
        return read_parquet_rows(files) if files else []

    def finalize(self, rows: Optional[List[Dict[str, Any]]] = None) -> Path:
        rows = self.load_rows() if rows is None else rows
        out = write_frames(rows, self.run_dir.parent, self.run_id, required_fields=self.required_fields)
        shutil.copy(self.parts / "meta.json", self.run_dir / "run_meta.json")
        shutil.rmtree(self.parts)
        return out
