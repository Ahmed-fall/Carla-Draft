"""Member 6: Shared 10K Offline SimLingo DataLoader.

All members (M2 warm-start, M3 PPO training, M4 LoRA/offline Pareto, M5 causal
audit, M6 profiling) MUST use this shared DataLoader so splits, preprocessing,
and seeds are identical across the team (Phase 0 gate).

Includes a `SyntheticOfflineDataset` fallback so every team member can run
smoke tests before downloading the 2-3 Hugging Face shards (~10K frames, 15-20 GB).
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from drivesplit.offline_data import frame_path


class SyntheticOfflineDataset:
    """Deterministic synthetic dataset matching the SimLingo offline sample schema."""

    def __init__(
        self,
        num_samples: int = 32,
        image_size: Tuple[int, int] = (448, 448),
        num_tiles: int = 2,
        seed: int = 42,
    ) -> None:
        import torch  # type: ignore

        self.num_samples = int(num_samples)
        self.image_size = image_size
        self.num_tiles = int(num_tiles)
        self.seed = int(seed)
        self._gen = torch.Generator().manual_seed(self.seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch  # type: ignore

        g = torch.Generator().manual_seed(self.seed + idx)
        h, w = self.image_size
        images = torch.randn((self.num_tiles, 3, h, w), generator=g)
        ego_state = torch.tensor([8.0 + (idx % 10), 0.0, 0.0, 0.0], dtype=torch.float32)
        target_points = torch.tensor([[15.0, 0.0], [30.0, 1.5]], dtype=torch.float32)
        gt_path = torch.stack(
            [torch.linspace(1.0, 20.0, 10), torch.zeros(10)], dim=-1
        )
        gt_speed = torch.linspace(1.0, 10.0, 10)
        return {
            "frame_id": f"synthetic_{idx:06d}",
            "images": images,
            "ego_state": ego_state,
            "target_points": target_points,
            "gt_path_waypoints": gt_path,
            "gt_speed_waypoints": gt_speed,
        }


class SimLingoOfflineDataset:
    """Read the pinned Kaggle manifest lazily using SimLingo's native transform."""

    def __init__(
        self, data_dir: Union[str, Path], max_frames: Optional[int] = 10000,
        *, manifest: Optional[Union[str, Path]] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest = Path(manifest) if manifest is not None else self.data_dir / "manifest_10000.csv"
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        with self.manifest.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"sample_id", "route_id", "frame_id", "image_path", "metadata_path", "source_shard"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Invalid M6 manifest header: {self.manifest}")
            self.records = list(reader)[:max_frames]
        if not self.records:
            raise ValueError(f"M6 manifest is empty: {self.manifest}")
        if len({row["sample_id"] for row in self.records}) != len(self.records):
            raise ValueError("M6 manifest contains duplicate sample IDs")

        self.speed_waypoints = {}
        sidecar = self.manifest.with_name(self.manifest.stem + "_trajectories.jsonl")
        if sidecar.is_file():
            with sidecar.open(encoding="utf-8") as handle:
                for line in handle:
                    entry = json.loads(line)
                    self.speed_waypoints[entry["sample_id"]] = entry["speed_waypoints_xy_m"]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        from drivesplit.causal.adapters.simlingo_adapter import load_rgb_cropped, tile_image

        row = self.records[idx]
        sample_id = row["sample_id"]
        with gzip.open(frame_path(self.data_dir, row, "metadata_path"), "rt", encoding="utf-8") as handle:
            measurement = json.load(handle)
        command = int(measurement["command"])
        next_command = measurement.get("next_command")
        waypoints = self.speed_waypoints.get(sample_id)
        if waypoints is None:
            speed_waypoints = torch.full((10, 2), float("nan"))
        else:
            speed_waypoints = torch.tensor(waypoints, dtype=torch.float32)
            if speed_waypoints.shape != (10, 2) or not torch.isfinite(speed_waypoints).all():
                raise ValueError(f"Invalid speed waypoint label for {sample_id}")
        return {
            "frame_id": sample_id,
            "source_frame_id": row["frame_id"],
            "sample_id": sample_id,
            "route_id": row["route_id"],
            "images": tile_image(load_rgb_cropped(frame_path(self.data_dir, row, "image_path"))),
            "ego_state": torch.tensor([float(measurement["speed"]), 0.0, 0.0, 0.0]),
            "target_points": torch.tensor(
                [measurement["target_point"], measurement["target_point_next"]], dtype=torch.float32
            ),
            "command": command,
            "next_command": command if next_command is None else int(next_command),
            "gt_speed_waypoints": speed_waypoints,
            "has_gt_speed_waypoints": waypoints is not None,
        }


def build_offline_dataloader(
    cfg: Dict[str, Any],
    *,
    synthetic: bool = False,
    num_synthetic: int = 32,
    shuffle: bool = False,
) -> Any:
    """Construct the shared PyTorch DataLoader from unified `config.yaml`."""
    import torch
    from torch.utils.data import DataLoader  # type: ignore

    prof_cfg = cfg.get("profiling", {})
    vis_cfg = cfg.get("vision", {})
    seed = int(cfg.get("experiment", {}).get("default_seed", 42))

    if synthetic:
        img_sz = tuple(vis_cfg.get("image_size", [448, 448]))
        ds = SyntheticOfflineDataset(
            num_samples=num_synthetic,
            image_size=(int(img_sz[0]), int(img_sz[1])),
            num_tiles=int(vis_cfg.get("num_tiles", 2)),
            seed=seed,
        )
    else:
        data_dir = cfg.get("paths", {}).get("offline_data_dir", "data/simlingo_10k")
        ds = SimLingoOfflineDataset(
            data_dir=data_dir,
            max_frames=int(prof_cfg.get("max_frames", 10000)),
            manifest=cfg.get("paths", {}).get("offline_manifest"),
        )

    return DataLoader(
        ds,
        batch_size=int(prof_cfg.get("batch_size", 8)),
        shuffle=shuffle,
        num_workers=0 if synthetic else int(prof_cfg.get("num_workers", 4)),
        pin_memory=not synthetic,
        generator=torch.Generator().manual_seed(seed),
    )
