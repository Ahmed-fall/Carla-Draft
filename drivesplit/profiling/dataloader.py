"""Member 6: Shared Junction-Indexed 10K Offline SimLingo DataLoader Scaffold.

All members (M2 warm-start, M3 PPO training, M4 CSI/CIS/D_feas audit, M5 causal
audit, M6 profiling) MUST use this shared DataLoader so splits, preprocessing,
command tags, distance-to-junction tags, and seeds are identical across the team.

Daytime local development uses `synthetic=True` (5-20 frames, zero dataset download,
zero CARLA required). Full 10K shard training & profiling runs on the workstation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from drivesplit.interfaces import NavigationCommand


class SyntheticOfflineDataset:
    """Deterministic synthetic dataset matching the junction-indexed SimLingo schema."""

    def __init__(
        self,
        num_samples: int = 16,
        image_size: Tuple[int, int] = (448, 448),
        num_tiles: int = 2,
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.image_size = image_size
        self.num_tiles = int(num_tiles)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch  # type: ignore

        g = torch.Generator().manual_seed(self.seed + idx)
        h, w = self.image_size
        images = torch.randn((self.num_tiles, 3, h, w), generator=g)
        ego_state = torch.tensor([8.0 + (idx % 10), 0.0, 0.0, 0.0], dtype=torch.float32)

        # Cycle realistic commands and distances to junction for M3/M4/M5 unit tests
        cmd_cycle = (
            int(NavigationCommand.LEFT),
            int(NavigationCommand.STRAIGHT),
            int(NavigationCommand.RIGHT),
            int(NavigationCommand.LANE_FOLLOW),
        )
        command = torch.tensor(cmd_cycle[idx % len(cmd_cycle)], dtype=torch.long)
        dist_to_junction_m = float((idx % 4) * 15.0 + 10.0)
        is_junction_frame = dist_to_junction_m <= 60.0

        gt_path = torch.stack(
            [torch.linspace(1.0, 20.0, 10), torch.zeros(10)], dim=-1
        )
        gt_speed = torch.linspace(1.0, 10.0, 10)
        return {
            "frame_id": f"synthetic_{idx:06d}",
            "images": images,
            "ego_state": ego_state,
            "command": command,
            "distance_to_junction_m": torch.tensor(dist_to_junction_m, dtype=torch.float32),
            "is_junction_frame": torch.tensor(is_junction_frame, dtype=torch.bool),
            "gt_path_waypoints": gt_path,
            "gt_speed_waypoints": gt_speed,
        }


class SimLingoOfflineDataset:
    """Junction-indexed 10K-frame SimLingo offline shard dataset (Member 6 Phase 0).

    Expects `<data_dir>/index.jsonl` generated on the workstation by Member 6's
    shard indexer. Each JSONL entry MUST include:
      - `frame_id`, `image_path`
      - `ego_speed_mps`
      - `command` (int RoadOption ID)
      - `distance_to_junction_m` (float, >= 0)
      - `feasible_commands` (list[int], optional for junction frames)
      - `gt_path_waypoints`, `gt_speed_waypoints`
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        *,
        max_frames: int = 10000,
        junction_only: bool = False,
        junction_distance_threshold_m: float = 60.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.index_path = self.data_dir / "index.jsonl"
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Offline shard index not found at {self.index_path}. "
                "On the workstation, Member 6 downloads 2-3 shards from Hugging Face "
                "RenzKa/simlingo (~10K frames, 15-20 GB; NEVER the full 600 GB set) "
                "and builds index.jsonl tagged by command & distance_to_junction_m."
            )
        self.records: List[Dict[str, Any]] = []
        with self.index_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if junction_only:
                    dist = float(rec.get("distance_to_junction_m", 1e9))
                    if dist > junction_distance_threshold_m:
                        continue
                self.records.append(rec)
                if len(self.records) >= max_frames:
                    break

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Member 6 Phase 0 TODO: Decode front RGB frame + SimLingo tiling (2x448x448) from shard
        raise NotImplementedError(
            "Member 6 Phase 0 TODO: implement shard frame decoding in SimLingoOfflineDataset.__getitem__"
        )


def build_offline_dataloader(
    cfg: Dict[str, Any],
    *,
    synthetic: bool = False,
    num_synthetic: int = 16,
    junction_only: bool = False,
    shuffle: bool = False,
) -> Any:
    """Construct the shared PyTorch DataLoader from unified `config.yaml`."""
    from torch.utils.data import DataLoader  # type: ignore

    prof_cfg = cfg.get("profiling", {})
    vis_cfg = cfg.get("vision", {})
    seed = int(cfg.get("experiment", {}).get("default_seed", 42))

    if synthetic:
        img_sz = tuple(vis_cfg.get("image_size", [448, 448]))
        ds: Any = SyntheticOfflineDataset(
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
            junction_only=junction_only,
            junction_distance_threshold_m=float(
                prof_cfg.get("junction_distance_threshold_m", 60.0)
            ),
        )

    return DataLoader(
        ds,
        batch_size=int(prof_cfg.get("batch_size", 8)),
        shuffle=shuffle,
        num_workers=0 if synthetic else int(prof_cfg.get("num_workers", 4)),
        pin_memory=not synthetic,
    )
