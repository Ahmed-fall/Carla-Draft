"""Member 3: SimLingo front-camera geometry and the token-region grids the budget policy acts on.

Every constant here is taken from SimLingo at the pinned commit (743b243, see docs/m3/design.md D.1):

* camera: ``team_code/config_simlingo.py`` L55-60: mount ``(-1.5, 0.0, 2.0)`` m in the ego frame,
  no rotation, 1024 x 512 px, horizontal FOV 110 deg.
* projection: ``dataset_generation/language_labels/utils.py`` (``build_projection_matrix``,
  ``project_all_corners``): pinhole K with ``f = W / (2 tan(fov / 2))``, principal point at the
  image centre, box corners from the actor origin up to ``2 * extent_z``.
* crop: ``dataloader/dataset_base.py`` L467 keeps the top ``int(H - (H * 4.8) // 16)`` = 359 rows
  (the bonnet is removed), then ``dynamic_preprocess`` resizes 1024 x 359 to 896 x 448 without
  preserving the aspect ratio and cuts two 448 x 448 tiles, left tile first.

Ego frame (CARLA, left-handed): x forward, y right, z up, origin at the ego actor origin (ground).
Image: u to the right, v down.

Token grids on the 896 x 448 canvas (two tiles side by side, as M2's ``_prepare_image`` lays them):

* coarse 28 px grid: 16 x 32 = 512 cells = SimLingo's 512 LLM image tokens (rho = 1);
* super 56 px grid: 8 x 16 = 128 regions. Each region is either kept at 28 px (4 tokens) or merged
  into one 56 px token. The budget policy decides this per region, so the realised budget is
  ``rho = (n_regions + 3 * n_kept) / base_num_tokens`` (``budget_from_kept``).

Region indices are row-major over the whole canvas (M2's ``merge_scores_56`` order).
M5's ``split_mask`` uses tile-major order (tile, then 8 x 8 raster); ``canvas_to_tile_major`` and
``tile_major_to_canvas`` convert between the two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

# SimLingo constants (pinned commit 743b243).
SIMLINGO_IMAGE_WH: Tuple[int, int] = (1024, 512)
SIMLINGO_FOV_DEG: float = 110.0
SIMLINGO_CAMERA_XYZ: Tuple[float, float, float] = (-1.5, 0.0, 2.0)
SIMLINGO_CROP_FRACTION: float = 4.8 / 16.0
SIMLINGO_CANVAS_WH: Tuple[int, int] = (896, 448)
SIMLINGO_TILE: int = 448
SIMLINGO_N_TILES: int = 2


def simlingo_crop_height(image_height: int = SIMLINGO_IMAGE_WH[1]) -> int:
    """Rows kept by SimLingo's bonnet crop: ``int(H - (H * 4.8) // 16)`` (359 for H = 512)."""
    return int(image_height - (image_height * 4.8) // 16)


@dataclass(frozen=True)
class CameraModel:
    """Pinhole front camera with SimLingo's crop, in normalised canvas coordinates.

    ``project`` returns ``(un, vn, valid)`` where ``un, vn`` are in ``[0, 1)`` across the cropped
    image (and therefore across any canvas it is resized to), and ``valid`` is False for points
    behind the camera or outside the cropped image.
    """

    width: int = SIMLINGO_IMAGE_WH[0]
    height: int = SIMLINGO_IMAGE_WH[1]
    fov_deg: float = SIMLINGO_FOV_DEG
    cam_xyz: Tuple[float, float, float] = SIMLINGO_CAMERA_XYZ
    crop_height: Optional[int] = None  # None -> SimLingo rule
    min_depth_m: float = 0.5

    @property
    def focal_px(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))

    @property
    def kept_rows(self) -> int:
        return simlingo_crop_height(self.height) if self.crop_height is None else int(self.crop_height)

    def project_px(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ego-frame points ``[..., 3]`` -> pixel ``(u, v)`` in the full 1024 x 512 image and depth."""
        pts = np.asarray(pts, dtype=np.float64)
        depth = pts[..., 0] - self.cam_xyz[0]
        safe = np.where(depth > self.min_depth_m, depth, np.nan)
        f = self.focal_px
        u = self.width / 2.0 + f * (pts[..., 1] - self.cam_xyz[1]) / safe
        v = self.height / 2.0 - f * (pts[..., 2] - self.cam_xyz[2]) / safe
        return u, v, depth

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v, depth = self.project_px(pts)
        un = u / float(self.width)
        vn = v / float(self.kept_rows)
        valid = (depth > self.min_depth_m) & np.isfinite(un) & np.isfinite(vn)
        valid &= (un >= 0.0) & (un < 1.0) & (vn >= 0.0) & (vn < 1.0)
        return un, vn, valid


DEFAULT_CAMERA = CameraModel()


@dataclass(frozen=True)
class RegionGrid:
    """Super-region grid (56 px) over the canvas, plus the coarse (28 px) grid under it."""

    rows: int = 8
    cols: int = 16
    n_tiles: int = SIMLINGO_N_TILES

    @property
    def n_regions(self) -> int:
        return self.rows * self.cols

    @property
    def coarse_hw(self) -> Tuple[int, int]:
        return (2 * self.rows, 2 * self.cols)

    @property
    def n_coarse(self) -> int:
        return 4 * self.n_regions

    @classmethod
    def from_canvas(cls, height: int, width: int, n_tiles: int = 1, region_px: int = 56) -> "RegionGrid":
        """Grid for a canvas padded up to a multiple of ``region_px`` (M2 pads to /56)."""
        rows = max(1, -(-int(height) // region_px))
        cols = max(1, -(-int(width) // region_px))
        return cls(rows=rows, cols=cols, n_tiles=max(1, int(n_tiles)))

    def cell_of(self, un: np.ndarray, vn: np.ndarray, *, coarse: bool = False) -> np.ndarray:
        """Row-major cell index for normalised coordinates (callers pass valid points only)."""
        rows, cols = self.coarse_hw if coarse else (self.rows, self.cols)
        r = np.clip(np.floor(np.asarray(vn) * rows).astype(np.int64), 0, rows - 1)
        c = np.clip(np.floor(np.asarray(un) * cols).astype(np.int64), 0, cols - 1)
        return r * cols + c


SIMLINGO_GRID = RegionGrid(rows=8, cols=16, n_tiles=2)


def budget_from_kept(n_kept: np.ndarray, n_regions: int, base_num_tokens: int) -> np.ndarray:
    """Realised rho when ``n_kept`` regions stay at 28 px and the rest merge to 56 px."""
    return (float(n_regions) + 3.0 * np.asarray(n_kept, dtype=np.float64)) / float(base_num_tokens)


def kept_for_budget(rho: float, n_regions: int, base_num_tokens: int) -> int:
    """Number of kept regions for ``rho``: ``n_regions - merge_count(base, n_regions, rho)``.

    Single source of budget rounding (docs/DECISIONS.md D5c): ``drivesplit.budget.merge_count``, the
    rule M2's quadtree, M4's baselines and M5's random split all use.
    """
    from drivesplit.budget import merge_count

    return n_regions - merge_count(int(base_num_tokens), int(n_regions), float(rho))


def canvas_to_tile_major(mask: np.ndarray, grid: RegionGrid = SIMLINGO_GRID) -> np.ndarray:
    """Row-major canvas region vector ``[rows * cols]`` -> M5 tile-major order.

    M5 (``random_split.merge_tokens``): block ``b = t * (rows * bw) + r * bw + c_local`` with
    ``bw = cols / n_tiles`` blocks per tile row.
    """
    arr = np.asarray(mask)
    if arr.shape[-1] != grid.n_regions or grid.cols % grid.n_tiles:
        raise ValueError(f"mask last dim {arr.shape[-1]} does not fit grid {grid}")
    bw = grid.cols // grid.n_tiles
    canvas = arr.reshape(arr.shape[:-1] + (grid.rows, grid.n_tiles, bw))
    tile_major = np.moveaxis(canvas, -2, -3)  # [..., tiles, rows, bw]
    return tile_major.reshape(arr.shape[:-1] + (grid.n_regions,))


def tile_major_to_canvas(mask: np.ndarray, grid: RegionGrid = SIMLINGO_GRID) -> np.ndarray:
    """Inverse of ``canvas_to_tile_major``."""
    arr = np.asarray(mask)
    if arr.shape[-1] != grid.n_regions or grid.cols % grid.n_tiles:
        raise ValueError(f"mask last dim {arr.shape[-1]} does not fit grid {grid}")
    bw = grid.cols // grid.n_tiles
    tiles = arr.reshape(arr.shape[:-1] + (grid.n_tiles, grid.rows, bw))
    canvas = np.moveaxis(tiles, -3, -2)  # [..., rows, tiles, bw]
    return canvas.reshape(arr.shape[:-1] + (grid.n_regions,))


def box_corners(position: Sequence[float], extent: Sequence[float], yaw: float, *,
                anchor: str = "bottom", z_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """8 corners ``[8, 3]`` of a SimLingo box in the ego frame.

    ``anchor="bottom"`` is SimLingo's own convention (``project_all_corners``): the box spans
    ``z in [pos_z, pos_z + 2 * extent_z]``. ``anchor="center"`` spans ``pos_z +- extent_z``; CARLA
    puts a walker's origin at its box centre, so walkers use it (design.md D.6). ``z_range=(z0, z1)``
    (metres above ``pos_z``) overrides the anchor; traffic-light heads use it (design.md D.8).
    """
    ex, ey, ez = (float(e) for e in extent)
    if z_range is not None:
        z0, z1 = (float(z) for z in z_range)
        if not z1 > z0:
            raise ValueError(f"z_range must be increasing, got {z_range}")
    elif anchor == "bottom":
        z0, z1 = 0.0, 2.0 * ez
    elif anchor == "center":
        z0, z1 = -ez, ez
    else:
        raise ValueError(f"anchor must be 'bottom' or 'center', got {anchor!r}")
    local = np.array([[sx * ex, sy * ey, z] for z in (z0, z1) for sx in (-1, 1) for sy in (-1, 1)])
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ rot.T + np.asarray(position, dtype=np.float64)[:3]


def project_box(corners: np.ndarray, camera: CameraModel = DEFAULT_CAMERA) -> Optional[Tuple[float, float, float, float]]:
    """Normalised 2D box ``(u0, v0, u1, v1)`` of the visible part, or None.

    Corners behind the camera are dropped (SimLingo does the same implicitly by filtering on
    x > 0); the box is clipped to the cropped image.
    """
    u, v, depth = camera.project_px(corners)
    front = depth > camera.min_depth_m
    if not np.any(front):
        return None
    un = u[front] / float(camera.width)
    vn = v[front] / float(camera.kept_rows)
    u0, u1 = float(np.clip(un.min(), 0.0, 1.0)), float(np.clip(un.max(), 0.0, 1.0))
    v0, v1 = float(np.clip(vn.min(), 0.0, 1.0)), float(np.clip(vn.max(), 0.0, 1.0))
    if u1 - u0 <= 0.0 or v1 - v0 <= 0.0:
        return None
    return u0, v0, u1, v1


def box_region_coverage(box: Tuple[float, float, float, float], grid: RegionGrid) -> np.ndarray:
    """Fraction of a normalised box's area that falls in each region ``[n_regions]`` (sums to 1)."""
    u0, v0, u1, v1 = box
    area = (u1 - u0) * (v1 - v0)
    out = np.zeros(grid.n_regions, dtype=np.float64)
    if area <= 0.0:
        return out
    r0, r1 = int(math.floor(v0 * grid.rows)), min(grid.rows - 1, int(math.floor(v1 * grid.rows - 1e-12)))
    c0, c1 = int(math.floor(u0 * grid.cols)), min(grid.cols - 1, int(math.floor(u1 * grid.cols - 1e-12)))
    for r in range(max(0, r0), r1 + 1):
        rv0, rv1 = r / grid.rows, (r + 1) / grid.rows
        dv = max(0.0, min(v1, rv1) - max(v0, rv0))
        if dv <= 0.0:
            continue
        for c in range(max(0, c0), c1 + 1):
            cu0, cu1 = c / grid.cols, (c + 1) / grid.cols
            du = max(0.0, min(u1, cu1) - max(u0, cu0))
            if du > 0.0:
                out[r * grid.cols + c] = du * dv / area
    return out
