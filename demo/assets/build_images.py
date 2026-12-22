from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from demo.assets.common import (
    ensure_dir,
    git_commit,
    load_json,
    relative_static_path,
    repo_root,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)
from demo.assets.frame_extraction import (
    extract_members,
    normalize_rgb_member_path,
)
from demo.assets.simlingo_preprocess import make_thumbnail, preprocess_camera_image


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description="Build demo image assets (original/tiles/thumbnails) for Issue #21.")
    p.add_argument("--manifest", type=Path, default=root / "demo/data/selected_frames.json")
    p.add_argument("--archives", type=Path, default=None, help="SimLingo archives dir (read-only, streaming extraction of needed members only)")
    p.add_argument("--extracted-root", type=Path, default=None, help="Root containing already-extracted rgb members")
    p.add_argument("--out-dir", type=Path, default=root / "demo/data/static", help="Static asset root (Issue layout)")
    p.add_argument("--thumbnail-width", type=int, default=320)
    p.add_argument("--max-num", type=int, default=2)
    p.add_argument("--input-size", type=int, default=448)
    p.add_argument("--use-global-img", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow-non-1024x512", action="store_true", help="Debug only; default fails on unexpected source size")
    return p.parse_args(argv)


def _safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__").replace("\\", "__").replace(":", "_")


def _resolve_source_rgb(frame: dict, extracted_root: Path | None, archives: Path | None) -> Path:
    rgb_path = str(frame.get("rgb_path") or frame.get("image_path") or "").strip()
    source_shard = frame.get("source_shard")
    if not rgb_path:
        raise ValueError(f"Frame {frame.get('frame_id')} missing rgb_path/image_path")
    member_path = normalize_rgb_member_path(rgb_path, source_shard=source_shard)

    # Try extracted root first.
    candidates: list[Path] = []
    if extracted_root is not None:
        candidates.append(extracted_root / member_path)
        candidates.append(extracted_root / rgb_path)
    # Also try rgb_path as-is if absolute.
    p = Path(rgb_path)
    if p.is_absolute():
        candidates.append(p)
    for c in candidates:
        if c.exists():
            return c

    # Try extraction from archives (only needed members).
    if archives is not None:
        stats = extract_members([rgb_path], archives, extracted_root or (repo_root() / "demo/data/extracted"), source_shards=[source_shard], include_rgb=True)
        missing = stats.get("missing", [])
        root = extracted_root or (repo_root() / "demo/data/extracted")
        candidate = root / member_path
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"RGB member not found after extraction for {frame.get('frame_id')}: {rgb_path}. Missing={missing}"
        )

    raise FileNotFoundError(
        f"Source image not found for {frame.get('frame_id')}: {rgb_path}. "
        "Provide --extracted-root or --archives."
    )


def _save_jpg(image: Image.Image, path: Path, quality: int = 95) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    image.save(tmp, format="JPEG", quality=quality)
    tmp.replace(path)


def _save_png(image: Image.Image, path: Path) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    image.save(tmp, format="PNG")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.manifest.exists():
        print(f"ERROR: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    manifest = load_json(args.manifest)
    frames = manifest.get("frames", [])
    if not frames:
        print("ERROR: manifest has no frames", file=sys.stderr)
        return 2

    static_root = args.out_dir
    original_dir = static_root / "original"
    tiles_dir = static_root / "tiles"
    thumbs_dir = static_root / "thumbnails"
    ensure_dir(original_dir)
    ensure_dir(tiles_dir)
    ensure_dir(thumbs_dir)

    records = []
    for frame in frames:
        frame_id = str(frame["frame_id"])
        safe = _safe_name(frame_id)
        src = _resolve_source_rgb(frame, args.extracted_root, args.archives)
        with Image.open(src) as im:
            image = im.convert("RGB")

        if image.size != (1024, 512) and not args.allow_non_1024x512:
            raise ValueError(
                f"Frame {frame_id} source image size {image.size} != expected (1024, 512). "
                "Use --allow-non-1024x512 only for debug."
            )

        original_path = original_dir / f"{safe}.jpg"
        if args.overwrite or not original_path.exists():
            _save_jpg(image, original_path)

        pre = preprocess_camera_image(
            image,
            input_size=args.input_size,
            use_thumbnail=args.use_global_img,
            max_num=args.max_num,
        )
        tile_paths = []
        for i, tile in enumerate(pre.tiles):
            # Skip thumbnail tile in outputs unless explicitly requested; thumbnail asset is handled separately.
            if pre.use_thumbnail and len(pre.tiles) == pre.max_num + 1 and i == len(pre.tiles) - 1:
                continue
            if tile.size != (args.input_size, args.input_size):
                raise ValueError(f"Tile {i} for {frame_id} has size {tile.size}, expected {(args.input_size, args.input_size)}")
            tile_path = tiles_dir / f"{safe}_tile_{i}.png"
            if args.overwrite or not tile_path.exists():
                _save_png(tile.convert("RGB"), tile_path)
            tile_paths.append(tile_path)

        thumb = make_thumbnail(image, width=args.thumbnail_width)
        thumb_path = thumbs_dir / f"{safe}.jpg"
        if args.overwrite or not thumb_path.exists():
            _save_jpg(thumb.convert("RGB"), thumb_path)

        records.append({
            "frame_id": frame_id,
            "source_rgb_path": str(frame.get("rgb_path") or ""),
            "source_file": str(src),
            "original_path": str(original_path),
            "original_relpath": relative_static_path(original_path, static_root),
            "original_sha256": sha256_file(original_path),
            "original_width": image.size[0],
            "original_height": image.size[1],
            "cropped_width": pre.cropped_size[0],
            "cropped_height": pre.cropped_size[1],
            "tile_paths": [str(p) for p in tile_paths],
            "tile_relpaths": [relative_static_path(p, static_root) for p in tile_paths],
            "tile_width": args.input_size,
            "tile_height": args.input_size,
            "tile_count": len(tile_paths),
            "thumbnail_path": str(thumb_path),
            "thumbnail_relpath": relative_static_path(thumb_path, static_root),
            "thumbnail_width": thumb.size[0],
            "thumbnail_height": thumb.size[1],
            "preprocess_source": pre.preprocess_source,
            "crop_source": pre.crop_source,
            "preprocess_call_params": {
                "input_size": args.input_size,
                "max_num": args.max_num,
                "use_thumbnail": args.use_global_img,
                "crop_bottom": "canonical adapter crop_bottom (remove bottom 4.8/16)",
                "note": "Canonical SimLingo adapter crop_bottom + dynamic_preprocess/build_transform spatial pipeline; see simlingo_preprocess.py",
            },
            "preprocess_target_size": list(pre.target_size),
            "preprocess_tile_boxes": [list(b) for b in pre.tile_boxes[:len(tile_paths)]],
        })
        print(f"OK {frame_id} -> {len(tile_paths)} tiles")

    out_manifest = {
        "schema_version": 1,
        "issue": "21",
        "generated_at_utc": utc_now_iso(),
        "source_git_commit": git_commit(),
        "selection_manifest": str(args.manifest),
        "static_root": str(static_root),
        "count": len(records),
        "images": records,
    }
    out_path = repo_root() / "demo/data/image_manifest.json"
    write_json_atomic(out_path, out_manifest)
    print(f"Wrote image manifest: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
