from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from demo.assets.common import ensure_dir


class DemoSchemaAdapter:
    name = "base"

    def init_schema(self, conn: sqlite3.Connection) -> None:
        raise NotImplementedError

    def upsert_frame(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError

    def upsert_overlay(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError

    def upsert_metric(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError

    def upsert_profile(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError

    def record_import(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError


class LocalSQLiteAdapter(DemoSchemaAdapter):
    name = "local"

    def __init__(self, schema_sql_path: Path):
        self.schema_sql_path = schema_sql_path

    def init_schema(self, conn: sqlite3.Connection) -> None:
        sql = self.schema_sql_path.read_text(encoding="utf-8")
        conn.executescript(sql)

    def upsert_frame(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        cols = [
            "frame_id","source_dataset","source_csv","source_row_index","scenario","route","frame_index","command","command_name",
            "speed_mps","is_stopped","hazard_tags_json","decision_lon","decision_lat","rgb_member_path","original_image_path",
            "thumbnail_path","tile_0_path","tile_1_path","source_git_commit","created_at_utc"
        ]
        self._upsert(conn, "frames", cols, row)

    def upsert_overlay(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        cols = ["overlay_id","frame_or_sample_id","rho","tile_index","svg_path","source_record_path","selection_summary_json","source_git_commit","created_at_utc"]
        self._upsert(conn, "overlays", cols, row)

    def upsert_metric(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        cols = ["metric_key","scope","frame_or_sample_id","run_id","metric_name","metric_value","metric_status","source_file","source_git_commit","notes","created_at_utc"]
        self._upsert(conn, "metrics", cols, row)

    def upsert_profile(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        cols = ["profile_id","profile_name","source_file","payload_json","source_git_commit","created_at_utc"]
        self._upsert(conn, "profiles", cols, row)

    def record_import(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO imports(import_type,source_file,source_git_commit,imported_at_utc,status,details_json) VALUES (?,?,?,?,?,?)",
            (row.get("import_type"), row.get("source_file"), row.get("source_git_commit"), row.get("imported_at_utc"), row.get("status"), row.get("details_json")),
        )

    @staticmethod
    def _upsert(conn: sqlite3.Connection, table: str, cols: list[str], row: dict[str, Any]) -> None:
        placeholders = ",".join(["?"] * len(cols))
        col_sql = ",".join(cols)
        updates = ",".join([f"{c}=excluded.{c}" for c in cols[1:]])
        sql = f"INSERT INTO {table}({col_sql}) VALUES ({placeholders}) ON CONFLICT({cols[0]}) DO UPDATE SET {updates}"
        conn.execute(sql, [row.get(c) for c in cols])


class MoamenSchemaAdapter(DemoSchemaAdapter):
    name = "moamen"

    def __init__(self, mapping_path: Path | None = None):
        self.mapping_path = mapping_path

    def init_schema(self, conn: sqlite3.Connection) -> None:
        raise NotImplementedError(
            "Moamen backend schema mapping not confirmed. Provide mapping/contract; "
            "use --schema-mode local until then."
        )

    def upsert_frame(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError("Moamen schema adapter not configured")

    def upsert_overlay(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError("Moamen schema adapter not configured")

    def upsert_metric(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError("Moamen schema adapter not configured")

    def upsert_profile(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError("Moamen schema adapter not configured")

    def record_import(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        raise NotImplementedError("Moamen schema adapter not configured")


def get_adapter(schema_mode: str, repo_root: Path) -> DemoSchemaAdapter:
    if schema_mode == "local":
        return LocalSQLiteAdapter(repo_root / "demo/assets/schema_local.sql")
    if schema_mode == "moamen":
        return MoamenSchemaAdapter()
    raise ValueError(f"Unknown schema mode: {schema_mode}")


def connect(db_path: Path) -> sqlite3.Connection:
    ensure_dir(db_path.parent)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
