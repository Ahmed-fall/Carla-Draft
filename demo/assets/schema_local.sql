-- Local canonical demo schema (ASSUMPTION). Adapter maps to Moamen schema when confirmed.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS frames (
  frame_id TEXT PRIMARY KEY,
  source_dataset TEXT NOT NULL,
  source_csv TEXT,
  source_row_index INTEGER,
  scenario TEXT,
  route TEXT,
  frame_index INTEGER,
  command INTEGER,
  command_name TEXT,
  speed_mps REAL,
  is_stopped INTEGER,
  hazard_tags_json TEXT,
  decision_lon TEXT,
  decision_lat TEXT,
  rgb_member_path TEXT,
  original_image_path TEXT,
  thumbnail_path TEXT,
  tile_0_path TEXT,
  tile_1_path TEXT,
  source_git_commit TEXT,
  created_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS overlays (
  overlay_id TEXT PRIMARY KEY,
  frame_or_sample_id TEXT NOT NULL,
  rho REAL,
  tile_index INTEGER,
  svg_path TEXT,
  source_record_path TEXT,
  selection_summary_json TEXT,
  source_git_commit TEXT,
  created_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
  metric_key TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  frame_or_sample_id TEXT,
  run_id TEXT,
  metric_name TEXT NOT NULL,
  metric_value REAL,
  metric_status TEXT NOT NULL CHECK (metric_status IN ('ok','pending','missing_source')),
  source_file TEXT,
  source_git_commit TEXT,
  notes TEXT,
  created_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS profiles (
  profile_id TEXT PRIMARY KEY,
  profile_name TEXT NOT NULL,
  source_file TEXT,
  payload_json TEXT,
  source_git_commit TEXT,
  created_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS imports (
  import_id INTEGER PRIMARY KEY AUTOINCREMENT,
  import_type TEXT NOT NULL,
  source_file TEXT,
  source_git_commit TEXT,
  imported_at_utc TEXT NOT NULL,
  status TEXT NOT NULL,
  details_json TEXT
);
