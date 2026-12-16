"""Setup checks A-C on the SimLingo fork."""

from __future__ import annotations

from pathlib import Path

import pytest

from drivesplit.calibration import checks as C
from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable

try:
    ensure_simlingo_importable()
except (FileNotFoundError, ImportError):
    pytest.skip("SimLingo not found: clone third_party/simlingo (see README)", allow_module_level=True)

from tests.causal import simlingo_fakes as F  # noqa: E402

GOOD = """
data_module:
  use_global_img: false
  base_dataset:
    route_as: target_point_command
    hist_len: 1
"""


def _write(tmp_path, text=GOOD):
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def _run(tmp_path, text=GOOD, **kw):
    res = C.run_checks(_write(tmp_path, text), get_conv_template=F.get_conv_template, **kw)
    return {r.name: r for r in res}


def test_all_ok_with_good_config(tmp_path):
    res = _run(tmp_path)
    assert {"A1", "A2", "A3", "A4", "B1", "B2", "C1", "C2"} <= set(res)
    bad = [r for r in res.values() if not r.ok]
    assert not bad, bad


def test_c1_hist_len_fails(tmp_path):
    res = _run(tmp_path, GOOD.replace("hist_len: 1", "hist_len: 3"))
    assert not res["C1"].ok
    assert "hist_len = 3" in res["C1"].detail


def test_c2_global_img_fails(tmp_path):
    res = _run(tmp_path, GOOD.replace("use_global_img: false", "use_global_img: true"))
    assert not res["C2"].ok


def test_a2_wrong_route_as_fails(tmp_path):
    res = _run(tmp_path, GOOD.replace("target_point_command", "command"))
    assert not res["A2"].ok


def test_missing_key_names_key(tmp_path):
    res = _run(tmp_path, "data_module:\n  base_dataset: {}\n  use_global_img: false\n")
    assert not res["A2"].ok and "route_as" in res["A2"].detail
    assert not res["C1"].ok and "hist_len" in res["C1"].detail


def test_b2_safety_prompt_fails(tmp_path, monkeypatch):
    real = C.build_query
    monkeypatch.setattr(C, "build_query", lambda *a, **k: real(*a, **k) + " <SAFETY>")
    assert not _run(tmp_path)["B2"].ok


def test_b2_missing_conversation_py(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPO_ROOT", tmp_path)
    res = C.run_checks(_write(tmp_path))
    r = {x.name: x for x in res}["B2"]
    assert not r.ok and "conversation.py" in r.detail


def test_b1_on_temp_files(tmp_path):
    root = tmp_path / "sl"
    (root / "team_code").mkdir(parents=True)
    (root / "simlingo_training").mkdir()
    (root / "team_code" / "config_simlingo.py").write_text("self.eval_route_as = 'target_point'\n")
    (root / "team_code" / "agent_simlingo.py").write_text("self.user_flag = 1\nself.custom_prompt = None\n")
    res = _run(tmp_path, simlingo_root=root)
    assert not res["B1"].ok and "user_flag" in res["B1"].detail
    assert res["A1"].ok and "target_point" in res["A1"].detail


def test_a3_detects_divergence(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "command_prompt", lambda c, n, tp: "Command: wrong.")
    assert not _run(tmp_path)["A3"].ok


def test_b1_fails_when_input_thread_enabled(tmp_path):
    root = tmp_path / "sl"
    (root / "team_code").mkdir(parents=True)
    (root / "simlingo_training").mkdir()
    (root / "team_code" / "config_simlingo.py").write_text("self.eval_route_as = 'target_point'\n")
    (root / "team_code" / "agent_simlingo.py").write_text(
        "self.user_flag = None\nself.custom_prompt = None\n"
        "threading.Thread(target=self.input_thread, daemon=True).start()\n"
    )
    res = _run(tmp_path, simlingo_root=root)
    assert not res["B1"].ok and "input_thread" in res["B1"].detail


def test_b1_ignores_commented_input_thread(tmp_path):
    root = tmp_path / "sl"
    (root / "team_code").mkdir(parents=True)
    (root / "simlingo_training").mkdir()
    (root / "team_code" / "config_simlingo.py").write_text("self.eval_route_as = 'target_point'\n")
    (root / "team_code" / "agent_simlingo.py").write_text(
        "self.user_flag = None\nself.custom_prompt = None\n"
        "    # threading.Thread(target=self.input_thread).start()\n"
    )
    assert _run(tmp_path, simlingo_root=root)["B1"].ok


def test_b2_detail_states_scope(tmp_path):
    assert "M5 build_query" in _run(tmp_path)["B2"].detail
