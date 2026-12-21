"""Every endpoint's response matches contract v1: the Pydantic models and the committed example JSON."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import TypeAdapter

from app import schemas as S
from conftest import CONTRACT

ENDPOINTS = {  # contract file -> (path template, response type)
    "health": ("/api/health", S.Health),
    "frames": ("/api/frames", list[S.FrameSummary]),
    "frame": ("/api/frames/{fid}", S.FrameDetail),
    "methods": ("/api/methods", list[S.MethodInfo]),
    "predictions": ("/api/frames/{fid}/predictions?method=apt&rho=0.5", S.PredictionOut),
    "predictions_no_mask": ("/api/frames/{fid}/predictions?method=lofi&rho=0.5", S.PredictionOut),
    "interventions": ("/api/frames/{fid}/interventions?method=vanilla&rho=1", list[S.InterventionOut]),
    "metrics": ("/api/metrics?group_by=method,rho", list[S.MetricOut]),
    "profile": ("/api/profile", S.ProfileOut),
    "overlays": ("/api/overlays?rho=0.5", list[S.OverlayOut]),
    "error": ("/api/frames/no-such-frame", S.ErrorOut),
}


def _kind(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return type(v).__name__


def same_shape(example: Any, actual: Any, where: str = "$") -> None:
    """Same keys and JSON types everywhere; null on either side matches anything (optional fields)."""
    if example is None or actual is None:
        return
    assert _kind(example) == _kind(actual), f"{where}: {_kind(example)} in the contract, {_kind(actual)} served"
    if isinstance(example, dict):
        assert set(example) == set(actual), f"{where}: keys {sorted(set(example) ^ set(actual))} differ"
        for k in example:
            same_shape(example[k], actual[k], f"{where}.{k}")
    elif isinstance(example, list) and example and actual:
        for i, item in enumerate(actual):
            same_shape(example[min(i, len(example) - 1)] if isinstance(example[0], list) else example[0], item,
                       f"{where}[{i}]")


def test_every_contract_file_is_covered():
    files = {p.stem for p in CONTRACT.glob("*.json")}
    assert files == set(ENDPOINTS) | {"infer", "job"}


@pytest.mark.parametrize("name", sorted(ENDPOINTS))
def test_contract_examples_are_valid(name):
    TypeAdapter(ENDPOINTS[name][1]).validate_python(json.loads((CONTRACT / f"{name}.json").read_text()))


def test_live_contract_examples_are_valid():
    S.InferAccepted.model_validate(json.loads((CONTRACT / "infer.json").read_text()))
    S.JobOut.model_validate(json.loads((CONTRACT / "job.json").read_text()))


@pytest.mark.parametrize("name", sorted(ENDPOINTS))
def test_response_matches_contract(client, first_frame, name):
    path, model = ENDPOINTS[name]
    r = client.get(path.format(fid=first_frame))
    assert r.status_code == (404 if name == "error" else 200), r.text
    body = r.json()
    TypeAdapter(model).validate_python(body)
    same_shape(json.loads((CONTRACT / f"{name}.json").read_text()), body)


def test_shape_checker_catches_drift():
    with pytest.raises(AssertionError, match="keys"):
        same_shape({"a": 1, "b": 2}, {"a": 1})
    with pytest.raises(AssertionError, match="number in the contract"):
        same_shape({"a": [[1.0, 2.0]]}, {"a": [["x", 2.0]]})
    same_shape({"a": None}, {"a": [True]})
