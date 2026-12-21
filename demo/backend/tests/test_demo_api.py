"""API behaviour beyond the shapes: filters, errors, CORS, gzip, static caching, live mode, latency."""

from __future__ import annotations

import statistics
import threading
import time

import pytest
from sqlmodel import Session, select

from app.models import Prediction


def test_health_and_docs(client):
    assert client.get("/api/health").json() == {"status": "ok", "version": "1.0.0", "mode": "replay"}
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert {"/api/health", "/api/frames", "/api/frames/{frame_id}", "/api/methods",
            "/api/frames/{frame_id}/predictions", "/api/frames/{frame_id}/interventions", "/api/metrics",
            "/api/profile", "/api/overlays", "/api/infer", "/api/jobs/{job_id}"} <= set(spec["paths"])


def test_frame_filters(client):
    all_frames = client.get("/api/frames").json()
    assert len(all_frames) == 40 and len({f["id"] for f in all_frames}) == 40
    assert {f["command"] for f in all_frames} == {1, 2, 3, 4, 5, 6}
    left = client.get("/api/frames?command=1").json()
    assert left and all(f["command"] == 1 for f in left)
    acc = client.get("/api/frames?scenario=Accident").json()
    assert acc and all(f["scenario"] == "Accident" for f in acc)
    stop = client.get("/api/frames?label=stop").json()
    assert stop and all(f["label"] == "stop" and f["speed"] == 0.0 for f in stop)
    q = client.get("/api/frames?q=PedestrianCross").json()  # case-insensitive, id / scenario / route / commentary
    assert q and len(q) < 40 and all(f["scenario"] == "PedestrianCrossing" for f in q)
    hits = client.get("/api/frames?q=pedestrian").json()
    for f in hits:
        d = client.get(f"/api/frames/{f['id']}").json()
        assert "pedestrian" in (d["id"] + d["scenario"] + d["route"] + d["gt_commentary"]).lower()
    assert client.get("/api/frames?command=1&scenario=Accident&label=stop&q=zzz").json() == []
    assert client.get("/api/frames?command=9").status_code == 422


def test_frame_detail_and_conventions(client, first_frame):
    f = client.get(f"/api/frames/{first_frame}").json()
    assert f["id"] == first_frame and len(f["tile_urls"]) == 2 and len(f["target_points"]) == 2
    assert f["image_url"].startswith("/static/frames/") and len(f["route_points"]) <= 40


def test_methods_and_coming_soon(client, first_frame):
    methods = {m["id"]: m for m in client.get("/api/methods").json()}
    assert list(methods) == ["vanilla", "random_split", "apt", "lofi", "tome", "drivesplit"]
    assert methods["vanilla"]["rhos"] == [1.0] and methods["apt"]["rhos"] == [0.7, 0.5, 0.35]
    assert methods["drivesplit"] == {"id": "drivesplit", "name": "DriveSPLIT (ours)", "family": "ours",
                                     "rhos": [0.7, 0.5, 0.35], "available": False}
    r = client.get(f"/api/frames/{first_frame}/predictions?method=drivesplit&rho=0.5")
    assert r.status_code == 404 and r.json() == {"error": "not_found",
                                                 "detail": f"drivesplit on {first_frame}: coming soon"}


def test_predictions(client, first_frame):
    v = client.get(f"/api/frames/{first_frame}/predictions?method=vanilla&rho=1").json()
    assert v["drift_vs_vanilla"] == {"ade_p": 0.0, "fde_p": 0.0, "ade_w": 0.0, "fde_w": 0.0}
    assert v["merged_mask"] == [False] * 128 and v["n_tokens_llm"] == 512
    for rho, n_llm in ((0.7, 359), (0.5, 257), (0.35, 179)):
        p = client.get(f"/api/frames/{first_frame}/predictions?method=random_split&rho={rho}").json()
        assert p["n_tokens_llm"] == n_llm and sum(p["merged_mask"]) == (512 - n_llm) // 3
    assert client.get(f"/api/frames/{first_frame}/predictions?method=tome&rho=0.35").json()["merged_mask"] is None
    # rho is matched at 2 decimals; a budget that was not run is a clean 404
    assert client.get(f"/api/frames/{first_frame}/predictions?method=apt&rho=0.500").status_code == 200
    r = client.get(f"/api/frames/{first_frame}/predictions?method=apt&rho=0.6")
    assert r.status_code == 404 and "rho=0.6" in r.json()["detail"]


@pytest.mark.parametrize("path,code,error", [
    ("/api/frames/nope", 404, "not_found"),
    ("/api/frames/nope/predictions?method=apt&rho=0.5", 404, "not_found"),
    ("/api/frames/{fid}/predictions?method=bogus&rho=0.5", 404, "not_found"),
    ("/api/frames/{fid}/predictions?method=apt", 422, "invalid_request"),
    ("/api/frames/{fid}/predictions?method=apt&rho=1.5", 422, "invalid_request"),
    ("/api/frames/{fid}/predictions?method=apt&rho=abc", 422, "invalid_request"),
    ("/api/frames/{fid}/interventions?method=bogus&rho=1", 404, "not_found"),
    ("/api/metrics?group_by=frame", 400, "bad_request"),
    ("/api/nothing-here", 404, "not_found"),
])
def test_errors_are_error_detail_json(client, first_frame, path, code, error):
    r = client.get(path.format(fid=first_frame))
    assert r.status_code == code
    body = r.json()
    assert set(body) == {"error", "detail"} and body["error"] == error and body["detail"]


def test_interventions(client, first_frame):
    rows = client.get(f"/api/frames/{first_frame}/interventions?method=vanilla&rho=1").json()
    ops = {(r["op"], r["mode"]) for r in rows}
    assert {"CAM_BLANK", "NEGATE", "PARAPHRASE", "DELETE", "ES_SWAP_SPEED", "CMD_SWAP", "DARK", "FOG_0.7"} == \
        {op for op, _ in ops}
    assert all(r["input_change"] for r in rows)
    assert client.get(f"/api/frames/{first_frame}/interventions?method=apt&rho=0.5").json() == []


def test_metrics_profile_overlays(client):
    m = client.get("/api/metrics").json()
    assert len(m) == 13 and m[0]["method"] == "vanilla"
    pending = [r for r in m if r["status"] == "pending"]
    assert len(pending) == 1 and pending[0]["ade_p"] is None and pending[0]["source_run"] is None
    assert all(r["source_run"] == "seed_fake" for r in m if r["status"] == "done")
    assert client.get("/api/profile").json()["source_run"] == "seed_fake"
    ov = client.get("/api/overlays?rho=0.5").json()
    assert {o["tile"] for o in ov} == {0, 1} and all(o["rho"] == 0.5 for o in ov)
    assert len(client.get("/api/overlays").json()) == 10


def test_empty_database_still_serves(make_client, tmp_path):
    with make_client(db=tmp_path / "empty.db") as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/frames").json() == [] and c.get("/api/metrics").json() == []
        assert all(not m["available"] for m in c.get("/api/methods").json())
        assert c.get("/api/profile").json()["error"] == "not_found"


def test_cors_app_and_framer_origins(client):
    for origin in ("http://localhost:3000", "https://drivesplit.framer.website", "https://x-y.framer.app"):
        r = client.get("/api/health", headers={"Origin": origin})
        assert r.headers["access-control-allow-origin"] == origin
    pre = client.options("/api/frames", headers={"Origin": "https://drivesplit.framer.website",
                                                 "Access-Control-Request-Method": "GET"})
    assert pre.status_code == 200
    assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "https://evil.example"}).headers


def test_gzip(client):
    r = client.get("/api/metrics", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("content-encoding") == "gzip"


def test_static_cache_headers_and_etag(client):
    r = client.get("/static/frames/f/thumb.jpg")
    assert r.status_code == 200 and r.headers["cache-control"] == "public, max-age=2592000"
    etag = r.headers["etag"]
    again = client.get("/static/frames/f/thumb.jpg", headers={"If-None-Match": etag})
    assert again.status_code == 304
    missing = client.get("/static/frames/f/none.jpg")
    assert missing.status_code == 404 and missing.json()["error"] == "not_found"


def test_p95_latency_under_200ms(client, first_frame):
    paths = ["/api/health", "/api/frames", "/api/frames?command=2", f"/api/frames/{first_frame}", "/api/methods",
             f"/api/frames/{first_frame}/predictions?method=apt&rho=0.5",
             f"/api/frames/{first_frame}/interventions?method=vanilla&rho=1", "/api/metrics", "/api/profile",
             "/api/overlays"]
    for p in paths:
        client.get(p)  # warm up
    times = []
    for _ in range(20):
        for p in paths:
            t0 = time.perf_counter()
            assert client.get(p).status_code == 200
            times.append((time.perf_counter() - t0) * 1000)
    p95 = statistics.quantiles(times, n=20)[18]
    assert p95 < 200.0, f"p95 {p95:.1f} ms"


# ----------------------------------------------------------------------------- live mode
def test_infer_is_off_in_replay(client, first_frame):
    r = client.post("/api/infer", json={"frame_id": first_frame, "method": "apt", "rho": 0.5})
    assert r.status_code == 404 and r.json()["error"] == "live_mode_off"
    assert client.get("/api/jobs/abc").json()["error"] == "live_mode_off"


def _fake_runner(engine_holder, gate=None):
    def factory():
        def run(frame_id, method, rho):
            if gate is not None:
                gate.wait(5)
            with Session(engine_holder["engine"]) as s:
                v = s.exec(select(Prediction).where(Prediction.frame_id == frame_id,
                                                    Prediction.method == "vanilla")).first()
                s.add(Prediction(frame_id=frame_id, method=method, rho=rho, commentary="live", path=v.path,
                                 speed_wps=v.speed_wps, merged_mask=None, n_tokens_llm=257, n_tokens_vit=1030,
                                 rho_realized=257 / 512, ms_per_frame=1.0, source="live", run_id="seed_fake"))
                s.commit()
        return run
    return factory


def _wait(c, job_id, until=("done", "error", "timeout")):
    for _ in range(200):
        body = c.get(f"/api/jobs/{job_id}").json()
        if body["status"] in until:
            return body
        time.sleep(0.01)
    raise AssertionError(body)


def test_live_job_runs_once_caches_and_rejects_while_busy(make_client, first_frame):
    holder, gate = {}, threading.Event()
    with make_client(mode="live", runner_factory=_fake_runner(holder, gate)) as c:
        holder["engine"] = c.app.state.engine
        assert c.get("/api/health").json()["mode"] == "live"
        job = c.post("/api/infer", json={"frame_id": first_frame, "method": "drivesplit", "rho": 0.5})
        assert job.status_code == 202
        busy = c.post("/api/infer", json={"frame_id": first_frame, "method": "drivesplit", "rho": 0.35})
        assert busy.status_code == 409 and busy.json()["error"] == "busy"
        gate.set()
        done = _wait(c, job.json()["job_id"])
        assert done["status"] == "done" and done["prediction"]["commentary"] == "live" and done["error"] is None
        cached = c.post("/api/infer", json={"frame_id": first_frame, "method": "drivesplit", "rho": 0.5})
        assert _wait(c, cached.json()["job_id"])["prediction"]["source"] == "live"
        assert c.get(f"/api/frames/{first_frame}/predictions?method=drivesplit&rho=0.5").status_code == 200
        assert c.get("/api/jobs/unknown").status_code == 404
        assert c.post("/api/infer", json={"frame_id": "nope", "method": "apt", "rho": 0.5}).status_code == 404
        assert c.post("/api/infer", json={"frame_id": first_frame, "method": "apt", "rho": 0}).status_code == 422


def test_live_timeout_and_error(make_client, first_frame):
    gate = threading.Event()

    def slow_factory():
        return lambda *a: gate.wait(5)

    with make_client(mode="live", runner_factory=slow_factory, timeout_s=0.05) as c:
        job = c.post("/api/infer", json={"frame_id": first_frame, "method": "apt", "rho": 0.6}).json()["job_id"]
        body = _wait(c, job, until=("timeout",))
        assert body["prediction"] is None and "no result after" in body["error"]
        gate.set()
        body = _wait(c, job, until=("error",))  # finished without writing a row
        assert body["error"] == "the job finished without writing a prediction"

    def failing_factory():
        def run(*a):
            raise RuntimeError("CUDA out of memory")
        return run

    with make_client(mode="live", runner_factory=failing_factory) as c:
        job = c.post("/api/infer", json={"frame_id": first_frame, "method": "apt", "rho": 0.6}).json()["job_id"]
        assert _wait(c, job)["error"] == "RuntimeError: CUDA out of memory"
