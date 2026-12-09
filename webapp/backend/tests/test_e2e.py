"""End to end on the fixture repository: create -> job process -> results endpoints."""
import json

import pytest

from tests.fixture_repo import fake_preflight


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _run(client, fixture_repo, monkeypatch_module, body):
    from services import github
    monkeypatch_module.setattr(github, "preflight",
                               lambda url, branch=None, window_months=12:
                               fake_preflight("acme", "widgets", fixture_repo, window_months))
    r = client.post("/api/v1/analyses", json=body)
    assert r.status_code == 201, r.text
    aid = r.json()["id"]
    from worker.runner import JobRunner
    assert JobRunner().wait_idle(timeout=900)
    a = client.get("/api/v1/analyses/%s" % aid).json()
    if a["status"] != "done":
        from app import config
        log = (config.analysis_dir(aid) / "job.log").read_text(errors="replace")
        pytest.fail("status %s: %s\n%s" % (a["status"], a["error"], log[-4000:]))
    return aid


@pytest.fixture(scope="module")
def quick_id(client, fixture_repo, monkeypatch_module):
    return _run(client, fixture_repo, monkeypatch_module,
                {"url": "https://github.com/acme/widgets"})


def test_quick_analysis_end_to_end(client, quick_id, fixture_repo):
    aid = quick_id
    a = client.get("/api/v1/analyses/%s" % aid).json()
    assert a["commit_sha"] == fixture_repo["head_sha"]
    assert all(s["status"] in ("done", "skipped") for s in a["stages"]), a["stages"]
    summ = a["summary"]
    assert 30 <= summ["n_files"] <= 60
    assert summ["trust"]["grade"] in "ABCD"
    assert summ["backtest_available"] is True

    # cache hit: same repo, commit and settings
    again = client.post("/api/v1/analyses", json={"url": "https://github.com/acme/widgets"})
    assert again.status_code == 200 and again.json()["cached"] and again.json()["id"] == aid

    ov = client.get("/api/v1/analyses/%s/overview" % aid).json()
    assert len(ov["top_files"]) == 10 and ov["top_files"][0]["rank"] == 1
    assert ov["summary"]["insights"]

    page = client.get("/api/v1/analyses/%s/files?limit=500&facets=true" % aid).json()
    assert page["total"] == summ["n_files"]
    paths = [f["path"] for f in page["items"]]
    assert all(p.startswith("pkg/") for p in paths)          # root, tests, docs excluded
    assert {f["band"] for f in page["items"]} == {"critical", "high", "moderate", "low"}
    filt = client.get("/api/v1/analyses/%s/files?band=critical&sort=predicted&order=desc"
                      % aid).json()
    assert 1 <= filt["total"] <= 4
    assert client.get("/api/v1/analyses/%s/files?q=mod_0" % aid).json()["total"] >= 1

    # file detail: Shapley values add up to the prediction
    d = client.get("/api/v1/analyses/%s/file" % aid, params={"path": paths[0]}).json()
    shap = d["shap"]
    assert shap["method"] == "exact"
    assert abs(shap["base"] + sum(i["phi"] for i in shap["items"]) - shap["prediction"]) < 1e-3
    assert len(d["metrics"]) == 19 and len(d["history"]) == 24 and d["similar"]

    card = client.get("/api/v1/analyses/%s/model" % aid).json()
    assert {x["key"] for x in card["cv"]["arms"]} == {"ga_ann", "all_ann", "persistence"}
    assert card["hyperparams_source"] == "defaults" and card["limitations"]

    bt = client.get("/api/v1/analyses/%s/backtest" % aid).json()
    assert bt["available"] and bt["lift"] and bt["metrics"]["model"]["capture20"] is not None

    tree = client.get("/api/v1/analyses/%s/treemap" % aid).json()
    assert tree["n_files"] == summ["n_files"]

    csv_ = client.get("/api/v1/analyses/%s/export.csv" % aid)
    assert csv_.status_code == 200 and csv_.text.strip().count("\n") == summ["n_files"]
    js = client.get("/api/v1/analyses/%s/export.json" % aid)
    assert len(json.loads(js.content)["files"]) == summ["n_files"]
    pdf = client.get("/api/v1/analyses/%s/export.pdf" % aid)
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    cmp_ = client.get("/api/v1/compare", params={"a": aid, "b": aid}).json()
    assert cmp_["same_repo"] and cmp_["files"]["n_common"] == summ["n_files"]

    # the event stream replays every event, then ends
    with client.stream("GET", "/api/v1/analyses/%s/events" % aid) as r:
        body = "".join(r.iter_text())
    assert "event: stage" in body and "event: done" in body and "event: end" in body


def test_research_and_meta(client):
    r = client.get("/api/v1/research").json()
    assert len(r["repos"]) == 18 and "ga_robust" in r["mean_r2"]
    assert "p_value" not in json.dumps(r)
    assert len(client.get("/api/v1/features").json()) == 19
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_full_mode_ga_end_to_end(client, fixture_repo, monkeypatch_module, quick_id):
    """Full mode with a tiny GA: live GA events, Optuna hyperparameters, GA model card."""
    aid = _run(client, fixture_repo, monkeypatch_module,
               {"url": "https://github.com/acme/widgets", "mode": "full",
                "ga_population": 4, "ga_generations": 2})
    card = client.get("/api/v1/analyses/%s/model" % aid).json()
    assert card["ga"] and len(card["ga"]["history"]) >= 1
    assert card["hyperparams_source"] == "optuna"
    log = client.get("/api/v1/analyses/%s/log" % aid).json()
    ga = [e for e in log if e["kind"] == "ga"]
    assert ga and ga[0]["best_features"] and 0.0 <= ga[0]["diversity"] <= 1.0
