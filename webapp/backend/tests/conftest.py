"""Test settings: a temporary storage folder, a local fixture repository instead of
GitHub, and tiny training settings. Set before app.config is imported."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="changeradar_test_"))
os.environ.update({
    "CR_STORAGE": str(_TMP / "storage"),
    "CR_LOCAL_CLONE_ROOT": str(_TMP / "repos"),
    "CR_EMBEDDED_WORKER": "0",
    "CR_QUICK_SEEDS": "1", "CR_FULL_SEEDS": "1", "CR_TUNE_TRIALS": "1",
    "CR_GA_POP": "4", "CR_GA_GENS": "2", "CR_GA_SEARCH_SEEDS": "1",
    "CR_GA_PLAYOFF_SEEDS": "1", "CR_GA_PLAYOFF_TOP": "2",
    "CR_TRAIN_WORKERS": "2", "CR_MIN_ROWS": "20", "CR_MIN_CHANGED": "5",
    "CR_POLL_INTERVAL": "0.5", "CR_SHAP_BUDGET": "200000",
})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def fixture_repo():
    from tests.fixture_repo import build
    return build(_TMP / "repos" / "acme" / "widgets")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.db import init_db
    from app.main import app
    init_db()
    with TestClient(app) as c:
        yield c
