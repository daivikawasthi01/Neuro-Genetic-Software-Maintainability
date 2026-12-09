"""A tiny, deterministic git repository with about 30 months of backdated history.

Built with one `git fast-import` call (no per-commit subprocesses), so it takes
about a second. About 60 Python files live under a package folder (repo-root
files are dropped by design); a few test, doc and root files exist only to
check that they are excluded. Some files are "hot" (changed often, growing in
size and complexity), most are quiet, and a few are created late, so the
snapshots differ in their file sets.
"""
from __future__ import annotations

import random
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

START = datetime(2024, 5, 3, 10, 0, tzinfo=timezone.utc)
MONTHS = 30
AUTHORS = [("Ada", "ada@example.com"), ("Brian", "brian@example.com"),
           ("Chen", "chen@example.com"), ("Dana", "dana@example.com")]


def _code(name: str, n_funcs: int, n_branches: int, version: int) -> str:
    lines = ['"""Module %s."""' % name, "import os", "import sys", ""]
    lines.append("class %s(object):" % name.title().replace("_", ""))
    lines.append('    """A class."""')
    for f in range(n_funcs):
        lines.append("    def method_%d(self, value, other=None):" % f)
        lines.append("        result = value")
        for b in range(n_branches):
            lines.append("        if value > %d:" % (b + f))
            lines.append("            result = result + %d  # step %d" % (b, version))
            if b % 2:
                lines.append("            for item in range(%d):" % b)
                lines.append("                result += item")
        lines.append("        return result")
        lines.append("")
    lines.append("VERSION = %d" % version)
    return "\n".join(lines) + "\n"


def _blob(path: str, content: str) -> bytes:
    data = content.encode()
    return b"M 100644 inline " + path.encode() + b"\ndata %d\n" % len(data) + data + b"\n"


def build(dest: Path, seed: int = 7) -> dict:
    """Create the repository at `dest` (branch main). Returns facts used by tests."""
    rng = random.Random(seed)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(dest)], check=True)

    folders = ["pkg/core", "pkg/api", "pkg/utils", "pkg/io"]
    files = {}
    for i in range(60):
        folder = folders[i % len(folders)]
        name = "mod_%02d" % i
        hot = rng.random() < 0.25
        files["%s/%s.py" % (folder, name)] = {
            "name": name, "hot": hot, "funcs": rng.randint(1, 4) + (2 if hot else 0),
            "branches": rng.randint(0, 3) + (2 if hot else 0), "version": 0,
            # most files exist from the start; some appear later
            "born": 0 if i < 48 else rng.choice([4, 9, 14, 20, 26]),
            "rate": (rng.uniform(0.5, 1.2) if hot else rng.uniform(0.02, 0.25)),
        }
    extras = {"setup.py": "from setuptools import setup\nsetup()\n",
              "tests/test_core.py": "def test_ok():\n    assert True\n",
              "docs/conf.py": "project = 'x'\n"}

    stream = bytearray()
    mark = 0
    ts = START
    n_commits = 0

    def commit(when: datetime, msg: str, changes: list[bytes]):
        nonlocal mark, n_commits
        mark += 1
        n_commits += 1
        a = AUTHORS[rng.randrange(len(AUTHORS))]
        t = int(when.timestamp())
        stream.extend(b"commit refs/heads/main\nmark :%d\n" % mark)
        stream.extend(("author %s <%s> %d +0000\n" % (a[0], a[1], t)).encode())
        stream.extend(("committer %s <%s> %d +0000\n" % (a[0], a[1], t)).encode())
        m = msg.encode()
        stream.extend(b"data %d\n" % len(m) + m + b"\n")
        for c in changes:
            stream.extend(c)
        stream.extend(b"\n")

    # initial commit: the files born at month 0 plus the excluded extras
    init = [_blob(p, _code(f["name"], f["funcs"], f["branches"], 0))
            for p, f in files.items() if f["born"] == 0]
    init += [_blob(p, c) for p, c in extras.items()]
    commit(ts, "Initial import", init)

    for month in range(MONTHS):
        base = START + timedelta(days=30.4 * month)
        for p, f in files.items():
            if f["born"] == month and month > 0:
                commit(base + timedelta(hours=rng.randint(1, 48)), "Add %s" % f["name"],
                       [_blob(p, _code(f["name"], f["funcs"], f["branches"], 0))])
        for p, f in files.items():
            if f["born"] > month or (f["born"] == month and month > 0):
                continue
            # Poisson-ish number of commits this month
            n = sum(1 for _ in range(4) if rng.random() < f["rate"] / 1.6)
            for _ in range(n):
                f["version"] += 1
                if f["hot"] and rng.random() < 0.3:
                    f["funcs"] += 1
                if rng.random() < 0.15:
                    f["branches"] += 1
                msg = rng.choice(["Fix bug in %s", "Refactor %s", "Improve %s", "fix issue with %s",
                                  "Add feature to %s", "Update %s"]) % f["name"]
                commit(base + timedelta(days=rng.uniform(2, 28)), msg,
                       [_blob(p, _code(f["name"], f["funcs"], f["branches"], f["version"]))])
    # fast-import requires commits in order of the branch; dates may interleave, which git allows
    r = subprocess.run(["git", "fast-import", "--quiet"], cwd=dest, input=bytes(stream),
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace"))
    subprocess.run(["git", "reset", "-q", "--hard", "main"], cwd=dest, check=True)
    head = subprocess.run(["git", "log", "-1", "--format=%H %cI"], cwd=dest, check=True,
                          capture_output=True, text=True).stdout.split()
    return {"path": dest, "n_commits": n_commits, "head_sha": head[0], "head_date": head[1],
            "n_source_files": len(files), "hot": sorted(p for p, f in files.items() if f["hot"])}


def fake_preflight(owner: str, name: str, facts: dict, window_months: int = 12) -> dict:
    """What services.github.preflight would return for the fixture repo."""
    return {"ok": True, "owner": owner, "name": name,
            "url": "https://github.com/%s/%s" % (owner, name), "description": "Fixture repo",
            "stars": 0, "default_branch": "main", "branch": "main",
            "head_sha": facts["head_sha"], "head_date": facts["head_date"], "size_mb": 0.1,
            "language": "Python", "languages": {"Python": 1.0}, "supported_share": 1.0,
            "estimated_files": 60, "created_at": START.isoformat(), "age_months": 31.0,
            "window_months": window_months, "backtest_possible": True, "errors": [],
            "warnings": [], "estimate_seconds": {"quick": 30, "full": 120}}
