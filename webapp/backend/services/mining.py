"""Clone a repository and mine the 19 features at several snapshot dates.

One git history index serves every snapshot. Structural and textual metrics
are cached per (path, blob-commit), so a file unchanged between two snapshots
is parsed once. The rules follow the thesis miner (src/data_collector.py):

  * features at snapshot S use only commits on or before S and the file's
    content at its last commit before S;
  * the label is the number of commits in (S, S + window];
  * a file with no commit before S did not exist at S and is skipped;
  * non-library paths and repo-root files are dropped (scripts/clean_corpus_v2).

Repository code is only parsed (tree-sitter), never executed. The clone has no
working tree at all: file contents are read from git objects, and git hooks are
disabled.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from dateutil.relativedelta import relativedelta

from src.data_collector import BUG_KEYWORDS, RepositoryHistoryIndex
from src.language_adapters import collect_structural_metrics, collect_textual_metrics, language_for_path
from src.process_metrics import count_loc

from app import config
from services.features import ORIG19

NON_LIBRARY = re.compile(
    r"(^|/)(docs_src|bench|www|scripts|\.claude|\.github|packages-private|release)(/|$)", re.I)
# Tests, docs, examples, vendored and generated code: never mined
DEFAULT_EXCLUDE = re.compile(
    r"(^|/)(tests?|testing|__tests__|spec|specs|docs?|examples?|samples?|benchmarks?|fixtures?|"
    r"node_modules|dist|build|target|bin|obj|vendor|third_party|\.venv|venv|__pycache__)(/|$)"
    r"|(_test|\.test|\.spec|Tests?)\.[a-z]+$|(^|/)test_[^/]*$|\.d\.ts$", re.I)

GIT_ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="echo", GCM_INTERACTIVE="never",
               GIT_LFS_SKIP_SMUDGE="1")

LANGUAGE_NAMES = {"python": "Python", "java": "Java", "typescript": "TypeScript", "c_sharp": "C#"}


class MiningError(RuntimeError):
    pass


def _git(args, cwd=None, timeout=600, allow_file=False):
    proto = "always" if allow_file else "never"
    try:
        r = subprocess.run(["git", "-c", "core.hooksPath=" + os.devnull,
                            "-c", "protocol.file.allow=" + proto, *args],
                           cwd=cwd, env=GIT_ENV, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise MiningError("git %s timed out after %d s" % (args[0], timeout)) from e
    if r.returncode != 0:
        raise MiningError((r.stderr or r.stdout).strip()[-500:])
    return r.stdout


def _parse_iso(s: str) -> datetime:
    return RepositoryHistoryIndex._parse_commit_date(s.strip())


def clone_source(url: str) -> tuple[str, bool]:
    """(what to pass to git clone, whether it is a local path). Local paths only in tests."""
    if config.LOCAL_CLONE_ROOT:
        owner, name = url.rstrip("/").split("/")[-2:]
        return str(Path(config.LOCAL_CLONE_ROOT) / owner / name), True
    return url + ".git", False


def clone(url: str, branch: str | None, dest: Path) -> dict:
    """Full-history, single-branch clone without a checkout."""
    if dest.exists():
        remove_clone(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source, local = clone_source(url)
    args = ["clone", "--no-checkout", "--single-branch", "--no-tags"]
    if branch:
        args += ["--branch", branch]
    _git(args + [source, str(dest)], timeout=config.CLONE_TIMEOUT_S, allow_file=local)
    return head_info(dest)


def head_info(repo_dir: Path, rev: str = "HEAD") -> dict:
    sha = _git(["rev-parse", rev], cwd=repo_dir).strip()
    iso = _git(["show", "-s", "--format=%cI", sha], cwd=repo_dir).strip()
    roots = _git(["log", "--format=%aI", "--max-parents=0", sha], cwd=repo_dir).split()
    n_commits = int(_git(["rev-list", "--count", sha], cwd=repo_dir).strip() or 0)
    first = min((_parse_iso(r) for r in roots), default=None)
    return {"sha": sha, "date": _parse_iso(iso), "first_commit": first, "n_commits": n_commits}


def resolve_as_of(repo_dir: Path, when: datetime) -> str:
    """The last commit on the cloned branch at or before `when`."""
    out = _git(["rev-list", "-1", "--before=" + when.isoformat(), "HEAD"], cwd=repo_dir).strip()
    if not out:
        raise MiningError("The repository has no commit before %s." % when.date().isoformat())
    return out


def list_source_files(repo_dir: Path, rev: str = "HEAD") -> list[str]:
    out = _git(["ls-tree", "-r", "--name-only", "-z", rev], cwd=repo_dir)
    files = []
    for p in out.split("\0"):
        if not p or language_for_path(p) is None:
            continue
        if DEFAULT_EXCLUDE.search(p) or NON_LIBRARY.search(p) or "/" not in p:
            continue
        files.append(p)
    return sorted(files)


def remove_clone(dest: Path) -> None:
    def _onerror(func, path, _):
        try:
            os.chmod(path, 0o700)
            func(path)
        except OSError:
            pass
    if Path(dest).exists():
        shutil.rmtree(dest, onerror=_onerror)


class Miner:
    def __init__(self, repo_dir: Path, window_months: int):
        self.repo_dir = str(repo_dir)
        self.months = window_months
        self.index = RepositoryHistoryIndex(self.repo_dir)
        self._parsed: dict[tuple, dict | None] = {}
        self.parse_errors = 0

    def close(self) -> None:
        try:
            self.index.repo.close()
        except Exception:
            pass

    def _code_metrics(self, path: str, record) -> dict | None:
        key = (path, record.sha)
        if key not in self._parsed:
            code = self.index.historical_code(record, path)
            if code is None:
                self._parsed[key] = None
            else:
                lang = language_for_path(path)
                try:
                    self._parsed[key] = {**collect_structural_metrics(code, lang),
                                         **collect_textual_metrics(code, lang),
                                         "loc": count_loc(code)}
                except Exception:                 # e.g. RecursionError on generated code
                    self.parse_errors += 1
                    self._parsed[key] = None
        return self._parsed[key]

    def row(self, path: str, snapshot: datetime) -> dict | None:
        """Features at `snapshot` and the label over (snapshot, snapshot + window]."""
        records = self.index.records_for(path)              # newest first
        past = [r for r in records if r.committed_at <= snapshot]
        if not past:
            return None
        end = snapshot + relativedelta(months=self.months)
        future = [r for r in records if snapshot < r.committed_at <= end]
        recent_start = snapshot - relativedelta(months=self.months)
        code = self._code_metrics(path, past[0])
        if code is None:
            return None
        ins = sum(r.insertions for r in past)
        dels = sum(r.deletions for r in past)
        bug = sum(1 for r in past if any(k in r.message.lower() for k in BUG_KEYWORDS))
        evo = {
            "commit_frequency": len(past),
            "author_count": len({r.author_email for r in past}),
            "bug_fix_ratio": bug / max(1, len(past)),
            "code_age_days": max(0, (snapshot - past[-1].committed_at).days),
            "code_churn": ins + dels,
            "added_deleted_ratio": ins / max(1, dels),
        }
        return {"file_name": path, "language": language_for_path(path),
                **{k: code[k] for k in ORIG19 if k in code}, **evo,
                "loc": code["loc"],
                "recent_commit_frequency": sum(1 for r in past if r.committed_at >= recent_start),
                "target_maintenance_effort": len(future),
                "target_bug_fixes": sum(1 for r in future
                                        if any(k in r.message.lower() for k in BUG_KEYWORDS))}

    def snapshot(self, files: list[str], when: datetime, progress=None) -> list[dict]:
        """Rows for every file that existed at `when`. `progress(done, total)` is called
        every 50 files."""
        rows = []
        for i, path in enumerate(files, 1):
            r = self.row(path, when)
            if r is not None:
                rows.append(r)
            if progress and (i % 50 == 0 or i == len(files)):
                progress(i, len(files))
        return rows

    def history(self, path: str, as_of: datetime, months: int = 24) -> tuple[list[int], int]:
        """Monthly commit counts for the `months` months up to as_of, oldest first,
        and the number of distinct authors in the last 12 months."""
        counts = [0] * months
        authors = set()
        start12 = as_of - relativedelta(months=12)
        for r in self.index.records_for(path):
            if r.committed_at > as_of:
                continue
            delta = (as_of.year - r.committed_at.year) * 12 + as_of.month - r.committed_at.month
            if 0 <= delta < months:
                counts[months - 1 - delta] += 1
            if r.committed_at > start12:
                authors.add(r.author_email)
        return counts, len(authors)


def month_labels(as_of: datetime, months: int = 24) -> list[str]:
    """'YYYY-MM' labels matching Miner.history, oldest first."""
    out = []
    for back in range(months - 1, -1, -1):
        d = as_of - relativedelta(months=back)
        out.append("%04d-%02d" % (d.year, d.month))
    return out


def clean_rows(rows: list[dict]) -> list[dict]:
    """The thesis' cleaning rule: drop files created on the snapshot day."""
    return [r for r in rows if r["code_age_days"] > 0]


def utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
