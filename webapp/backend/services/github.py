"""GitHub URL validation and the pre-flight check (GitHub REST API, no clone)."""
from __future__ import annotations

import re
from datetime import datetime, timezone

import requests

from app import config

URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$")

# GitHub's language names for the languages src/language_adapters.py can parse
SUPPORTED = {"Python": "python", "Java": "java", "TypeScript": "typescript", "C#": "c_sharp"}


class PreflightError(ValueError):
    pass


def parse_url(url: str) -> tuple[str, str]:
    m = URL_RE.match((url or "").strip())
    if not m:
        raise PreflightError("Enter a GitHub repository URL like https://github.com/owner/repo")
    repo = m.group("repo")
    if repo in (".", ".."):
        raise PreflightError("That is not a valid repository name.")
    return m.group("owner"), repo


def canonical_url(owner: str, repo: str) -> str:
    return "https://github.com/%s/%s" % (owner, repo)


def _get(path: str):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ChangeRadar"}
    if config.GITHUB_TOKEN:
        headers["Authorization"] = "Bearer " + config.GITHUB_TOKEN
    try:
        r = requests.get("https://api.github.com" + path, headers=headers, timeout=12)
    except requests.RequestException as e:
        raise PreflightError("Could not reach the GitHub API (%s). Check the server's "
                             "internet connection." % type(e).__name__) from e
    if r.status_code == 404:
        raise PreflightError("Repository not found, or it is private. Only public repositories "
                             "are supported.")
    if r.status_code in (403, 429) and (r.headers.get("X-RateLimit-Remaining") == "0"
                                        or r.status_code == 429):
        raise PreflightError("GitHub API rate limit reached. Try again later, or set "
                             "CR_GITHUB_TOKEN on the server.")
    if r.status_code == 409:
        raise PreflightError("This repository is empty.")
    if r.status_code == 422:
        raise PreflightError("Branch not found in this repository.")
    if r.status_code >= 400:
        raise PreflightError("GitHub answered %d for this repository." % r.status_code)
    return r.json()


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def estimate_seconds(n_files: int, size_mb: float, mode: str, backtest: bool) -> int:
    """Rough runtime: clone + three mined snapshots + training. Calibrated on a laptop."""
    clone = 5 + size_mb * 0.6
    mine = n_files * 3 * 0.06
    train = 40 + n_files * 0.02
    if mode == "full":
        train = 240 + n_files * 0.6 / max(1, config.TRAIN_WORKERS) * 8
    total = clone + mine + train * (2 if backtest else 1)
    return int(total)


def preflight(url: str, branch: str | None = None, window_months: int = 12) -> dict:
    owner, name = parse_url(url)
    meta = _get("/repos/%s/%s" % (owner, name))
    if meta.get("private"):
        raise PreflightError("Private repositories are not supported.")
    owner, name = meta["owner"]["login"], meta["name"]       # canonical capitalisation
    branch = branch or meta.get("default_branch") or "main"
    langs = _get("/repos/%s/%s/languages" % (owner, name))
    head = _get("/repos/%s/%s/commits/%s" % (owner, name, requests.utils.quote(branch, safe="")))
    head_date = _parse_date(head["commit"]["committer"]["date"])
    created = _parse_date(meta.get("created_at"))

    total_bytes = sum(langs.values()) or 1
    supported_bytes = sum(v for k, v in langs.items() if k in SUPPORTED)
    size_mb = round(meta.get("size", 0) / 1024.0, 1)
    est_files = max(1, int(supported_bytes / 7000))
    now = datetime.now(timezone.utc)
    age_months = (now - created).days / 30.44 if created else None
    errors, warnings = [], []

    if supported_bytes / total_bytes < 0.05 or supported_bytes < 20000:
        errors.append("No supported source code found. ChangeRadar reads Python, Java, "
                      "TypeScript and C#; plain JavaScript is not supported yet.")
    if size_mb > config.MAX_REPO_MB:
        errors.append("Repository is too large (%.0f MB; the limit is %d MB)."
                      % (size_mb, config.MAX_REPO_MB))
    need = window_months + 1
    if age_months is not None and age_months < need:
        errors.append("Repository is younger than %d months; the model needs a full %d-month "
                      "window of history to learn from." % (need, window_months))
    if head_date and (now - head_date).days > 365:
        warnings.append("No commits in the last year: the training labels will be mostly "
                        "zero and predictions unreliable.")
    if langs.get("JavaScript", 0) / total_bytes > 0.3:
        warnings.append("Much of this repository is plain JavaScript, which is not analysed.")
    if est_files > config.MAX_SOURCE_FILES:
        warnings.append("Very large code base (about %d source files): only the first %d "
                        "files in path order will be analysed." % (est_files, config.MAX_SOURCE_FILES))
    backtest_possible = age_months is not None and age_months >= 2 * window_months + 1
    if not backtest_possible and not errors:
        warnings.append("Less than %d months of history, so the backtest will be skipped."
                        % (2 * window_months + 1))

    main_lang = max((k for k in langs if k in SUPPORTED), key=lambda k: langs[k], default=None)
    n_est = min(est_files, config.MAX_SOURCE_FILES)
    return {
        "ok": not errors,
        "owner": owner, "name": name, "url": canonical_url(owner, name),
        "description": meta.get("description"), "stars": meta.get("stargazers_count"),
        "default_branch": meta.get("default_branch"), "branch": branch,
        "head_sha": head["sha"], "head_date": head_date.isoformat() if head_date else None,
        "size_mb": size_mb, "language": main_lang,
        "languages": {k: round(v / total_bytes, 3) for k, v in
                      sorted(langs.items(), key=lambda kv: -kv[1])[:8]},
        "supported_share": round(supported_bytes / total_bytes, 3),
        "estimated_files": est_files,
        "created_at": created.isoformat() if created else None,
        "age_months": round(age_months, 1) if age_months is not None else None,
        "window_months": window_months,
        "backtest_possible": backtest_possible,
        "errors": errors, "warnings": warnings,
        "estimate_seconds": {
            "quick": estimate_seconds(n_est, size_mb, "quick", backtest_possible),
            "full": estimate_seconds(n_est, size_mb, "full", backtest_possible),
        },
    }
