"""
REAL fossil census over a uniform random sample of the live PyPI index.

For each sampled project: query the JSON API (latest-release upload date -> age,
requires_python, yanked), then run `uv pip compile` to test whether its full dependency
closure still resolves+builds into a fresh Python 3.13 (the real install-impossibility test).

Caveat: resolution allows building source distributions, i.e. it executes third-party
setup.py (isolated by uv, 60s timeout). This is standard for ecosystem-mining studies.

Usage:
    python -m src.census --n 600 --workers 8 --pyver 3.13
"""
from __future__ import annotations
import argparse, json, logging, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import requests

LOG = logging.getLogger("census")
OUT = Path(__file__).resolve().parent.parent / "outputs"
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}  # uv must resolve standalone


def classify(stderr: str) -> str:
    s = (stderr or "").lower()
    if "was not found in the package registry" in s or "has no available distribution" in s:
        return "not_found_or_no_release"
    if "no wheels with a matching python" in s or "requires-python" in s or "incompatible with the requested python" in s:
        return "python_incompatible"
    if "failed to build" in s or "build backend" in s or "build dependencies" in s:
        return "build_failure"
    if "no solution found" in s or "are incompatible" in s or "conflict" in s:
        return "unsatisfiable_dependencies"
    if "yank" in s:
        return "yanked"
    return "other"


def probe(name: str, pyver: str, timeout: int):
    rec = {"name": name, "fossil": None, "cause": None, "age_years": None, "requires_python": None}
    # 1) metadata: age + requires_python
    try:
        r = requests.get(f"https://pypi.org/pypi/{name}/json", timeout=20)
        if r.status_code == 200:
            data = r.json()
            rec["requires_python"] = data["info"].get("requires_python")
            # latest upload time across the newest version's files
            ups = [f["upload_time_iso_8601"] for files in data.get("releases", {}).values()
                   for f in files if f.get("upload_time_iso_8601")]
            if ups:
                latest = max(datetime.fromisoformat(u.replace("Z", "+00:00")) for u in ups)
                rec["age_years"] = (datetime.now(timezone.utc) - latest).days / 365.25
    except Exception:
        pass
    # 2) real resolution test
    try:
        p = subprocess.run(["uv", "pip", "compile", "-", "--python-version", pyver,
                            "--quiet", "--no-progress", "--no-config"],
                           input=name, capture_output=True, text=True, timeout=timeout, env=ENV)
        if p.returncode == 0:
            rec["fossil"] = False
        else:
            rec["fossil"] = True
            rec["cause"] = classify(p.stderr)
    except subprocess.TimeoutExpired:
        rec["fossil"] = None
        rec["cause"] = "resolve_timeout"
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pyver", default="3.13")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output metrics file (e.g. py310)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT / "census.log", mode="w")])

    names = json.load(open(OUT / "_all_names.json"))
    rng = random.Random(args.seed)
    sample = rng.sample(names, args.n)
    LOG.info("sampling %d of %d PyPI projects (uniform), resolving for Python %s",
             args.n, len(names), args.pyver)

    recs, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(probe, nm, args.pyver, args.timeout): nm for nm in sample}
        for i, fut in enumerate(as_completed(futs), 1):
            recs.append(fut.result())
            if i % 25 == 0:
                done = [r for r in recs if r["fossil"] is not None]
                prev = np.mean([r["fossil"] for r in done]) if done else 0
                LOG.info("  %d/%d  running fossil rate=%.1f%%  (%.0fs)",
                         i, args.n, 100 * prev, time.time() - t0)

    decided = [r for r in recs if r["fossil"] is not None]
    fossils = [r for r in decided if r["fossil"]]
    prev = len(fossils) / len(decided) if decided else 0.0
    # bootstrap CI
    arr = np.array([r["fossil"] for r in decided], dtype=float)
    boot = [np.mean(rng.choices(list(arr), k=len(arr))) for _ in range(2000)]
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    # causes
    causes = {}
    for r in fossils:
        causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    # age-stratified survival (fraction installable by age bucket)
    surv = {}
    for r in decided:
        if r["age_years"] is None:
            continue
        b = int(r["age_years"])
        surv.setdefault(b, []).append(0 if r["fossil"] else 1)
    survival = {int(k): float(np.mean(v)) for k, v in sorted(surv.items()) if len(v) >= 3}

    metrics = {
        "mode": "real",
        "pyver": args.pyver,
        "n_sampled": args.n,
        "n_decided": len(decided),
        "n_timeouts": sum(1 for r in recs if r["cause"] == "resolve_timeout"),
        "fossil_prevalence": prev,
        "prevalence_ci95": [lo, hi],
        "failure_causes": causes,
        "survival_by_age": survival,
        "elapsed_sec": round(time.time() - t0, 1),
        "caveat": "resolution allows sdist builds (executes setup.py, 60s timeout); uniform index sample",
    }
    suffix = f"_{args.tag}" if args.tag else ""
    json.dump(metrics, open(OUT / f"metrics_real{suffix}.json", "w"), indent=2)
    json.dump([r for r in fossils][:200], open(OUT / f"fossil_seedlist{suffix}.json", "w"), indent=2)
    LOG.info("DONE: fossil prevalence = %.1f%% (95%% CI %.1f-%.1f) over %d decided pkgs in %.0fs",
             100 * prev, 100 * lo, 100 * hi, len(decided), time.time() - t0)
    LOG.info("causes: %s", causes)
    LOG.info("survival by age (yr -> frac installable): %s",
             {k: round(v, 2) for k, v in survival.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
