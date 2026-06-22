"""
Resolver cross-check: do `pip` and `uv` agree on PyPI install-impossibility?

Closes the last robustness axis of the fossil census. On the SAME seed-fixed sample, we resolve
each package's dependency closure for Python 3.13 with BOTH resolvers and compare per-package
verdicts: each resolver's fossil prevalence, raw agreement, Cohen's kappa, and a McNemar test
for systematic disagreement. Both resolvers run build-allowed (sdists may build) for parity.

- uv:  `uv pip compile -` (inline requirement = the package name)
- pip: `<py3.13> -m pip install <pkg> --dry-run --ignore-installed --report -` in a seeded 3.13 venv

Usage:
    python -m src.pip_crosscheck --n 150 --workers 6
"""
from __future__ import annotations
import argparse, json, logging, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

LOG = logging.getLogger("crosscheck")
OUT = Path(__file__).resolve().parent.parent / "outputs"
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
PYVER = "3.13"


def ensure_venv():
    """Create a seeded (pip-included) Python 3.13 venv once; return its python path."""
    venv = OUT / "_venv313"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        LOG.info("creating Python 3.13 venv (with pip) for the pip resolver...")
        subprocess.run(["uv", "venv", str(venv), "--python", PYVER, "--seed", "--quiet"],
                       check=True, env=ENV)
    return str(py)


def uv_verdict(pkg, timeout):
    try:
        p = subprocess.run(["uv", "pip", "compile", "-", "--python-version", PYVER,
                            "--quiet", "--no-progress", "--no-config"],
                           input=pkg, capture_output=True, text=True, timeout=timeout, env=ENV)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return None


def pip_verdict(py, pkg, timeout):
    try:
        p = subprocess.run([py, "-m", "pip", "install", pkg, "--dry-run", "--ignore-installed",
                            "--quiet", "--disable-pip-version-check", "--report", os.devnull],
                           capture_output=True, text=True, timeout=timeout, env=ENV)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return None


def probe(py, pkg, timeout):
    return {"name": pkg, "uv": uv_verdict(pkg, timeout), "pip": pip_verdict(py, pkg, timeout)}


def mcnemar(b, c):
    """McNemar chi-square with continuity correction (1 dof)."""
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    # survival of chi2 with 1 dof
    from math import erfc, sqrt
    p = erfc(sqrt(chi2 / 2.0))
    return float(chi2), float(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT / "crosscheck.log", mode="w")])

    py = ensure_venv()
    names = json.load(open(OUT / "_all_names.json"))
    sample = random.Random(args.seed).sample(names, args.n)
    LOG.info("cross-checking %d packages: uv vs pip, both targeting Python %s", args.n, PYVER)

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(probe, py, nm, args.timeout): nm for nm in sample}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 20 == 0:
                LOG.info("  %d/%d (%.0fs)", i, args.n, time.time() - t0)

    # keep packages both resolvers decided (neither timed out)
    dec = [r for r in rows if r["uv"] is not None and r["pip"] is not None]
    uv_fossil = np.array([not r["uv"] for r in dec])     # fossil = not installable
    pip_fossil = np.array([not r["pip"] for r in dec])
    n = len(dec)
    agree = float(np.mean(uv_fossil == pip_fossil)) if n else 0.0
    # confusion (fossil = positive)
    a = int(np.sum(uv_fossil & pip_fossil))      # both fossil
    d = int(np.sum(~uv_fossil & ~pip_fossil))    # both installable
    b = int(np.sum(uv_fossil & ~pip_fossil))     # uv fossil, pip ok
    c = int(np.sum(~uv_fossil & pip_fossil))     # pip fossil, uv ok
    from sklearn.metrics import cohen_kappa_score
    kappa = float(cohen_kappa_score(uv_fossil, pip_fossil)) if len(set(uv_fossil)) > 1 else 1.0
    chi2, pval = mcnemar(b, c)

    metrics = {
        "mode": "resolver-crosscheck", "pyver": PYVER, "n_sampled": args.n, "n_decided_both": n,
        "uv_fossil_prevalence": float(uv_fossil.mean()) if n else None,
        "pip_fossil_prevalence": float(pip_fossil.mean()) if n else None,
        "raw_agreement": agree, "cohen_kappa": kappa,
        "confusion": {"both_fossil": a, "both_installable": d,
                      "uv_fossil_pip_ok": b, "pip_fossil_uv_ok": c},
        "mcnemar_chi2": chi2, "mcnemar_p": pval,
        "n_uv_timeout": sum(1 for r in rows if r["uv"] is None),
        "n_pip_timeout": sum(1 for r in rows if r["pip"] is None),
        "elapsed_sec": round(time.time() - t0, 1),
        "interpretation": ("resolvers agree" if agree >= 0.9 and pval > 0.05
                           else "resolvers disagree systematically" if pval <= 0.05
                           else "moderate agreement"),
    }
    json.dump(metrics, open(OUT / "metrics_crosscheck.json", "w"), indent=2)
    json.dump(rows, open(OUT / "crosscheck_rows.json", "w"), indent=2)
    LOG.info("DONE: uv prevalence=%.1f%% pip prevalence=%.1f%% | agreement=%.1f%% kappa=%.2f | "
             "McNemar chi2=%.2f p=%.3f -> %s",
             100 * metrics["uv_fossil_prevalence"], 100 * metrics["pip_fossil_prevalence"],
             100 * agree, kappa, chi2, pval, metrics["interpretation"])
    LOG.info("confusion: %s", metrics["confusion"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
