"""
FOSSIL-PACKAGE CENSUS — prevalence of install-impossible packages on the live PyPI index.

Claim: a measurable, age-scaling fraction of the *current* PyPI index can no longer be
installed into a fresh modern environment ("fossils"), because their dependency closure is
now unsatisfiable. We report the prevalence, how fossilisation scales with package age and
dependency-closure size, and the failure-cause breakdown.

`--demo` runs a fully-offline synthetic census (deterministic) that exercises the whole
estimator: stratified-by-year sampling, prevalence with CI, a fossilisation survival curve,
and a failure-cause breakdown. `--real` does a metadata-level installability scan against the
live PyPI JSON API for a list of packages (fast proxy; the full study uses a resolver
dry-run).

Run:
    python -m src.main --demo
    python -m src.main --real --packages numpy,flask,some-old-pkg
"""
from __future__ import annotations
import argparse, json, logging, sys
from pathlib import Path
import numpy as np

LOG = logging.getLogger("fossils")
FAILURE_CAUSES = ["unsatisfiable_pin", "python_cap", "yanked_dependency", "missing_transitive"]


# ---------------------------------------------------------------- demo (offline)
def make_synthetic_index(n=40000, n_years=15, seed=0):
    """Synthetic PyPI-like index: each project has an age and a dependency-closure size.

    Fossilisation probability rises with age and closure size (the planted law), with a
    failure cause sampled conditionally.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(0, n_years, size=n)                 # years since last release
    closure = rng.poisson(6, size=n) + 1                   # transitive dependency count
    # planted fossilisation hazard: older + larger closure => more likely unsatisfiable
    z = -3.0 + 0.28 * age + 0.12 * (closure - 6)
    p = 1.0 / (1.0 + np.exp(-z))
    fossil = rng.binomial(1, p).astype(bool)
    # failure cause depends on why it broke
    cause = np.empty(n, dtype=object)
    for i in np.where(fossil)[0]:
        w = np.array([0.4 + 0.02 * closure[i], 0.25 + 0.03 * age[i], 0.2, 0.15], dtype=float)
        w = w / w.sum()
        cause[i] = rng.choice(FAILURE_CAUSES, p=w)
    return age, closure, fossil, cause


def prevalence_ci(fossil, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(fossil); point = float(fossil.mean())
    boot = [rng.choice(fossil, size=n, replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def survival_by_age(age, fossil, n_years):
    """Fraction STILL installable as a function of age (a fossilisation survival curve)."""
    xs, surv = [], []
    for a in range(n_years):
        m = age == a
        if m.sum() >= 5:
            xs.append(int(a)); surv.append(float(1.0 - fossil[m].mean()))
    return xs, surv


def fossil_halflife(xs, surv):
    """Age at which installability drops below 0.5 (linear interpolation)."""
    for i in range(1, len(surv)):
        if surv[i] < 0.5 <= surv[i - 1]:
            x0, x1, y0, y1 = xs[i - 1], xs[i], surv[i - 1], surv[i]
            return float(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0))
    return None


def run_demo(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    age, closure, fossil, cause = make_synthetic_index(n=args.n, seed=args.seed)
    point, lo, hi = prevalence_ci(fossil, seed=args.seed)
    xs, surv = survival_by_age(age, fossil, n_years=15)
    half = fossil_halflife(xs, surv)
    causes = {c: int((cause == c).sum()) for c in FAILURE_CAUSES}
    total_fossils = int(fossil.sum())
    cause_frac = {c: (causes[c] / total_fossils if total_fossils else 0.0) for c in FAILURE_CAUSES}

    metrics = {
        "mode": "demo",
        "n_packages": int(args.n),
        "fossil_prevalence": point,
        "prevalence_ci95": [lo, hi],
        "fossil_halflife_years": half,
        "failure_cause_counts": causes,
        "failure_cause_fraction": cause_frac,
        "survival_curve": {"age_years": xs, "frac_installable": surv},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    LOG.info("fossil prevalence = %.1f%% (95%% CI %.1f-%.1f), half-life ~%.1f yr",
             100 * point, 100 * lo, 100 * hi, half if half else float("nan"))
    LOG.info("dominant failure cause: %s", max(cause_frac, key=cause_frac.get))
    _plots(out, xs, surv, cause_frac, half)
    return metrics


def _plots(out, xs, surv, cause_frac, half):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        LOG.warning("matplotlib unavailable (%s)", e); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(xs, surv, "o-", color="#1a73e8")
    ax[0].axhline(0.5, ls="--", color="gray")
    if half: ax[0].axvline(half, ls=":", color="red", label=f"half-life ~{half:.1f}y")
    ax[0].set_xlabel("package age (years)"); ax[0].set_ylabel("fraction still installable")
    ax[0].set_title("PyPI fossilisation survival curve"); ax[0].set_ylim(0, 1); ax[0].legend()
    ks = list(cause_frac.keys()); vs = [cause_frac[k] for k in ks]
    order = np.argsort(vs)
    ax[1].barh([ks[i] for i in order], [vs[i] for i in order], color="#34a853")
    ax[1].set_title("Why fossils break"); ax[1].set_xlabel("fraction of fossils")
    fig.tight_layout(); fig.savefig(out / "fossil_census.png", dpi=130)
    LOG.info("wrote %s", out / "fossil_census.png")


# ---------------------------------------------------------------- real (live PyPI)
def scan_real(packages, out, current_python=(3, 13)):
    """Metadata-level installability proxy via the PyPI JSON API (no resolver).

    Flags: requires_python excludes current Python; all newest-release files yanked. A full
    study should replace this with `uv pip install --dry-run` in a disposable venv.
    """
    import requests
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
    pyver = Version(f"{current_python[0]}.{current_python[1]}")
    rows = []
    for name in packages:
        rec = {"name": name, "fossil": None, "cause": None}
        try:
            r = requests.get(f"https://pypi.org/pypi/{name}/json", timeout=15)
            if r.status_code != 200:
                rec.update(fossil=True, cause="not_found"); rows.append(rec); continue
            data = r.json()
            rp = data["info"].get("requires_python") or ""
            urls = data.get("urls", [])
            if rp and pyver not in SpecifierSet(rp):
                rec.update(fossil=True, cause="python_cap")
            elif urls and all(u.get("yanked") for u in urls):
                rec.update(fossil=True, cause="yanked_dependency")
            else:
                rec.update(fossil=False, cause=None)
        except Exception as e:  # pragma: no cover
            rec.update(fossil=None, cause=f"error:{type(e).__name__}")
        rows.append(rec)
        LOG.info("%-30s fossil=%s cause=%s", name, rec["fossil"], rec["cause"])
    scanned = [r for r in rows if r["fossil"] is not None]
    prev = (sum(r["fossil"] for r in scanned) / len(scanned)) if scanned else None
    metrics = {"mode": "real", "n_scanned": len(scanned), "fossil_prevalence_proxy": prev,
               "rows": rows, "note": "metadata proxy only; full study uses resolver dry-run"}
    (out / "metrics_real.json").write_text(json.dumps(metrics, indent=2))
    LOG.info("metadata-proxy fossil prevalence over %d pkgs = %s", len(scanned),
             f"{prev:.2%}" if prev is not None else "n/a")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description="PyPI fossil-package census")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--real", action="store_true", help="scan live PyPI (metadata proxy)")
    ap.add_argument("--packages", default="", help="comma-separated names for --real")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs"))
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(Path(args.out) / "run.log", mode="w")])
    if args.real:
        pkgs = [p.strip() for p in args.packages.split(",") if p.strip()]
        if not pkgs:
            LOG.error("--real needs --packages name1,name2,..."); return 2
        scan_real(pkgs, Path(args.out)); return 0
    run_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
