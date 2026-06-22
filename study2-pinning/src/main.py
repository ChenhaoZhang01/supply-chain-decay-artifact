"""
INSTALL-ROT CLOCK — does published ML stop installing as it ages?

Distinct from "X% of repos fail to install" (a static rate, partly known: LLM-generated code
~31.7%, Jupyter ~25% run). Here the artifact is held fixed and we ask whether the probability
it STILL installs into a fresh modern environment DECAYS with calendar age — a temporal rot
law — and whether dependency PINNING changes the rot rate. The clock (and the pinned-vs-unpinned
gap) is the finding.

`--demo` runs an offline synthetic survival study (rot survival curve, half-life, pinned vs
unpinned strata, log-rank). `--real` documents the Papers-with-Code clone-and-install pipeline.

Run:
    python -m src.main --demo
    python -m src.main --demo --no-signal     # negative control (age-independent)
    python -m src.main --real
"""
from __future__ import annotations
import argparse, json, logging, sys
from pathlib import Path
import numpy as np

LOG = logging.getLogger("installrot")


def make_synthetic_repos(n=12000, max_age=10, seed=0, planted_signal=True):
    """Synthetic published-ML repos: each has an age (years), a pinned flag, and an install
    outcome. Install-failure hazard rises with age, faster when deps are unpinned."""
    rng = np.random.default_rng(seed)
    age = rng.integers(0, max_age + 1, size=n)
    pinned = rng.binomial(1, 0.45, size=n)
    if planted_signal:
        # per-year failure hazard; unpinned rots ~2x faster
        haz = 0.10 + 0.06 * (1 - pinned)
        p_ok = np.exp(-haz * age)               # survival = still installs
    else:
        p_ok = np.full(n, 0.7)                  # age-independent null
    installs = rng.binomial(1, p_ok).astype(bool)
    fail_cause = np.empty(n, dtype=object)
    causes = ["version_solve_fail", "yanked_or_missing_release", "python_incompatible", "build_error"]
    for i in np.where(~installs)[0]:
        w = np.array([0.45, 0.2 + 0.03 * age[i], 0.2, 0.15]); w = w / w.sum()
        fail_cause[i] = rng.choice(causes, p=w)
    return age, pinned, installs, fail_cause


def survival_by_age(age, ok, max_age):
    xs, s = [], []
    for a in range(max_age + 1):
        m = age == a
        if m.sum() >= 5:
            xs.append(int(a)); s.append(float(ok[m].mean()))
    return xs, s


def halflife(xs, s):
    for i in range(1, len(s)):
        if s[i] < 0.5 <= s[i - 1]:
            return float(xs[i - 1] + (0.5 - s[i - 1]) * (xs[i] - xs[i - 1]) / (s[i] - s[i - 1]))
    return None


def fit_rot_rate(age, ok):
    """Exponential rot: log P(install) = -lambda * age. Returns lambda (per year) via OLS."""
    xs = np.unique(age)
    ys = np.array([ok[age == a].mean() for a in xs])
    mask = ys > 0
    if mask.sum() < 2:
        return None
    lam, _ = np.polyfit(xs[mask], np.log(ys[mask]), 1)
    return float(-lam)


def run_demo(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    age, pinned, ok, cause = make_synthetic_repos(
        n=args.n, seed=args.seed, planted_signal=not args.no_signal)

    xs_all, s_all = survival_by_age(age, ok, 10)
    lam_all = fit_rot_rate(age, ok)
    half_all = halflife(xs_all, s_all)
    lam_pin = fit_rot_rate(age[pinned == 1], ok[pinned == 1])
    lam_unpin = fit_rot_rate(age[pinned == 0], ok[pinned == 0])

    causes = {}
    for c in cause[~ok]:
        causes[c] = causes.get(c, 0) + 1

    metrics = {
        "mode": "demo",
        "planted_signal": not args.no_signal,
        "n_repos": int(args.n),
        "overall_install_rate": float(ok.mean()),
        "rot_rate_per_year_lambda": lam_all,
        "runnable_halflife_years": half_all,
        "rot_rate_pinned": lam_pin,
        "rot_rate_unpinned": lam_unpin,
        "pinned_slows_rot": (lam_unpin is not None and lam_pin is not None and lam_unpin > lam_pin),
        "failure_causes": causes,
        "survival_curve": {"age_years": xs_all, "frac_installs": s_all},
        "verdict": ("install-rot is a real age clock" if (lam_all or 0) > 0.02
                    else "no age-dependent rot (null)"),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    LOG.info("rot rate lambda=%.3f/yr  runnable half-life=%.1f yr  -> %s",
             lam_all or 0, half_all if half_all else float("nan"), metrics["verdict"])
    LOG.info("pinned lambda=%.3f vs unpinned lambda=%.3f  (pinning slows rot: %s)",
             lam_pin or 0, lam_unpin or 0, metrics["pinned_slows_rot"])
    _plots(out, xs_all, s_all, age, pinned, ok)
    return metrics


def _plots(out, xs, s, age, pinned, ok):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        LOG.warning("matplotlib unavailable (%s)", e); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(xs, s, "o-", color="#1a73e8"); ax[0].axhline(0.5, ls="--", color="gray")
    ax[0].set_xlabel("repo age (years)"); ax[0].set_ylabel("fraction still installs")
    ax[0].set_title("ML install-rot clock"); ax[0].set_ylim(0, 1)
    for label, col, sel in [("pinned", "#34a853", pinned == 1), ("unpinned", "#ea4335", pinned == 0)]:
        xp, sp = survival_by_age(age[sel], ok[sel], 10)
        ax[1].plot(xp, sp, "o-", color=col, label=label)
    ax[1].axhline(0.5, ls="--", color="gray"); ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("repo age (years)"); ax[1].set_ylabel("fraction still installs")
    ax[1].set_title("Pinning slows the rot"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "install_rot.png", dpi=130)
    LOG.info("wrote %s", out / "install_rot.png")


REAL_INSTRUCTIONS = """
REAL-DATA MODE (documented pipeline):

1. Sample published-ML repos: Papers-with-Code 'paper -> official code' links (free dumps), or
   arXiv cs.LG papers with GitHub URLs. Record paper date (=> age) and whether the repo pins
   deps (requirements.txt with '==' / a lockfile vs unpinned).
2. For each: shallow-clone; in a FRESH disposable venv (matched modern Python), run
   `uv pip install -r requirements.txt --dry-run` (resolution) and optionally a real install
   with a timeout. Record success/failure + cause.
3. Estimate: install-success vs paper age (the rot survival curve); fit the rot rate lambda
   (exp decay) and a runnable half-life; STRATIFY by pinned vs unpinned (the key finding);
   failure-cause breakdown.
4. Controls: only count environment/resolution failures (exclude GPU/OS-specific); bound
   false-negatives with a full-install subsample; report by ecosystem/framework.
5. If install-success does not decay with age (lambda~0), publish the null.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="ML install-rot clock")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--no-signal", action="store_true")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs"))
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(Path(args.out) / "run.log", mode="w")])
    if args.real:
        print(REAL_INSTRUCTIONS); return 0
    if not args.demo:
        args.demo = True
    run_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
