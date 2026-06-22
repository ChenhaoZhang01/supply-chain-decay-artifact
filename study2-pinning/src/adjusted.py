"""Age-adjusted test of the pinning paradox (addresses the paper's stated #1 confound).

Fits logistic regression  install ~ pinned + age_years  on the 100 resolved repos and reports
the age-adjusted odds ratio for pinning. If pinning stays significant after adjustment, package
age does not explain the pinned-vs-unpinned gap.

Run from project root:   python -m src.adjusted
"""
import json, os
import numpy as np
import statsmodels.api as sm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_adjusted(dec):
    """Logistic regression install ~ pinned + age on filtered repo rows.

    The paper's #1 confound is that pinning might just track package age. This isolates the pinning
    effect after adjusting for age; if `pinned_p` stays small, age does not explain the gap. Returns
    the metrics dict (and the OR expressed as unpinned-vs-pinned, the install advantage of not pinning).
    """
    y = np.array([1 if r["installs"] else 0 for r in dec])          # 1 = installs
    pinned = np.array([1 if r["pinned"] else 0 for r in dec])
    age = np.array([r["age_years"] for r in dec])

    X = sm.add_constant(np.column_stack([pinned, age]))            # const, pinned, age
    res = sm.Logit(y, X).fit(disp=False)
    or_ = np.exp(res.params)
    ci = np.exp(res.conf_int())
    adj = 1.0 / or_[1]   # unpinned-vs-pinned install advantage, age-adjusted
    return {
        "n": len(dec),
        "pinned_mean_age": float(age[pinned == 1].mean()),
        "unpinned_mean_age": float(age[pinned == 0].mean()),
        "pinned_coef": float(res.params[1]), "pinned_p": float(res.pvalues[1]),
        "age_coef": float(res.params[2]), "age_p": float(res.pvalues[2]),
        "adjusted_OR_unpinned_vs_pinned": float(adj),
        "adjusted_OR_ci95": [float(1 / ci[1, 1]), float(1 / ci[1, 0])],
        "pseudo_r2": float(res.prsquared),
    }


if __name__ == "__main__":
    rows = json.load(open(os.path.join(HERE, "outputs", "rot_rows.json")))
    dec = [r for r in rows if r.get("installs") is not None
           and r.get("age_years") is not None and r.get("pinned") is not None]
    out = fit_adjusted(dec)
    print(f"n={out['n']} | pinned mean age={out['pinned_mean_age']:.2f}  "
          f"unpinned mean age={out['unpinned_mean_age']:.2f}")
    print("\nLogistic regression: install ~ pinned + age_years")
    print(f"  pinned      coef={out['pinned_coef']:+.3f}  p={out['pinned_p']:.2e}")
    print(f"  age_years   coef={out['age_coef']:+.3f}  p={out['age_p']:.2e}")
    lo, hi = out["adjusted_OR_ci95"]
    print(f"\nAge-adjusted odds of installing, UNPINNED vs PINNED = "
          f"{out['adjusted_OR_unpinned_vs_pinned']:.1f}x (95% CI {lo:.1f}-{hi:.1f}), p={out['pinned_p']:.2e}")
    print("Verdict:", "pinning effect SURVIVES age adjustment" if out["pinned_p"] < 0.05
          else "pinning effect not significant after adjustment")
    json.dump(out, open(os.path.join(HERE, "outputs", "metrics_adjusted.json"), "w"), indent=2)
    print("\nwrote outputs/metrics_adjusted.json")
