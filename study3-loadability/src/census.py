"""
MODEL-CHECKPOINT LOADABILITY CENSUS — can an aging Hugging Face model still be loaded?

The model-side sibling of the dataset Loadability Clock (project 32). For a download-weighted
sample of public HF models, we test whether `transformers.AutoConfig.from_pretrained` resolves the
checkpoint's architecture under the current `transformers` (config.json only, no weights), in an
isolated subprocess with a hard timeout. We report the loadable rate (gated separated), the share
that needs `trust_remote_code` (custom architectures), the dominant failure causes, and loadability
vs model age.

"Resolvable" is a necessary precondition for `from_pretrained`; it slightly over-counts vs a full
weight load (a resolvable config can still fail at weight download). Metric labeled accordingly.

Usage:
    python -m src.census --n 250 --workers 5 --timeout 45 --min-downloads 100
"""
from __future__ import annotations
import argparse, json, logging, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

LOG = logging.getLogger("model_census")
PROJ = Path(__file__).resolve().parent.parent
OUT = PROJ / "outputs"


def classify(exc: str) -> str:
    s = (exc or "").lower()
    if "trust_remote_code" in s or "custom code" in s or "requires you to execute" in s:
        return "needs_trust_remote_code"
    if "does not appear to have a file named config.json" in s or "no file named config" in s:
        return "no_config_json"
    if "gated" in s or "401" in s or "403" in s or "awaiting a review" in s or "access to model" in s:
        return "gated_or_auth"
    if "is not a valid model identifier" in s or "repositorynotfound" in s or "404" in s or "not found" in s:
        return "removed_or_missing"
    if "unrecognized" in s or "should have a `model_type`" in s or "keyerror" in s or "not recognized" in s:
        return "unknown_architecture"
    if "connection" in s or "timeout" in s or "timed out" in s or "max retries" in s:
        return "network_transient"
    return "other_error"


def try_resolve(mid, timeout):
    try:
        p = subprocess.run([sys.executable, "-m", "src._loadtest", mid],
                           capture_output=True, text=True, timeout=timeout, cwd=str(PROJ))
        for ln in reversed((p.stdout or "").splitlines()):
            ln = ln.strip()
            if ln.startswith("{"):
                d = json.loads(ln)
                return d["ok"], d.get("cause")
        return False, f"no_output_rc{p.returncode}: {(p.stderr or '')[:120]}"
    except subprocess.TimeoutExpired:
        return None, "resolve_timeout"


def probe(api, mid, created_at, timeout):
    rec = {"id": mid, "loads": None, "cause": None, "age_years": None}
    if created_at is None:
        try:
            created_at = api.model_info(mid).created_at
        except Exception:
            created_at = None
    if created_at is not None:
        try:
            rec["age_years"] = (datetime.now(timezone.utc) - created_at).days / 365.25
        except Exception:
            pass
    ok, cause = try_resolve(mid, timeout)
    if ok is None:
        rec["loads"], rec["cause"] = None, "resolve_timeout"
    else:
        rec["loads"] = ok
        rec["cause"] = classify(cause) if not ok else None
    return rec


def survival_by_age(rows, max_age=8):
    xs, s = [], []
    for a in range(max_age + 1):
        sub = [r for r in rows if r["age_years"] is not None and int(r["age_years"]) == a]
        if len(sub) >= 5:
            xs.append(a); s.append(float(np.mean([r["loads"] for r in sub])))
    return xs, s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--pool", type=int, default=8000)
    ap.add_argument("--min-downloads", type=int, default=100)
    ap.add_argument("--library", default="transformers",
                    help="restrict to this HF library so AutoConfig is the correct loader ('' = no filter)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT / "census.log", mode="w")])
    for n in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(n).setLevel(logging.WARNING)
    import transformers
    from huggingface_hub import HfApi
    api = HfApi()
    LOG.info("transformers %s | listing up to %d models (by downloads, library=%s)...",
             transformers.__version__, args.pool, args.library or "any")
    kw = {"limit": args.pool, "sort": "downloads"}
    if args.library:
        kw["library"] = args.library
    try:
        lister = api.list_models(**kw)
    except TypeError:
        lister = api.list_models(limit=args.pool)
    pool = []
    for info in lister:
        dl = getattr(info, "downloads", 0) or 0
        parts = info.id.split("/")
        if dl >= args.min_downloads and not (len(parts) == 2 and parts[0] == parts[1]):
            pool.append((info.id, getattr(info, "created_at", None)))
    LOG.info("pool after download/junk filter: %d models", len(pool))
    rng = random.Random(args.seed); rng.shuffle(pool)
    sample = pool[:args.n]
    LOG.info("probing %d model checkpoints (AutoConfig resolution)...", len(sample))

    recs, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(probe, api, mid, ca, args.timeout): mid for mid, ca in sample}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                recs.append(fut.result())
            except Exception:
                pass
            if i % 20 == 0:
                dec = [r for r in recs if r["loads"] is not None]
                rate = np.mean([r["loads"] for r in dec]) if dec else 0
                LOG.info("  %d/%d  resolvable=%.1f%%  (%.0fs)", i, len(sample), 100 * rate, time.time() - t0)

    n_timeout = sum(1 for r in recs if r["loads"] is None)
    dec = [r for r in recs if r["loads"] is not None]
    genuine = [r for r in dec if r["cause"] != "network_transient"]
    rate = float(np.mean([r["loads"] for r in genuine])) if genuine else 0.0
    non_gated = [r for r in genuine if r["cause"] != "gated_or_auth"]
    rate_excl_gated = float(np.mean([r["loads"] for r in non_gated])) if non_gated else 0.0
    causes = {}
    for r in genuine:
        if not r["loads"]:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    # "needs_trust_remote_code" is custom-code; count its prevalence among decided
    n_custom = causes.get("needs_trust_remote_code", 0)
    xs, sv = survival_by_age([r for r in genuine if r["age_years"] is not None])

    metrics = {
        "mode": "real", "transformers_version": transformers.__version__,
        "metric": "AutoConfig-resolvable (config.json only; necessary precondition for from_pretrained)",
        "n_sampled": len(sample), "n_decided": len(genuine), "n_timeout": n_timeout,
        "resolvable_rate": rate, "resolvable_rate_excl_gated": rate_excl_gated,
        "needs_trust_remote_code_count": n_custom,
        "failure_causes": causes,
        "survival_by_age": {int(a): round(v, 3) for a, v in zip(xs, sv)},
        "elapsed_sec": round(time.time() - t0, 1),
        "caveat": "config-resolvable over-counts vs full weight load; gated separated; transient excluded",
    }
    json.dump(metrics, open(OUT / "metrics_real.json", "w"), indent=2)
    json.dump(recs, open(OUT / "loadability_rows.json", "w"), indent=2, default=str)
    LOG.info("DONE: resolvable=%.1f%% (excl-gated %.1f%%) over %d models | needs_trust_remote_code=%d | timeouts=%d",
             100 * rate, 100 * rate_excl_gated, len(genuine), n_custom, n_timeout)
    LOG.info("failure causes: %s", causes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
