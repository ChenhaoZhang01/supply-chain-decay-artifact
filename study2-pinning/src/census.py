"""
REAL install-rot census over arXiv ML papers that link a GitHub repo.

(Papers-with-Code's paper->repo dump was sunset in 2025, so we anchor on arXiv directly.)
For each year, sample cs.LG/cs.CV/cs.CL papers, extract github.com repo links from the
abstract/comment, fetch the repo's dependency manifest (requirements.txt OR pyproject.toml),
detect pinning, and run `uv pip compile` to test whether those deps still resolve into a fresh
Python 3.13. Age = paper submission date. Outputs install-success vs age (the rot clock).

Usage:
    python -m src.census --per-year 300 --years 2016-2024 --workers 10
"""
from __future__ import annotations
import argparse, json, logging, os, re, subprocess, sys, time, tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import requests

LOG = logging.getLogger("rotcensus")
OUT = Path(__file__).resolve().parent.parent / "outputs"
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
GH = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
ATOM = "{http://www.w3.org/2005/Atom}"
ARX = "{http://arxiv.org/schemas/atom}"
SKIP_OWNERS = {"sponsors", "features", "about", "topics", "marketplace", "explore"}


def arxiv_year(year, cats, max_results):
    import xml.etree.ElementTree as ET
    catq = "+OR+".join(f"cat:{c}" for c in cats)
    q = f"({catq})+AND+submittedDate:[{year}01010000+TO+{year}12312359]"
    url = ("http://export.arxiv.org/api/query?search_query=" + q +
           f"&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=ascending")
    out = []
    try:
        r = requests.get(url, timeout=60)
        root = ET.fromstring(r.text)
        for e in root.findall(f"{ATOM}entry"):
            pub = e.findtext(f"{ATOM}published")
            summ = e.findtext(f"{ATOM}summary") or ""
            comment = e.findtext(f"{ARX}comment") or ""
            out.append((pub, summ + " " + comment))
    except Exception as ex:
        LOG.warning("arxiv %s failed: %s", year, ex)
    return out


def repo_from_text(text):
    m = GH.search(text)
    if not m:
        return None
    owner, repo = m.group(1), m.group(2).removesuffix(".git").rstrip(".")
    if owner.lower() in SKIP_OWNERS:
        return None
    return f"{owner}/{repo}"


def _get(url):
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200 and r.text.strip():
            return r.text
    except Exception:
        pass
    return None


def fetch_deps(repo):
    """Return (requirement_lines:list[str], source:str, pinned:bool) or (None, reason, None)."""
    for branch in ("main", "master"):
        # 1) requirements.txt variants
        for fn in ("requirements.txt", "requirements/requirements.txt", "requirements/base.txt"):
            t = _get(f"https://raw.githubusercontent.com/{repo}/{branch}/{fn}")
            if t:
                lines = [ln.strip() for ln in t.splitlines()
                         if ln.strip() and not ln.strip().startswith(("#", "-", "git+", "http", "."))]
                if lines:
                    return lines, "requirements.txt", ("==" in t)
        # 2) pyproject.toml (PEP 621)
        t = _get(f"https://raw.githubusercontent.com/{repo}/{branch}/pyproject.toml")
        if t:
            try:
                data = tomllib.loads(t)
                deps = (data.get("project", {}) or {}).get("dependencies", []) or []
                if deps:
                    return list(deps), "pyproject.toml", any("==" in d for d in deps)
            except Exception:
                pass
    return None, "no_manifest", None


def classify(stderr):
    s = (stderr or "").lower()
    if "no solution found" in s or "are incompatible" in s or "conflict" in s:
        return "unsatisfiable_dependencies"
    if "no wheels with a matching python" in s or "requires-python" in s:
        return "python_incompatible"
    if "was not found" in s or "no available distribution" in s:
        return "missing_release"
    if "failed to build" in s or "build backend" in s:
        return "build_failure"
    return "other"


def resolve(lines, pyver, timeout):
    payload = "\n".join(lines)
    try:
        p = subprocess.run(["uv", "pip", "compile", "-", "--python-version", pyver,
                            "--quiet", "--no-progress", "--no-config"],
                           input=payload, capture_output=True, text=True, timeout=timeout, env=ENV)
        return (p.returncode == 0), (None if p.returncode == 0 else classify(p.stderr))
    except subprocess.TimeoutExpired:
        return None, "resolve_timeout"


def probe(pub, text, pyver, timeout):
    repo = repo_from_text(text)
    if not repo:
        return {"has_repo": False}
    lines, source, pinned = fetch_deps(repo)
    age = None
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(pub.replace("Z", "+00:00"))).days / 365.25
    except Exception:
        pass
    if lines is None:
        return {"has_repo": True, "repo": repo, "source": "no_manifest", "installs": None, "age_years": age}
    ok, cause = resolve(lines, pyver, timeout)
    return {"has_repo": True, "repo": repo, "source": source, "pinned": pinned,
            "age_years": age, "installs": ok, "cause": cause}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-year", type=int, default=300)
    ap.add_argument("--years", default="2016-2024")
    ap.add_argument("--cats", default="cs.LG,cs.CV,cs.CL")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--pyver", default="3.13")
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT / "census.log", mode="w")])
    y0, y1 = (int(x) for x in args.years.split("-"))
    cats = args.cats.split(",")

    papers = []
    for y in range(y0, y1 + 1):
        b = arxiv_year(y, cats, args.per_year); papers += b
        LOG.info("arxiv %d: %d papers", y, len(b)); time.sleep(3)
    LOG.info("collected %d papers; probing...", len(papers))

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe, pub, txt, args.pyver, args.timeout) for pub, txt in papers]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.append(fut.result())
            except Exception:
                pass
            if i % 100 == 0:
                wreq = sum(1 for r in rows if r.get("installs") is not None)
                LOG.info("  %d/%d papers | repos=%d with-manifest-resolved=%d (%.0fs)",
                         i, len(papers), sum(1 for r in rows if r.get("has_repo")), wreq, time.time() - t0)

    have_repo = [r for r in rows if r.get("has_repo")]
    dec = [r for r in rows if r.get("installs") is not None]
    rate = float(np.mean([r["installs"] for r in dec])) if dec else None
    pin = [r for r in dec if r.get("pinned")]
    unp = [r for r in dec if r.get("pinned") is False]
    causes = {}
    for r in dec:
        if not r["installs"]:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    surv = {}
    for r in dec:
        if r.get("age_years") is not None:
            bkt = int(r["age_years"]); surv.setdefault(bkt, []).append(int(r["installs"]))
    survival = {int(k): round(float(np.mean(v)), 3) for k, v in sorted(surv.items()) if len(v) >= 4}
    lam = None
    if survival and len(survival) >= 2:
        xs = np.array(list(survival.keys()), float); ys = np.array(list(survival.values()), float)
        m = ys > 0
        if m.sum() >= 2:
            lam = float(-np.polyfit(xs[m], np.log(ys[m]), 1)[0])

    metrics = {
        "mode": "real", "source": "arxiv->github (requirements.txt|pyproject.toml)", "pyver": args.pyver,
        "n_papers": len(papers), "n_with_github_link": len(have_repo),
        "n_resolved": len(dec), "n_no_manifest": sum(1 for r in have_repo if r.get("source") == "no_manifest"),
        "install_success_rate": rate, "rot_rate_lambda_per_year": lam,
        "install_rate_pinned": (float(np.mean([r["installs"] for r in pin])) if pin else None),
        "install_rate_unpinned": (float(np.mean([r["installs"] for r in unp])) if unp else None),
        "n_pinned": len(pin), "n_unpinned": len(unp),
        "failure_causes": causes, "survival_by_age": survival,
        "elapsed_sec": round(time.time() - t0, 1),
        "caveat": "repos linked in arXiv abstract/comment; requirements.txt|pyproject deps; uv builds sdists (timeout)",
    }
    json.dump(metrics, open(OUT / "metrics_real.json", "w"), indent=2)
    json.dump(rows, open(OUT / "rot_rows.json", "w"), indent=2)
    LOG.info("DONE: github-link rate=%d/%d | resolved n=%d | install-success=%s | lambda=%s/yr",
             len(have_repo), len(papers), len(dec), round(rate, 3) if rate else None, lam)
    LOG.info("pinned=%s (n=%d) unpinned=%s (n=%d) | causes=%s",
             metrics["install_rate_pinned"], len(pin), metrics["install_rate_unpinned"], len(unp), causes)
    LOG.info("survival by age: %s", survival)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
