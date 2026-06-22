"""Decompose model-loadability failures into format / auth / genuine-breakage strata.

The raw resolvable rate conflates four very different things. This separates them so the result is
honest: GGUF (wrong loader, llama.cpp format), gated (needs a token), needs-trust_remote_code
(custom, opt-in), and genuine breakage (non-GGUF checkpoints transformers can't resolve — the
model-side version-drift / fossilization signal).

Run from project root:   python -m src.decompose
"""
import json, os
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_gguf(x):
    return "gguf" in x["id"].lower()


def decompose(rows):
    """Split decided loadability rows into format / auth / genuine-breakage strata.

    The whole paper hinges on this separation: GGUF is a wrong-loader format mismatch, not decay,
    so it must be carved out before any "loadability" number means anything. `loadable_in_principle`
    is the only stratum where a failure is genuine version-drift breakage.
    """
    dec = [x for x in rows if x["loads"] is not None]
    gguf = [x for x in dec if is_gguf(x)]
    gated = [x for x in dec if not is_gguf(x) and x["cause"] == "gated_or_auth"]
    trc = [x for x in dec if not is_gguf(x) and x["cause"] == "needs_trust_remote_code"]
    core = [x for x in dec if not is_gguf(x) and x["cause"] not in ("gated_or_auth", "needs_trust_remote_code")]
    core_ok = sum(x["loads"] for x in core)
    genuine_fail = [x for x in core if not x["loads"]]
    return {
        "n_decided": len(dec),
        "cleanly_resolvable": sum(x["loads"] for x in dec),
        "strata": {
            "gguf_wrong_loader": len(gguf),
            "gated_needs_token": len(gated),
            "needs_trust_remote_code": len(trc),
            "genuine_breakage_non_gguf": len(genuine_fail),
        },
        "loadable_in_principle": {  # non-GGUF, non-gated, non-trc
            "n": len(core),
            "resolvable_rate": round(core_ok / len(core), 3) if core else None,
            "genuine_failure_causes": dict(Counter(x["cause"] for x in genuine_fail)),
        },
        "note": ("GGUF = llama.cpp format, not transformers-loadable by design (format fragmentation, "
                 "not decay). Genuine breakage = non-GGUF transformers checkpoints transformers can't "
                 "resolve, dominated by unknown_architecture (model_type newer than installed transformers)."),
    }


if __name__ == "__main__":
    rows = json.load(open(os.path.join(HERE, "outputs", "loadability_rows.json")))
    out = decompose(rows)
    json.dump(out, open(os.path.join(HERE, "outputs", "metrics_decomposition.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
