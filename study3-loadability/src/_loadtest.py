"""Isolated model-loadability test (METADATA-ONLY: config resolution, no weight download).

Tests whether `transformers.AutoConfig.from_pretrained(id)` resolves a model's architecture under
the current `transformers` (downloads only the small config.json). This is the necessary first step
of any `from_pretrained` load; failure means the checkpoint cannot be loaded as-is. Run as a
subprocess so a hung resolution can be hard-killed.

Usage: python -m src._loadtest <model_id>   ->  one JSON line {"ok": bool, "cause": str|null}
"""
import sys, json


def main():
    mid = sys.argv[1]
    out = {"ok": None, "cause": None}
    try:
        import logging
        for n in ("transformers", "huggingface_hub", "urllib3", "filelock"):
            logging.getLogger(n).setLevel(logging.ERROR)
        from transformers import AutoConfig
        AutoConfig.from_pretrained(mid)        # resolves architecture; downloads config.json only
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["cause"] = f"{type(e).__name__}: {str(e)[:220]}"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
