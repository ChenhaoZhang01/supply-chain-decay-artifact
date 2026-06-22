# Software Supply-Chain Decay: replication artifact

This repository reproduces the three measurements in the paper "Software Supply-Chain Decay: Three
Measurements of Artifacts That Are Available but No Longer Usable." Each study is self-contained.

> Anonymized for double-blind review. Author and institution details are withheld. A permanent
> archived version with a DOI will be deposited on acceptance.

## Layout

```
study1-pypi-fossils/    Study 1: install-impossibility prevalence across PyPI
study2-pinning/         Study 2: the pinning paradox in arXiv-linked research code
study3-loadability/     Study 3: Hugging Face model loadability and format fragmentation
```

Each study folder contains:

- `src/` the measurement harness (census, classification, statistics).
- `tests/` stdlib `unittest` tests for the pure estimators and classifiers (no network).
- `outputs/` the metrics JSON and figures reported in the paper, plus per-artifact verdicts.
- `requirements.txt` the dependencies for that study.

## Reproducing

Python 3.13 is recommended. From a study folder:

```bash
pip install -r requirements.txt
python -m unittest discover tests        # run the offline tests
python -m src.census --help              # see live-census options
```

The live censuses query public data sources (the PyPI index and JSON API, the arXiv API, the GitHub
raw-content API, and the Hugging Face Hub API) and the `uv` resolver or the `transformers` library, so
exact counts shift over time as those ecosystems change. The committed `outputs/` are the snapshot used in
the paper.

### Key results, and where to find them

| Study | Headline | File |
|---|---|---|
| 1 | 13.4% of PyPI is install-impossible (n=9,990, CI 12.7-14.1) | `study1-pypi-fossils/outputs/metrics_real_n10k.json` |
| 1 | uv/pip cross-check, Cohen's kappa = 0.86 | `study1-pypi-fossils/outputs/metrics_crosscheck.json` |
| 2 | Pinned 15.4% vs unpinned 80% install; age-adjusted OR 21.5, p=1.9e-8 | `study2-pinning/outputs/metrics_real.json`, `metrics_adjusted.json` |
| 3 | 30% GGUF, 17% genuine breakage among transformers-tagged models | `study3-loadability/outputs/metrics_decomposition.json` |

## Notes on method

- Every use-test runs in an isolated, time-limited subprocess. No artifact is installed into the host.
- Building source distributions executes third-party code, so build-failure shares are upper bounds.
- A successful resolution is a lower bound on dysfunction: it means an artifact can be obtained and set up,
  not that it runs correctly.

## License

Code released under the MIT License. Sampled metadata in `outputs/` belongs to the respective upstream
projects and is included only to document the measurement.
