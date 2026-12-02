# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research codebase (docs and README are in Vietnamese) studying **byte-budgeted memory-bank compression for PatchCore-style industrial anomaly localization**. The question: how small can a nearest-neighbour memory bank get (64–512 KiB, counting PCA parameters and metadata) while keeping small-defect localization (`small_pro`, `small_aupro`) within 3 pp of a full FP32 bank? Configurations are frozen on 8 MVTec AD `dev` categories, then confirmed on held-out phases (`holdout`, `external` = MVTec AD 2, `visa`, `ksdd2`). Design and metric definitions live in `docs/protocol.md`, `docs/metrics.md`, `docs/prototype.md`.

## Setup and commands

Python 3.12 venv; torch/torchvision are installed separately (CUDA 12.6 wheel index, or `cpu` for offline checks), then:

```bash
python -m pip install -r study/requirements.txt
python -m pip install -e './centroid+coreset'   # required: study imports patchcore_candidate
```

Tests are `unittest`, fully offline with synthetic fixtures (no datasets or GPU needed):

```bash
python -m unittest discover -s tests                                  # all
python -m unittest discover -s tests -p "test_segment.py"             # one file
python -m unittest discover -s tests -p "test_segment.py" -k epsilon  # one test by name substring
```

Always run through `discover -s tests`: `tests/test_frontier.py` does `from test_study import write_fixture`, so `tests/` must be on `sys.path`. `test_dinomaly2_cli_smoke_with_official_weights` skips unless `DINOMALY2_TEST_WEIGHTS` points to the real weights file and the pinned Dinomaly2 checkout exists.

Lint config (ruff, line length 100, rules E/F/I/B/UP) is in `centroid+coreset/pyproject.toml`; ruff is not part of the requirements.

Study CLI (`python -m study <cmd>`): `plan`, `run`, `lock`, `verify`, `report`. Key flags: `--phase {dev,holdout,external,visa,ksdd2}`, `--suite {core,all,locked,prototype,prototype-search,segment}`, `--data`, `--device`, `--out` (defaults to `results/bank-<suite>`, or `results/bank-study` for core/all/locked). Dev pilots can narrow with `--category`, `--seed`, `--variant` (named variants automatically pull in their FP32 `full` and ladder references). `--cache` shares one feature cache across suites. Other entry points: `python -m study.audit` (image/component counts from masks only), `python -m study.compare` (score external continuous maps against a locked study), `python -m study.qualitative`, `python -m frontier.workspace {fetch,prepare}`, `python -m frontier.native {superadd,isvlpp,robis,patchcore}`, `python -m frontier.pq`, `python -m frontier.dinomaly2`. Full run order is in `README.md` and `frontier/README.md`.

## Architecture

**Packages.**
- `study/`: the benchmark harness and the proposed methods.
- `centroid+coreset/` (`patchcore_candidate`): the repo's original candidate, used by the harness as the `LEGACY` selectors in `study/runner.py`. It is fit on an internal ~12.5% probe split carved out of `build`.
- `frontier/`: adapters for external baselines (SuperADD, RoBiS, ISVL++, PatchCore full-frame, FAISS PQ, Dinomaly2). They stage data, export continuous score maps, and hand them to `study.compare`. Their pinned upstream checkouts go under `frontier/upstream/`, and `work/` and `exports/` are gitignored.

**Experiment matrix (`study/protocol.py`).** Everything is driven by frozen constants (categories per phase, `SEEDS = (13, 37, 73)`, budgets, `TARGET_FPR = 0.01`, `SMALL_AREA = 0.001`, decision margins) and the `Variant` dataclass. `Variant.name` is the canonical ID used for file names, CLI `--variant` and lock entries. Its format is `backbone__selector__encoding[__budget][__pcaN|__raw][__rhoN]`, e.g. `fusion__segment_hybrid__int8__262144__pca32`. Each suite (`variants(phase, suite, choices)`) is a different matrix. On non-dev phases, the matrix is restricted to what the lock chose.

**Pipeline per category (`study/runner.py::run_category`).**
1. `data.normal_splits` makes a deterministic, SHA-256-ordered `build`/`calibration` split and checks for content overlap with `test`.
2. `features.FeatureStore` extracts features, cached under `<out>/_cache`. Every image is resized to 392², giving a 28×28 grid of 384-D L2-normalized patches. `cnn` is WRN50-2, `vit` is pinned DINOv2-S, and `fusion` is both.
3. A bank is fit with one of three paths, chosen by selector:
   - `bank.fit_bank` for `full`/`greedy`/`random`/`centroid`.
   - `prototype.PrototypeFit` for PCA + e-means selectors (`PROJECTED_SELECTORS`).
   - `segment.SegmentFit` for `segment_*`.
   - Legacy `patchcore_candidate` for the `LEGACY` selectors.
4. The bank is serialized (formats `PCBANK01`, `PCSEGB01`, plus a `PCPCA001` projection file), then **reloaded from disk** for scoring. `artifact_bytes` = on-disk bank + PCA file size, and it must be ≤ budget.
5. Calibration score maps set a threshold at 1% FPR. Test maps are upsampled to native resolution and scored with `metrics.evaluate`.

Per-variant outputs live in `<out>/<phase>/<category>/<seed>/<variant>.{json,normal.json,maps.npz,bank,pca}`. `full` FP32 banks are fit once with seed 0, stored in `<seed>/../_full/` and reused across seeds.

**Provenance and locking (`study/trace.py`, `study/__main__.py`). This constrains code edits.**
- `implementation_digest()` hashes every `.py` in `study/`, `frontier/` and `centroid+coreset/src/patchcore_candidate/`, plus `study/requirements.txt` and `frontier/sources.json`. That hash is each record's `run_id`.
- **Any edit to those files changes `run_id`.** Existing results in an output dir then stop validating: `run` raises on mismatched existing records, and `lock.json` integrity fails. Use a fresh `--out` after code changes.
- `lock` freezes dev results into `lock.json`, with a hash of the dev records. Held-out phases refuse to run without a matching lock, and `lock` refuses to overwrite an existing one.
- `valid_records` also rejects mixed runtime environments or batch sizes within a phase/suite.
- Re-running `run` resumes: it verifies the existing artifacts by SHA-256 and rebuilds only incomplete ones.

**Decisions (`study/report.py`).** `report` re-verifies all artifacts, then writes CSVs, figures and `decision.json`. That file holds paired, category-level one-sided Student-t non-inferiority bounds against both `cnn__full__fp32` and the same-backbone full FP32 bank, tested as a fixed sequence from the largest budget down (stop at first failure; `insufficient_data` / `baseline_below_floor` are distinct from `does_not_qualify`), plus suite-specific contrasts such as `prototype_vs_pca_greedy_at_256_kib` and `segment_contrasts_at_256_kib`.

**Reference ladder.** `prototype`, `prototype-search` and `segment` matrices are wrapped by `protocol.with_ladder`, which inserts unbudgeted FP32 `pca_full` (all build patches projected) and `pool_full` (32,768-patch pool, projected or `__raw`) references before candidates, so loss splits into PCA / pool / selection+quantization. `pca_full`'s threshold (keyed per seed) becomes the PCA candidates' `reference_threshold`.

**Protocol invariant.** Only normal images (`build`, plus the internal probe carved from `build`) may be used to fit banks or tune anything. `calibration` is only for thresholds, and test images/masks never influence fitting or selection. The tests enforce this, e.g. disjoint probe splits and the staging-has-no-ground-truth checks.
