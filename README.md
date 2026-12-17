# Dimensionless evolved priority rules and LNS for 2D orthogonal bin packing

Author: **Pablo Agudo Moreno**, Independent Researcher (<paabloagudo01@gmail.com>).

This repository accompanies the manuscript `paper/main.pdf` (v1.0.0, December 2026). It contains the C++
engines and Python wrappers, the frozen official rule and frozen LNS configuration, all synthetic and
canonical datasets, per-instance canonical and clean-protocol results, audit reports, unit tests,
publication figures and scripts that recompute every aggregate, paired test and table number.

Release: https://github.com/pabloagudo01/evolved-scale-invariant-2bp/releases/tag/v1.0.0

License: MIT for code and data (`LICENSE`); the manuscript is submitted to arXiv under CC BY 4.0.
Citation metadata: `CITATION.cff`.

## Quick verification

```bash
python3 scripts/reproduce.py
```

This verifies the SHA-256 manifest of `data/`, the frozen config/rule/engine-source hashes, runs the
pytest suite, executes a deterministic iteration-limited LNS smoke test on six dev instances
(5 repair operators + greedy + Rollout-3, every layout independently validated in Python), and runs
`scripts/audit_numbers.py`, which must report zero discrepancies.

To regenerate the five vector figures (PDF + PNG) from the released result JSONs:

```bash
python3 scripts/reproduce.py --figures
```

(or `python3 scripts/make_figures.py`).

## Full canonical evaluation and clean LargeScale-R protocols (optional, long)

```bash
python3 scripts/reproduce.py --full-eval                # canonical suites into reproduced_results/
python3 scripts/reproduce.py --full-eval --suite lns2bp-rot1
```

Canonical budgets are wall-clock seconds: 1.0 s per small instance (BENG, CLASS, lns2bp) and 3.0 s per
LargeScale-R instance. On a contended 8-core Apple M2 host the complete blind evaluation took roughly
40 minutes per small 500/538-instance suite and about 12-23 minutes wall for the 200-instance
LargeScale suite with 4 workers. Re-running with wall-clock budgets is **not** expected to be bitwise
identical: the SA temperature depends on the elapsed wall-clock fraction and iteration counts vary
with machine load. Iteration-budget runs (`iter_limit > 0`, `time_limit = 0`) are deterministic; this
is what the unit tests and smoke verification exercise. The frozen results shipped in
`data/results/` are the ones analysed in the paper.

The two complementary clean LargeScale-R protocols are driven by:

```bash
python3 scripts/eval_greedy_lns.py --suite LargeScale-R-rot1 --workers 4
python3 scripts/eval_lns_large_clean.py --mode time --time-limit 43.0 --methods 0,1,2 --workers 4
python3 scripts/eval_lns_large_clean.py --mode iter --iter-limit 500 --methods 0,1,2 --workers 4
python3 scripts/stats_large_clean.py
```

The 43.0 s budget was pre-declared as `max(10.0, 2.5 * 17.1957 s)`, where 17.1957 s is the maximum
per-instance wall time of the corrected Greedy-Evolved construction on this suite. Both protocols
use the same frozen rule, configuration, seeds and four-worker harness as the canonical runs.

## Repository layout

```
data/                  synthetic split + canonical datasets (no leakage) + frozen config/rule
data/results/          per-instance canonical and clean-protocol results, paired stats, audits,
                       bibliography verification, published references
src/                   C++17 engines (v2b rotation-aware shelf, v3 rollout/beam, LNS) and Python wrappers
scripts/               evaluation, statistics, figures, audit and reproduction drivers
tests/                 pytest suite (engine, rotation, LNS, validator, scale invariance, determinism, release data)
paper/                 main.tex, references.bib, main.pdf, figures/ (PDF+PNG)
data/data_manifest.json SHA-256 of every file under data/
```

The prebuilt `.dylib` files target macOS arm64. On other systems recompile the three C++ engines from
`src/` (e.g. `clang++ -O3 -shared -fPIC -std=c++17 src/bpp_lns_engine.cpp -o src/libbpp_lns.dylib`)
and point `BPP_LIB`, `BPP_LIB_V3`, `BPP_LNS_LIB` at the rebuilt libraries if needed. On this host the
engines were compiled with Homebrew clang 23.1.7 (`-O3 -march=native`); the Apple clang driver needed
the Homebrew clang include paths for the C++ standard library.

## Frozen artifacts

* Official rule: `raw_54246` (frozen before any canonical evaluation; `data/results/official_rule_frozen.json`),
  `place = (bssf * rank_max) * imin`, `item = (-item_perim + 0.2 * (-contact)) + min(0.0833, bssf)`.
  `rule_sha256`: `eeda90f2d15cd5a982054a93ee123761784f842f6f21e7448abcbdaff0738816`.
* LNS configuration: `data/lns_config_frozen.json`, `config_sha256`:
  `5aed186dbd2f6cf3a6552f50143634325a4bdb16ac669bf10c0d304120b801aa`,
  `engine_source_sha256`:
  `d39cc4cea20bb820a5a3ffcbc9261693416fcb0f4f26458e2c36466044b9234e`.
  Shared destruction (`k` uniform in 2..12; weights 0.5/0.25/0.25 for least-filled/random/partial-small;
  `partial_frac = 0.5`), shared SA acceptance (`t0 = 0.02`, `t1 = 0.001`) and per-instance seed
  `20261217 + idx`; zero perturbation noise; only the repair operator changes across the five LNS methods.

## Verification status (v1.0.0)

* `python3 -m pytest -q tests` passes in full (three consecutive runs before packaging).
* `scripts/audit_numbers.py` exits 0 with **zero discrepancies**; it independently recomputes totals,
  W/T/L, Wilcoxon signed-rank p-values, Holm-adjusted p-values, rank-biserial correlations, Cliff's
  delta, timing sums, validation counts, the corrected Greedy-Evolved audit, the clean LargeScale-R
  protocols and the bibliography verification, and checks that numeric tokens in `paper/main.tex`,
  this README and the submission guide are traceable to the verified result files.
* Validation: all 15,872 canonical layouts, 2,296 corrected Greedy-Evolved reruns and 1,200 clean
  LargeScale-R layouts were validated = **19,368 validation checks, 0 invalid** (17,272 distinct primary
  layouts; 0 bin mismatches between the old and corrected greedy runs). The 800 deterministic new
  layouts (200 greedy + 600 500-iteration) were additionally re-solved from scratch and re-validated
  with 0 bin, iteration, min-fill or validity mismatches. Every check verifies zero overlaps, zero bin
  overflow, exact item multiset and rotation-flag consistency.
* Corrected Greedy-Evolved timing on LargeScale-R: 142.19 s CPU / 334.30 s wall over the 200 instances
  (engine 142.08 / 334.06 s; maximum per instance 5.30 s CPU and 17.20 s wall), replacing the invalid
  slow-path measurement 1333.59 s CPU / 2277.13 s wall caused by unconditional evaluation of unused
  extra features and rank blocks in the v2b engine.
* `paper/main.pdf` compiles cleanly with four `pdflatex` passes plus `bibtex` (no errors, warnings,
  undefined references, overfull or underfull boxes). The arXiv tarball compiles from scratch to a
  byte-identical PDF.

## Key results (bins, lower is better)

Canonical frozen blind evaluation: 1.0 s/instance small suites, 3.0 s/instance LargeScale-R, rotations
off/on as indicated (Greedy timings are the corrected LNS-engine measurements). `E` = LNS-Evolved,
`BSSFa` = LNS-Classical-BSSF|area.

| suite | n | Greedy | Rollout-3 | E | BSSFa | Oracle60 | Published-LNS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLASS-rot0 | 500 | 7358 | 7282 | 7267 | 7265 | 7319 | -- |
| CLASS-rot1 | 500 | 7110 | 7031 | 7017 | 7029 | 7084 | -- |
| lns2bp-rot0 | 538 | 7597 | 7513 | 7493 | 7497 | 7557 | 7459 |
| lns2bp-rot1 | 538 | 7330 | 7249 | 7231 | 7244 | 7302 | 7190 |
| BENG-rot0 | 10 | 68 | 68 | 68 | 68 | 68 | -- |
| BENG-rot1 | 10 | 67 | 67 | 67 | 67 | 67 | -- |
| LargeScale-R-rot1 | 200 | 12094 | -- | 12076 | 12207 | 12190 | 11841 |

### Complementary clean LargeScale-R protocols

The 3.0 s canonical budget gave 26 zero-iteration runs for LNS-Evolved because the evolved initial
construction alone can take up to 17.1957 s wall. Two pre-declared complementary protocols remove this
artefact; every layout is valid and every run performs LNS iterations.

| LargeScale-R-rot1 (200 instances) | LNS-Evolved | BSSFa | BSSFm | Greedy-Evolved |
|---|---:|---:|---:|---:|
| 3.0 s canonical | 12076 | 12207 | 12157 | 12094 |
| 43.0 s clean (zero-iteration runs: 0) | 12066 | 12194 | 12144 | 12094 |
| 500 iterations deterministic (100000 per LNS method) | 12083 | 12232 | 12186 | 12094 |

* **43.0 s protocol:** LNS-Evolved vs BSSF|area: 104/96/0 W/T/L, mean difference -0.6400 bins, Holm p = 8.17e-21, rank-biserial +1.000, Cliff's delta -0.0227. LNS-Evolved vs BSSF|maxside:
  78/122/0 W/T/L, mean difference -0.3900 bins, Holm p = 1.03e-18, rank-biserial +1.000, Cliff's delta -0.0150. LNS-Evolved vs Greedy-Evolved: 28/172/0 W/T/L, mean difference -0.1400 bins, Holm p = 1.21e-07, rank-biserial +1.000, Cliff's delta -0.0075. Engine wall total for LNS-Evolved:
  8608.25 s versus nominal 8600 s (+0.096%). LNS-Evolved
  executes 1265485 iterations versus 11625870
  (9.2x) for BSSF|area and 14081852 (11.1x)
  for BSSF|maxside.
* **500-iteration control:** LNS-Evolved vs BSSF|area: 114/86/0 W/T/L, mean difference -0.7450 bins, Holm p = 4.37e-22, rank-biserial +1.000, Cliff's delta -0.0276. LNS-Evolved vs BSSF|maxside:
  94/105/1 W/T/L, mean difference -0.5150 bins, Holm p = 5.68e-20, rank-biserial +0.981, Cliff's delta -0.0202. LNS-Evolved vs Greedy-Evolved: 11/189/0 W/T/L, mean difference -0.0550 bins, Holm p = 9.77e-04, rank-biserial +1.000, Cliff's delta -0.0034. Every LNS method executes exactly
  100000 iterations; because the evolved repair costs more per iteration, its engine times are
  2444.2 s CPU / 4093.8 s wall
  versus 128.7 / 249.5 s
  for BSSF|area and 81.8 / 145.5 s
  for BSSF|maxside.

### Honest summary

LNS-Evolved significantly improves over Greedy-Evolved, Rollout-3-Evolved, Oracle60 and all four
classical LNS repairs on the pooled main four suites (and over classical repairs on LargeScale-R at
3.0 s), but the margins over classical repairs are small in bins and not uniform: on CLASS-rot0
BSSFa is not significantly different from E (10/478/12, Holm p = 1) and has 2 fewer total bins (7265
vs 7267). The published reference LNS is stronger on the lns2bp benchmark (7459 and 7190 bins vs 7493
and 7231; pooled 2/997/77, Holm p = 1.93e-16), at much larger recorded time budgets (time sums
2,211,771 ms and 2,153,374 ms on the 538 small instances), and on LargeScale-R (11841 bins, recorded
`bestTime` sum 56,229,667 ms = 15.62 h versus 3.0 s/instance canonical and 43.0 s/instance clean for
our runs). Time-budgeted runs are not bitwise reproducible; Rollout-3 is omitted on LargeScale-R
because even the corrected greedy construction reaches 17.20 s wall on the largest instances. Other
limitations are documented in the manuscript.
