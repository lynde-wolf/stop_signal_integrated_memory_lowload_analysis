# CLAUDE.md — Instructions for AI Assistants

This file is the authoritative reference for AI assistants working in this project. It documents the directory structure, preprocessing pipeline, module inventory, and notebook style conventions.

---

## Project overview

Experiment 2 integrates the stop signal directly into a memory task (`stop_signal_with_integrated_memory`). Participants perform memory encoding trials interleaved with integrated stop+probe trials where the go/stop response also serves as the memory recognition response. A control block uses a simple stop-signal task with shapes only (no memory load).

Data is collected via Prolific and hosted on an Experiment Factory server (study collection 134). Raw exports arrive as battery JSON files containing multiple experiments and subjects.

---

## Directory structure

```
experiment_2/
├── src/experiment_2/              # Core analysis package
│   ├── config.py                  # Path configuration (reads .env)
│   ├── unpack_battery.py          # Battery JSON → per-subject CSVs (Step 1)
│   ├── serverExperimentalData.py  # Per-file JSON → per-subject CSVs (Step 1 alt)
│   ├── clean_shape.py             # Raw CSVs → reshaped trial-level CSVs (Step 2)
│   ├── flag_to_exclude.py         # QC exclusion flagging (Step 3)
│   ├── create_post_qc_datasets.py # Apply exclusions → final trial datasets (Step 3)
│   ├── subjectwise_metrics.py     # Trial data → participant-level metrics (Step 4)
│   ├── calculate_binomial_thresholds.py  # Chance-level thresholds for QC
│   ├── bic_bayes.py               # BIC and Bayes Factor helpers
│   ├── within_subject_ci.py       # Cousineau-Morey within-subject CIs
│   └── utils.py                   # Shared utilities (load_json, etc.)
├── tests/                         # pytest test suite — one test_*.py per module
├── notebooks/                     # Analysis notebooks (exploration only)
│   └── deprec/                    # Retired notebooks (never deleted)
├── scripts/                       # One-off utility scripts
├── raw_data/                      # Raw data — NOT on git, read-only
│   ├── 134/                       # Study collection 134
│   │   ├── battery-308/           # Per-subject JSON files (unpacked)
│   │   ├── battery_308_*.json     # Battery JSON exports (batches)
│   │   └── battery_309_*.json     # Battery JSON exports (batches)
│   ├── pilot_data/
│   ├── unified.csv                # Server manifest (subject → filename mapping)
│   └── study_collections.json
├── data/                          # All pipeline outputs — NOT on git
│   ├── preprocessed_data/         # Per-subject CSVs (one folder per prolific_id)
│   │   └── <prolific_id>/
│   │       ├── stop_signal_with_integrated_memory/
│   │       │   └── sub-<pid>_task-<exp>_date-<ts>.csv
│   │       └── race_ethnicity_RMR_survey_rdoc/
│   │           └── sub-<pid>_task-<exp>_date-<ts>.csv
│   ├── results/                   # Cleaned, reshaped, and metric CSVs
│   └── figures/
├── pyproject.toml                 # Dependencies (uv), entry-points, tool config
├── .env.example                   # Template for local path config
└── .gitignore
```

---

## Preprocessing pipeline

The pipeline transforms raw server exports into analysis-ready datasets. Each step has a dedicated module in `src/experiment_2/` and a corresponding CLI entry-point registered in `pyproject.toml`.

### Step 1: Unpack raw data → per-subject CSVs

**When new data arrives as a battery JSON** (the common case for ongoing collection):

```python
from experiment_2.unpack_battery import unpack_battery
stats = unpack_battery("raw_data/<sc-num>/battery_<num>_<yyyy.mm.dd.num.json>")
```

CLI: `unpack-battery raw_data/<sc-num>/battery_<num>_<yyyy.mm.dd.num.json>'

This parses the battery JSON (which contains multiple experiments × subjects packed as Python-literal strings with JSON-encoded trialdata inside), extracts each subject's trial data into a DataFrame, and writes one CSV per subject per experiment into `data/preprocessed_data/<prolific_id>/<exp_name>/`.

**Battery JSON format notes:**
- Top-level keys are experiment names (e.g. `stop_signal_with_integrated_memory`, `race_ethnicity_RMR_survey_rdoc`).
- Each experiment maps to a list of `{"subject": "<id>", "data": "<python-dict-literal>"}`.
- The `data` string is a Python dict literal (single-quoted keys) — parsed with `ast.literal_eval`, not `json.loads`.
- Inside `data`, `trialdata` is a JSON-encoded string of trial rows.

**If data arrives as individual per-subject JSON files** (the older format in `raw_data/134/battery-308/`):

```python
# Uses serverExperimentalData.py — processes all JSON files under raw_data/
# CLI: preprocess
```

Both paths produce the same output layout in `data/preprocessed_data/`.

### Step 2: Clean and reshape → trial-level analysis files

```python
# CLI: clean_shape
```

Module: `clean_shape.py`. Reads per-subject CSVs from `data/preprocessed_data/`, splits into two output streams:
1. **Simple stop signal trials** (`test_simple_stop_trial`) — standalone go/stop trials, no memory component. Columns prefixed with `trial_`.
2. **Integrated memory + stop trials** (`test_memory_trial` + `test_integrated_probe_trial`) — reshaped so each row is one trial sequence with `memory_trial_*`, `stop_trial_*`, and `memory_recognition_*` columns.

Outputs per subject: `reshaped_stop_signal_data_<pid>.csv` and `reshaped_stop_signal_im_task_data_<pid>.csv`.
Combined outputs in `data/results/`: `all_participants_reshaped_data_stop_signal.csv` and `all_participants_reshaped_data_stop_signal_im_task.csv`.

### Step 3: QC and exclusion

Modules: `flag_to_exclude.py`, `create_post_qc_datasets.py`. Flags participants based on exclusion criteria (see `src/experiment_2/exclusion_criteria.txt`) and produces post-QC trial datasets.

### Step 4: Subject-wise metrics

```python
# CLI: subjectwise_metrics
```

Module: `subjectwise_metrics.py`. Computes participant-level summary metrics (SSRT, accuracy, RT, etc.) from the post-QC trial data.

### Running the full pipeline

```bash
unpack-battery raw_data/134/<battery_file>.json   # Step 1 (new data)
clean_shape                                        # Step 2
# Step 3 (QC — run as needed)
subjectwise_metrics                                # Step 4
```

Or programmatically, each module's `main()` function runs that step.

---

## Path configuration

All paths flow through `src/experiment_2/config.py` (`ProjectConfig` dataclass). Two env vars can be set in `.env`:
- `EXP2_DATADIR` — processed outputs (defaults to `./data`)
- `EXP2_RAWDATADIR` — raw data (defaults to `./raw_data`)

Never hardcode paths. Always use `config.preprocessed_data_dir`, `config.results_dir`, `config.figures_dir`, etc.

---

## Module inventory

| Module | Purpose | CLI entry-point |
|---|---|---|
| `config.py` | Path configuration via `ProjectConfig` | — |
| `unpack_battery.py` | Battery JSON → per-subject CSVs | `unpack-battery` |
| `serverExperimentalData.py` | Per-file JSON → per-subject CSVs | `preprocess` |
| `clean_shape.py` | Raw CSVs → reshaped trial-level data | `clean_shape` |
| `flag_to_exclude.py` | QC exclusion flagging | — |
| `create_post_qc_datasets.py` | Apply exclusions → final datasets | — |
| `subjectwise_metrics.py` | Trial data → participant metrics | `subjectwise_metrics` |
| `calculate_binomial_thresholds.py` | Chance-level accuracy thresholds | — |
| `bic_bayes.py` | BIC calculation, ΔBIC interpretation, BF₁₀ | — |
| `within_subject_ci.py` | Cousineau-Morey within-subject CIs | — |
| `utils.py` | `load_json` and shared helpers | — |

---

## Key conventions

- Raw data (`raw_data/`) is **read-only**. Never modify raw files.
- Analysis logic lives in `src/experiment_2/`. Notebooks are for exploration only.
- Every module in `src/` has a corresponding `tests/test_<module>.py`.
- Run `pytest` after any change to `src/`, `tests/`, or `pyproject.toml`.
- Dependencies managed with `uv` (`uv sync`). Python ≥ 3.12.

---

## Data collection notes

- Study collection: 134
- Platform: Prolific
- Battery 308: initial collection batch (per-subject JSON files in `raw_data/134/battery-308/`)
- Battery 309: second batch (2026-03-31), unpacked from `battery_309_2026.03.31.201525.json` — 9 survey + 7 task subjects added to preprocessed_data
- New batteries will follow the same naming pattern: `battery_<id>_<timestamp>.json`

---

## Notebook style guide

### Structure & cell ordering

Every notebook follows this structure, without exception:

1. **Cell 0 (Markdown)** — Title (`# Title: Subtitle`), one-line description, then `## Table of Contents` with a numbered list matching the section headers below
2. **Cell 1 (Code)** — All imports, config initialization, path definitions, and data loading
3. **Cell 2–3 (Markdown + Code)** — Import of the within-subject CI helper from `experiment_2.within_subject_ci`
4. **Remaining cells (alternating Markdown + Code)** — One markdown header per code section, numbered to match the TOC

Each markdown header cell precedes exactly one code cell. The markdown cell names and briefly describes what the code below does — including any statistical assumptions being tested or corrections applied.

---

### Imports cell

Always the very first code cell. Format:

```python
#imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import scipy.stats as stats

from experiment_2.config import ProjectConfig

# Initialize config — go up one level from notebooks/ to project root
project_root = Path.cwd().parent
config = ProjectConfig(project_root=project_root)

# Pathing
trial_wise_data_wm_path = config.results_dir / 'post_qc_stop_signal_wm_trials.csv'
trial_wise_data_stop_path = config.results_dir / 'post_qc_stop_signal_trials.csv'
subject_wise_metrics_wm_path = config.results_dir / 'post_qc_stop_signal_wm_metrics.csv'
subject_wise_metrics_stop_path = config.results_dir / 'post_qc_stop_signal_metrics.csv'

# Load data
trial_wise_data_wm = pd.read_csv(trial_wise_data_wm_path)
trial_wise_data_stop = pd.read_csv(trial_wise_data_stop_path)
metrics_data_wm = pd.read_csv(subject_wise_metrics_wm_path)
metrics_data_stop = pd.read_csv(subject_wise_metrics_stop_path)
```

Rules:
- Imports grouped (stdlib → third-party → project), no blank lines between groups
- Paths always go through `config`, never hardcoded
- Data loaded in the same cell as path definitions

---

### Section headers

**In markdown cells:** `## N. Section Name` — H2, numbered, matching the TOC entry exactly.

**In code cells:** major subsections delimited with `# === SECTION TITLE ===`. No other header style.

**Printed to console:** `print("="*70)` followed by the section title on the next line. Use `print("="*70)` again as a closing divider for long sections.

---

### Within-subject confidence intervals

The Cousineau (2005) + Morey (2008) within-subject CI function lives in `src/experiment_2/within_subject_ci.py`. Notebooks must **import** it — never redefine it inline:

```python
from experiment_2.within_subject_ci import calculate_within_subject_ci
```

Do not simplify or modify the canonical implementation. Changes go in the module, not in notebooks. Function signature: `calculate_within_subject_ci(data_matrix, confidence_level=0.95)`.

---

### Statistical output format

Always report: statistic, degrees of freedom, p-value, effect size, and a plain-English significance statement. Use this format:

```
t(df) = X.XXXX, p = 0.XXXXXX
Significant: Yes (α = 0.05)
Effect size (Cohen's d): X.XXXX (medium effect)
```

For RM ANOVAs, always run Mauchly's sphericity test first and apply Greenhouse-Geisser correction if violated. For pairwise comparisons, apply Bonferroni correction and state it explicitly.

BIC model comparisons and Bayes Factors live in `src/experiment_2/bic_bayes.py`. Notebooks must **import** these functions — never redefine them inline:

```python
from experiment_2.bic_bayes import calculate_bic, interpret_bic_delta, calculate_bf10
```

Always report ΔBIC, the evidence-strength label (via `interpret_bic_delta`), and BF₁₀ (via `calculate_bf10`). Changes to BIC/Bayes logic go in the module, not in notebooks.

Participant counts with complete data are always printed at the start of any analysis section: `Participants with complete data for all conditions: N`.

---

### Data filtering pattern

Use this pattern consistently when aligning across datasets:

```python
participants_both = list(set(metrics_data_stop['prolific_id']) &
                         set(metrics_data_wm['prolific_id']))

stop_data = metrics_data_stop[metrics_data_stop['prolific_id'].isin(participants_both)]
stop_data = stop_data.dropna(subset=['target_column'])

wm_data = metrics_data_wm[metrics_data_wm['prolific_id'].isin(participants_both)]
wm_data = wm_data.dropna(subset=['wm_col_1', 'wm_col_2'])

common_participants = list(set(stop_data['prolific_id']) & set(wm_data['prolific_id']))
stop_data_filtered = stop_data[stop_data['prolific_id'].isin(common_participants)]
wm_data_filtered = wm_data[wm_data['prolific_id'].isin(common_participants)]
```

---

### Commission vs. omission errors

These are distinct and must not be conflated. Definitions:

- **Omission error**: `memory_recognition_rt` is NaN (no response given). Even though `memory_recognition_correct_trial` is coded as 0 for these rows, they are not errors of commission.
- **Commission error**: `memory_recognition_correct_trial == 0` AND `memory_recognition_rt.notna()` (a response was given but was wrong).

Whenever grouping by "probe correct vs. probe incorrect," document explicitly which error types are included. If a sequential-dependency analysis uses `prev_probe_correct == 0`, add a comment noting whether omissions are included and why, or filter them out: `.loc[trial_data['memory_recognition_rt'].notna()]`.

---

### Figures

**Figure size:** `(10, 6)` for single plots; `(14, 5)` for two horizontal subplots; `(18, 5)` for three.

**Titles:** `fontsize=14, fontweight='bold'`. Subtitles (e.g. `\n(Within-Subject 95% CI)`) appended with a newline inside the title string.

**Axis labels:** `fontsize=13, fontweight='bold'`.

**Tick labels:** `fontsize=11`.

**Grid:** always `ax.grid(True, alpha=0.3, axis='y')` — light horizontal gridlines only.

**Always call** `plt.tight_layout()` then `plt.show()`.

**Color palettes:**

| Use case | Colors |
|---|---|
| 3 WM load conditions (0, 2, 4) | `['#2E86AB', '#A23B72', '#F18F01']` |
| Simple Stop + 3 WM loads | `['#C1121F', '#2E86AB', '#A23B72', '#F18F01']` |
| Two conditions (e.g. correct/incorrect) | `['#2E86AB', '#A23B72']` |
| Omission comparison | `['#E07A5F', '#81B29A']` |

**Bar plot configuration:**

```python
bars = ax.bar(x_pos, all_means, yerr=all_cis, capsize=8,
              alpha=0.8, color=colors, edgecolor='black', linewidth=1.5,
              error_kw={'linewidth': 2, 'ecolor': 'black'})
```

Always add value labels above bars:

```python
for bar, mean, ci in zip(bars, all_means, all_cis):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + ci + offset,
            f'{mean:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
```

Add a chance line (`y=0.5`) for accuracy plots and a reference line for baseline conditions:

```python
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Chance')
ax.axhline(y=simple_stop_mean, color='#C1121F', linestyle='--', linewidth=2.5,
           label='Simple Stop Reference')
```

**Histograms:** always add mean (red) and median (orange) reference lines with legend labels.

---

### Variable naming

| Suffix / pattern | Meaning |
|---|---|
| `trial_wise_data_{type}` | Trial-level DataFrame |
| `subject_wise_metrics_{type}` or `metrics_data_{type}` | Participant-level aggregated metrics |
| `{metric}_matrix` | Wide-format DataFrame: rows = participants, columns = conditions |
| `df_long_{metric}` | Long-format DataFrame for pingouin/statsmodels |
| `{metric}_means` | Array of condition means |
| `{metric}_cis` or `all_cis` | Array of CI half-widths |
| `common_participants` | Filtered list of IDs with complete data across datasets |

---

### Comments

Comments explain intent and methodology, not just mechanics. Steps in multi-step procedures get numbered comments (`# Step 1: ...`). Never leave a complex operation without a note on why it's done that way.

---

### Testing

Tests live in `tests/` and are run with pytest from the project root:

```bash
pytest
```

**When to run tests:** Run the full test suite whenever a file or folder in the pipeline is **added, renamed, or modified**. This includes any change to files under `src/experiment_2/`, `tests/`, or to `pyproject.toml`. Do not skip this step.

**When adding a new module:** Every new `.py` file added to `src/experiment_2/` must have a corresponding `tests/test_<module>.py`. The test file should cover, at minimum:

- Known-answer / hand-calculated cases for numerical functions
- Edge cases (empty inputs, single-row data, NaN handling)
- Basic type and shape checks on outputs

**When modifying an existing module:** After editing, run at least the tests for the changed module (`pytest tests/test_<module>.py`), then the full suite to check for regressions.

---

### Deprecated notebooks

Obsolete notebooks go in `notebooks/deprec/`. They are not deleted.
