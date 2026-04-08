# Experiment 4: Integrated Stop Signal + Working Memory (Low Load)

Context for collaborators and AI assistants.

## Project overview

Experiment 4 replicates the **integrated design** from Experiment 2 (stop signal placed at the recognition probe, not nested between encoding and probe) but with a **lower working memory load** — set sizes of 0, 2, and 4 letters rather than 2, 4, and 6 (`exp_id: stop_signal_with_integrated_memory`). On 0-letter trials the memory display is `##` and the recognition probe is `()`, which the participant treats as "not in memory set".

The experiment also includes a **control block** using a simple stop-signal task with shapes only (no memory load), `exp_id: stop_signalc`. The control block shares the task scaffolding with the integrated block inside `experiment_4_task/stop_signal_with_integrated_memory/`.

- Task code: `experiment_4_task/stop_signal_with_integrated_memory/`
  (GitHub: lynde-wolf/stop_signal_integrated_memory_lowload_task)
- Pilot data: `raw_data/pilot_data/`

This analysis codebase is currently being set up to mirror `experiment_1/` and `experiment_2/`.

## Directory structure

```
experiment_4/
├── src/experiment_2/       # Core analysis package (to be renamed / populated)
│   └── config.py           # Path configuration (reads from .env)
├── tests/                  # pytest test suite
├── notebooks/              # Exploratory analysis notebooks
├── scripts/                # One-off or utility scripts
├── raw_data/               # Raw data from experiment server — NOT on git
│   └── pilot_data/         # Pilot run data
├── data/                   # All pipeline outputs — NOT on git
│   ├── preprocessed_data/
│   ├── results/
│   └── figures/
├── pyproject.toml          # Dependencies (managed with uv)
├── .env.example            # Template for local path config — copy to .env
└── .gitignore
```

## Environment setup

```bash
uv venv
uv sync
cp .env.example .env   # then edit .env with your local paths if needed
```

## Path configuration

All paths flow through `src/experiment_2/config.py` (name carried over from the exp 2 clone; can be renamed later). Two env vars can be set in `.env`:
- `EXP4_DATADIR` — where processed outputs go (defaults to `./data`)
- `EXP4_RAWDATADIR` — where raw data lives (defaults to `./raw_data`)

Raw data is never committed to git.

## Key conventions

- Mirror the conventions from `experiment_2/` where applicable — this is the direct low-load counterpart.
- Raw data is read-only. Never modify files in `raw_data/`.
- Notebooks in `notebooks/` are for exploration — analysis logic lives in `src/`.
- Tests live in `tests/` and run with `pytest`.

## Data source

Data is collected via Prolific and hosted on an Experiment Factory server (study collection 134). Raw exports arrive as battery JSON files containing multiple experiments and subjects.
