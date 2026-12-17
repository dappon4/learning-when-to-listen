# Learning When to Listen

## Setup

Use Python 3.11 or newer on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run
For the full experiment, extract the audio archive and place `Medley-solos-DB_metadata.csv` in the same data directory. [Medley-solos-DB v1.2](https://zenodo.org/records/3464194)

```bash
python run.py all --data-root /path/to/data
```

Results go to `outputs/`.
