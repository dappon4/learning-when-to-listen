# Learning When to Listen

## Paper

The paper formulates early instrument recognition as a reinforcement learning problem, compares stopping policies on Medley-solos-DB, and tests a cost-independent STOP value. [Read the paper (PDF)](paper/final_report.pdf) · [Reproduce the experiments](paper/README.md)

## Results

On the official test split, the one-step policy earned the highest mean return among deployable policies. The cost-independent STOP variant used 64 ms less audio than temporal Double Q and earned a slightly higher return.

| Policy | Mean return | Mean audio (s) | Accuracy |
| --- | ---: | ---: | ---: |
| One-step (myopic) | **0.2024** | 0.514 | 61.06% |
| Confidence-only Double Q | 0.1960 | 0.712 | 63.19% |
| Temporal Double Q | 0.1926 | 0.602 | 62.30% |
| Cost-independent STOP | 0.1936 | 0.538 | 61.53% |

Results are averaged across eight listening costs and three seeds.

![Test return and observed audio duration by listening cost for five stopping policies](paper/figures/stopping-tradeoff.png)

![Fixed-prefix logistic classifier accuracy and balanced accuracy on validation and test](paper/figures/classifier-accuracy.png)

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
