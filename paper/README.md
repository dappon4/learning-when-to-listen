# Learning When to Listen

## Reproduce the results

Run from the project root in a fresh checkout. The commands write the `outputs/` layout consumed by the report scripts. Use Python 3.12 and the dependencies in [the project README](../README.md). The CPU runs used NumPy 2.5.3, pandas 3.0.5, librosa 1.0.0, scikit-learn 1.9.0, soundfile 0.14.0, PyTorch 2.11.0, and matplotlib 3.11.1. The STOP-head ablation used the same PyTorch version with the CUDA build running on CPU.

Download `Medley-solos-DB_metadata.csv` and `Medley-solos-DB.tar.gz` from the v1.2 release. Extract the audio and place the CSV at the data root. [Medley-solos-DB v1.2](https://zenodo.org/records/3464194)

```bash
python run.py all --data-root /path/to/medley-solos-db-v1.2 --seed 42 --seeds 42 43 44 --device cpu
python run.py all --data-root /path/to/medley-solos-db-v1.2 --seed 42 --seeds 42 43 44 --device cpu \
  --q-backup double --output-dir outputs/refinement/logistic-double
python -m paper.paired_bootstrap
python -m paper.stop_head_ablation outputs outputs/paper-stop-head
python -m paper.make_figure
```

To reproduce the classifier sensitivity analysis, select the MLP with the training and validation caches, then compare both backups on validation. The study selected the Double backup by averaging the two Q variants' validation returns across all costs and seeds.

```bash
python -m src.refine_classifier select --source outputs --output-dir outputs/refinement/classifier-selection \
  --epochs 50 --seed 42
for backup in max double; do
  python -m src.refine_classifier materialize --source outputs \
    --refinement-dir outputs/refinement/classifier-selection --output-dir "outputs/refinement/mlp-$backup"
  python run.py train --output-dir "outputs/refinement/mlp-$backup" --seeds 42 43 44 \
    --q-backup "$backup" --device cpu
done
python -m src.refine_classifier materialize --source outputs \
  --refinement-dir outputs/refinement/classifier-selection --output-dir outputs/refinement/mlp-double --include-test
python run.py evaluate --output-dir outputs/refinement/mlp-double --device cpu
```

| Report result | Output |
| --- | --- |
| Classifier accuracy and balanced accuracy across prefixes | `classifier_curve.csv` in `outputs/` and `outputs/refinement/mlp-double/` |
| MLP selection and backup comparison | `outputs/refinement/classifier-selection/trials.csv` and `training_history.csv` in each MLP output directory |
| Return, accuracy, and audio duration for the stopping policies | `aggregate_metrics.csv` in each `run.py` evaluation directory. Use cost 0.20 for the operating-point table and the unweighted mean of eight costs for the sweep averages. |
| Paired test-song intervals | `paper/paired_bootstrap.csv`, computed from the logistic clip-level results and the test UUID-to-song assignments in `outputs/manifest.csv` |
| Cost-independent STOP ablation and matched standard temporal Q | `outputs/paper-stop-head/metrics.csv` and `training_history.csv`. The former has per-split, per-seed, per-cost results. The latter records validation checkpoints. |
