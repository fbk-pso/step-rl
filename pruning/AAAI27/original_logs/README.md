# Original AAAI logs

These eight archives contain the complete `AAAI_logs` tree used for the paper
release, including original planner stdout and stderr, Slurm outputs, model
files, training traces, intermediate profiles, and per-method planning bundles.
Each archive expands under `AAAI_logs/<source>/<benchmark>/`. The archives are
split by source and benchmark so every file fits GitHub's file size limit.

`archive_index.csv` lists the SHA-256 digest and source file count of every
archive. From the `AAAI27` directory, restore the two GitHub-compressed trace
CSVs, verify the release checksums, and extract the log archives with:

```bash
python3 materialize_data.py
sha256sum -c SHA256SUMS
for archive in original_logs/*.tar.gz; do tar -xzf "$archive"; done
```

The empty `RL_logs/t_plant_watering` directory is preserved. Plant Watering
paper planning uses the augmented logs. The original logs contain more
intermediate profiles and diagnostic files than the portable result set under
`experiments/`; the latter retains the paper planning records and models in
paths usable by the artifact scripts.

The original paper PDFs are in
`experiments/augmented/analysis/paper-release/`. The matching source-specific
PDF and SVG plots, CSV and TSV planning data and tables, and analysis manifests are in
`experiments/{RL,augmented}/analysis/paper-source-tables/`. Regenerate these
source-specific outputs from the paper JSONL records with:

```bash
python3 run_analysis_export.py --experiment-source RL --scope training --scope testing --result-tag paper --analysis-tag paper-source-tables --overwrite
python3 run_analysis_export.py --experiment-source augmented --scope training --scope testing --result-tag paper --analysis-tag paper-source-tables --overwrite
```
