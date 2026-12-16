# Original AAAI results

Original paper planning outcomes were extracted from the archived per-method `.tar.bz2` runs under `AAAI_logs`. Every available per-instance planner JSON payload is retained in `artifact_data/<source>/<benchmark>/<scope>/planning_results_paper.jsonl`, including plans, statuses, time, expanded states and pruned states. The original bundle SHA-256 values are in `provenance/paper_original/archive_index.csv`. Cluster stderr and duplicate generated training examples were omitted from the curated records; the complete original logs are archived under `original_logs/`.

Some archived stdout files lack a planner JSON payload. Their records have `missing_payload=true`, `solved=false`, and `status=unknown`; only an explicit exit code 124 is labeled a timeout. No plan, expansion count or success claim was invented for those entries. The table below reports their number separately.

The learned automata from those runs are under each `training/automata/` directory. Model DOT files are byte-identical to the source logs. JSON model metadata was changed only to replace obsolete absolute cluster paths with release-relative paths; original and release checksums are in `RELEASE_PROVENANCE.json`.

The source name `t_plant_watering_ehc` in the old logs maps to `t_plant_watering` here. The seven source/benchmark combinations contain both same-size (`training`) and generalized (`testing`) planning results. The frozen AAAI27 entry points support `hadd`; the archived records also include historical `hff` evaluations for comparison, but this release does not claim that `run_planning.py` reproduces HFF without modification.

| Trace source | Benchmark | Split | Records | Solved | Missing payloads |
|---|---|---|---:|---:|---:|
| RL | kitting | testing | 1496 | 1131 | 36 |
| RL | kitting | training | 720 | 705 | 1 |
| RL | majsp | testing | 360 | 71 | 88 |
| RL | majsp | training | 246 | 229 | 2 |
| RL | matchcellar | testing | 480 | 362 | 0 |
| RL | matchcellar | training | 756 | 756 | 0 |
| augmented | kitting | testing | 2618 | 1844 | 59 |
| augmented | kitting | training | 840 | 799 | 2 |
| augmented | majsp | testing | 360 | 76 | 124 |
| augmented | majsp | training | 246 | 229 | 2 |
| augmented | matchcellar | testing | 240 | 157 | 2 |
| augmented | matchcellar | training | 378 | 378 | 0 |
| augmented | t_plant_watering | testing | 576 | 85 | 127 |
| augmented | t_plant_watering | training | 264 | 93 | 35 |

The original logs are included as eight benchmark archives under `original_logs/`; see [their index](original_logs/README.md). The generated PDF tables and figures are in `artifact_data/augmented/analysis/paper-release/`, including separate RL and augmented outputs. Source-specific PDFs, SVGs, CSV and TSV planning data and tables, and analysis manifests are in `artifact_data/{RL,augmented}/analysis/paper-source-tables/`. All 70 source-specific PDFs match the corresponding flat paper PDFs byte for byte. Recreate the flat PDFs from the portable JSONL with `python run_analysis.py --experiment-source both --scope training --scope testing --rl-result-tag paper --augmented-result-tag paper --analysis-tag paper-release --check`, then omit `--check` and add `--overwrite` to regenerate them. Use `run_analysis_export.py` as described in the original logs index to regenerate the source-specific outputs. The paper JSONL includes all available methods and heuristics in one tagged result set. Run `python verify_artifact.py` and `python test_installation.py` after installing the pinned environment. The `experiments/` compatibility link keeps these frozen commands working.
