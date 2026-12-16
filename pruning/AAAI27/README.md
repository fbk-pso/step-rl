# AAAI27 public release

This release contains the frozen AAAI27 code and input datasets, plus the original paper-run planning records and learned DFA models. The source-code digest in `ARTIFACT_MANIFEST.json` is unchanged. The publication additions and path normalization are recorded in `RELEASE_PROVENANCE.json`.

Start with [RESULTS.md](RESULTS.md) for the paper results, then follow the installation and reproduction guide below. The supplied `planning_results_paper.jsonl` files are derived from the August planning archives; their archive checksums are listed in `provenance/paper_original/archive_index.csv`. Upload instructions are in [UPLOAD.md](UPLOAD.md).

The [AAAI27 branch in fbk-pso/step-rl](https://github.com/fbk-pso/step-rl/tree/pruning/aaai27-public-artifact/pruning/AAAI27) contains this artifact. The [STEP-RL repository](https://github.com/fbk-pso/step-rl) may contain newer code.

For a GitHub checkout, run `python3 materialize_data.py` once from this directory before using the datasets. It restores two large trace CSVs from the committed gzip archives. The Zenodo archive already contains the expanded CSVs. Then run `sha256sum -c SHA256SUMS` to verify every file.

---

# AAAI27 artifact

This artifact reproduces RL trace generation, optional trace augmentation,
automata learning, automata-guided planning, and paper analysis for `majsp`,
`kitting`, `t_plant_watering`, and `matchcellar`. Run commands from the
`AAAI27` root.

## License

The artifact is available for independent reproduction, validation, and
extension. Code and scripts are licensed under GPL-3.0-or-later; datasets,
documentation, tables, and plots are licensed under CC BY 4.0. Bundled
third-party material retains its own notices. See `LICENSE` for the exact scope
and attribution requirements.

## Experiment layout

The curated inputs, models, planning records, tables, and plots are under
`artifact_data/`. The `original_logs/` archives preserve the unprocessed run
outputs. Frozen scripts and manifests use `experiments/`; this compatibility
link points to `artifact_data/` and keeps the reproduction commands working.
The `provenance/` directory indexes the original planning bundles and records
the analysis build.

The two data trees answer different experimental questions:

```text
artifact_data/
├── RL/<benchmark>/                 traces generated only by RL Tool
│   ├── training/                   traces, same-size instances, and RL automata
│   └── testing/                    generalized instances and RL planning results
└── augmented/<benchmark>/          RL traces plus augmentation-generated traces
    ├── training/                   augmented traces, same-size instances, and automata
    └── testing/                    generalized instances and planning results
```

`training` planning instances have the same parameter ranges and sizes used to
learn the automata. `testing` contains generalized, usually larger, instances.
Automata are always learned from `<source>/<benchmark>/training/traces.csv`,
then used for both scopes.

RL automata learning and RL planning are supported for `majsp`, `kitting`, and
`matchcellar`. The RL trace for `t_plant_watering` is only an input to data
augmentation; learn and plan for that benchmark under `augmented`.

## Installation

### Docker

On Ubuntu, install Docker Engine and the Compose v2 plugin if
`sudo docker compose version` does not already work:

```bash
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
sudo apt install docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin
sudo systemctl start docker
sudo docker run hello-world
sudo docker compose version
```

Then build and run the automatic installation tests:

```bash
sudo docker compose build --no-cache artifact
sudo docker compose run --rm artifact
```

Success ends with `PASSED: all 11 tests passed`. Docker commands in the
workflow use this prefix:

```text
sudo docker compose run --rm artifact python
```

### Without Docker

The main workflow was tested with Python 3.14.4:

```bash
sudo apt update
sudo apt install git python3 python3-venv
PYTHON_BOOTSTRAP=python3 ./setup_environment.sh
```

The setup creates `.venv`, installs the pinned packages (including Unified
Planning), and runs the same tests as Docker. Rerun them with:

```bash
.venv/bin/python test_installation.py
```

## 1. Optional: generate RL traces with RL Tool

> **Optional.** The artifact already includes every RL input trace required by
> Step 2. RL exploration is not deterministic, so regenerated traces and final
> results may differ slightly from the bundled results.

RL Tool has different dependencies and its own TamerLite version. Install it
in its isolated environment, not in the main `.venv`:

```bash
RLTOOL_PYTHON_BOOTSTRAP=python3 ./rl-tool/setup_environment.sh
```

Generate each benchmark separately. `--install` replaces that benchmark's
bundled `experiments/RL/<benchmark>/training/traces.csv` only after RL Tool
finishes successfully; omit `--install` to keep the new file under
`rl-tool/runs/` for comparison.

```bash
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py majsp --install
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py kitting --install
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py matchcellar --install
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py t_plant_watering --install
```

The first three traces can be used for both RL experiments and augmentation.
The `t_plant_watering` trace is generated only as an augmentation input; do not
run RL automata learning or RL planning for it. A quick configuration check or
small smoke run is available before committing to the full RL run:

```bash
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py majsp --check
rl-tool/.venv/bin/python rl-tool/scripts/run_artifact_traces.py majsp --episodes 10
```

RL Tool is intentionally outside the main Docker environment. A Docker-only
reproduction starts from the bundled RL traces.

## 2. Optional: data augmentation

> **Optional.** The artifact already contains the final augmented
> `training/traces.csv` for all four benchmarks. Skip directly to Step 3 to use
> those bundled datasets. Run this step only to reconstruct them from the RL
> traces or to augment newly generated RL traces from Step 1.

Data augmentation reads exactly:

```text
experiments/RL/<benchmark>/training/traces.csv
```

`run_refinement.py` runs the configured TSB refinement pipeline, keeps its
per-problem refined datasets and statistics under
`experiments/augmented/tmp/<benchmark>/`, and automatically invokes
`build_dataset.py`. The build keeps all surviving positive traces and samples
up to 150,000 negative traces with seed 42. Its final output is:

```text
experiments/augmented/<benchmark>/training/traces.csv
```

Run one benchmark at a time:

```bash
.venv/bin/python run_refinement.py majsp --timeout 600
.venv/bin/python run_refinement.py kitting --timeout 600
.venv/bin/python run_refinement.py matchcellar --timeout 600
.venv/bin/python run_refinement.py t_plant_watering --timeout 600
```

For Docker, retain the benchmark name and arguments, for example:

```bash
sudo docker compose run --rm artifact \
  python run_refinement.py kitting --timeout 600
```

Refinement can require substantial temporary space; at least 200 GB free is
recommended. At completion the runner prints the measured reclaimable size.
After checking the final `traces.csv`, delete only the exact temporary path it
printed, for example `experiments/augmented/tmp/kitting`. The runner never
deletes it automatically and refuses to reuse a non-empty temporary workspace.

## 3. Automata learning

Choose one benchmark and one trace source. For example, learn `majsp` from the
original RL traces:

```bash
.venv/bin/python run_training.py majsp --trace-source RL
```

Or learn it from the augmented traces:

```bash
.venv/bin/python run_training.py majsp --trace-source augmented
```

By default this trains every profile set in
`experiments/<source>/<benchmark>/training/automata_profiles.json`. Select one
profile set with, for example, `--profile-sets robot`. The learned files are
stored under:

```text
experiments/<source>/<benchmark>/training/automata/
```

`t_plant_watering --trace-source RL` is intentionally rejected. Use:

```bash
.venv/bin/python run_training.py t_plant_watering --trace-source augmented
```

Docker uses the same arguments:

```bash
sudo docker compose run --rm artifact \
  python run_training.py majsp --trace-source augmented
```

## 4. Planning

Only the `hadd` heuristic is supported. Results are written into the selected
source tree, never into the other one.

### One instance of one benchmark

This runs testing problem 42 of `kitting` with the baseline and every
configured learned method. Omitting `--method` means all methods:

```bash
.venv/bin/python run_planning.py kitting \
  --automata-source augmented \
  --scope testing --problem-id 42 \
  --heuristic hadd --timeout 600 \
  --output-tag kitting-augmented-testing-p42
```

Use `--method baseline` for only unpruned TamerLite. Learned method names are:

- `single_abstract` for the `monolithic` profile set;
- `multi-profile-<profile-set-name>` for a typed profile set;
- labels such as `single:abstract` and `multi:robot` are also accepted.

For example, run only the typed `kitting` automaton:

```bash
.venv/bin/python run_planning.py kitting \
  --automata-source augmented \
  --scope testing --problem-id 42 \
  --method multi-profile-robot__kit-int \
  --heuristic hadd --timeout 600 \
  --output-tag kitting-typed-testing-p42
```

Repeat `--method` to select more than one method. Use a new `--output-tag` for
each result set; pass `--overwrite` only when replacement is intentional.

### Define a new profile

Edit the profile file for the source whose automata you are training:

```text
experiments/<RL|augmented>/<benchmark>/training/automata_profiles.json
```

Add a named entry under `profile_sets`. Each inner list is an ordered tuple of
ANML action-parameter types. Type names must exist in that benchmark's
`domain.anml`. For example:

```json
{
  "schema_version": 1,
  "profile_sets": {
    "my_profile": {
      "profiles": [
        ["robot", "kit"],
        ["integer"]
      ]
    }
  }
}
```

Keep existing entries when adding this fragment. The standalone profile
`[""]` is the monolithic automaton and cannot be mixed with typed profiles in
one set. Train and select the new method with:

```bash
.venv/bin/python run_training.py kitting \
  --trace-source augmented --profile-sets my_profile
.venv/bin/python run_planning.py kitting \
  --automata-source augmented --scope testing \
  --method multi-profile-my_profile \
  --heuristic hadd --timeout 600 --output-tag kitting-my-profile
```

### All instances of one benchmark

Run both scopes as two explicit commands. Here `training` means same-size
instances; `testing` means generalized instances:

```bash
.venv/bin/python run_planning.py kitting \
  --automata-source augmented --scope training \
  --heuristic hadd --timeout 600 --output-tag kitting-augmented-full

.venv/bin/python run_planning.py kitting \
  --automata-source augmented --scope testing \
  --heuristic hadd --timeout 600 --output-tag kitting-augmented-full
```

To select only one scope, run only its command. To select only one method, add
`--method baseline`, `--method single_abstract`, or a typed method name to that
command. Replace `augmented` with `RL` for a supported RL benchmark.

The Docker form is identical after its prefix, for example:

```bash
sudo docker compose run --rm artifact python run_planning.py kitting \
  --automata-source augmented --scope testing --method baseline \
  --heuristic hadd --timeout 600 --output-tag kitting-baseline-testing
```

Planning result files are stored in:

```text
experiments/<source>/<benchmark>/<training|testing>/planning_results_<tag>.jsonl
experiments/<source>/<benchmark>/<training|testing>/planning_run_manifest_<tag>.json
```

## 5. Analyze available results

The analysis runner examines the selected result tag and scopes, analyzes every
matching result set that exists, and prints `[SKIP]` for unavailable
benchmark/scope combinations. A present but incomplete or inconsistent result
set remains an error. Thus analysis can run after one benchmark or one scope;
it does not require a complete benchmark matrix.

Analyze the augmented `kitting-augmented-full` results from the planning
example above:

```bash
.venv/bin/python run_analysis.py \
  --experiment-source augmented \
  --scope training --scope testing \
  --result-tag kitting-augmented-full \
  --analysis-tag kitting-available
```

To compare whatever matching RL and augmented results are available, give the
two planning tags:

```bash
.venv/bin/python run_analysis.py \
  --experiment-source both \
  --scope training --scope testing \
  --rl-result-tag RL_RESULT_TAG \
  --augmented-result-tag AUGMENTED_RESULT_TAG \
  --analysis-tag available-comparison
```

Use the same arguments after the Docker prefix for container analysis.

Single-source outputs are stored under:

```text
experiments/<source>/analysis/<analysis-tag>/
```

Combined output is stored under:

```text
experiments/augmented/analysis/<analysis-tag>/
```

The output contains two PDF tables (automata learning and planning), all
available time/plan-length scatter plots, all cactus plots, and
`analysis_manifest.json` with the exact inputs, generated files, and checksums.
