#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
DEFAULT_PYTHON="$ARTIFACT_ROOT/.venv/bin/python"

PYTHON_BIN="$DEFAULT_PYTHON"
CONFIG_PATH=""
DATASET_PATH=""
DOMAIN_PATH=""
OUTPUT_DIR=""
RPNI_ALGORITHM="gsm"
USE_SLURM=0
SLURM_QUEUE="compute"
SLURM_QUEUES=()
SLURM_CPUS_PER_TASK="1"
SLURM_MEM="50G"
SLURM_TIME=""
SLURM_EXCLUDE_NODES=""
SLURM_NODELIST=""
SLURM_LOG_DIR=""
SLURM_EXTRA_ARGS="--ntasks=1"
SLURM_JOBS_FILE=""
TRAINING_MANIFEST_FILE=""
SLURM_SUBMISSION_INDEX=0
PROFILES_FILE=""
PROFILE_SET_SELECTION=""
METHOD_SELECTION_EXPLICIT=0
PROFILE_SETS_MANIFEST_JSON=""

EXTRA_ARGS=()
SELECTED_METHODS=()
PROFILE_SET_ROWS=()
RESOLVED_METHODS=()
USEFUL_METHODS=(
  single_abstract
  multi-unary
  multi-unary-int
  multi-unary-const-actions
  multi-unary-int-const-actions
  multi-action
  multi-repeated
)
DEFAULT_METHODS=(
  single_plain
  single_split
  single_abstract
  multi-unary
  multi-unary-goals
  multi-unary-goals-init
  multi-unary-compact-goals-init
  multi-unary-compact-no-neg-goals-init
  multi-unary-int
  multi-unary-goals-int
  multi-unary-goals-init-int
  multi-unary-compact-goals-init-int
  multi-unary-compact-no-neg-goals-init-int
  multi-action
  multi-action-goals
  multi-action-goals-init
  multi-action-compact-goals-init
  multi-action-compact-no-neg-goals-init
  multi-action-int
  multi-action-goals-int
  multi-action-goals-init-int
  multi-action-compact-goals-init-int
  multi-action-compact-no-neg-goals-init-int
  multi-repeated
  multi-repeated-goals
  multi-repeated-goals-init
  multi-repeated-compact-goals-init
  multi-repeated-compact-no-neg-goals-init
  multi-repeated-int
  multi-repeated-goals-int
  multi-repeated-goals-init-int
  multi-repeated-compact-goals-init-int
  multi-repeated-compact-no-neg-goals-init-int
)

usage() {
  cat <<'EOF'
Usage:
  ./train_all_automata.sh \
    --experiment-dir /path/to/experiment_dir

Optional:
  --python /path/to/python
  --rpni-algorithm gsm|classic
  --refine-negatives-tsbt
  --refine-negatives-oplen
  --positive-trace-relaxation VALUE
  --keep-all-positive-traces
  --negative-traces N
  --planner-traces /path/to/planner_traces.csv
  --no-include-positive-prefixes
  --no-flip-acceptance
  --methods method1,method2,...
  --useful-methods
  --profiles-file /path/to/profiles.json
  --profile-sets name1,name2,...
  --slurm
  --queue QUEUE
  --queues QUEUE1,QUEUE2,...
  --cpus-per-task N
  --exclude-nodes NODE1,NODE2,...
  --nodelist NODE1,NODE2,...
  --time HH:MM:SS
  --mem SIZE
  --log-dir /path/to/slurm_logs
  --slurm-extra-args "..."

Any multi method can also append:
  -const-actions
to include parameterless actions in every profile, and also integer-only actions
when no integer monitor is present.

User-defined profile sets:
  training/automata_profiles.json is used automatically when present.
  --profiles-file overrides that path and trains profile_sets from another file.
  --profile-sets restricts training to the listed set names; otherwise all sets
  in the file are trained. A profile set containing only [""] resolves to the
  existing single_abstract method. Typed sets are saved as multi-profile-<name>.

This learns:
  single_plain
  single_split
  single_abstract
  multi-unary
  multi-unary-goals
  multi-unary-goals-init
  multi-unary-compact-goals-init
  multi-unary-compact-no-neg-goals-init
  multi-unary-int
  multi-unary-goals-int
  multi-unary-goals-init-int
  multi-unary-compact-goals-init-int
  multi-unary-compact-no-neg-goals-init-int
  multi-action
  multi-action-goals
  multi-action-goals-init
  multi-action-compact-goals-init
  multi-action-compact-no-neg-goals-init
  multi-action-int
  multi-action-goals-int
  multi-action-goals-init-int
  multi-action-compact-goals-init-int
  multi-action-compact-no-neg-goals-init-int
  multi-repeated
  multi-repeated-goals
  multi-repeated-goals-init
  multi-repeated-compact-goals-init
  multi-repeated-compact-no-neg-goals-init
  multi-repeated-int
  multi-repeated-goals-int
  multi-repeated-goals-init-int
  multi-repeated-compact-goals-init-int
  multi-repeated-compact-no-neg-goals-init-int
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --experiment-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --rpni-algorithm)
      RPNI_ALGORITHM="$2"
      shift 2
      ;;
    --methods)
      IFS=',' read -r -a SELECTED_METHODS <<< "$2"
      METHOD_SELECTION_EXPLICIT=1
      shift 2
      ;;
    --useful-methods)
      SELECTED_METHODS=("${USEFUL_METHODS[@]}")
      METHOD_SELECTION_EXPLICIT=1
      shift
      ;;
    --profiles-file)
      PROFILES_FILE="$2"
      shift 2
      ;;
    --profile-sets)
      PROFILE_SET_SELECTION="$2"
      shift 2
      ;;
    --slurm)
      USE_SLURM=1
      shift
      ;;
    --queue)
      SLURM_QUEUE="$2"
      shift 2
      ;;
    --queues)
      IFS=',' read -r -a SLURM_QUEUES <<< "$2"
      shift 2
      ;;
    --cpus-per-task)
      SLURM_CPUS_PER_TASK="$2"
      shift 2
      ;;
    --exclude-nodes)
      SLURM_EXCLUDE_NODES="$2"
      shift 2
      ;;
    --nodelist)
      SLURM_NODELIST="$2"
      shift 2
      ;;
    --time)
      SLURM_TIME="$2"
      shift 2
      ;;
    --mem)
      SLURM_MEM="$2"
      shift 2
      ;;
    --log-dir)
      SLURM_LOG_DIR="$2"
      shift 2
      ;;
    --slurm-extra-args)
      SLURM_EXTRA_ARGS="$2"
      shift 2
      ;;
    --positive-trace-relaxation)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --keep-all-positive-traces)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --negative-traces)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --planner-traces)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --refine-negatives-tsbt|--refine-negatives-oplen|--no-include-positive-prefixes|--no-flip-acceptance)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$OUTPUT_DIR" ]]; then
  usage >&2
  exit 2
fi
if [[ -d "$OUTPUT_DIR/training" && -d "$OUTPUT_DIR/testing" ]]; then
  OUTPUT_DIR="$OUTPUT_DIR/training"
fi

if [[ -z "$PROFILES_FILE" && -f "$OUTPUT_DIR/automata_profiles.json" ]]; then
  PROFILES_FILE="$OUTPUT_DIR/automata_profiles.json"
  echo "Using default profiles file: $PROFILES_FILE"
fi
if [[ -n "$PROFILE_SET_SELECTION" && -z "$PROFILES_FILE" ]]; then
  echo "--profile-sets requires --profiles-file or $OUTPUT_DIR/automata_profiles.json." >&2
  exit 2
fi

if [[ -n "$PROFILES_FILE" ]]; then
  if [[ ! -f "$PROFILES_FILE" ]]; then
    echo "Profiles file does not exist: $PROFILES_FILE" >&2
    exit 2
  fi
  PROFILE_DOMAIN="$OUTPUT_DIR/domain.anml"
  if [[ ! -f "$PROFILE_DOMAIN" ]]; then
    echo "Cannot validate profile sets; domain file does not exist: $PROFILE_DOMAIN" >&2
    exit 2
  fi
  PROFILE_SETS_MANIFEST_JSON="$(
    "$PYTHON_BIN" "$REPO_ROOT/src/profile_sets.py" \
      --profiles-file "$PROFILES_FILE" \
      --domain "$PROFILE_DOMAIN" \
      --profile-sets "$PROFILE_SET_SELECTION" \
      --format json
  )"
  mapfile -t PROFILE_SET_ROWS < <(
    "$PYTHON_BIN" "$REPO_ROOT/src/profile_sets.py" \
      --profiles-file "$PROFILES_FILE" \
      --domain "$PROFILE_DOMAIN" \
      --profile-sets "$PROFILE_SET_SELECTION" \
      --format tsv
  )
fi

mkdir -p "$OUTPUT_DIR/automata"
if [[ -z "$SLURM_LOG_DIR" ]]; then
  SLURM_LOG_DIR="$OUTPUT_DIR/automata/slurm_logs"
fi
if [[ -z "$SLURM_JOBS_FILE" ]]; then
  SLURM_JOBS_FILE="$OUTPUT_DIR/automata/slurm_jobs.tsv"
fi
if [[ -z "$TRAINING_MANIFEST_FILE" ]]; then
  TRAINING_MANIFEST_FILE="$OUTPUT_DIR/automata/training_manifest.json"
fi

write_training_manifest() {
  local selected_methods_csv=""
  if [[ "${#RESOLVED_METHODS[@]}" -gt 0 ]]; then
    selected_methods_csv="$(IFS=,; echo "${RESOLVED_METHODS[*]}")"
  fi
  EXPERIMENT_DIR_ENV="$OUTPUT_DIR" \
  RPNI_ALGORITHM_ENV="$RPNI_ALGORITHM" \
  USE_SLURM_ENV="$USE_SLURM" \
  SELECTED_METHODS_ENV="$selected_methods_csv" \
  PROFILE_SETS_MANIFEST_ENV="$PROFILE_SETS_MANIFEST_JSON" \
  TRAINING_MANIFEST_FILE_ENV="$TRAINING_MANIFEST_FILE" \
  "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

payload = {
    "experiment_dir": os.environ["EXPERIMENT_DIR_ENV"],
    "output_dir": str(Path(os.environ["EXPERIMENT_DIR_ENV"]) / "automata"),
    "rpni_algorithm": os.environ["RPNI_ALGORITHM_ENV"],
    "use_slurm": os.environ["USE_SLURM_ENV"] == "1",
    "selected_methods": [],
    "methods": [
        "single_plain",
        "single_split",
        "single_abstract",
        "multi-unary",
        "multi-unary-goals",
        "multi-unary-goals-init",
        "multi-unary-compact-goals-init",
        "multi-unary-compact-no-neg-goals-init",
        "multi-unary-int",
        "multi-unary-goals-int",
        "multi-unary-goals-init-int",
        "multi-unary-compact-goals-init-int",
        "multi-unary-compact-no-neg-goals-init-int",
        "multi-action",
        "multi-action-goals",
        "multi-action-goals-init",
        "multi-action-compact-goals-init",
        "multi-action-compact-no-neg-goals-init",
        "multi-action-int",
        "multi-action-goals-int",
        "multi-action-goals-init-int",
        "multi-action-compact-goals-init-int",
        "multi-action-compact-no-neg-goals-init-int",
        "multi-repeated",
        "multi-repeated-goals",
        "multi-repeated-goals-init",
        "multi-repeated-compact-goals-init",
        "multi-repeated-compact-no-neg-goals-init",
        "multi-repeated-int",
        "multi-repeated-goals-int",
        "multi-repeated-goals-init-int",
        "multi-repeated-compact-goals-init-int",
        "multi-repeated-compact-no-neg-goals-init-int",
    ],
}

selected_methods = os.environ.get("SELECTED_METHODS_ENV", "").strip()
if selected_methods:
    payload["selected_methods"] = [entry for entry in selected_methods.split(",") if entry]

profile_sets_manifest = os.environ.get("PROFILE_SETS_MANIFEST_ENV", "").strip()
if profile_sets_manifest:
    profile_sets_payload = json.loads(profile_sets_manifest)
    payload["profiles_file"] = profile_sets_payload["source"]
    payload["profile_sets"] = profile_sets_payload["profile_sets"]
    payload["methods"] = list(payload["selected_methods"])
    for entry in profile_sets_payload["profile_sets"]:
        resolved_method = entry["resolved_method"]
        if resolved_method not in payload["methods"]:
            payload["methods"].append(resolved_method)

Path(os.environ["TRAINING_MANIFEST_FILE_ENV"]).write_text(
    json.dumps(payload, indent=2, sort_keys=True),
    encoding="utf-8",
)
PY
}

next_slurm_queue() {
  if [[ "${#SLURM_QUEUES[@]}" -eq 0 ]]; then
    printf '%s\n' "$SLURM_QUEUE"
    return 0
  fi

  local queue_count="${#SLURM_QUEUES[@]}"
  local selected_queue="${SLURM_QUEUES[$((SLURM_SUBMISSION_INDEX % queue_count))]}"
  SLURM_SUBMISSION_INDEX=$((SLURM_SUBMISSION_INDEX + 1))
  printf '%s\n' "$selected_queue"
}

build_train_command() {
  local train_method="$1"
  shift
  printf '%q ' "$PYTHON_BIN" "$REPO_ROOT/train_automaton.py" \
    -i "$OUTPUT_DIR" \
    --method "$train_method" \
    --rpni_algorithm "$RPNI_ALGORITHM" \
    "${EXTRA_ARGS[@]}" \
    "$@"
}

array_contains() {
  local needle="$1"
  shift
  local entry
  for entry in "$@"; do
    if [[ "$entry" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

method_requires_const_actions() {
  local label="$1"
  [[ "$label" == *-const-actions ]]
}

method_requires_integer_monitor() {
  local label="$1"
  [[ "$label" == *-int || "$label" == *-int-const-actions ]]
}

method_has_numeric_action_parameters() {
  "$PYTHON_BIN" - <<PY
import sys
from pathlib import Path
repo = Path(${REPO_ROOT@Q})
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "src" / "trace_preprocessing"))
from trace_conversion_utils import read_domain_symbols
domain_path = Path(${OUTPUT_DIR@Q}).parent / "domain.anml" if (Path(${OUTPUT_DIR@Q}) / "..").exists() else Path(${OUTPUT_DIR@Q}) / "domain.anml"
if not domain_path.exists():
    domain_path = Path(${OUTPUT_DIR@Q}) / "domain.anml"
_, _, _, action_parameter_types = read_domain_symbols(domain_path)
has_numeric = any(
    any(parameter_type == "integer" for parameter_type in parameter_types)
    or any(parameter_type in {"real", "number", "float", "int"} for parameter_type in parameter_types)
    for parameter_types in action_parameter_types.values()
)
raise SystemExit(0 if has_numeric else 1)
PY
}

method_has_eligible_const_actions() {
  local label="$1"
  local include_integer_monitor=0
  if [[ "$label" == *-int ]] || [[ "$label" == *-int-const-actions ]]; then
    include_integer_monitor=1
  fi
  "$PYTHON_BIN" - <<PY
import sys
from pathlib import Path
repo = Path(${REPO_ROOT@Q})
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "src" / "trace_preprocessing"))
from abstract_traces_by_object_type import has_eligible_constant_actions
from trace_conversion_utils import read_domain_symbols
domain_path = Path(${OUTPUT_DIR@Q}).parent / "domain.anml" if (Path(${OUTPUT_DIR@Q}) / "..").exists() else Path(${OUTPUT_DIR@Q}) / "domain.anml"
if not domain_path.exists():
    domain_path = Path(${OUTPUT_DIR@Q}) / "domain.anml"
_, _, _, action_parameter_types = read_domain_symbols(domain_path)
raise SystemExit(0 if has_eligible_constant_actions(action_parameter_types, include_integer_profiles=${include_integer_monitor}) else 1)
PY
}

method_output_exists() {
  local label="$1"
  local method_dir="$OUTPUT_DIR/automata/$label"
  local legacy_dir=""
  local is_multi=0

  case "$label" in
    single_plain)
      legacy_dir="$OUTPUT_DIR/automata/single_dfa_plain"
      ;;
    single_split)
      legacy_dir="$OUTPUT_DIR/automata/single_dfa_split"
      ;;
    single_abstract)
      legacy_dir="$OUTPUT_DIR/automata/single_dfa_abstract"
      ;;
    multi-unary)
      legacy_dir="$OUTPUT_DIR/automata/multi_dfa_abstract_other"
      is_multi=1
      ;;
    multi-*)
      is_multi=1
      ;;
  esac

  if [[ "$is_multi" -eq 1 ]]; then
    if [[ -f "$method_dir/summary.json" ]]; then
      return 0
    fi
    if [[ -n "$legacy_dir" && -f "$legacy_dir/summary.json" ]]; then
      return 0
    fi
    return 1
  fi

  if [[ -f "$method_dir/automaton.dot" ]]; then
    return 0
  fi
  if [[ -n "$legacy_dir" && -f "$legacy_dir/automaton.dot" ]]; then
    return 0
  fi

  if find "$method_dir" -type f -name 'automaton.dot' -print -quit 2>/dev/null | grep -q .; then
    return 0
  fi
  if [[ -n "$legacy_dir" ]] && find "$legacy_dir" -type f -name 'automaton.dot' -print -quit 2>/dev/null | grep -q .; then
    return 0
  fi

  return 1
}

profile_output_digest_matches() {
  local label="$1"
  local expected_digest="$2"
  local metadata_path="$OUTPUT_DIR/automata/$label/training_stats.json"
  if [[ "$label" == multi-* ]]; then
    metadata_path="$OUTPUT_DIR/automata/$label/summary.json"
  fi
  "$PYTHON_BIN" - "$metadata_path" "$expected_digest" <<'PY'
import json
import sys
from pathlib import Path

metadata_path = Path(sys.argv[1])
expected_digest = sys.argv[2]
if not metadata_path.is_file():
    raise SystemExit(1)
payload = json.loads(metadata_path.read_text(encoding="utf-8"))
raise SystemExit(0 if payload.get("profile_config_digest") == expected_digest else 1)
PY
}

run_train() {
  local label="$1"
  local train_method="$2"
  local expected_profile_digest="$3"
  shift 3
  if method_requires_integer_monitor "$label" && ! method_has_numeric_action_parameters; then
    echo "==> Skipping $label (no numeric action parameters in domain)"
    return
  fi
  if method_requires_const_actions "$label" && ! method_has_eligible_const_actions "$label"; then
    echo "==> Skipping $label (no eligible constant actions in domain)"
    return
  fi
  if method_output_exists "$label"; then
    if [[ -n "$expected_profile_digest" && "$label" != "single_abstract" ]] &&
       ! profile_output_digest_matches "$label" "$expected_profile_digest"; then
      echo "Existing output for $label was trained from a different profile definition." >&2
      echo "Remove or rename $OUTPUT_DIR/automata/$label, or choose a new profile-set name." >&2
      exit 2
    fi
    if [[ "$label" == multi-* ]]; then
      echo "==> Skipping $label (summary.json already present)"
    else
      echo "==> Skipping $label (automaton.dot already present)"
    fi
    return
  fi
  if [[ "$USE_SLURM" -eq 1 ]]; then
    local wrapped_cmd
    local selected_queue
    wrapped_cmd="$(build_train_command "$train_method" "$@")"
    selected_queue="$(next_slurm_queue)"
    echo "==> Submitting $label to Slurm queue $selected_queue"
    local sbatch_output
    sbatch_output="$(
      sbatch \
      --partition "$selected_queue" \
      --cpus-per-task "$SLURM_CPUS_PER_TASK" \
      --mem "$SLURM_MEM" \
      ${SLURM_EXCLUDE_NODES:+--exclude "$SLURM_EXCLUDE_NODES"} \
      ${SLURM_NODELIST:+--nodelist "$SLURM_NODELIST"} \
      --job-name "train_${label}" \
      --output "$SLURM_LOG_DIR/%x-%j.out" \
      ${SLURM_EXTRA_ARGS:+$SLURM_EXTRA_ARGS} \
      --wrap "cd $(printf '%q' "$REPO_ROOT") && $wrapped_cmd"
    )"
    local job_id
    job_id="$(printf '%s\n' "$sbatch_output" | grep -Eo '[0-9]+' | tail -n 1)"
    echo "    $sbatch_output"
    printf '%s\t%s\n' "$label" "$job_id" >> "$SLURM_JOBS_FILE"
    return
  fi
  echo "==> Training $label"
  "$PYTHON_BIN" "$REPO_ROOT/train_automaton.py" \
    -i "$OUTPUT_DIR" \
    --method "$train_method" \
    --rpni_algorithm "$RPNI_ALGORITHM" \
    "${EXTRA_ARGS[@]}" \
    "$@"
}

METHODS_TO_RUN=()
if [[ -z "$PROFILES_FILE" || "$METHOD_SELECTION_EXPLICIT" -eq 1 ]]; then
  METHODS_TO_RUN=("${DEFAULT_METHODS[@]}")
fi
if [[ "$METHOD_SELECTION_EXPLICIT" -eq 1 ]]; then
  METHODS_TO_RUN=("${SELECTED_METHODS[@]}")
fi

PROFILE_RESOLVED_METHODS=()
for row in "${PROFILE_SET_ROWS[@]}"; do
  IFS=$'\t' read -r profile_set_name profile_set_kind resolved_method profile_digest encoded_features encoded_profiles <<< "$row"
  if ! array_contains "$resolved_method" "${PROFILE_RESOLVED_METHODS[@]}"; then
    PROFILE_RESOLVED_METHODS+=("$resolved_method")
  fi
done

FILTERED_METHODS_TO_RUN=()
for method in "${METHODS_TO_RUN[@]}"; do
  if array_contains "$method" "${PROFILE_RESOLVED_METHODS[@]}"; then
    echo "==> Profile-set definition takes precedence over duplicate method $method"
    continue
  fi
  FILTERED_METHODS_TO_RUN+=("$method")
done
METHODS_TO_RUN=("${FILTERED_METHODS_TO_RUN[@]}")

for method in "${METHODS_TO_RUN[@]}"; do
  RESOLVED_METHODS+=("$method")
done
for row in "${PROFILE_SET_ROWS[@]}"; do
  IFS=$'\t' read -r profile_set_name profile_set_kind resolved_method profile_digest encoded_features encoded_profiles <<< "$row"
  if ! array_contains "$resolved_method" "${RESOLVED_METHODS[@]}"; then
    RESOLVED_METHODS+=("$resolved_method")
  fi
done

if [[ "$USE_SLURM" -eq 1 ]]; then
  mkdir -p "$SLURM_LOG_DIR"
  : > "$SLURM_JOBS_FILE"
fi
write_training_manifest

for method in "${METHODS_TO_RUN[@]}"; do
  run_train "$method" "$method" ""
done

EXECUTED_PROFILE_METHODS=()
for row in "${PROFILE_SET_ROWS[@]}"; do
  IFS=$'\t' read -r profile_set_name profile_set_kind resolved_method profile_digest encoded_features encoded_profiles <<< "$row"
  if array_contains "$resolved_method" "${EXECUTED_PROFILE_METHODS[@]}"; then
    echo "==> Skipping duplicate profile set $profile_set_name (resolves to $resolved_method)"
    continue
  fi
  EXECUTED_PROFILE_METHODS+=("$resolved_method")
  if [[ "$profile_set_kind" == "single_dfa" ]]; then
    run_train \
      "$resolved_method" \
      "single_abstract" \
      "$profile_digest" \
      --profile-set-name "$profile_set_name" \
      --profile-config-digest "$profile_digest"
    continue
  fi

  profile_args=(
    --profiles-only
    --profile-set-name "$profile_set_name"
    --profile-config-digest "$profile_digest"
  )
  IFS=',' read -r -a profile_features <<< "$encoded_features"
  for profile_feature in "${profile_features[@]}"; do
    case "$profile_feature" in
      goals-init)
        profile_args+=(--include-goals-init-prefixes)
        ;;
      compact)
        profile_args+=(--compact-init-prefixes)
        ;;
      no-neg)
        profile_args+=(--drop-negative-init-predicates)
        ;;
      const-actions)
        profile_args+=(--include-constant-actions)
        ;;
      ""|-)
        ;;
      *)
        echo "Unsupported resolved profile feature: $profile_feature" >&2
        exit 2
        ;;
    esac
  done
  IFS=';' read -r -a tuple_profiles <<< "$encoded_profiles"
  for tuple_profile in "${tuple_profiles[@]}"; do
    profile_args+=(--tuple-profile "$tuple_profile")
  done
  run_train "$resolved_method" "multi" "$profile_digest" "${profile_args[@]}"
done

if [[ "$USE_SLURM" -eq 1 ]]; then
  echo "Submitted all automata-learning jobs. Outputs will be written under: $OUTPUT_DIR/automata"
  echo "Slurm logs: $SLURM_LOG_DIR"
  echo "Submitted jobs: $SLURM_JOBS_FILE"
  echo "After the jobs finish, run:"
  echo "  ./.venv/bin/python analyzing_scripts/analyze_automata_training.py -i $OUTPUT_DIR/automata"
else
  "$PYTHON_BIN" "$REPO_ROOT/analyzing_scripts/analyze_automata_training.py" -i "$OUTPUT_DIR/automata"
  echo "All automata saved under: $OUTPUT_DIR/automata"
  echo "Training summary written to: $OUTPUT_DIR/automata/automata_training_summary.json"
fi
