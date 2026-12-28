#!/usr/bin/env bash
set -Eeuo pipefail

export PATH="/usr/bin:/bin:$PATH"

# Overnight training runner. A thin wrapper around the orchestrator:
#   python -m pipeline run --profile "$PIPELINE_PROFILE" --run-dir "$RUN_DIR" [--set KEY=VALUE ...]
# Stage order, resume rules and profiles live in pipeline/ and configs/pipeline/. The PowerShell
# twin, scripts/run_overnight_training.ps1, takes the same knobs and delegates the same way.
#
# Usage:
#   bash scripts/run_overnight_training.sh                    # full profile, fresh timestamped run dir
#   bash scripts/run_overnight_training.sh --list-stages      # print the stage plan and exit
#   bash scripts/run_overnight_training.sh --dry-run          # print each stage's decision, run nothing
#   bash scripts/run_overnight_training.sh --from-stage train_suite
#   bash scripts/run_overnight_training.sh --only train       # the three train stages
#   PIPELINE_PROFILE=demo bash scripts/run_overnight_training.sh
#   RUN_NAME=overnight_gpu_001 bash scripts/run_overnight_training.sh   # resume that run on purpose
#   REQUIRE_GPU=0 DEVICE=cpu bash scripts/run_overnight_training.sh
#
# Knobs. Each one that is set becomes a --set override. Unset knobs keep the profile's value.
#   PIPELINE_PROFILE            full (default) or demo
#   PYTHON                      interpreter for the orchestrator (default: CONDA_PREFIX, then python)
#   RUN_NAME, RESULTS_ROOT      run dir results/<RUN_NAME>, or RESULTS_ROOT as given. Unset: fresh results/overnight_<timestamp>
#   REQUIRE_GPU                 require_gpu (0/1). The orchestrator checks torch.cuda before any stage.
#   DEVICE                      device (cpu|cuda). With REQUIRE_GPU=0 and DEVICE unset: cpu
#   SKIP_EXISTING_ARTIFACTS     skip_existing_artifacts (0/1). 0 reruns every stage
#   REBUILD_SPLIT_MANIFEST      rebuild_split_manifest (0/1). Stops any run that recorded the old manifest
#   RUN_STORETIME_REPORT        stages.storetime_report (0/1)
#   RUN_MODEL_SUITE             stages.train_suite (0/1)
#   RUN_XGBOOST_ABLATION        stages.train_xgboost (0/1)
#   RUN_MAFNET                  stages.train_benchmark (0/1): the corrected benchmark, static-only + MAFNet x seeds + LightGBM
#   RUN_FINAL_SUMMARY           report.final_summary (0/1)
#   RUN_PYTEST                  preflight_tests (0/1)
#   TARGET_COL, SEED, BOOTSTRAP_ITERATIONS, COHORT_VERSION
#   FEATURE_SELECTION, MAX_FEATURES        feature_selection.method, feature_selection.max_features
#   XGBOOST_ABLATION_ESTIMATORS, XGBOOST_EARLY_STOPPING_ROUNDS   xgboost_ablation.n_estimators, .early_stopping_rounds
#   ENABLE_LIGHTGBM_GPU         model_configs.lightgbm_gpu (0/1)
#   COHORT_PATH, BASELINE_FEATURES_PATH, EXPANDED_FEATURES_PATH, MAFNET_EVENTS_PATH, SPLIT_MANIFEST_PATH
#                               paths.cohort, paths.baseline_features, paths.expanded_features, paths.events, paths.split_manifest
#   RUN_LOG_FILE, GLOBAL_LOG_FILE   log copies (default: <run dir>/log.txt and repo log.txt)
#
# Dropped: RUN_MAFNET_ABLATIONS. The corrected benchmark already fits the MAFNet-T+S and MAFNet-Full
# variants over every seed, so the separate single-seed ablation runner is gone; RUN_MAFNET controls both.
# Retired, fail fast: SKIP_PREPROCESS, RUN_LEGACY_XGBOOST_ENSEMBLE.

SCRIPT_PATH="${BASH_SOURCE[0]}"
SCRIPT_DIR="${SCRIPT_PATH%/*}"
if [[ "$SCRIPT_DIR" == "$SCRIPT_PATH" ]]; then
  SCRIPT_DIR="."
fi
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

die() {
  echo "$*" >&2
  exit 1
}

if [[ "${SKIP_PREPROCESS:-0}" == "1" ]]; then
  die "SKIP_PREPROCESS is retired: the corrected path has no preprocess_* steps. Unset it."
fi
if [[ "${RUN_LEGACY_XGBOOST_ENSEMBLE:-0}" == "1" ]]; then
  die "RUN_LEGACY_XGBOOST_ENSEMBLE is retired: it reads the all-rows preprocessed CSV. Unset it."
fi

LIST_ONLY=0
PASSTHROUGH=()
while (($#)); do
  case "$1" in
    --list-stages) LIST_ONLY=1 ;;
    --dry-run) PASSTHROUGH+=(--dry-run) ;;
    --from-stage|--only)
      (($# >= 2)) || die "$1 needs a stage name."
      PASSTHROUGH+=("$1" "$2")
      shift
      ;;
    *) die "Unknown argument: $1" ;;
  esac
  shift
done

has() {
  [[ -n "${!1:-}" ]]
}

bool_value() {
  local name="$1"
  local value="${!name}"
  case "$value" in
    1|true|yes|on) echo true ;;
    0|false|no|off) echo false ;;
    *) die "$name must be 0 or 1 (got '$value')." ;;
  esac
}

OVERRIDES=()
set_override() {
  OVERRIDES+=(--set "$1=$2")
}

map_bool() {
  if has "$1"; then set_override "$2" "$(bool_value "$1")"; fi
}

map_value() {
  if has "$1"; then set_override "$2" "${!1}"; fi
}

map_bool REQUIRE_GPU require_gpu
if has DEVICE; then
  set_override device "$DEVICE"
elif has REQUIRE_GPU && [[ "$(bool_value REQUIRE_GPU)" == false ]]; then
  set_override device cpu
fi
map_bool SKIP_EXISTING_ARTIFACTS skip_existing_artifacts
map_bool REBUILD_SPLIT_MANIFEST rebuild_split_manifest
map_bool RUN_STORETIME_REPORT stages.storetime_report
map_bool RUN_MODEL_SUITE stages.train_suite
map_bool RUN_XGBOOST_ABLATION stages.train_xgboost
map_bool RUN_MAFNET stages.train_benchmark
map_bool RUN_FINAL_SUMMARY report.final_summary
map_bool RUN_PYTEST preflight_tests
map_bool ENABLE_LIGHTGBM_GPU model_configs.lightgbm_gpu
map_value TARGET_COL target_col
map_value SEED seed
map_value BOOTSTRAP_ITERATIONS bootstrap_iterations
map_value XGBOOST_ABLATION_ESTIMATORS xgboost_ablation.n_estimators
map_value XGBOOST_EARLY_STOPPING_ROUNDS xgboost_ablation.early_stopping_rounds
map_value FEATURE_SELECTION feature_selection.method
map_value MAX_FEATURES feature_selection.max_features
map_value COHORT_VERSION cohort_version
map_value COHORT_PATH paths.cohort
map_value BASELINE_FEATURES_PATH paths.baseline_features
map_value EXPANDED_FEATURES_PATH paths.expanded_features
map_value MAFNET_EVENTS_PATH paths.events
map_value SPLIT_MANIFEST_PATH paths.split_manifest

PIPELINE_PROFILE="${PIPELINE_PROFILE:-full}"

resolve_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    PYTHON="${PYTHON//\\//}"
    return
  fi
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    local prefix="${CONDA_PREFIX//\\//}"
    for candidate in "$prefix/python.exe" "$prefix/bin/python" "$prefix/python"; do
      if [[ -x "$candidate" ]]; then
        PYTHON="$candidate"
        return
      fi
    done
  fi
  PYTHON="$(command -v python || command -v python3 || true)"
  [[ -n "$PYTHON" ]] || die "Unable to locate python. Set PYTHON, for example: PYTHON=/c/Users/you/miniconda3/envs/early-icu-mortality/python.exe bash scripts/run_overnight_training.sh"
}
resolve_python

if [[ "$LIST_ONLY" == "1" ]]; then
  exec "$PYTHON" -m pipeline list-stages --profile "$PIPELINE_PROFILE" "${OVERRIDES[@]}"
fi

# A fresh timestamped run dir unless RUN_NAME or RESULTS_ROOT names one. Naming one resumes it.
if [[ -n "${RESULTS_ROOT:-}" ]]; then
  RUN_DIR="$RESULTS_ROOT"
elif [[ -n "${RUN_NAME:-}" ]]; then
  RUN_DIR="$ROOT_DIR/results/$RUN_NAME"
else
  RUN_DIR="$ROOT_DIR/results/overnight_$(date +%Y%m%d_%H%M%S)"
  if [[ -e "$RUN_DIR" ]]; then
    die "Default run dir $RUN_DIR already exists. New runs get a fresh timestamped dir; set RUN_NAME to resume a run on purpose."
  fi
fi

mkdir -p "$RUN_DIR"
RUN_LOG_FILE="${RUN_LOG_FILE:-$RUN_DIR/log.txt}"
GLOBAL_LOG_FILE="${GLOBAL_LOG_FILE:-$ROOT_DIR/log.txt}"
touch "$RUN_LOG_FILE" "$GLOBAL_LOG_FILE"
exec > >(tee -a "$RUN_LOG_FILE" "$GLOBAL_LOG_FILE") 2>&1

kill_descendants() {
  local parent="$1"
  local child
  local children
  children="$(ps -eo pid=,ppid= | awk -v parent_pid="$parent" '$2 == parent_pid {print $1}')"
  for child in $children; do
    kill_descendants "$child"
    kill -TERM "$child" 2>/dev/null || true
  done
}

handle_interrupt() {
  log "Received interrupt. Stopping all running jobs..."
  kill_descendants "$$"
  exit 130
}

trap 'handle_interrupt' INT TERM

log "Run dir: $RUN_DIR"
log "Profile: $PIPELINE_PROFILE. Python: $PYTHON"

set +e
"$PYTHON" -m pipeline run --profile "$PIPELINE_PROFILE" --run-dir "$RUN_DIR" "${OVERRIDES[@]}" "${PASSTHROUGH[@]}"
status=$?
set -e
log "Orchestrator exit status: $status"
exit "$status"
