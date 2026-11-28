<#
Overnight training runner for Windows PowerShell. A thin wrapper around the orchestrator:
  python -m pipeline run --profile <profile> --run-dir <run dir> [--set KEY=VALUE ...]
Stage order, resume rules and profiles live in pipeline/ and configs/pipeline/. The bash twin,
scripts/run_overnight_training.sh, takes the same knobs and delegates the same way.

Usage:
  .\scripts\run_overnight_training.ps1                    # full profile, fresh timestamped run dir
  .\scripts\run_overnight_training.ps1 -ListStages        # print the stage plan and exit
  .\scripts\run_overnight_training.ps1 -DryRun            # print each stage's decision, run nothing
  .\scripts\run_overnight_training.ps1 -FromStage train_suite
  .\scripts\run_overnight_training.ps1 -Only train        # the three train stages
  .\scripts\run_overnight_training.ps1 overnight_gpu_001  # resume results\overnight_gpu_001 on purpose

Knobs are the same environment variables as the bash script (set them with $env:NAME = "value").
Unset knobs keep the profile's value. Each knob that is set becomes a --set override:
  PIPELINE_PROFILE, PYTHON, RUN_NAME, RESULTS_ROOT, REQUIRE_GPU, DEVICE, SKIP_EXISTING_ARTIFACTS,
  REBUILD_SPLIT_MANIFEST, RUN_STORETIME_REPORT, RUN_MODEL_SUITE, RUN_XGBOOST_ABLATION, RUN_MAFNET,
  RUN_FINAL_SUMMARY, RUN_PYTEST, TARGET_COL, SEED, BOOTSTRAP_ITERATIONS, COHORT_VERSION,
  FEATURE_SELECTION, MAX_FEATURES, XGBOOST_ABLATION_ESTIMATORS, XGBOOST_EARLY_STOPPING_ROUNDS,
  ENABLE_LIGHTGBM_GPU, COHORT_PATH, BASELINE_FEATURES_PATH, EXPANDED_FEATURES_PATH, MAFNET_EVENTS_PATH,
  SPLIT_MANIFEST_PATH, RUN_LOG_FILE, GLOBAL_LOG_FILE.
Dropped: RUN_MAFNET_ABLATIONS (the corrected benchmark covers the MAFNet ablation variants).
Retired, fail fast: SKIP_PREPROCESS, RUN_LEGACY_XGBOOST_ENSEMBLE.
#>

[CmdletBinding()]
param(
  [Parameter(Position = 0)]
  [string]$RunName,
  [switch]$ListStages,
  [switch]$DryRun,
  [string]$FromStage,
  [string]$Only
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$rootDir = (Resolve-Path (Join-Path (Split-Path -Parent $PSCommandPath) "..")).Path
Set-Location $rootDir

function Get-Knob([string]$Name) {
  $value = [Environment]::GetEnvironmentVariable($Name)
  if ([string]::IsNullOrWhiteSpace($value)) { return $null }
  return $value
}

function ConvertTo-BoolText([string]$Name, [string]$Value) {
  switch -Regex ($Value) {
    '^(1|true|yes|on)$' { return "true" }
    '^(0|false|no|off)$' { return "false" }
    default { throw "$Name must be 0 or 1 (got '$Value')." }
  }
}

$script:Overrides = New-Object System.Collections.Generic.List[string]

function Add-Override([string]$Key, [string]$Value) {
  $script:Overrides.Add("--set")
  $script:Overrides.Add("$Key=$Value")
}

function Add-BoolKnob([string]$Name, [string]$Key) {
  $raw = Get-Knob $Name
  if ($null -ne $raw) { Add-Override $Key (ConvertTo-BoolText $Name $raw) }
}

function Add-ValueKnob([string]$Name, [string]$Key) {
  $raw = Get-Knob $Name
  if ($null -ne $raw) { Add-Override $Key $raw }
}

foreach ($retired in @("SKIP_PREPROCESS", "RUN_LEGACY_XGBOOST_ENSEMBLE")) {
  if ((Get-Knob $retired) -eq "1") { throw "$retired is retired. Unset it." }
}

Add-BoolKnob "REQUIRE_GPU" "require_gpu"
$deviceKnob = Get-Knob "DEVICE"
$requireGpuKnob = Get-Knob "REQUIRE_GPU"
if ($null -ne $deviceKnob) {
  Add-Override "device" $deviceKnob
} elseif ($null -ne $requireGpuKnob -and (ConvertTo-BoolText "REQUIRE_GPU" $requireGpuKnob) -eq "false") {
  Add-Override "device" "cpu"
}
Add-BoolKnob "SKIP_EXISTING_ARTIFACTS" "skip_existing_artifacts"
Add-BoolKnob "REBUILD_SPLIT_MANIFEST" "rebuild_split_manifest"
Add-BoolKnob "RUN_STORETIME_REPORT" "stages.storetime_report"
Add-BoolKnob "RUN_MODEL_SUITE" "stages.train_suite"
Add-BoolKnob "RUN_XGBOOST_ABLATION" "stages.train_xgboost"
Add-BoolKnob "RUN_MAFNET" "stages.train_benchmark"
Add-BoolKnob "RUN_FINAL_SUMMARY" "report.final_summary"
Add-BoolKnob "RUN_PYTEST" "preflight_tests"
Add-BoolKnob "ENABLE_LIGHTGBM_GPU" "model_configs.lightgbm_gpu"
Add-ValueKnob "TARGET_COL" "target_col"
Add-ValueKnob "SEED" "seed"
Add-ValueKnob "BOOTSTRAP_ITERATIONS" "bootstrap_iterations"
Add-ValueKnob "XGBOOST_ABLATION_ESTIMATORS" "xgboost_ablation.n_estimators"
Add-ValueKnob "XGBOOST_EARLY_STOPPING_ROUNDS" "xgboost_ablation.early_stopping_rounds"
Add-ValueKnob "FEATURE_SELECTION" "feature_selection.method"
Add-ValueKnob "MAX_FEATURES" "feature_selection.max_features"
Add-ValueKnob "COHORT_VERSION" "cohort_version"
Add-ValueKnob "COHORT_PATH" "paths.cohort"
Add-ValueKnob "BASELINE_FEATURES_PATH" "paths.baseline_features"
Add-ValueKnob "EXPANDED_FEATURES_PATH" "paths.expanded_features"
Add-ValueKnob "MAFNET_EVENTS_PATH" "paths.events"
Add-ValueKnob "SPLIT_MANIFEST_PATH" "paths.split_manifest"

$profileName = Get-Knob "PIPELINE_PROFILE"
if ($null -eq $profileName) { $profileName = "full" }
$overrideArgs = $script:Overrides.ToArray()

$python = Get-Knob "PYTHON"
if ($null -eq $python) {
  $condaPrefix = Get-Knob "CONDA_PREFIX"
  if ($null -ne $condaPrefix -and (Test-Path (Join-Path $condaPrefix "python.exe"))) {
    $python = Join-Path $condaPrefix "python.exe"
  } else {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $found) { $python = $found.Source }
  }
}
if ($null -eq $python) {
  throw 'Unable to locate python. Set PYTHON, for example: $env:PYTHON = "C:\path\to\python.exe"'
}

if ($ListStages) {
  & $python -m pipeline list-stages --profile $profileName @overrideArgs
  exit $LASTEXITCODE
}

$passthrough = @()
if ($DryRun) { $passthrough += "--dry-run" }
if ($FromStage) { $passthrough += @("--from-stage", $FromStage) }
if ($Only) { $passthrough += @("--only", $Only) }

$resultsRoot = Get-Knob "RESULTS_ROOT"
$runNameValue = if ($RunName) { $RunName } else { Get-Knob "RUN_NAME" }
if ($null -ne $resultsRoot) {
  $runDir = $resultsRoot
} elseif ($null -ne $runNameValue) {
  $runDir = Join-Path $rootDir (Join-Path "results" $runNameValue)
} else {
  $runDir = Join-Path $rootDir ("results\overnight_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
  if (Test-Path $runDir) {
    throw "Default run dir $runDir already exists. New runs get a fresh timestamped dir; set RUN_NAME to resume a run on purpose."
  }
}
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

$runLog = Get-Knob "RUN_LOG_FILE"
if ($null -eq $runLog) { $runLog = Join-Path $runDir "log.txt" }
$globalLog = Get-Knob "GLOBAL_LOG_FILE"
if ($null -eq $globalLog) { $globalLog = Join-Path $rootDir "log.txt" }

Write-Host ("[{0}] Run dir: {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $runDir)
Write-Host ("[{0}] Profile: {1}. Python: {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $profileName, $python)

# Native stderr lines become error records under Stop, so the call runs under Continue.
$ErrorActionPreference = "Continue"
& $python -m pipeline run --profile $profileName --run-dir $runDir @overrideArgs @passthrough 2>&1 |
  Tee-Object -FilePath $runLog -Append |
  Tee-Object -FilePath $globalLog -Append
$status = $LASTEXITCODE
$ErrorActionPreference = "Stop"
Write-Host ("[{0}] Orchestrator exit status: {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $status)
exit $status
