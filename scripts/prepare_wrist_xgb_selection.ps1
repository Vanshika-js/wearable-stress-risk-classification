$ErrorActionPreference = "Stop"

# Run from D:\wearable-stress-risk-classification-v4.1
$Root = (Get-Location).Path
$DevSummary = Join-Path $Root "experiments\four_model_dev_A0_20261130\model_summary.csv"
$OldFreeze = Join-Path $Root "experiments\v4\FREEZE.json"
$Tag = "wrist_xgb_selected"
$NewFreeze = Join-Path $Root "experiments\v4\FREEZE_WRIST_XGBOOST.json"
$TargetArtifact = Join-Path $Root "models\real\wrist__$Tag"
$TargetFeatureCache = Join-Path $Root "data\processed\real\features_wrist__$Tag.csv"

foreach ($required in @($DevSummary, $OldFreeze)) {
    if (-not (Test-Path $required -PathType Leaf)) {
        throw "Required input is missing: $required"
    }
}
foreach ($target in @($NewFreeze, $TargetArtifact, $TargetFeatureCache)) {
    if (Test-Path $target) {
        throw "Target already exists; nothing was overwritten: $target. Inspect it or choose a new artifact tag."
    }
}

# Create a separate decision freeze from the selected development-only wrist summary.
# The old FREEZE.json is preserved.
$freeze = Get-Content $OldFreeze -Raw | ConvertFrom-Json
$freeze.model = "xgboost"
$freeze.models = @("logreg", "rf", "svm", "xgboost")
$freeze.chosen_by = "manual selection from development-only wrist four-model comparison"
$freeze.frozen_at = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$freeze.dev_results_sha256 = (Get-FileHash -LiteralPath $DevSummary -Algorithm SHA256).Hash.ToLowerInvariant()
$freeze | Add-Member -MemberType NoteProperty -Name "dev_summary_path" -Value "experiments/four_model_dev_A0_20261130/model_summary.csv" -Force
$freeze | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $NewFreeze -Encoding UTF8

Write-Host "Created separate XGBoost selection freeze; prior FREEZE.json is unchanged."
Write-Host "Freeze: $NewFreeze"
Write-Host "Training will create a fresh tagged feature table and model artifact."
Write-Host "No model artifact or feature cache was overwritten."
Write-Host ""
Write-Host "Next run this command from the project root:"
Write-Host 'python train.py --data-path "D:\WESAD" --sensors wrist --models xgboost --artifact-tag wrist_xgb_selected --test-subjects S9 S14 S16 --freeze-file "experiments\v4\FREEZE_WRIST_XGBOOST.json" --no-loso'
