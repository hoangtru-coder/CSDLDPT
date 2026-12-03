param(
    [Parameter(Mandatory)] [string] $Python,
    [ValidateSet('gui','adapter-check','smoke','run')] [string] $Action = 'gui',
    [string] $Artifacts,
    [string] $SmokeEvidence
)
$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path $Python).Path
$project = (Resolve-Path "$PSScriptRoot/..").Path
$env:PYTHONPATH = "$project/src"
$env:BIRD_CBIR_REAL_CONFIG = "$project/config/real.json"
if ($Action -eq 'gui') {
    $env:BIRD_CBIR_REAL_CONFIG = "$project/config/real-a01a08.json"
    & $Python -B -m streamlit run "$project/src/bird_cbir/app.py" --server.address localhost --browser.gatherUsageStats false
    exit $LASTEXITCODE
}
$paths = @('--handoff', "$project/data/evaluation", '--media-root', "$project/data/media",
    '--sqlite', "$project/data/bird_database.db", '--candidate', "$project/extractor",
    '--extraction-manifest', "$project/data/extraction_manifest.json",
    '--profiles', "$project/config/profiles.real.proposed.json", '--receipt', "$project/config/approval.json")
if ($Action -in @('smoke','run')) {
    if (!$Artifacts) { throw 'Specify a new output directory with -Artifacts.' }
    $paths += @('--artifacts', $Artifacts)
}
if ($Action -eq 'run') {
    if (!$SmokeEvidence) { throw 'Specify smoke-pass.json with -SmokeEvidence.' }
    $paths += @('--smoke-evidence', $SmokeEvidence)
}
& $Python -X utf8 -B "$project/scripts/run_evaluation_real.py" @paths "--$Action"
exit $LASTEXITCODE


