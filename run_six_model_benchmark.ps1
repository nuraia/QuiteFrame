param(
    [string]$SpeakerVideo = "assets\speaker.mp4",
    [string]$OrdinaryBackground = "assets\crowd.mp4",
    [string]$ReflectionBackground = "assets\office_reflection.mp4",
    [string]$CrowdedBackground = "assets\crowd2.mp4",
    [int]$Frames = 120,
    [int]$Trials = 3
)
$ErrorActionPreference = "Stop"
$Repo = $PSScriptRoot
$Runner = Join-Path $Repo "run_two_stream_benchmark.py"
$OutputRoot = Join-Path $Repo "results\six_model_three_scenarios"
$LogDir = Join-Path $OutputRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:NUMEXPR_NUM_THREADS = "2"
$env:PYTHONUTF8 = "1"

function Resolve-InputPath([string]$PathText) {
    if ([IO.Path]::IsPathRooted($PathText)) { return [IO.Path]::GetFullPath($PathText) }
    return [IO.Path]::GetFullPath((Join-Path $Repo $PathText))
}
$SpeakerVideo = Resolve-InputPath $SpeakerVideo
$Backgrounds = @{
    ordinary = Resolve-InputPath $OrdinaryBackground
    reflection = Resolve-InputPath $ReflectionBackground
    crowded = Resolve-InputPath $CrowdedBackground
}
if (-not (Test-Path $SpeakerVideo)) { throw "Speaker video not found: $SpeakerVideo" }
foreach ($scene in $Backgrounds.Keys) { if (-not (Test-Path $Backgrounds[$scene])) { throw "Background video not found for $scene`: $($Backgrounds[$scene])" } }

$Models = @(
    [pscustomobject]@{ Name="mediapipe-selfie"; Weight="models\selfie_segmenter_landscape.tflite" },
    [pscustomobject]@{ Name="pp-humanseg-v2"; Weight="models\portrait_pphumansegv2_lite_256x144_inference_model_with_softmax\model.pdiparams" },
    [pscustomobject]@{ Name="sinet"; Weight="models\SINet.pth" },
    [pscustomobject]@{ Name="modnet"; Weight="models\modnet_photographic_portrait_matting.onnx" },
    [pscustomobject]@{ Name="rvm"; Weight="models\rvm_mobilenetv3_fp32.onnx" },
    [pscustomobject]@{ Name="deeplabv3-mobilenet"; Weight="models\deeplabv3_mobilenet_v3_large-fc3c493d.pth" }
)
$Missing = @()
foreach ($m in $Models) {
    $dir = Join-Path $Repo $m.Name
    if (-not (Test-Path (Join-Path $dir ".venv\Scripts\python.exe"))) { $Missing += "$($m.Name): missing .venv\Scripts\python.exe" }
    if (-not (Test-Path (Join-Path $dir "run.py"))) { $Missing += "$($m.Name): missing run.py" }
    if (-not (Test-Path (Join-Path $dir $m.Weight))) { $Missing += "$($m.Name): missing $($m.Weight)" }
}
if ($Missing.Count -gt 0) {
    Write-Host "Preflight found missing model setups:" -ForegroundColor Yellow
    $Missing | ForEach-Object { Write-Host " - $_" }
    Write-Host "Copy setup_six_models.ps1 into this folder and run it, then rerun this benchmark."
    exit 2
}

$Failures = @()
foreach ($m in $Models) {
    $modelDir = Join-Path $Repo $m.Name
    $py = Join-Path $modelDir ".venv\Scripts\python.exe"
    foreach ($scene in @("ordinary", "reflection", "crowded")) {
        for ($trial = 1; $trial -le $Trials; $trial++) {
            $runDir = Join-Path $OutputRoot ("{0}\{1}\trial_{2}" -f $m.Name, $scene, $trial)
            New-Item -ItemType Directory -Force -Path $runDir | Out-Null
            $log = Join-Path $LogDir ("{0}__{1}__trial{2}.log" -f $m.Name, $scene, $trial)
            Write-Host "`n[$($m.Name)] [$scene] trial $trial/$Trials" -ForegroundColor Cyan
            $arguments = @(
                $Runner, "--model-folder", $modelDir, "--model-name", $m.Name,
                "--speaker-video", $SpeakerVideo,
                "--background-video", $Backgrounds[$scene],
                "--scene", $scene, "--output-dir", $runDir,
                "--width", "640", "--height", "360", "--fps", "25",
                "--max-frames", "$Frames", "--sample-frame", "60", "--threads", "2",
                "--modnet-ref-size", "256", "--rvm-downsample-ratio", "0.4", "--deeplab-input-size", "256"
            )
            & $py @arguments 2>&1 | Tee-Object -FilePath $log
            $code = $LASTEXITCODE
            if ($code -ne 0) {
                $Failures += [pscustomobject]@{ Model=$m.Name; Scenario=$scene; Trial=$trial; ExitCode=$code; Log=$log }
                Write-Host "FAILED (exit $code); continuing." -ForegroundColor Red
            }
        }
    }
}
if ($Failures.Count -gt 0) {
    $Failures | Export-Csv (Join-Path $OutputRoot "failures.csv") -NoTypeInformation -Encoding UTF8
    Write-Host "Some runs failed. See $OutputRoot\failures.csv" -ForegroundColor Yellow
}
Write-Host "`nAll requested runs attempted. Logs: $LogDir" -ForegroundColor Green
Write-Host "Summarize using a Python 3.10 interpreter: python summarize_six_model_benchmark.py" -ForegroundColor Green
