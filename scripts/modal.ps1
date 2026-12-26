param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Check', 'Connect', 'Smoke', 'GpuCheck', 'Diagnostic', 'PrepareData', 'InspectData', 'CacheModel', 'TrainPilot', 'TrainNatural', 'EvaluatePilot', 'PublishPilot', 'Sanity32', 'ConvertText', 'Shell')]
    [string]$Action,
    [string]$Text,
    [string]$Checkpoint
)

if ($Action -eq 'ConvertText' -and [string]::IsNullOrWhiteSpace($Text)) {
    throw 'ConvertText requires a nonempty -Text argument.'
}
if ($Action -in @('EvaluatePilot', 'PublishPilot') -and [string]::IsNullOrWhiteSpace($Checkpoint)) {
    throw "$Action requires -Checkpoint with the saved checkpoint name."
}
if ($Checkpoint -and $Checkpoint -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') {
    throw 'Use a saved checkpoint name without a path.'
}

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$modalCommand = Get-Command modal -CommandType Application -ErrorAction SilentlyContinue
$modalExecutable = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.local/bin/modal.exe'
if ($modalCommand) { $modalExecutable = $modalCommand.Source }
if (-not (Test-Path -LiteralPath $modalExecutable)) {
    throw 'Install the Modal CLI with uv tool install modal==1.6.4'
}

$entrypoints = @{
    Smoke = 'smoke'; GpuCheck = 'gpu_check'; Diagnostic = 'diagnostic'
    PrepareData = 'prepare_data'; InspectData = 'inspect_data'; CacheModel = 'cache_model'
    TrainPilot = 'train_pilot'; TrainNatural = 'train_natural'; Sanity32 = 'sanity32'
    EvaluatePilot = 'evaluate_saved_pilot'; PublishPilot = 'publish_pilot'; ConvertText = 'convert_text'
}
switch ($Action) {
    'Check' { $modalArgs = @('token', 'info') }
    'Connect' { $modalArgs = @('token', 'set') }
    'Shell' { $modalArgs = @('shell', 'infra/modal_app.py::gpu_check') }
    default {
        $modalArgs = @('run', "infra/modal_app.py::$($entrypoints[$Action])")
        if ($Action -eq 'ConvertText') {
            # Pass Armenian and quoted input as a single ASCII argument.
            $modalArgs += @('--text-base64', [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Text)))
        }
        if ($Checkpoint -and $Action -in @('ConvertText', 'EvaluatePilot', 'PublishPilot')) {
            $modalArgs += @('--checkpoint', $Checkpoint)
        }
    }
}

$previousPythonUtf8 = $env:PYTHONUTF8
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $projectRoot
try {
    if (Test-Path -LiteralPath '.env') {
        & uv run --no-project --env-file .env $modalExecutable @modalArgs
    } else {
        & $modalExecutable @modalArgs
    }
    if ($LASTEXITCODE -ne 0) { throw "Modal $Action failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:PYTHONUTF8 = $previousPythonUtf8
}
