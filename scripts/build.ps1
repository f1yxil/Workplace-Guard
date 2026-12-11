#Requires -Version 5.1
<#
.SYNOPSIS
Test and build Workplace Guard for Windows x64, including four offline models.
.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Installer
#>
[CmdletBinding()]
param(
    [string]$Python,
    [switch]$Installer,
    [switch]$SkipDependencies,
    [switch]$SkipModelDownload,
    [switch]$StagedOutput,
    [string]$InnoCompilerPath,
    [switch]$AllowInno7
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProjectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
. (Join-Path $PSScriptRoot 'build_support.ps1')
. (Join-Path $PSScriptRoot 'release_support.ps1')
$VersionSource = Join-Path $ProjectRoot 'workplace_guard\version.py'
$VersionText = Get-Content -LiteralPath $VersionSource -Raw
$VersionMatch = [regex]::Match($VersionText, '__version__\s*=\s*["'']([^"'']+)["'']')
if (-not $VersionMatch.Success) { throw "Could not read application version from $VersionSource" }
$AppVersion = $VersionMatch.Groups[1].Value
if ($AppVersion -notmatch '^\d+\.\d+\.\d+$') { throw 'Version must use major.minor.patch format.' }

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this build on Windows. PyInstaller cannot cross-compile Windows executables.'
}

if (-not $Python) {
    $Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        $Launcher = Get-Command 'py.exe' -ErrorAction SilentlyContinue
        if ($Launcher) {
            Invoke-Checked -Executable $Launcher.Source -Arguments @(
                '-3', '-m', 'venv', (Join-Path $ProjectRoot '.venv')
            )
        } else {
            $BasePython = Get-Command 'python.exe' -ErrorAction SilentlyContinue
            if (-not $BasePython) {
                throw 'Building requires Python 3.10+ x64. Install it or pass -Python PATH. End users do not need Python.'
            }
            Invoke-Checked -Executable $BasePython.Source -Arguments @(
                '-m', 'venv', (Join-Path $ProjectRoot '.venv')
            )
        }
    }
}
$PythonCommand = Get-Command $Python -ErrorAction SilentlyContinue
if (-not $PythonCommand) { throw "Python not found: $Python" }
$Python = $PythonCommand.Source

# Validate release prerequisites before deleting any previous artifacts.
$Signing = Get-SigningConfiguration
$InnoCompiler = $null
if ($Installer) {
    $InnoCompiler = Find-InnoCompiler -ExplicitPath $InnoCompilerPath -AllowInno7:$AllowInno7
    Write-Host "Inno Setup engine: $($InnoCompiler.Version); compiler: $($InnoCompiler.Path)"
}

$OldPythonUtf8 = $env:PYTHONUTF8
$OldPythonEncoding = $env:PYTHONIOENCODING
$OldYoloConfig = $env:YOLO_CONFIG_DIR
$OldYoloAutoinstall = $env:YOLO_AUTOINSTALL
$OldYoloOffline = $env:YOLO_OFFLINE
$OldMplConfig = $env:MPLCONFIGDIR
$OldWorkplaceData = $env:WORKPLACE_GUARD_HOME
$OldQtPlatform = $env:QT_QPA_PLATFORM
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $ProjectRoot '.cache\ultralytics'
$env:YOLO_AUTOINSTALL = 'False'
$env:MPLCONFIGDIR = Join-Path $ProjectRoot '.cache\matplotlib'
$ValidationRoot = Join-Path $ProjectRoot ('build\validation\' + [guid]::NewGuid().ToString('N'))
$env:WORKPLACE_GUARD_HOME = Join-Path $ValidationRoot 'data'
$env:QT_QPA_PLATFORM = 'offscreen'

Push-Location -LiteralPath $ProjectRoot
try {
    $ArtifactTargets = @(Get-SafeBuildTargets -ProjectRoot $ProjectRoot -StagedOutput:$StagedOutput)
    if (-not $StagedOutput) {
        foreach ($LegacyInstaller in @(Save-LegacyInstallers -ProjectRoot $ProjectRoot)) {
            Write-Host "Preserved legacy installer: $LegacyInstaller"
        }
    }
    $BuildDirectory = $ArtifactTargets[0]
    $DistributionDirectory = $ArtifactTargets[1]
    $BundleDirectory = Join-Path $DistributionDirectory 'WorkplaceGuard'
    if ($StagedOutput) {
        Write-Warning "Staged output selected. Existing canonical dist files are preserved; all normal validation remains enabled."
    }
    # These are generated artifacts only; user data lives in LOCALAPPDATA.
    foreach ($ArtifactTarget in $ArtifactTargets) {
        if (Test-Path -LiteralPath $ArtifactTarget) {
            Write-Host "Removing generated artifacts: $ArtifactTarget"
            Remove-Item -LiteralPath $ArtifactTarget -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Path $BuildDirectory -Force | Out-Null
    # Pytest's --basetemp and the frozen self-test report live under this
    # per-build directory.  Create it explicitly because pytest does not make
    # missing parent directories when --basetemp is nested below build\.
    New-Item -ItemType Directory -Path $ValidationRoot -Force | Out-Null
    # Metadata enumeration only: compile once instead of invoking Add-Type on
    # every application start. No camera is opened by this helper.
    & (Join-Path $ProjectRoot 'scripts\prepare_camera_helper.ps1')
    Invoke-Checked -Executable $Python -Arguments @(
        '-c', "import struct, sys; assert sys.platform == 'win32' and struct.calcsize('P') == 8 and sys.version_info >= (3, 10), 'Windows x64 and Python 3.10+ are required'"
    )
    if (-not $SkipDependencies) {
        Invoke-Checked -Executable $Python -Arguments @(
            '-m', 'pip', 'install', '-r', 'requirements.txt', '-r', 'requirements-build.txt'
        )
    }

    $ModelArguments = @((Join-Path $ProjectRoot 'scripts\prepare_models.py'))
    if ($SkipModelDownload) { $ModelArguments += '--no-download' }
    Invoke-Checked -Executable $Python -Arguments $ModelArguments
    $env:YOLO_OFFLINE = 'True'

    Write-Host 'Running the complete test suite before packaging...'
    Invoke-Checked -Executable $Python -Arguments @(
        '-m', 'pytest', '-q', 'tests', '-p', 'no:cacheprovider',
        '--basetemp', (Join-Path $ValidationRoot 'pytest')
    )

    Invoke-Checked -Executable $Python -Arguments @('-m', 'compileall', '-q', 'workplace_guard', 'main.py', 'scripts')
    Invoke-Checked -Executable $Python -Arguments @('main.py', '--self-test', '--self-test-report', (Join-Path $ValidationRoot 'source-self-test.txt'))

    Write-Host 'Building WorkplaceGuard.exe (GUI) and WorkplaceGuardCLI.exe (diagnostics)...'
    Invoke-Checked -Executable $Python -Arguments @(
        '-m', 'PyInstaller', '--noconfirm', '--clean',
        '--distpath', $DistributionDirectory,
        '--workpath', (Join-Path $ProjectRoot 'build\pyinstaller'),
        (Join-Path $ProjectRoot 'WorkplaceGuard.spec')
    )
    $Application = Join-Path $BundleDirectory 'WorkplaceGuard.exe'
    if (-not (Test-Path -LiteralPath $Application -PathType Leaf)) {
        throw "Expected executable is missing: $Application"
    }
    $DiagnosticApplication = Join-Path $BundleDirectory 'WorkplaceGuardCLI.exe'
    if (-not (Test-Path -LiteralPath $DiagnosticApplication -PathType Leaf)) {
        throw "Expected diagnostics executable is missing: $DiagnosticApplication"
    }
    Invoke-Checked -Executable $Python -Arguments @(
        (Join-Path $ProjectRoot 'scripts\verify_executables.py'),
        $BundleDirectory,
        '--version', $AppVersion
    )

    Write-Host 'Checking the packaged application, offline models and isolated local storage...'
    $SelfTestReport = Join-Path $ValidationRoot 'frozen-self-test.txt'
    Invoke-Checked -Executable $DiagnosticApplication -Arguments @('--self-test', '--self-test-report', $SelfTestReport)
    Write-Host "Packaged self-test report: $SelfTestReport"
    Write-Host "Application: $Application"
    Write-Host "Developer diagnostics: $DiagnosticApplication"
    Write-Host "Distribute the entire bundle directory, not the executable alone: $BundleDirectory"

    if ($Installer) {
        Invoke-ReleaseSigning -Configuration $Signing -Path $Application
        Invoke-ReleaseSigning -Configuration $Signing -Path $DiagnosticApplication
        Invoke-ReleaseSigning -Configuration $Signing -Path (Join-Path $BundleDirectory '_internal\helpers\WorkplaceGuardCameraProbe.exe')
        Invoke-Checked -Executable $InnoCompiler.Path -Arguments @(
            "/DDistribution=$BundleDirectory",
            (Join-Path $ProjectRoot 'installer\WorkplaceGuard.iss')
        )
        $SetupFile = Join-Path $ProjectRoot "dist\installer\WorkplaceGuard-Setup-v$AppVersion.exe"
        if (-not (Test-Path -LiteralPath $SetupFile -PathType Leaf)) {
            throw "Expected installer is missing: $SetupFile"
        }
        Invoke-ReleaseSigning -Configuration $Signing -Path $SetupFile
        Write-Host "Installer (all users, administrator): $SetupFile"
    } else {
        Invoke-ReleaseSigning -Configuration $Signing -Path $Application
        Invoke-ReleaseSigning -Configuration $Signing -Path $DiagnosticApplication
        Invoke-ReleaseSigning -Configuration $Signing -Path (Join-Path $BundleDirectory '_internal\helpers\WorkplaceGuardCameraProbe.exe')
    }
    Invoke-Checked -Executable $Python -Arguments @(
        (Join-Path $ProjectRoot 'scripts\audit_bundle.py'),
        $BundleDirectory,
        '--json', (Join-Path $ProjectRoot 'build\bundle-audit.json'),
        '--markdown', (Join-Path $ProjectRoot 'build\bundle-audit.md')
    )
    $BuildMetadata = [ordered]@{
        app_version = $AppVersion
        inno_version = if ($InnoCompiler) { $InnoCompiler.Version.ToString() } else { $null }
        signed = $null -ne $Signing
        validation_directory = (Split-Path -Leaf $ValidationRoot)
        distribution_directory = $DistributionDirectory
        staged_output = [bool]$StagedOutput
    }
    $BuildMetadata | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $ProjectRoot 'build\release-validation.json') -Encoding UTF8
} finally {
    Pop-Location
    $env:PYTHONUTF8 = $OldPythonUtf8
    $env:PYTHONIOENCODING = $OldPythonEncoding
    $env:YOLO_CONFIG_DIR = $OldYoloConfig
    $env:YOLO_AUTOINSTALL = $OldYoloAutoinstall
    $env:YOLO_OFFLINE = $OldYoloOffline
    $env:MPLCONFIGDIR = $OldMplConfig
    $env:WORKPLACE_GUARD_HOME = $OldWorkplaceData
    $env:QT_QPA_PLATFORM = $OldQtPlatform
}
