#Requires -Version 5.1
<# Build the optional metadata-only helper with the local .NET Framework C#
   compiler. No dependencies, camera device, download or package manager. #>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Build the Windows metadata helper on Windows.' }
$ProjectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$Source = Join-Path $ProjectRoot 'assets\camera_devices\metadata.cs'
$OutputDirectory = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot 'build\runtime\helpers'))
$ExpectedParent = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot 'build\runtime'))
if ([System.IO.Path]::GetDirectoryName($OutputDirectory) -ne $ExpectedParent) {
    throw 'Metadata helper target escapes the build directory.'
}
$Compiler = $null
foreach ($Relative in @('Microsoft.NET\Framework64\v4.0.30319\csc.exe', 'Microsoft.NET\Framework\v4.0.30319\csc.exe')) {
    $Candidate = Join-Path $env:WINDIR $Relative
    if (Test-Path -LiteralPath $Candidate -PathType Leaf) { $Compiler = $Candidate; break }
}
if (-not $Compiler) {
    Write-Warning 'Optional metadata helper compiler not found. Bounded PowerShell discovery remains available.'
    exit 0
}
foreach ($Relative in @('build', 'build\runtime', 'build\runtime\helpers')) {
    $Directory = Join-Path $ProjectRoot $Relative
    if (Test-Path -LiteralPath $Directory) {
        $Item = Get-Item -LiteralPath $Directory -Force
        if (-not $Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing metadata helper target through a file or reparse point: $Directory"
        }
    } else {
        New-Item -Path $Directory -ItemType Directory | Out-Null
    }
}
$Output = Join-Path $OutputDirectory 'WorkplaceGuardCameraProbe.exe'
$VersionSource = Get-Content -LiteralPath (Join-Path $ProjectRoot 'workplace_guard\version.py') -Raw
$VersionMatch = [regex]::Match($VersionSource, '__version__\s*=\s*["''](\d+\.\d+\.\d+)["'']')
if (-not $VersionMatch.Success) { throw 'Application version is invalid.' }
$Version = $VersionMatch.Groups[1].Value
$Metadata = Join-Path $OutputDirectory 'camera-helper-version.cs'
$CopyrightSymbol = [char]0x00A9
foreach ($File in @($Output, $Metadata)) {
    if (Test-Path -LiteralPath $File) {
        $Item = Get-Item -LiteralPath $File -Force
        if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing a redirected metadata helper file: $File"
        }
    }
}
$MetadataSource = @"
using System.Reflection;
[assembly: AssemblyTitle("Workplace Guard camera device metadata")]
[assembly: AssemblyDescription("Metadata-only device discovery; no camera stream")]
[assembly: AssemblyProduct("Workplace Guard")]
[assembly: AssemblyCompany("Workplace Guard Project")]
[assembly: AssemblyCopyright("Copyright $CopyrightSymbol 2026 Workplace Guard Project")]
[assembly: AssemblyVersion("$Version.0")]
[assembly: AssemblyFileVersion("$Version.0")]
[assembly: AssemblyInformationalVersion("$Version")]
"@
[System.IO.File]::WriteAllText($Metadata, $MetadataSource, [System.Text.UTF8Encoding]::new($false))
& $Compiler /nologo /optimize+ /codepage:65001 /target:exe /platform:anycpu /reference:System.Web.Extensions.dll ("/out:" + $Output) $Source $Metadata
if ($LASTEXITCODE -ne 0) { throw 'C# metadata helper compilation failed.' }
if (-not (Test-Path -LiteralPath $Output -PathType Leaf)) { throw 'Metadata helper executable is missing.' }
Write-Host "Metadata-only helper: $Output"
