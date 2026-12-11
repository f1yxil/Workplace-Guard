# No side effects on import. Toolchain selection never downloads software.
Set-StrictMode -Version Latest

function Get-InnoCompilerInfo {
    param([Parameter(Mandatory = $true)][string]$Path)
    $Resolved = (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path
    # ISCC.exe/ISCmplr.dll can report 0.0.0.0 in Windows resources. Ask the
    # actual compiler engine using a no-output script; do not trust filenames.
    $Start = [System.Diagnostics.ProcessStartInfo]::new()
    $Start.FileName = $Resolved
    $Start.Arguments = '-'
    $Start.UseShellExecute = $false
    $Start.CreateNoWindow = $true
    $Start.RedirectStandardInput = $true
    $Start.RedirectStandardOutput = $true
    $Start.RedirectStandardError = $true
    $Process = [System.Diagnostics.Process]::new()
    $Process.StartInfo = $Start
    try {
        [void]$Process.Start()
        $Output = $Process.StandardOutput.ReadToEndAsync()
        $Errors = $Process.StandardError.ReadToEndAsync()
        $Process.StandardInput.WriteLine("[Setup]`nAppName=ToolchainProbe`nAppVersion=1`nDefaultDirName={tmp}\ToolchainProbe`nOutput=no`nUninstallable=no")
        $Process.StandardInput.Close()
        if (-not $Process.WaitForExit(15000)) {
            $Process.Kill()
            throw 'Inno Setup compiler version probe timed out.'
        }
        $Text = $Output.Result + $Errors.Result
        $Match = [regex]::Match($Text, 'Compiler engine version:\s*Inno Setup\s+(\d+\.\d+\.\d+)')
        if (-not $Match.Success -or $Process.ExitCode -ne 0) {
            throw 'Could not verify the installed Inno Setup engine version.'
        }
        return [pscustomobject]@{ Path = $Resolved; Version = [version]$Match.Groups[1].Value }
    } finally { $Process.Dispose() }
}

function Select-InnoCompiler {
    param([object[]]$Compilers, [switch]$AllowInno7)
    $Usable = @($Compilers | Where-Object {
        ($_.Version.Major -eq 6 -and $_.Version -ge [version]'6.7.3') -or
        ($AllowInno7 -and $_.Version.Major -eq 7)
    } | Sort-Object Version -Descending)
    if ($Usable.Count -eq 0) {
        throw 'Inno Setup 6.7.3+ (major 6) is required. Older/unknown compilers are refused. Inno Setup 7 needs explicit -AllowInno7 and compatibility testing.'
    }
    return $Usable[0]
}

function Find-InnoCompiler {
    param([string]$ExplicitPath, [switch]$AllowInno7)
    $Paths = [System.Collections.Generic.List[string]]::new()
    if ($ExplicitPath) { $Paths.Add($ExplicitPath) }
    elseif ($env:WG_ISCC) { $Paths.Add($env:WG_ISCC) }
    else {
        $Command = Get-Command 'ISCC.exe' -ErrorAction SilentlyContinue
        if ($Command) { $Paths.Add($Command.Source) }
        foreach ($Root in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
            if (-not $Root) { continue }
            foreach ($Major in @('6', '7')) {
                $Candidate = Join-Path $Root "Inno Setup $Major\ISCC.exe"
                if (Test-Path -LiteralPath $Candidate -PathType Leaf) { $Paths.Add($Candidate) }
            }
        }
    }
    $Compilers = @()
    foreach ($Path in @($Paths | Select-Object -Unique)) {
        try {
            $Info = Get-InnoCompilerInfo -Path $Path
            if ($Info.Version -lt [version]'6.7.3') { Write-Warning "Ignoring old Inno Setup $($Info.Version)." }
            $Compilers += $Info
        } catch { Write-Warning "Ignoring an unverifiable Inno Setup compiler: $($_.Exception.Message)" }
    }
    return Select-InnoCompiler -Compilers $Compilers -AllowInno7:$AllowInno7
}

function Get-SigningConfiguration {
    # Use Windows certificate storage/HSM; no PFX passwords in command lines,
    # build arguments, files or logs. Import a real certificate separately.
    if (-not $env:WG_SIGN_CERT_SHA1) {
        if ($env:WG_SIGN_TIMESTAMP_URL -or $env:WG_SIGNTOOL) {
            throw 'Signing is partially configured: set WG_SIGN_CERT_SHA1 or remove the signing settings.'
        }
        Write-Warning 'unsigned development build: no code-signing certificate configured; Windows SmartScreen may warn.'
        return $null
    }
    if ($env:WG_SIGN_CERT_SHA1 -notmatch '^[A-Fa-f0-9]{40}$') { throw 'WG_SIGN_CERT_SHA1 must be a certificate thumbprint.' }
    if ($env:WG_SIGN_TIMESTAMP_URL -notmatch '^https?://[^\s]+$') { throw 'WG_SIGN_TIMESTAMP_URL must name an RFC3161 timestamp service.' }
    $Store = if ($env:WG_SIGN_CERT_STORE) { $env:WG_SIGN_CERT_STORE } else { 'My' }
    if ($Store -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid certificate store name.' }
    $Machine = $env:WG_SIGN_MACHINE_STORE -eq '1'
    $StoreRoot = if ($Machine) { 'LocalMachine' } else { 'CurrentUser' }
    $Certificate = Get-Item -LiteralPath "Cert:\$StoreRoot\$Store\$env:WG_SIGN_CERT_SHA1" -ErrorAction Stop
    if (-not $Certificate.HasPrivateKey -or $Certificate.Subject -eq $Certificate.Issuer -or
        $Certificate.NotAfter -le (Get-Date) -or $Certificate.NotBefore -gt (Get-Date)) {
        throw 'A valid non-self-signed code-signing certificate with an accessible private key is required.'
    }
    $Ekus = @($Certificate.EnhancedKeyUsageList | ForEach-Object { $_.ObjectId.Value })
    if ('1.3.6.1.5.5.7.3.3' -notin $Ekus) { throw 'Certificate is not valid for code signing.' }
    $SignTool = $env:WG_SIGNTOOL
    if (-not $SignTool) {
        $Command = Get-Command 'signtool.exe' -ErrorAction SilentlyContinue
        if ($Command) { $SignTool = $Command.Source }
        else {
            $Sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
            $Tools = @(Get-ChildItem -LiteralPath $Sdk -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'x64\signtool.exe' } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
            if ($Tools.Count) { $SignTool = $Tools[0] }
        }
    }
    if (-not $SignTool -or -not (Test-Path -LiteralPath $SignTool -PathType Leaf)) { throw 'Install Windows SDK SignTool or set WG_SIGNTOOL.' }
    return [pscustomobject]@{
        Tool = $SignTool; Thumbprint = $env:WG_SIGN_CERT_SHA1; Store = $Store
        Machine = $Machine; TimestampUrl = $env:WG_SIGN_TIMESTAMP_URL
    }
}

function Get-SignToolArguments {
    param([Parameter(Mandatory = $true)]$Configuration, [Parameter(Mandatory = $true)][string]$Path)
    $Arguments = @('sign', '/fd', 'SHA256', '/td', 'SHA256', '/tr', $Configuration.TimestampUrl,
        '/sha1', $Configuration.Thumbprint, '/s', $Configuration.Store, '/d', 'Workplace Guard')
    if ($Configuration.Machine) { $Arguments += '/sm' }
    return $Arguments + @($Path)
}

function Invoke-ReleaseSigning {
    param($Configuration, [Parameter(Mandatory = $true)][string]$Path)
    if ($null -eq $Configuration) { return }
    $Arguments = @(Get-SignToolArguments -Configuration $Configuration -Path $Path)
    & $Configuration.Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'Authenticode signing or RFC3161 timestamp failed. Release aborted.' }
    & $Configuration.Tool verify /pa /all /tw $Path
    if ($LASTEXITCODE -ne 0) { throw 'Authenticode verification failed. Release aborted.' }
    $Signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($Signature.Status -ne 'Valid' -or $null -eq $Signature.TimeStamperCertificate -or
        $Signature.SignerCertificate.Thumbprint -ne $Configuration.Thumbprint) {
        throw 'The final file does not have the expected trusted, timestamped signature.'
    }
    Write-Host "Verified Authenticode signature: $([IO.Path]::GetFileName($Path))"
}
