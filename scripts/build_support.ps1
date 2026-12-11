# Build helpers have no side effects when dot-sourced by the build or tests.
Set-StrictMode -Version Latest

function Get-SafeBuildTargets {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [switch]$StagedOutput
    )

    $RootPath = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\', '/')
    $RootItem = Get-Item -LiteralPath $RootPath -Force -ErrorAction Stop
    if (-not $RootItem.PSIsContainer) { throw 'Project root must be a directory.' }

    # Reject redirected ancestors as well. OneDrive can mark Documents with a
    # cloud reparse tag without redirecting its location; that is not a link.
    $Ancestor = $RootItem
    while ($null -ne $Ancestor) {
        $Ancestor = Get-Item -LiteralPath $Ancestor.FullName -Force -ErrorAction Stop
        $LinkType = $Ancestor.PSObject.Properties['LinkType']
        $Redirected = $LinkType -and -not [string]::IsNullOrEmpty($LinkType.Value)
        if (($Ancestor.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -and
            (($Ancestor.FullName -eq $RootPath) -or $Redirected)) {
            throw "Refusing artifact cleanup through a reparse point: $($Ancestor.FullName)"
        }
        $Ancestor = $Ancestor.Parent
    }

    $Targets = @()
    $Names = @('build', 'dist')
    if ($StagedOutput) { $Names = @('build', '.cache\windows-staged-output\dist') }
    foreach ($Name in $Names) {
        $Target = [System.IO.Path]::GetFullPath((Join-Path $RootPath $Name))
        if (-not $Target.StartsWith($RootPath + [System.IO.Path]::DirectorySeparatorChar,
                                   [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Artifact target is outside the project: $Target"
        }
        # The staging location is fixed, not a caller-controlled delete path.
        # Validate every existing ancestor before examining/removing its tree;
        # .cache or windows-staged-output must not redirect cleanup elsewhere.
        $TargetAncestor = [System.IO.Path]::GetDirectoryName($Target)
        while ($TargetAncestor -ne $RootPath) {
            if (Test-Path -LiteralPath $TargetAncestor) {
                $ParentItem = Get-Item -LiteralPath $TargetAncestor -Force -ErrorAction Stop
                if (-not $ParentItem.PSIsContainer) { throw "Artifact ancestor is not a directory: $TargetAncestor" }
                if ($ParentItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                    throw "Refusing artifact cleanup through a reparse point: $TargetAncestor"
                }
            }
            $TargetAncestor = [System.IO.Path]::GetDirectoryName($TargetAncestor)
        }
        $Targets += $Target
        if (-not (Test-Path -LiteralPath $Target)) { continue }
        $Item = Get-Item -LiteralPath $Target -Force -ErrorAction Stop
        if (-not $Item.PSIsContainer) { throw "Artifact target is not a directory: $Target" }

        # Inspect one directory at a time; do not let recursive enumeration
        # follow a nested junction before we have checked its attributes.
        $Pending = [System.Collections.Generic.Stack[System.IO.FileSystemInfo]]::new()
        $Pending.Push($Item)
        while ($Pending.Count -gt 0) {
            $Current = $Pending.Pop()
            if ($Current.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                throw "Refusing artifact cleanup containing a reparse point: $($Current.FullName)"
            }
            if ($Current.PSIsContainer) {
                foreach ($Child in Get-ChildItem -LiteralPath $Current.FullName -Force -ErrorAction Stop) {
                    $Pending.Push($Child)
                }
            }
        }
    }
    # Return only once *both* trees passed validation. A failure must never
    # remove one artifact tree before discovering that the other is unsafe.
    return $Targets
}

function Get-LocalArtifactSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    # Use streaming .NET hashing even when optional PowerShell modules are not
    # autoloaded in the build environment. Never read a large Setup into RAM.
    $Algorithm = [System.Security.Cryptography.SHA256]::Create()
    $Stream = $null
    try {
        $Stream = [System.IO.File]::OpenRead($Path)
        return [System.BitConverter]::ToString($Algorithm.ComputeHash($Stream)).Replace('-', '')
    } finally {
        if ($null -ne $Stream) { $Stream.Dispose() }
        $Algorithm.Dispose()
    }
}

function Save-LegacyInstallers {
    <# Preserve retired CurrentUser Setup files before a clean dist removal.
       Copy only validated generated files; never move/delete user data. #>
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$ProjectRoot)

    $Targets = @(Get-SafeBuildTargets -ProjectRoot $ProjectRoot)
    $RootPath = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\', '/')
    $SourceDirectory = Join-Path $Targets[1] 'installer'
    if (-not (Test-Path -LiteralPath $SourceDirectory -PathType Container)) { return }
    $Sources = @(Get-ChildItem -LiteralPath $SourceDirectory -File -Force -ErrorAction Stop |
        Where-Object { $_.Name -match '^WorkplaceGuard-Setup-CurrentUser-v\d+\.\d+\.\d+\.exe$' })
    if ($Sources.Count -eq 0) { return }

    $ArchiveParent = [System.IO.Path]::GetFullPath((Join-Path $RootPath 'artifacts'))
    $ArchiveDirectory = [System.IO.Path]::GetFullPath((Join-Path $ArchiveParent 'legacy-installers'))
    if ([System.IO.Path]::GetDirectoryName($ArchiveParent) -ne $RootPath -or
        [System.IO.Path]::GetDirectoryName($ArchiveDirectory) -ne $ArchiveParent) {
        throw 'Legacy installer archive must remain inside the project artifacts directory.'
    }
    foreach ($Directory in @($ArchiveParent, $ArchiveDirectory)) {
        if (Test-Path -LiteralPath $Directory) {
            $Item = Get-Item -LiteralPath $Directory -Force -ErrorAction Stop
            if (-not $Item.PSIsContainer -or ($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) {
                throw "Refusing legacy archive through a file or reparse point: $Directory"
            }
        } else {
            $null = New-Item -Path $Directory -ItemType Directory -ErrorAction Stop
        }
    }
    foreach ($Source in $Sources) {
        # Both build/dist trees passed the no-reparse-point validation above.
        $Suffix = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
        $Destination = [System.IO.Path]::GetFullPath((Join-Path $ArchiveDirectory ($Source.BaseName + '-legacy-' + $Suffix + '.exe')))
        if ([System.IO.Path]::GetDirectoryName($Destination) -ne $ArchiveDirectory -or
            (Test-Path -LiteralPath $Destination)) {
            throw 'Unsafe or colliding legacy installer archive path.'
        }
        Copy-Item -LiteralPath $Source.FullName -Destination $Destination -ErrorAction Stop
        if ((Get-LocalArtifactSha256 -Path $Source.FullName) -ne
            (Get-LocalArtifactSha256 -Path $Destination)) {
            throw "Legacy installer verification failed; original build artifacts were not removed: $Destination"
        }
        Write-Output $Destination
    }
}
