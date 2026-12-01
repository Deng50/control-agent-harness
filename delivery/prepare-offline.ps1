[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Cache,
    [Parameter(Mandatory=$true)][string]$Python, [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
$release = Split-Path -Parent $PSScriptRoot
$cacheRoot = [IO.Path]::GetFullPath($Cache)
$wheels = Join-Path $cacheRoot 'wheels'
$ok = & $Python -I -c "import sys,sysconfig; print(int(sys.platform == 'win32' and sys.maxsize > 2**32 and (3,10) <= sys.version_info[:2] <= (3,13) and not sysconfig.get_config_var('Py_GIL_DISABLED')))"
if ($LASTEXITCODE -ne 0 -or $ok -ne '1') { throw 'Pass Windows x64 CPython 3.10-3.13 matching the target minor version.' }
$core = (Get-Content -Encoding UTF8 -Raw -LiteralPath (Join-Path $release 'manifest.json') | ConvertFrom-Json).packages.core
if ([IO.Path]::GetFileName([string]$core.file) -ne $core.file) { throw 'Invalid core archive name.' }
$archive = Join-Path $release $core.file
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $core.sha256) { throw 'Core archive checksum mismatch.' }
New-Item -ItemType Directory -Force -Path $wheels | Out-Null
$options = @()
if ($VerifyOnly) { $options = @('--no-index','--find-links',$wheels) }
& $Python -I -X utf8 -m pip --isolated --disable-pip-version-check download --dest $wheels --only-binary=:all: @options -r (Join-Path $PSScriptRoot 'requirements-windows.txt')
if ($LASTEXITCODE -ne 0) { throw 'Wheel download failed. Verify network access and target Python version.' }
# Read only known scripts from the verified release. Use the same official URLs and hashes as installation.
$stage = Join-Path $cacheRoot ('offline-stage-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
try {
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($name in 'portable-matlab.ps1','oneclick-matlab-components.ps1','oneclick-session.ps1','windows-paths.ps1','official-matlab-components.ps1') {
            $entry = $zip.GetEntry('scripts/' + $name)
            if (-not $entry) { throw "Missing MATLAB cache helper: $name" }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $stage $name))
        }
    } finally { $zip.Dispose() }
    & (Join-Path $stage 'portable-matlab.ps1') -Action Cache -OfflineCache (Join-Path $cacheRoot 'matlab') -Offline:$VerifyOnly
    Write-Output "Prepared offline cache at $cacheRoot"
} finally {
    if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($stage)) -eq $cacheRoot.TrimEnd('\') -and
        [IO.Path]::GetFileName($stage) -match '^offline-stage-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
