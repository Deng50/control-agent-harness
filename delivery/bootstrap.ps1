# Windows PowerShell 5.1 entry. Use $args so Python's --options pass through verbatim.
$ErrorActionPreference = 'Stop'
$installerArgs = @($args)
$release = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (-not (Test-Path -LiteralPath (Join-Path $release 'manifest.json'))) {
    throw 'Extract the complete release/control-plugins-1.0.0-windows-x64.zip and launch its Install-ControlPlugins.cmd.'
}
function Install-UserRuntime([string]$Id) {
    $winget = Get-Command winget.exe -CommandType Application -ErrorAction SilentlyContinue
    if ('--offline' -in $installerArgs -or -not $winget) {
        throw "Missing $Id. Install it on this computer before offline use."
    }
    & $winget.Source install --exact --id $Id --scope user --architecture x64 --source winget --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "WinGet could not prepare $Id (exit $LASTEXITCODE)." }
    $env:PATH += ';' + [Environment]::ExpandEnvironmentVariables([Environment]::GetEnvironmentVariable('Path','User'))
}
function Find-InstallerPython {
    $candidates = @($env:CONTROL_INSTALL_PYTHON)
    if (-not $env:CONTROL_INSTALL_PYTHON) {
        $profileHome = if ($env:DSH_HOME) { $env:DSH_HOME } else { Join-Path $env:USERPROFILE '.dsh' }
        for ($i=0; $i -lt $installerArgs.Count; $i++) {
            if ($installerArgs[$i] -eq '--home' -and $i+1 -lt $installerArgs.Count) { $profileHome = $installerArgs[$i+1] }
            if ($installerArgs[$i] -like '--home=*') { $profileHome = $installerArgs[$i].Substring(7) }
        }
        $store = Join-Path ([IO.Path]::GetFullPath($profileHome)) 'control-plugins-v1'
        $receipt = Join-Path $store 'installation.json'
        if ([IO.File]::Exists($receipt)) {
            $root = (Get-Content -Raw -Encoding UTF8 -LiteralPath $receipt | ConvertFrom-Json).root
            if ($root -and [IO.Path]::GetDirectoryName($root) -eq (Join-Path $store 'versions') -and
                    [IO.Path]::GetFileName($root) -match '^[0-9a-f]{12}$') {
                $candidates += Join-Path $root '.venv\Scripts\python.exe'
            }
        }
        $cacheDir = Join-Path $store 'environments'
        if ([IO.Directory]::Exists($cacheDir)) {
            foreach ($cached in (Get-ChildItem -LiteralPath $cacheDir -Filter '*.json' -File)) {
                $id = (Get-Content -Raw -Encoding UTF8 -LiteralPath $cached.FullName | ConvertFrom-Json).id
                if ($id -match '^[a-f0-9]{12}$') { $candidates += Join-Path $cacheDir "$id\Scripts\python.exe" }
            }
        }
        $candidates += @(Get-Command python.exe -All -CommandType Application -ErrorAction SilentlyContinue |
            Where-Object Source -NotMatch '\\Microsoft\\WindowsApps\\' | ForEach-Object Source)
        foreach ($hive in 'HKCU','HKLM') {
            foreach ($sub in Get-ChildItem -Path ("${hive}:\SOFTWARE\Python\PythonCore") -ErrorAction SilentlyContinue) {
                $key = Get-Item -LiteralPath (Join-Path $sub.PSPath 'InstallPath') -ErrorAction SilentlyContinue
                if ($key -and $key.GetValue('')) { $candidates += Join-Path $key.GetValue('') 'python.exe' }
            }
        }
    }
    foreach ($exe in $candidates) {
        if ($exe -and [IO.File]::Exists($exe)) {
            & $exe -I -B -c "import sys,sysconfig;sys.exit(not ((3,10)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32 and not sysconfig.get_config_var('Py_GIL_DISABLED')))"
            if ($LASTEXITCODE -eq 0) { return $exe }
        }
    }
}
$python = Find-InstallerPython
if (-not $python -and '--offline' -notin $installerArgs -and -not $env:CONTROL_INSTALL_PYTHON -and
        ($installerArgs.Count -eq 0 -or 'install' -in $installerArgs -or $installerArgs[0].StartsWith('--'))) {
    $winget = Get-Command winget.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($winget) {
        & $winget.Source install --exact --id Python.Python.3.12 --scope user --architecture x64 --source winget --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -eq 0) { $python = Find-InstallerPython }
    }
}
if (-not $python) { throw 'Install CPython 3.10-3.13 x64, or set CONTROL_INSTALL_PYTHON to a compatible python.exe.' }
if (-not (Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue)) { Install-UserRuntime 'Git.MinGit' }
$node = Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$nodeOK = $false
if ($node) {
    $version = & $node.Source -p "process.versions.node+' '+process.arch"
    $nodeOK = $LASTEXITCODE -eq 0 -and $version -match '^(\d+\.\d+\.\d+) x64$' -and [version]$Matches[1] -ge [version]'24.9.0'
}
if (-not $nodeOK) {
    if ($env:CONTROL_INSTALL_NODE) {
        $nodeBin = Split-Path -Parent (Get-Item -LiteralPath $env:CONTROL_INSTALL_NODE).FullName
    } else {
        # Private portable distribution. Its checksum is pinned with the host release.
        $tag = 'v24.22.3'
        $name = "node-$tag-win-x64"
        $binRoot = Join-Path $env:LOCALAPPDATA 'ControlEngineering\runtime'
        $nodeBin = Join-Path $binRoot $name
        if (-not (Test-Path -LiteralPath (Join-Path $nodeBin 'node.exe'))) {
            if ('--offline' -in $installerArgs) { throw 'Offline install requires Node.js >=24.9 x64 on PATH or CONTROL_INSTALL_NODE.' }
            $stage = Join-Path $binRoot ('prepare-' + [guid]::NewGuid())
            [void][IO.Directory]::CreateDirectory($stage)
            $zip = Join-Path $stage 'node.zip'
            Invoke-WebRequest -UseBasicParsing -Uri "https://nodejs.org/dist/$tag/$name.zip" -OutFile $zip
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne 'e612af99f626ab415ea225af6bce5c971feb448cb5cae250bb1c3fa50c5f7d9f') { throw 'Private Node.js SHA-256 mismatch.' }
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::ExtractToDirectory($zip, $stage)
            try { [IO.Directory]::Move((Join-Path $stage $name), $nodeBin) }
            catch [IO.IOException] { if (-not [IO.File]::Exists((Join-Path $nodeBin 'node.exe'))) { throw } }
            Remove-Item -LiteralPath $zip
            if (@(Get-ChildItem -LiteralPath $stage -Force).Count -eq 0) { [IO.Directory]::Delete($stage) }
        }
    }
    $env:PATH = $nodeBin + ';' + $env:PATH
}
& $python -I -B -X utf8 (Join-Path $PSScriptRoot 'manage.py') @installerArgs
exit $LASTEXITCODE
