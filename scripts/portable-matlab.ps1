[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidateSet('Prepare','Verify','Start','Cache')][string]$Action,
    [string]$StateRoot, [string]$MatlabExecutable, [string]$OfflineCache, [switch]$Offline,
    [switch]$RequireOptimization, [string]$HarnessHome, [ValidateRange(1,65535)][int]$Port = 5288,
    [switch]$NoOpen, [string[]]$AdditionalPatch = @()
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'oneclick-matlab-components.ps1')
. (Join-Path $PSScriptRoot 'oneclick-session.ps1')
$project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if ($OfflineCache) { $OfflineCache = [IO.Path]::GetFullPath($OfflineCache) }
if ($Action -eq 'Cache') {
    if (-not $OfflineCache) { throw 'Pass -OfflineCache <wheelhouse-parent>\matlab for the three official assets.' }
    foreach ($asset in (Get-ControlOfficialMatlabAssets)) {
        $url = 'https://github.com/matlab/' + $asset.Repo + '/releases/download/' + $asset.Tag + '/' + $asset.Name
        Get-ControlMatlabAsset $OfflineCache $asset.Name $url $asset.Hash -Offline:$Offline
    }
    return
}
if (-not $StateRoot) { throw 'Pass -StateRoot for the private MATLAB components, sessions and receipts.' }
$StateRoot = Get-ControlLocalWorkspacePath $StateRoot
$receiptPath = Join-Path $StateRoot 'matlab-install.json'
if (-not $MatlabExecutable -and [IO.File]::Exists($receiptPath)) {
    $MatlabExecutable = (Get-Content -Raw -Encoding UTF8 -LiteralPath $receiptPath | ConvertFrom-Json).matlabExecutable
}
if ($MatlabExecutable -and [IO.Directory]::Exists($MatlabExecutable)) {
    $MatlabExecutable = Join-Path $MatlabExecutable 'bin\matlab.exe'
}
$matlab = Find-ControlMatlabExecutable $MatlabExecutable
$componentRoot = Join-Path $StateRoot 'components'
$paths = Resolve-ControlOfficialMatlabComponents $componentRoot -OfflineCache $OfflineCache -Offline:$Offline -CheckOnly:($Action -ne 'Prepare')
foreach ($asset in (Get-ControlOfficialMatlabAssets)) {
    if (-not $paths[$asset.Key]) { throw "Missing or invalid $($asset.Name) in $componentRoot. Run Prepare." }
}
$paths.MatlabExecutable = $matlab
if ($Action -eq 'Start') {
    if (-not $HarnessHome) { throw 'Pass the installed Harness profile with -HarnessHome.' }
    foreach ($key in @('MW_MCP_SERVER_MATLAB_SESSION_CONNECTION_DETAILS','MW_MCP_SERVER_MATLAB_ROOT',
        'MW_MCP_SERVER_INITIAL_WORKING_FOLDER','MW_MCP_SERVER_MATLAB_DISPLAY_MODE')) {
        if ([Environment]::GetEnvironmentVariable($key)) { throw "$key conflicts with the private MATLAB session." }
    }
    $sessionRoot = Join-Path $StateRoot 'sessions'
    $resource = Join-Path $StateRoot 'shared-resource'
    $appData = Get-ControlSessionAppData -ProjectRoot $project -SessionRoot $sessionRoot -ResourceDirectory $resource -Components $paths
    & (Join-Path $PSScriptRoot 'start-web.ps1') -Matlab -VerifyMatlab -HarnessHome $HarnessHome -Port $Port -NoOpen:$NoOpen `
        -MatlabMcpExecutable $paths.MatlabMcpExecutable -SimulinkToolkitRoot $paths.SimulinkToolkitRoot `
        -MatlabSessionAppData $appData -MatlabResourceDirectory $resource -AdditionalPatch $AdditionalPatch
    return
}

# Never reuse a running user's MATLAB for the install / health check.
$probe = Join-Path $StateRoot ('verify-' + [guid]::NewGuid().ToString('N'))
$node = (Get-Command node.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$launcher = $null
try {
    & (Join-Path $PSScriptRoot 'start-matlab-session.ps1') @paths -SessionDirectory $probe -VerificationSession | Out-Host
    $record = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $probe 'launch.json') | ConvertFrom-Json
    $launcher = Get-Process -Id $record.pid -ErrorAction Stop
    if ($launcher.Path -ne $matlab -or
        [Math]::Abs(($launcher.StartTime.ToUniversalTime() - ([datetimeoffset]$record.started_at_utc).UtcDateTime).TotalSeconds) -gt 15) {
        $launcher = $null
        throw 'Could not identify the disposable MATLAB launcher.'
    }
    $marker = Join-Path $probe 'appdata\control-harness-session.json'
    $elapsed = [Diagnostics.Stopwatch]::StartNew()
    while (-not [IO.File]::Exists($marker)) {
        if ($launcher.HasExited -or $elapsed.Elapsed.TotalSeconds -gt 180) {
            $log = Join-Path $probe 'matlab.log'
            $diagnostic = if ([IO.File]::Exists($log)) { (Get-Content -Encoding UTF8 -Tail 8 -LiteralPath $log) -join ' ' }
            throw "MATLAB startup or license checkout failed. Check MATLAB/Simulink activation. $diagnostic"
        }
        Start-Sleep -Milliseconds 350
    }
    $mode = if ($RequireOptimization) { 'yes' } else { 'no' }
    $output = & $node (Join-Path $PSScriptRoot 'verify-portable-matlab.mjs') $paths.MatlabMcpExecutable $paths.SimulinkToolkitRoot $probe $mode
    if ($LASTEXITCODE -ne 0) { throw 'MATLAB MCP / Simulink check failed. See the reported tool or license error.' }
    $summary = $output | ConvertFrom-Json
    if (-not $summary.privateSessionVerified) { throw 'MATLAB did not return the verified session receipt.' }
    if ($Action -eq 'Prepare') {
        $content = [ordered]@{schema=1;matlabExecutable=$matlab;verification=$summary} | ConvertTo-Json -Depth 5
        $temporary = Join-Path $StateRoot ('matlab-install-' + [guid]::NewGuid().ToString('N') + '.tmp')
        try {
            [IO.File]::WriteAllText($temporary,$content,[Text.UTF8Encoding]::new($false))
            if ([IO.File]::Exists($receiptPath)) {
                [IO.File]::Replace($temporary,$receiptPath,[System.Management.Automation.Language.NullString]::Value)
            } else { [IO.File]::Move($temporary,$receiptPath) }
        } finally { if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) } }
    }
    $output
} finally {
    if ($launcher) {
        [IO.File]::WriteAllText((Join-Path $probe 'finish'),'')
        if (-not $launcher.WaitForExit(15000)) {
            # This verified -wait process owns only this disposable probe tree.
            & "$env:SystemRoot\System32\taskkill.exe" /PID $launcher.Id /T /F | Out-Null
            if (-not $launcher.WaitForExit(10000)) { throw "Disposable MATLAB did not exit. Inspect PID $($launcher.Id)." }
        }
        $launcher.Dispose()
    }
    if ([IO.Directory]::Exists($probe) -and
        [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($probe)) -eq $StateRoot -and
        [IO.Path]::GetFileName($probe) -match '^verify-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath ('\\?\' + $probe) -Recurse -Force
    }
}
