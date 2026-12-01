param([Parameter(Mandatory=$true)][string]$Workspace, [switch]$Prepare, [switch]$PrepareForSession)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows-paths.ps1')
$project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$path = Get-ControlLocalWorkspacePath $Workspace
$python = Join-Path $project '.venv\Scripts\python.exe'
$probe = Join-Path $project 'src\control_harness\workspace_probe.py'

function Read-WorkspaceSecurity([string]$Directory) {
    $json = & $python -I -S -B $probe --inspect --windows-acl -- $Directory
    if (-not $json) { throw 'Workspace diagnosis did not return a result. Check the project Python environment.' }
    return ($json | ConvertFrom-Json)
}

if (-not ($Prepare -or $PrepareForSession)) {
    $state = Read-WorkspaceSecurity $path
    $state | ConvertTo-Json -Depth 6
    if (-not $state.ok) { throw ('Workspace preflight failed: ' + ($state.error | ConvertTo-Json -Compress -Depth 4)) }
    return
}

# Lock the entire existing path against replacement
# while checking for reparse points and adjusting the leaf security descriptor.
$workspaceParent = Join-Path $project 'workspaces'
$localPaths = Join-Path $project 'delivery\local-paths.json'
if ([IO.File]::Exists($localPaths)) {
    $local = Get-Content -Encoding UTF8 -Raw -LiteralPath $localPaths | ConvertFrom-Json
    $workspaceParent = Get-ControlLocalWorkspacePath $local.workspaceRoot
    if ($workspaceParent -eq [IO.Path]::GetPathRoot($workspaceParent)) {
        throw 'Invalid workspaceRoot in delivery/local-paths.json.'
    }
}
$prefixes = @($workspaceParent)
if (-not $PrepareForSession) { $prefixes += Join-Path $project 'test-output' }
if (-not ($prefixes | Where-Object { $path.StartsWith(($_ + '\'), [StringComparison]::OrdinalIgnoreCase) })) {
    throw "Choose a dedicated child of the managed workspace directory ($workspaceParent). Explicit test preparation also accepts a child of this version's test-output."
}
if (-not ('ControlWorkspaceDirectoryPin' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class ControlWorkspaceDirectoryPin {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern SafeFileHandle CreateFileW(string path, uint access, uint share,
        IntPtr security, uint disposition, uint flags, IntPtr template);
    public static SafeFileHandle Pin(string path) {
        var handle = CreateFileW(path, 0x80, 3, IntPtr.Zero, 3, 0x02200000, IntPtr.Zero);
        if (handle.IsInvalid) throw new Win32Exception(Marshal.GetLastWin32Error());
        return handle;
    }
}
'@
}
$parts = [Collections.Generic.Stack[string]]::new()
$entry = [IO.DirectoryInfo]::new($path)
while ($null -ne $entry) { $parts.Push($entry.FullName); $entry = $entry.Parent }
$pins = [Collections.Generic.Stack[IDisposable]]::new()
try {
    foreach ($entryPath in $parts) {
        if (-not [IO.Directory]::Exists($entryPath)) {
            # Each parent has been pinned and checked; only new work directories
            # get created here. We never change an ancestor's ACL.
            if ($PrepareForSession) { throw 'The selected Session workspace no longer exists.' }
            [void][IO.Directory]::CreateDirectory($entryPath)
        }
        $pins.Push([ControlWorkspaceDirectoryPin]::Pin($entryPath))
        if (([IO.File]::GetAttributes($entryPath) -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Preparation refused a reparse point: $entryPath"
        }
    }
    $before = Read-WorkspaceSecurity $path
    if (-not $before.owner_is_current_user -or $before.filesystem -ne 'NTFS') {
        throw 'Preparation requires a local NTFS workspace owned by the current user.'
    }
    $added = @()
    if (-not $before.ok) {
        foreach ($right in @('WRITE_DAC', 'WRITE_OWNER')) {
            if (-not $before.effective_rights.$right) {
                if ($before.right_errors.$right -ne 5) { throw "OS error checking $right. No ACL change attempted." }
                $added += $right
            }
        }
        if (-not $added.Count) { throw 'The preflight failure cannot be repaired with a leaf ACE.' }
        if ($PrepareForSession -and ($added.Count -ne 1 -or $added[0] -ne 'WRITE_OWNER' -or -not $before.effective_rights.WRITE_DAC)) {
            throw 'Automatic preparation requires effective WRITE_DAC and only a missing WRITE_OWNER.'
        }
        $mask = 0
        if ('WRITE_DAC' -in $added) { $mask = $mask -bor 0x40000 }
        if ('WRITE_OWNER' -in $added) { $mask = $mask -bor 0x80000 }
        $leaf = [IO.DirectoryInfo]::new($path)
        $sections = [Security.AccessControl.AccessControlSections]'Access, Owner'
        if ($PSVersionTable.PSEdition -eq 'Core') { $acl = [IO.FileSystemAclExtensions]::GetAccessControl($leaf, $sections) }
        else { $acl = $leaf.GetAccessControl($sections) }
        $user = [Security.Principal.WindowsIdentity]::GetCurrent().User
        if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $user.Value) { throw 'Workspace owner changed.' }
        # Adding an explicit allow must not override an inherited denial. Include
        # deny-only token groups and the special OWNER RIGHTS principal.
        $principals = @($user.Value, 'S-1-3-4') + @([Security.Principal.WindowsIdentity]::GetCurrent().Groups | ForEach-Object { $_.Value })
        $denial = $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]) | Where-Object {
            $_.AccessControlType -eq 'Deny' -and $principals -contains $_.IdentityReference.Value -and
            -not ($_.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -and
            (([int64]$_.FileSystemRights -band ($mask -bor 0x10000000)) -ne 0)
        }
        if ($denial) {
            if ($PrepareForSession) {
                [ordered]@{prepared=$false; workspace=$path; reason='applicable_deny_ace'; added_leaf_rights=@()} | ConvertTo-Json -Compress
                return
            }
            throw 'Workspace ACL denies the requested right to this account. Preserve the denial and select another workspace.'
        }
        $rule = [Security.AccessControl.FileSystemAccessRule]::new($user,
            [Security.AccessControl.FileSystemRights]$mask, 'None', 'None', 'Allow')
        $acl.AddAccessRule($rule)
        if ($PSVersionTable.PSEdition -eq 'Core') { [IO.FileSystemAclExtensions]::SetAccessControl($leaf, $acl) }
        else { $leaf.SetAccessControl($acl) }
    }
    $after = Read-WorkspaceSecurity $path
    [ordered]@{prepared=$after.ok; workspace=$path; added_leaf_rights=$added; before=$before; after=$after} | ConvertTo-Json -Depth 8
    if (-not $after.ok) { throw 'Leaf preparation did not satisfy the effective-rights check.' }
} finally {
    while ($pins.Count) { $pins.Pop().Dispose() }
}
