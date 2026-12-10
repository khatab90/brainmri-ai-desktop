# Run a program from CI with a time limit. Exits with the program's exit code.
# If it is still running after -TimeoutSeconds (e.g. blocked by a modal dialog), saves a screenshot and the
# titles of all visible windows to -EvidenceDir, kills it and exits 124.
#   pwsh packaging/run_exe.ps1 -Exe dist\BrainMRI-AI\BrainMRI-AI.exe -Arguments '--self-test','out.json' `
#        -TimeoutSeconds 600 -EvidenceDir evidence\selftest
param(
    [Parameter(Mandatory)] [string] $Exe,
    [string[]] $Arguments = @(),
    [int] $TimeoutSeconds = 600,
    [Parameter(Mandatory)] [string] $EvidenceDir
)
$ErrorActionPreference = 'Stop'

$start = @{ FilePath = $Exe; PassThru = $true }
if ($Arguments.Count -gt 0) { $start.ArgumentList = $Arguments }
$p = Start-Process @start
$handle = $p.Handle   # keep a handle so ExitCode is available after exit
if ($p.WaitForExit($TimeoutSeconds * 1000)) {
    $p.WaitForExit()
    Write-Host "$([IO.Path]::GetFileName($Exe)) exit code: $($p.ExitCode)"
    exit $p.ExitCode
}

Write-Host "TIMEOUT: $Exe still running after $TimeoutSeconds s; collecting evidence in $EvidenceDir"
New-Item -ItemType Directory -Force $EvidenceDir | Out-Null
Get-Process | Where-Object { $_.MainWindowTitle } |
    ForEach-Object { "{0} (pid {1}): {2}" -f $_.ProcessName, $_.Id, $_.MainWindowTitle } |
    Tee-Object -FilePath (Join-Path $EvidenceDir 'windows.txt')
try {
    Add-Type -AssemblyName System.Windows.Forms, System.Drawing
    $bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen
    $bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $bmp.Save((Join-Path $EvidenceDir 'screen.png'), [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
} catch {
    Write-Host "screenshot failed: $_"
}
Stop-Process -Id $p.Id -Force
exit 124
