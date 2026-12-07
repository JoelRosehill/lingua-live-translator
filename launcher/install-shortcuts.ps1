# Create Desktop and Start Menu shortcuts for Lingua.
$Root = Split-Path -Parent $PSScriptRoot
$Wscript = Join-Path $env:WINDIR "System32\wscript.exe"
$Vbs = Join-Path $PSScriptRoot "Lingua.vbs"
$Icon = Join-Path $PSScriptRoot "Lingua.ico"
$Backend = Join-Path $Root "backend"

$shell = New-Object -ComObject WScript.Shell

$targets = @(
    (Join-Path $env:USERPROFILE "Desktop\Lingua.lnk"),
    (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Lingua.lnk")
)

foreach ($target in $targets) {
    $shortcut = $shell.CreateShortcut($target)
    $shortcut.TargetPath = $Wscript
    $shortcut.Arguments = '"' + $Vbs + '"'
    $shortcut.WorkingDirectory = $Backend
    $shortcut.IconLocation = $Icon + ",0"
    $shortcut.Description = "Lingua live interpreter"
    $shortcut.Save()
    Write-Host "Wrote $target"
}
