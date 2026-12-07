# Stop the Lingua server listening on port 8000.
$conn = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($conn) {
    Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
    Write-Host "Lingua stopped."
} else {
    Write-Host "Lingua is not running."
}

# Ollama keeps models in VRAM until told otherwise. Free them for games.
try {
    $loaded = (Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps" -TimeoutSec 3).models
    foreach ($m in $loaded) {
        $body = @{ model = $m.name; keep_alive = 0 } | ConvertTo-Json
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -Body $body -TimeoutSec 5 | Out-Null
        Write-Host "Unloaded $($m.name) from VRAM."
    }
} catch { }
