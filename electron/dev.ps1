param(
  [int]$Port = 5173
)

$ErrorActionPreference = "SilentlyContinue"

# Fast process killing on local ports using netstat (much faster than Get-NetTCPConnection on Windows)
$ports = @($Port, 8000)
foreach ($p in $ports) {
  $pids = netstat -ano | Select-String "LISTENING" | Select-String ":$p\s+" | ForEach-Object {
    if ($_ -match '\s+(\d+)$') { $matches[1] }
  } | Select-Object -Unique
  
  foreach ($pid in $pids) {
    if ($pid -and $pid -ne 0) {
      Stop-Process -Id $pid -Force
    }
  }
}

$ErrorActionPreference = "Stop"

vite --host 127.0.0.1 --port $Port --strictPort


