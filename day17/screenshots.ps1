param([ValidateRange(1,5)][int]$Number)
$ErrorActionPreference='Stop'
$dir=Join-Path $PSScriptRoot 'outputs'
$script=Join-Path $PSScriptRoot 'evidence.py'
switch ($Number) {
  1 { uv run python $script live-traces; if ($LASTEXITCODE -ne 0) {throw 'Live trace evidence missing or invalid'}; Write-Host 'Also capture the real Langfuse trace UI.' }
  2 { uv run python $script live-cache; if ($LASTEXITCODE -ne 0) {throw 'Cache evidence missing or invalid'} }
  3 { uv run python $script live-mcp; if ($LASTEXITCODE -ne 0) {throw 'MCP or routing evidence missing or invalid'} }
  4 { Start-Process 'https://github.com/Mudavath-Giri-Naik/ai-lab/actions'; Write-Host 'Open the completed Day 17 evaluation gates run and capture its actual status.' }
  5 { $p=Join-Path $dir 'live_dashboard.html'; if (!(Test-Path $p)) {throw 'Live dashboard not generated'}; Invoke-Item $p }
}
