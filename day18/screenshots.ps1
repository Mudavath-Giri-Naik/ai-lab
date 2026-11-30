param([Parameter(Mandatory=$true)][ValidateSet(1,2,3,4)][int]$Number)
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot 'outputs'
function Show-File($name) {
  $p = Join-Path $dir $name
  if (!(Test-Path $p)) { throw "Missing evidence: $p. Complete the associated verification first." }
  Get-Content $p
}
switch ($Number) {
  1 { Show-File 'smoke.txt' }
  2 { Show-File 'docker_smoke.txt' }
  3 { Show-File 'chaos.txt' }
  4 { Show-File 'tests.txt'; Show-File 'eval.txt' | Select-Object -Last 8 }
}
