param([ValidateSet(1,2,3)][int]$Number=1)
$root = Join-Path $PSScriptRoot 'outputs'
if ($Number -eq 1) {
  $path = Join-Path $root 'judge_live.json'
  if (!(Test-Path $path)) { throw 'Live judge results not found. Run judge_live.py first.' }
  $labels = @{}; (Get-Content (Join-Path $PSScriptRoot 'datasets\judge20_labels.json') -Raw | ConvertFrom-Json) | ForEach-Object { $labels[$_.id] = $_.label }
  $r = (Get-Content $path -Raw | ConvertFrom-Json) | ForEach-Object { $_ | Add-Member reference $labels[$_.id] -PassThru | Add-Member agreement ($_.verdict -eq $labels[$_.id]) -PassThru }
  $r | Format-Table id,reference,verdict,agreement,reason -AutoSize
  $first = @($r | Where-Object { [int]$_.id.Substring(1) -le 10 })
  'First ten agreement: {0}/{1}' -f @($first | Where-Object {$_.agreement}).Count,$first.Count
  'Full calibration agreement: {0}/{1}' -f @($r | Where-Object {$_.agreement}).Count,@($r).Count
  'Expected full set: 20. Human reference review required (see datasets\human_confirmation.json).'
} elseif ($Number -eq 2) {
  Write-Output 'Open the actual GitHub Actions run in the browser to capture hosted CI evidence.'
  Get-Content (Join-Path $root 'tests.txt')
  Get-Content (Join-Path $root 'summary.json')
} else {
  Write-Output 'Capture the actual shared QA pairing artifact, severity, fix and independent retest.'
}
