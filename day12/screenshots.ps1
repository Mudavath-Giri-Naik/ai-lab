<#
.SYNOPSIS
  Show the actual saved Day 12 results for one of the three report screenshots.

.EXAMPLE
  powershell -File day12\screenshots.ps1 1
  powershell -File day12\screenshots.ps1 2
  powershell -File day12\screenshots.ps1 3

  1  Embedding dimension, similarity matrix, closest pair, refund/reimbursement similarity, cache results
  2  Chroma collection count, three metadata-filtered queries, a cited RAG answer, off-topic refusals
  3  All 15 evaluation results, correct and refusal counts, automated test results

  Reads only saved files in day12\outputs. Nothing is estimated or defaulted: a missing
  result is shown as NOT RUN, so run the live pipeline first:
    uv run python day12/rag.py live --authorize
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateRange(1, 3)]
    [int]$Number
)

$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot 'outputs'
$livePath = Join-Path $dir 'live_run.txt'
$smokePath = Join-Path $dir 'live_smoke_test.json'
$pytestPath = Join-Path $dir 'pytest_run.txt'
$refusal = "I don't know. The policy documents do not contain that information."

function Get-Lines([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return @() }
    return @(Get-Content -LiteralPath $Path -Encoding UTF8)
}

# Return the lines from the first line matching $Start up to (not including) the first line matching $End.
function Get-Section([string[]]$Lines, [string]$Start, [string]$End) {
    $i = [array]::FindIndex($Lines, [Predicate[string]]{ param($l) $l -like "*$Start*" })
    if ($i -lt 0) { return @() }
    $out = @()
    for ($j = $i; $j -lt $Lines.Count; $j++) {
        if ($j -gt $i -and $Lines[$j] -like "*$End*") { break }
        $out += $Lines[$j]
    }
    return $out
}

function Show-Line([string[]]$Lines, [string]$Prefix) {
    $hit = @($Lines | Where-Object { $_ -like "$Prefix*" })
    if ($hit.Count -eq 0) { Write-Host "  $Prefix NOT RUN" -ForegroundColor Yellow; return }
    foreach ($h in $hit) { Write-Host "  $h" }
}

function Get-Smoke {
    if (-not (Test-Path -LiteralPath $smokePath)) { return @() }
    return @(Get-Content -LiteralPath $smokePath -Raw -Encoding UTF8 | ConvertFrom-Json)
}

Write-Host ''
Write-Host "=== Day 12 screenshot $Number ===" -ForegroundColor Cyan

$live = Get-Lines $livePath
if ($live.Count -eq 0) { Write-Host "NOT RUN: $livePath is missing. Run the live pipeline first." -ForegroundColor Yellow }

switch ($Number) {
    1 {
        Write-Host 'Embedding dimension and similarity:' -ForegroundColor Green
        Show-Line $live '20 sentences embedded'
        Write-Host ''
        Write-Host 'Cosine similarity matrix (first 10 sentences):'
        $matrix = Get-Section $live '10-sentence cosine matrix' 'Closest pair'
        if ($matrix.Count -eq 0) { Write-Host '  NOT RUN' -ForegroundColor Yellow } else { $matrix | Select-Object -Skip 1 | ForEach-Object { Write-Host "  $_" } }
        Write-Host ''
        Write-Host 'Closest pair and refund/reimbursement:' -ForegroundColor Green
        Show-Line $live 'Closest pair'
        Show-Line $live 'Refund / reimbursement context similarity'
        Show-Line $live 'Standalone words similarity'
        Write-Host ''
        Write-Host 'Cache and batching:' -ForegroundColor Green
        Show-Line $live 'Embedding cache check'
    }
    2 {
        Write-Host 'Chroma collection:' -ForegroundColor Green
        Show-Line $live 'Markdown files'
        Write-Host ''
        Write-Host 'Metadata-filtered queries:' -ForegroundColor Green
        $filters = Get-Section $live '3 filtered queries' 'POLICY Q&A'
        if ($filters.Count -eq 0) { Write-Host '  NOT RUN' -ForegroundColor Yellow } else { $filters | Select-Object -Skip 1 | Where-Object { $_ -ne '' } | ForEach-Object { Write-Host "  $_" } }
        Write-Host ''
        $items = Get-Smoke
        Write-Host 'Cited RAG answer:' -ForegroundColor Green
        $cited = @($items | Where-Object { $_.correct -and $_.citations.Count -gt 0 } | Select-Object -First 1)
        if ($cited.Count -eq 0) { Write-Host '  NOT RUN' -ForegroundColor Yellow }
        else { Write-Host "  Q: $($cited[0].question)"; Write-Host "  A: $($cited[0].answer)"; Write-Host "  Sources: $($cited[0].citations -join ', ')" }
        Write-Host ''
        Write-Host 'Off-topic refusals:' -ForegroundColor Green
        $off = @($items | Where-Object { $_.citations.Count -eq 0 -and $_.answer -eq $refusal })
        if ($off.Count -eq 0) { Write-Host '  NOT RUN' -ForegroundColor Yellow }
        else { foreach ($o in $off) { Write-Host "  Q: $($o.question) -> refused, citations=none" } }
    }
    3 {
        $items = Get-Smoke
        Write-Host "Evaluation results ($($items.Count) of 15 run):" -ForegroundColor Green
        if ($items.Count -eq 0) { Write-Host '  NOT RUN: no saved live evaluation.' -ForegroundColor Yellow }
        $n = 0
        foreach ($x in $items) {
            $n++
            $status = if ($x.correct) { 'PASS' } else { 'FAIL' }
            $cites = if ($x.citations.Count -gt 0) { $x.citations -join ',' } else { 'none' }
            Write-Host ("  {0:00} {1} | {2} | citations={3}" -f $n, $status, $x.question, $cites)
        }
        for ($k = $n + 1; $k -le 15; $k++) { Write-Host ("  {0:00} NOT RUN" -f $k) -ForegroundColor Yellow }
        $correct = @($items | Where-Object { $_.correct }).Count
        $refusals = @($items | Where-Object { $_.answer -eq $refusal }).Count
        Write-Host ''
        Write-Host "Correct answers: $correct / 15 (target 11)"
        Write-Host "Refusals:        $refusals (unanswerable questions: 3)"
        Write-Host ''
        Write-Host 'Automated tests:' -ForegroundColor Green
        $t = Get-Lines $pytestPath
        if ($t.Count -eq 0) { Write-Host '  NOT RUN' -ForegroundColor Yellow }
        else { $t | Where-Object { $_ -match 'PASSED|FAILED|ERROR|passed|failed' } | ForEach-Object { Write-Host "  $_" } }
    }
}
Write-Host ''
