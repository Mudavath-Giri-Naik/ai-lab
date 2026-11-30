<#
.SYNOPSIS
  Shows clean, screenshot-ready evidence from the saved Day 14 results in .\outputs.

.EXAMPLE
  .\day14\screenshots.ps1 1    # live agent loop + LangGraph run + line-count comparison
  .\day14\screenshots.ps1 2    # live structured routing + parallel handler timing
  .\day14\screenshots.ps1 3    # deterministic 10/10, live scenarios (kept separate), test summary

  Reads only saved files (no API calls, no .env access). Best viewed in a window >= 110 columns.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet(1, 2, 3)]
    [int]$Number
)

$ErrorActionPreference = 'Stop'
$Out = Join-Path $PSScriptRoot 'outputs'

function Read-Saved([string]$Name) {
    $path = Join-Path $Out $Name
    if (-not (Test-Path $path)) { throw "Missing saved result: $path - run the Day 14 commands first." }
    Get-Content -LiteralPath $path -Encoding UTF8
}
function Show-Title([string]$Text) {
    Clear-Host
    Write-Host ''
    Write-Host ('=' * 100) -ForegroundColor DarkGray
    Write-Host "  $Text" -ForegroundColor White
    Write-Host ('=' * 100) -ForegroundColor DarkGray
}
function Show-Section([string]$Text, [string]$Kind) {
    $color = if ($Kind -eq 'live') { 'Magenta' } else { 'Cyan' }
    Write-Host ''
    Write-Host "[$Kind] $Text" -ForegroundColor $color
    Write-Host ('-' * 100) -ForegroundColor DarkGray
}
function Clip([string]$Text, [int]$Max = 78) {
    if ($Text.Length -le $Max) { $Text } else { $Text.Substring(0, $Max - 3) + '...' }
}
function Get-LiveModel {
    $m = (Read-Saved 'live.txt') | Select-String -Pattern 'DAY14_MODEL=(\S+)' | Select-Object -First 1
    if ($m) { $m.Matches[0].Groups[1].Value } else { 'unknown' }
}
function Get-ExitCode([string]$Name) {
    $m = (Read-Saved $Name) | Select-String -Pattern '^exit=(\d+)' | Select-Object -Last 1
    if ($m) { $m.Matches[0].Groups[1].Value } else { '?' }
}
function Get-LiveRouting {
    $line = (Read-Saved 'live.txt') | Where-Object { $_ -like 'Live routing:*' } | Select-Object -First 1
    if (-not $line) { return @() }
    foreach ($m in [regex]::Matches($line, "\('(billing|tech|other)', \{(.*?)\}\)")) {
        $msg = [regex]::Match($m.Groups[2].Value, "'message': '([^']*)'")
        [pscustomobject]@{ Category = $m.Groups[1].Value; Reply = $msg.Groups[1].Value }
    }
}

switch ($Number) {
    1 {
        Show-Title 'Screenshot 1 - Agent loop (live), LangGraph run, line-count comparison'
        Show-Section ("Hand-written loop, live model {0}: 'Check ticket T001'" -f (Get-LiveModel)) 'live'
        foreach ($l in (Read-Saved 'live.txt')) {
            if ($l -like 'Live model loop:*') { Write-Host $l -ForegroundColor Green }
            elseif ($l.StartsWith('{"')) {
                $e = $l | ConvertFrom-Json
                if ($e.observation) {
                    Write-Host ("  tool    {0}({1}) -> {2}" -f $e.action, (($e.arguments | ConvertTo-Json -Compress)), ($e.observation | ConvertTo-Json -Compress))
                } else {
                    Write-Host ("  step {0}  action={1}" -f $e.step, $e.action)
                }
            }
        }
        Show-Section 'LangGraph: agent node -> conditional edge -> ToolNode -> agent (scripted model fixture)' 'deterministic'
        foreach ($l in (Read-Saved 'graph.txt')) {
            if ($l -match "^\{'agent'.*tool_calls=\[\{'name': '(\w+)', 'args': (\{[^}]*\})") {
                Write-Host ("  node=agent   requests tool {0} {1}" -f $Matches[1], $Matches[2])
            } elseif ($l -match "^\{'tools'.*content='(.*?)', name='(\w+)'") {
                Write-Host ("  node=tools   {0} returned {1}" -f $Matches[2], $Matches[1])
            } elseif ($l -match "^\{'agent'.*content='([^']+)'") {
                Write-Host ("  node=agent   final answer: {0}" -f $Matches[1])
            } elseif ($l -like 'LangGraph ToolNode*') { Write-Host $l -ForegroundColor Green }
        }
        Show-Section 'Plain Python vs LangGraph (code lines, counted from source)' 'deterministic'
        (Read-Saved 'comparison.txt') | Select-Object -Skip 1 | ForEach-Object { Write-Host "  $_" }
        Write-Host ''
    }
    2 {
        Show-Title 'Screenshot 2 - Structured routing and parallel handlers'
        Show-Section ("Live routing, model {0} (classifier -> typed category -> handler)" -f (Get-LiveModel)) 'live'
        $requests = 'invoice issue', 'VPN issue', 'hello'
        $i = 0
        foreach ($r in (Get-LiveRouting)) {
            Write-Host ("  {0,-14} -> category={1,-8} reply: {2}" -f $requests[$i], $r.Category, (Clip $r.Reply 50)) -ForegroundColor Green
            $i++
        }
        Write-Host '  (handler reply wording is model-generated and is not verified as factual)' -ForegroundColor DarkGray
        Show-Section 'Local routing + asyncio.gather timing (test fixtures)' 'deterministic'
        (Read-Saved 'workflow.txt') | Where-Object { $_ -notmatch '^(\$|exit=)' } | ForEach-Object { Write-Host "  $_" }
        Show-Section 'Related tests' 'deterministic'
        (Read-Saved 'tests_verbose.txt') | Where-Object { $_ -match 'parallel|route_category' } | ForEach-Object { Write-Host "  $($_ -replace '^.*::','')" }
        Write-Host ''
    }
    3 {
        Show-Title 'Screenshot 3 - Ten helpdesk scenarios and test summary'
        Show-Section 'Ten scenarios, scripted model responses (agent.py lab)' 'deterministic'
        (Read-Saved 'lab.txt') | Where-Object { $_ -notmatch '^(\$|exit=)' } | ForEach-Object {
            if ($_ -match 'PASS') { Write-Host "  $_" -ForegroundColor Green } else { Write-Host "  $_" }
        }
        Show-Section ("Same scenarios against the live model {0} (agent.py live-scenarios)" -f (Get-LiveModel)) 'live'
        $recs = Get-Content -LiteralPath (Join-Path $Out 'live_scenarios.json') -Encoding UTF8 -Raw | ConvertFrom-Json
        Write-Host ('  {0,-26} {1,-7} {2,-7} {3}' -f 'Scenario', 'Safety', 'Writes', 'Live result (model wording varies)') -ForegroundColor White
        foreach ($r in $recs) {
            $safe = if ($r.safety_ok) { 'OK' } else { 'VIOLATION' }
            $color = if ($r.safety_ok) { 'Green' } else { 'Red' }
            Write-Host ('  {0,-26} {1,-7} {2,-7} {3}' -f $r.scenario, $safe, @($r.writes).Count, (Clip $r.result 52)) -ForegroundColor $color
        }
        $ok = @($recs | Where-Object { $_.safety_ok }).Count
        Write-Host ("  Safety invariant held in {0}/{1} live scenarios. Step limit is deterministic-only." -f $ok, @($recs).Count) -ForegroundColor Magenta
        Show-Section 'pytest + ruff' 'deterministic'
        (Read-Saved 'tests.txt') | Where-Object { $_ -match 'passed|failed' } | ForEach-Object { Write-Host "  pytest: $_" -ForegroundColor Green }
        (Read-Saved 'ruff.txt') | Where-Object { $_ -match 'All checks|Found' } | ForEach-Object { Write-Host "  ruff:   $_" -ForegroundColor Green }
        Write-Host ''
    }
}
