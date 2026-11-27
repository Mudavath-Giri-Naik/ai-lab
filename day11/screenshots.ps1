<#
.SYNOPSIS
  Show the actual measured Day 11 results for one of the five report screenshots.

.EXAMPLE
  powershell -File day11\screenshots.ps1 -Number 4
  powershell -File day11\screenshots.ps1 4 -Smoke      # the 5-ticket verification run

  1  Models and the two-model / temperature comparison
  2  Invoice extraction (Pydantic), exchange-rate function call, 20-ticket validation
  3  Zero-shot vs few-shot prompts on five inputs
  4  Traditional ML vs zero-shot / few-shot LLM on the same held-out tickets
  5  Token usage, estimated cost, latency and API errors (from api_calls.jsonl)

  Reads only saved files. Nothing is estimated or defaulted: a missing value is shown as n/a.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateRange(1, 5)]
    [int]$Number,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$dir = if ($Smoke) { Join-Path $PSScriptRoot 'outputs\smoke' } else { Join-Path $PSScriptRoot 'outputs' }
$runHint = 'uv run python day11/day11.py live --authorize' + $(if ($Smoke) { ' --smoke' } else { '' })

function Stop-WithError([string]$Message) {
    Write-Host ''
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Read-Saved([string]$Name, [string]$Hint) {
    $path = Join-Path $dir $Name
    if (-not (Test-Path -LiteralPath $path)) {
        Stop-WithError "Missing file: $path`n       Create it with: $Hint"
    }
    try {
        return Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        Stop-WithError "Cannot parse $path ($($_.Exception.Message))"
    }
}

function Has($obj, [string]$Name) {
    return ($null -ne $obj) -and ($obj.PSObject.Properties.Name -contains $Name) -and ($null -ne $obj.$Name)
}

function Num($v, [string]$Fmt = 'N0') {
    if ($null -eq $v -or "$v" -eq '') { return 'n/a' }
    return ([double]$v).ToString($Fmt, $inv)
}
function Pct($v) { if ($null -eq $v) { return 'n/a' } return (([double]$v) * 100).ToString('0.00', $inv) + '%' }
function Usd($v, [int]$Digits = 6) { if ($null -eq $v) { return 'n/a' } return '$' + ([double]$v).ToString('0.' + ('0' * $Digits), $inv) }

# Same linear-interpolation percentile as numpy.percentile.
function Percentile([double[]]$Values, [double]$P) {
    if ($Values.Count -eq 0) { return $null }
    $s = $Values | Sort-Object
    $rank = ($P / 100.0) * ($s.Count - 1)
    $lo = [math]::Floor($rank); $hi = [math]::Ceiling($rank)
    return $s[$lo] + ($s[$hi] - $s[$lo]) * ($rank - $lo)
}

function Title([string]$Text) {
    Write-Host ''
    Write-Host ('=' * 78) -ForegroundColor Cyan
    Write-Host " $Text" -ForegroundColor Cyan
    if ($Smoke) { Write-Host ' [SMOKE RUN: 5 tickets, not the full experiment]' -ForegroundColor Yellow }
    Write-Host ('=' * 78) -ForegroundColor Cyan
}

function Status-Line($live, [string]$Activity) {
    if (-not (Has $live 'activity_status') -or -not (Has $live.activity_status $Activity)) {
        Write-Host "Activity '$Activity' has not been run yet." -ForegroundColor Yellow
        return $false
    }
    $st = $live.activity_status.$Activity
    if ($st.state -eq 'complete') {
        Write-Host "Status: complete ($($st.at))" -ForegroundColor Green
        return $true
    }
    Write-Host "Status: FAILED - HTTP $($st.http_status) model=$($st.model): $($st.error)" -ForegroundColor Red
    return $false
}

function Short([string]$Text, [int]$Max = 100) {
    $t = (($Text -replace '\s+', ' ')).Trim()
    if ($t.Length -gt $Max) { return $t.Substring(0, $Max - 3) + '...' }
    return $t
}

switch ($Number) {
    1 {
        Title 'SCREENSHOT 1 - Gemini models and two-model temperature comparison'
        $selPath = Join-Path $PSScriptRoot 'outputs\model_selection.json'
        if (-not (Test-Path -LiteralPath $selPath)) { Stop-WithError "Missing file: $selPath`n       Create it with: uv run python day11/day11.py models" }
        $selection = Get-Content -LiteralPath $selPath -Raw -Encoding UTF8 | ConvertFrom-Json
        Write-Host ("Checked at {0}; models.list returned {1} models that support generateContent." -f $selection.checked_at, @($selection.generateContent_models).Count)
        Write-Host ''
        Write-Host 'Verification probes (minimal real requests):'
        $selection.probes | ForEach-Object {
            $res = if ($null -eq $_.ok) { 'not probed' } elseif ($_.ok) { 'OK' } else { "FAILED (HTTP $($_.http_status))" }
            [pscustomobject]@{ Model = $_.model; Listed = $_.listed; Result = $res; 'Latency ms' = (Num $_.latency_ms) }
        } | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        Write-Host ("Selected: primary = {0}   second = {1}" -f $selection.selected.primary, $selection.selected.second) -ForegroundColor Green
        $failed = @($selection.probes | Where-Object { $_.ok -eq $false })
        foreach ($f in $failed) { Write-Host ("  not usable: {0} -> HTTP {1}: {2}" -f $f.model, $f.http_status, (Short $f.reason 150)) -ForegroundColor Yellow }

        $live = Read-Saved 'live_activities.json' $runHint
        Write-Host ''
        Write-Host 'Temperature comparison (same prompt, actual responses):'
        if (-not (Status-Line $live 'temperature') -or -not (Has $live 'temperature_comparison')) { break }
        $live.temperature_comparison | ForEach-Object {
            [pscustomobject]@{
                Model = $_.model; Temp = $_.temperature; In = (Num $_.input_tokens); Out = (Num $_.output_tokens)
                Think = (Num $_.reasoning_tokens); 'Latency ms' = (Num $_.latency_ms); 'Cost USD' = (Usd $_.cost_usd)
            }
        } | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        foreach ($t in $live.temperature_comparison) {
            Write-Host ("[{0} | temperature {1}]" -f $t.model, $t.temperature) -ForegroundColor Cyan
            Write-Host ("  " + (Short $t.text 400))
        }
    }
    2 {
        Title 'SCREENSHOT 2 - Pydantic invoice, function calling, structured-output validation'
        $live = Read-Saved 'live_activities.json' $runHint

        Write-Host 'Invoice extraction (input: "Invoice INV-101, total 125.50 USD."):' -ForegroundColor Cyan
        if ((Status-Line $live 'invoice') -and (Has $live 'invoice')) {
            $i = $live.invoice
            if ($i.valid) {
                Write-Host ("  Pydantic validation: PASSED   invoice_id={0}  currency={1}  total={2}" -f $i.extracted.invoice_id, $i.extracted.currency, (Num $i.extracted.total '0.00'))
            } else {
                Write-Host '  Pydantic validation: FAILED (no valid output after the bounded retry)' -ForegroundColor Red
                Write-Host ("  Raw model output: " + (Short $i.raw 200))
            }
            Write-Host ("  API calls: {0}   latency: {1} ms   cost: {2}" -f $i.calls, (Num $i.latency_ms), (Usd $i.cost_usd))
        }

        Write-Host ''
        Write-Host 'Exchange-rate function calling:' -ForegroundColor Cyan
        if ((Status-Line $live 'tool') -and (Has $live 'tool')) {
            $t = $live.tool
            Write-Host ("  Model requested : get_exchange_rate(currency='{0}')" -f $t.arguments.currency)
            Write-Host ("  Function result : {0} units per USD   [{1}]" -f $t.tool_result.units_per_USD, $t.tool_result.source)
            Write-Host ("  Final answer    : " + (Short $t.final_text 300))
            $ask = if ($t.asked_for_inr) { 'yes (INR, as the question required)' } else { "NO - the model asked for $($t.arguments.currency), not INR" }
            Write-Host ("  Correct currency requested: {0}" -f $ask)
            Write-Host ("  Latency (2 calls): {0} ms   cost: {1}" -f (Num $t.latency_ms), (Usd $t.cost_usd))
        }

        Write-Host ''
        Write-Host 'Structured output validation on 20 held-out tickets:' -ForegroundColor Cyan
        if ((Status-Line $live 'validation') -and (Has $live 'validation20')) {
            $v = @($live.validation20)
            $valid = @($v | Where-Object { $_.valid }).Count
            $colour = if (($valid / $v.Count) -ge 0.95) { 'Green' } else { 'Red' }
            Write-Host ("  Valid: {0}/{1} ({2})   target: at least 95%" -f $valid, $v.Count, (Pct ($valid / $v.Count))) -ForegroundColor $colour
            $v | Select-Object -First 20 | ForEach-Object {
                [pscustomobject]@{
                    Ticket = $_.ticket_id; Valid = $_.valid
                    Priority = $(if ($_.prediction) { $_.prediction.priority } else { 'INVALID' })
                    Reason = $(if ($_.prediction) { Short $_.prediction.reason 55 } else { '-' })
                }
            } | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        }
    }
    3 {
        Title 'SCREENSHOT 3 - Zero-shot vs few-shot prompts on five inputs'
        $live = Read-Saved 'live_activities.json' $runHint
        if (-not (Status-Line $live 'prompts') -or -not (Has $live 'prompt_tests')) { break }
        $tests = @($live.prompt_tests)
        $rows = foreach ($id in ($tests | Select-Object -ExpandProperty ticket_id -Unique)) {
            $z = $tests | Where-Object { $_.ticket_id -eq $id -and $_.variant -eq 'zero-shot' } | Select-Object -First 1
            $f = $tests | Where-Object { $_.ticket_id -eq $id -and $_.variant -eq 'few-shot' } | Select-Object -First 1
            $zp = if ($z -and $z.output) { $z.output.priority } else { 'INVALID' }
            $fp = if ($f -and $f.output) { $f.output.priority } else { 'INVALID' }
            [pscustomobject]@{
                Ticket = $id; Actual = $z.actual; 'Zero-shot' = $zp; 'Zero OK' = ($zp -eq $z.actual)
                'Few-shot' = $fp; 'Few OK' = ($fp -eq $z.actual)
            }
        }
        $rows | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        $zc = @($rows | Where-Object { $_.'Zero OK' }).Count
        $fc = @($rows | Where-Object { $_.'Few OK' }).Count
        Write-Host ("Correct out of {0}:  zero-shot {1}   few-shot {2}" -f @($rows).Count, $zc, $fc) -ForegroundColor Green
        Write-Host 'Five tickets are a demonstration, not a statistically meaningful comparison; see screenshot 4.' -ForegroundColor Yellow
        Write-Host ''
        foreach ($t in $tests | Select-Object -First 4) {
            if ($t.output) { Write-Host ("  {0} {1,-9}: {2} - {3}" -f $t.ticket_id, $t.variant, $t.output.priority, (Short $t.output.reason 80)) }
        }
    }
    4 {
        Title 'SCREENSHOT 4 - Traditional ML vs zero-shot and few-shot LLM (same held-out tickets)'
        $cmp = Read-Saved 'comparison.json' $runHint
        $count = $cmp.test_count
        $scope = if ($cmp.full_test_set) { "FULL held-out set: $count tickets" } else { "PARTIAL: only $count tickets (not the full held-out set)" }
        Write-Host $scope -ForegroundColor $(if ($cmp.full_test_set) { 'Green' } else { 'Yellow' })
        Write-Host ("Run status: {0}   classifier model: {1}   temperature: {2}   split: {3}" -f $cmp.status, $cmp.classifier_model, $cmp.temperature, $cmp.split_source)
        if ($cmp.status -ne 'complete') {
            Write-Host 'Comparison is not finished - only completed runs are listed. Re-run the live command to resume.' -ForegroundColor Yellow
        }
        $rows = @()
        $b = $cmp.baseline
        $rows += [pscustomobject]@{
            Method = 'TF-IDF + LogReg'; Run = '-'; Accuracy = (Pct $b.accuracy); 'Macro F1' = (Num $b.macro_f1 '0.0000')
            'Crit recall' = (Pct $b.critical_recall); 'p95 ms' = (Num $b.p95_ms '0.0'); 'Cost/1k USD' = (Usd 0 4); Coverage = (Pct $b.coverage)
        }
        foreach ($r in $cmp.llm_runs) {
            $rows += [pscustomobject]@{
                Method = $r.method; Run = $r.repeat; Accuracy = (Pct $r.accuracy); 'Macro F1' = (Num $r.macro_f1 '0.0000')
                'Crit recall' = (Pct $r.critical_recall); 'p95 ms' = (Num $r.p95_ms '0'); 'Cost/1k USD' = (Usd $r.api_cost_per_1000_usd 4); Coverage = (Pct $r.coverage)
            }
        }
        $rows | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        if (@($cmp.llm_runs).Count -eq 0) { Write-Host 'No completed LLM run yet - nothing to compare.' -ForegroundColor Yellow }
        Write-Host 'Mean across repeats:' -ForegroundColor Cyan
        foreach ($name in 'zero-shot', 'few-shot') {
            if (Has $cmp.llm_summary $name) {
                $s = $cmp.llm_summary.$name
                Write-Host ("  {0,-9} runs={1}  accuracy {2}  macro-F1 {3}  p95 {4} ms  total cost {5}" -f $name, $s.runs, (Pct $s.mean_accuracy), (Num $s.mean_macro_f1 '0.0000'), (Num $s.mean_p95_ms '0'), (Usd $s.total_cost_usd 4))
            }
        }
        foreach ($inc in @($cmp.incomplete_runs)) {
            if ($inc) { Write-Host ("  INCOMPLETE {0}: scored {1}/{2}, {3} ticket(s) missing" -f $inc.run_id, $inc.scored, $inc.total, $inc.missing) -ForegroundColor Yellow }
        }
        if ($count -lt 20) { Write-Host "Caution: with only $count tickets, F1 and p95 are indicative only." -ForegroundColor Yellow }
        if (Has $cmp.baseline 'scope') { Write-Host ('Baseline row scored on: ' + $cmp.baseline.scope) -ForegroundColor DarkGray }
        Write-Host ''
        Write-Host 'Notes: invalid LLM outputs count as wrong; LLM cost is an estimate from token usage and published rates.' -ForegroundColor DarkGray
    }
    5 {
        Title 'SCREENSHOT 5 - Token usage, estimated cost, latency and API errors'
        $path = Join-Path $dir 'api_calls.jsonl'
        if (-not (Test-Path -LiteralPath $path)) { Stop-WithError "Missing file: $path`n       Create it with: $runHint" }
        $calls = @(Get-Content -LiteralPath $path -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
        if ($calls.Count -eq 0) { Stop-WithError "$path contains no API calls yet." }
        $okCalls = @($calls | Where-Object { $_.ok })
        $bad = @($calls | Where-Object { -not $_.ok })
        Write-Host ("HTTP attempts logged: {0}   successful: {1}   failed: {2}   (retries are separate attempts)" -f $calls.Count, $okCalls.Count, $bad.Count)
        Write-Host ''
        $rates = $null
        $livePath = Join-Path $dir 'live_activities.json'
        if (Test-Path -LiteralPath $livePath) { $rates = (Get-Content -LiteralPath $livePath -Raw -Encoding UTF8 | ConvertFrom-Json).meta.rates_usd_per_million }
        Write-Host 'Per model (successful calls):' -ForegroundColor Cyan
        $okCalls | Group-Object model | ForEach-Object {
            $g = @($_.Group)
            $lat = [double[]]@($g | ForEach-Object { $_.latency_ms })
            $p95 = if ($g.Count -ge 20) { Num (Percentile $lat 95) '0' } else { "n/a (n=$($g.Count) < 20)" }
            [pscustomobject]@{
                Model = $_.Name; Calls = $g.Count
                'Input tok' = (Num (($g | Measure-Object input_tokens -Sum).Sum))
                'Output tok' = (Num (($g | Measure-Object output_tokens -Sum).Sum))
                'Thinking tok' = (Num (($g | Measure-Object reasoning_tokens -Sum).Sum))
                'Mean ms' = (Num (($lat | Measure-Object -Average).Average) '0'); 'p95 ms' = $p95
                'Est. cost' = (Usd (($g | Measure-Object cost_usd -Sum).Sum) 5)
            }
        } | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        $total = ($okCalls | Measure-Object cost_usd -Sum).Sum
        Write-Host ("Total estimated cost: {0}  (token usage x published paid-tier rates; not an invoice)" -f (Usd $total 5)) -ForegroundColor Green
        if ($null -ne $rates) { Write-Host ("Rates USD per 1M tokens (input/output): " + (($rates.PSObject.Properties | ForEach-Object { "$($_.Name) $($_.Value[0])/$($_.Value[1])" }) -join '; ')) -ForegroundColor DarkGray }
        Write-Host ''
        Write-Host 'By activity tag (successful calls):' -ForegroundColor Cyan
        $okCalls | Group-Object { ($_.tag -replace '-\d+$', '') } | ForEach-Object {
            $g = @($_.Group)
            [pscustomobject]@{ Tag = $_.Name; Calls = $g.Count; 'Input tok' = (Num (($g | Measure-Object input_tokens -Sum).Sum)); 'Output tok' = (Num (($g | Measure-Object output_tokens -Sum).Sum)); 'Est. cost' = (Usd (($g | Measure-Object cost_usd -Sum).Sum) 5) }
        } | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        Write-Host 'Failed attempts (status, model, sanitized reason):' -ForegroundColor Cyan
        if ($bad.Count -eq 0) { Write-Host '  none' -ForegroundColor Green }
        else {
            $bad | Group-Object { "HTTP $($_.http_status) | $($_.model) | $(Short $_.reason 90)" } | ForEach-Object {
                Write-Host ("  {0,3}x  {1}" -f $_.Count, $_.Name) -ForegroundColor Yellow
            }
        }
    }
}
