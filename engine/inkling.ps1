#requires -Version 5.1
<#
  Inkling Engine: runs thinkingmachines/Inkling-2-Mini on a 4 GB GPU + 24 GB RAM laptop,
  alongside normal work (editor, browser, builds).

  Kernels come from llama.cpp (CUDA). This layer adds what a stock run lacks:
    * loop-aware expert placement: Inkling's middle layers (6-17) run 3x per token, so their
      experts go to the GPU first. Each GPU-resident looped layer removes 3 layer-evaluations
      of CPU memory traffic per token instead of 1.
    * a VRAM budget planner read from the model file itself (GGUF tensor table).
    * an auto-tuner that benchmarks real server configs for speed AND for CPU/RAM footprint,
      and keeps two modes: 'background' (default, leaves the machine usable) and 'max'.
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'setup', 'plan', 'tune', 'chat', 'serve', 'start', 'stop', 'status', 'test')]
    [string]$Command = 'help',

    [ValidateSet('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')]
    [string]$Effort = 'low',

    [ValidateSet('background', 'max')]
    [string]$Mode = 'background',

    [ValidateSet('q2', 'q3')]
    [string]$Quant = 'q2',

    [int]$Ctx = 16384,
    [int]$Budget = 4096,
    [int]$Port = 8080,
    [int]$Threads = 0,
    [int]$IdleUnload = 600,
    [switch]$Vision,
    [switch]$Naive
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root      = Split-Path -Parent $PSScriptRoot
$BinDir    = Join-Path $Root 'runtime\llama'
$ModelDir  = Join-Path $Root 'models'
$LogDir    = Join-Path $Root 'logs'
$TunedFile = Join-Path $Root "tuned-$Quant.json"
$PidFile   = Join-Path $Root 'server.pid'

# Official llama.cpp Windows CUDA build. It ships CPU backends for every x86 level and picks
# AVX2/FMA ('haswell') on this Ryzen at runtime. The conda-forge build was compiled without
# AVX2, which made the CPU-side experts ~7x slower (1.4 vs 10 tok/s), so it is not used.
# GitHub throttles each connection on this network, so the zip comes down over many ranges.
$Release = 'b13093'
$LlamaZipUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$Release/llama-$Release-bin-win-cuda-12.4-x64.zip"
$LlamaZipSize = 377014136
# CUDA 12 runtime DLLs (cudart, cuBLAS) from conda-forge instead of GitHub's 444 MB cudart zip.
$CudaSpec = @('cuda-cudart=12.9', 'libcublas=12.9')
$MicromambaUrl = 'https://conda.anaconda.org/conda-forge/win-64/micromamba-2.10.0-0.tar.bz2'
$Micromamba = Join-Path $Root 'runtime\micromamba\Library\bin\micromamba.exe'

# Unsloth dynamic quants in the mainline-llama.cpp tensor layout.
#   q2 (default): 8.5 GiB, ~6.5 GiB in RAM, leaves room for editor + builds. 91.6% same top token
#                 as the 8-bit reference.
#   q3:           12.7 GiB, ~10.5 GiB in RAM. 96.3% same top token. Use when not multitasking.
$Models = @{
    q2 = @{
        File   = 'Inkling-2-Mini-UD-Q2_K_XL.gguf'
        Url    = 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file'
        Size   = 9138716608
        Sha256 = 'b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1'
    }
    q3 = @{
        File   = 'Inkling-2-Mini-UD-Q3_K_XL.gguf'
        Url    = 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file'
        Size   = 13631779296
        Sha256 = 'e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639'
    }
}
$Model = $Models[$Quant]
$Mmproj = @{
    File = 'mmproj-F16.gguf'
    Url  = 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-F16.gguf'
}

# Model-card sampling: temperature 1.0, no truncation.
$Sampling = @('--temp', '1.0', '--top-p', '1.0', '--top-k', '0', '--min-p', '0.0')

$ModelPath  = Join-Path $ModelDir $Model.File
$MmprojPath = Join-Path $ModelDir $Mmproj.File

# --------------------------------------------------------------------------- helpers

function Write-Step([string]$msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-Note([string]$msg) { Write-Host "    $msg" -ForegroundColor DarkGray }
function Format-GiB([double]$bytes) { '{0:N2} GiB' -f ($bytes / 1GB) }
function Format-MiB([double]$bytes) { '{0:N0} MiB' -f ($bytes / 1MB) }

# Windows PowerShell 5.1 does not escape quotes when it builds a native command line,
# so build one ourselves with the MSVC rules every llama.cpp binary parses.
function Join-NativeArgs([string[]]$list) {
    ($list | ForEach-Object {
        $a = $_ -replace '(\\*)"', '$1$1\"'
        if ($a -match '[\s]' -or $a -eq '') { '"' + ($a -replace '(\\+)$', '$1$1') + '"' } else { $a }
    }) -join ' '
}

function Assert-Installed {
    if (-not (Test-Path (Join-Path $BinDir 'llama-server.exe'))) { throw "Runtime missing. Run: inkling setup" }
    if (-not (Test-Path $ModelPath)) { throw "Model missing. Run: inkling setup" }
}

# Run a native tool and show its stderr as notes. Windows PowerShell 5.1 turns native stderr into
# terminating errors under ErrorActionPreference=Stop whenever output is redirected, which would
# abort setup on curl's routine "too slow, retrying" messages.
function Invoke-Native([scriptblock]$sb) {
    $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { & $sb 2>&1 | ForEach-Object { if ("$_".Trim()) { Write-Note ("$_".Trim()) } } }
    finally { $ErrorActionPreference = $eap }
}

function Invoke-Download([string]$url, [string]$dest, [long]$size = 0) {
    $part = "$dest.part"
    $done = $size -gt 0 -and (Test-Path $part) -and (Get-Item $part).Length -eq $size
    if (-not $done) {
        # --speed-limit/--speed-time turn a stalled connection into a retry that resumes (-C -).
        Invoke-Native { curl.exe -sS -L --fail --retry 30 --retry-all-errors --retry-delay 5 --speed-limit 20000 --speed-time 30 -C - -o $part $url }
        if ($LASTEXITCODE -ne 0) { throw "download failed ($LASTEXITCODE): $url" }
    }
    Move-Item -Force $part $dest
}

# Many-connection range download through curl's --parallel (a config file gives each range its
# own transfer). Chunks that fail are retried in further rounds, then the parts are joined.
function Invoke-ParallelDownload([string]$url, [string]$dest, [long]$size, [int]$n = 32) {
    if ((Test-Path $dest) -and (Get-Item $dest).Length -eq $size) { return }
    $final = & curl.exe -sIL -o NUL -w '%{url_effective}' $url
    $parts = "$dest.parts"
    New-Item -ItemType Directory -Force $parts | Out-Null
    $chunk = [long][math]::Ceiling($size / $n)
    $ranges = @(for ($i = 0; $i -lt $n; $i++) {
        $s = $i * $chunk; $e = [math]::Min($size, $s + $chunk) - 1
        if ($s -le $e) { [pscustomobject]@{ I = $i; S = $s; E = $e; Path = (Join-Path $parts "$i") } }
    })
    for ($round = 1; $round -le 6; $round++) {
        $todo = @($ranges | Where-Object { -not (Test-Path $_.Path) -or (Get-Item $_.Path).Length -ne ($_.E - $_.S + 1) })
        if ($todo.Count -eq 0) { break }
        Write-Note "round ${round}: $($todo.Count) of $($ranges.Count) ranges"
        $cfg = New-Object System.Text.StringBuilder
        [void]$cfg.AppendLine('parallel'); [void]$cfg.AppendLine("parallel-max = $n")
        $first = $true
        foreach ($r in $todo) {
            if (-not $first) { [void]$cfg.AppendLine('next') }; $first = $false
            [void]$cfg.AppendLine("url = `"$final`"")
            [void]$cfg.AppendLine("output = `"$($r.Path -replace '\\', '/')`"")
            [void]$cfg.AppendLine("range = $($r.S)-$($r.E)")
            [void]$cfg.AppendLine('silent'); [void]$cfg.AppendLine('show-error')
            [void]$cfg.AppendLine('retry = 20'); [void]$cfg.AppendLine('retry-all-errors')
            [void]$cfg.AppendLine('speed-limit = 2000'); [void]$cfg.AppendLine('speed-time = 20')
        }
        $cfgPath = Join-Path $parts 'curl.cfg'
        [IO.File]::WriteAllText($cfgPath, $cfg.ToString())
        Invoke-Native { curl.exe --config $cfgPath }   # failed ranges are retried next round
        if ($round -gt 1) { $final = & curl.exe -sIL -o NUL -w '%{url_effective}' $url }   # signed URLs expire
    }
    $out = [IO.File]::Create("$dest.tmp")
    try {
        foreach ($r in $ranges) {
            $len = (Get-Item $r.Path).Length
            if ($len -ne ($r.E - $r.S + 1)) { throw "range $($r.I) incomplete ($len bytes)" }
            $in = [IO.File]::OpenRead($r.Path); try { $in.CopyTo($out) } finally { $in.Dispose() }
        }
    } finally { $out.Dispose() }
    if ((Get-Item "$dest.tmp").Length -ne $size) { throw "download size mismatch for $url" }
    Move-Item -Force "$dest.tmp" $dest
    Remove-Item -Recurse -Force $parts
}

# Free VRAM as CUDA itself reports it (after WDDM's reservation), which is ~800 MiB below
# what nvidia-smi shows on this laptop. Falls back to nvidia-smi.
function Get-GpuMemory {
    $exe = Join-Path $BinDir 'llama-server.exe'
    if (Test-Path $exe) {
        $out = & $exe --list-devices 2>&1 | Out-String
        if ($out -match 'CUDA0:.*\((\d+) MiB, (\d+) MiB free\)') {
            $t = [int]$Matches[1]; $f = [int]$Matches[2]
            return [pscustomobject]@{ TotalMiB = $t; UsedMiB = $t - $f; FreeMiB = $f }
        }
    }
    $line = & nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | Select-Object -First 1
    $parts = $line -split ',' | ForEach-Object { [int]$_.Trim() }
    [pscustomobject]@{ TotalMiB = $parts[0]; UsedMiB = $parts[1]; FreeMiB = $parts[0] - $parts[1] - 800 }
}

function Get-VramUsedMiB {
    [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
}

function Get-FreeRamGiB {
    $os = Get-CimInstance Win32_OperatingSystem
    [math]::Round($os.FreePhysicalMemory / 1MB, 1)
}

function Get-PhysicalCores {
    (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
}

# --------------------------------------------------------------------------- model map

function Get-ModelMap {
    if (-not ('GgufFile' -as [type])) { Add-Type -Path (Join-Path $PSScriptRoot 'GgufReader.cs') }
    $g = [GgufFile]::Read($ModelPath)
    $arch = [string]$g.Meta['general.architecture']
    $nLayers = [int]$g.Meta["$arch.block_count"]

    # Loop core: read from GGUF metadata when present, else the published config (6..17, 3 passes).
    # (inkling2_loop.loop.start / loop.end are a half-open range, loop.count is the pass count)
    $coreStart = 6; $coreEnd = 18; $passes = 3
    $loopKeys = @{}
    foreach ($k in @($g.Meta.Keys)) {
        if ($k -notlike "$arch.loop.*") { continue }
        $v = $g.Meta[$k]; $loopKeys[$k.Substring($arch.Length + 1)] = $v
        switch ($k.Substring($arch.Length + 6)) {
            'start' { $coreStart = [int]$v }
            'end'   { $coreEnd = [int]$v }
            'count' { $passes = [int]$v }
        }
    }

    $layers = @{}
    for ($i = 0; $i -lt $nLayers; $i++) {
        $p = 1; if ($i -ge $coreStart -and $i -lt $coreEnd) { $p = $passes }
        $layers[$i] = [pscustomobject]@{ Index = $i; Passes = $p; ExpertBytes = [long]0; Tensors = 0 }
    }
    $dense = [long]0; $embd = [long]0
    foreach ($t in $g.Tensors) {
        if ($t.Name -match '^blk\.(\d+)\.[^.]*_exps\.') {
            $L = $layers[[int]$Matches[1]]; $L.ExpertBytes += $t.Size; $L.Tensors++
        } elseif ($t.Name -like 'token_embd.*') {
            $embd += $t.Size      # llama.cpp keeps the input embedding on the CPU
        } else {
            $dense += $t.Size     # attention, norms, router, loop gates, output head -> GPU
        }
    }

    # KV cache shape (falls back to the published config).
    $headKv = 8; $headDim = 128; $swa = 1024
    $v = $g.Meta["$arch.attention.head_count_kv"]; if ($v -is [array]) { $v = $v[0] }; if ($v) { $headKv = [int]$v }
    $v = $g.Meta["$arch.attention.key_length"]; if ($v) { $headDim = [int]$v }
    $v = $g.Meta["$arch.attention.sliding_window"]; if ($v) { $swa = [int]$v }

    # Full-attention layers: False in the sliding-window pattern (5, 11, 17, 23 for this model).
    $global = @(5, 11, 17, 23)
    $pat = $g.Meta["$arch.attention.sliding_window_pattern"]
    if ($pat -is [array]) { $global = @(for ($i = 0; $i -lt $pat.Count; $i++) { if (-not $pat[$i]) { $i } }) }
    $nGlobalCaches = 0; $nSwaCaches = 0
    foreach ($L in $layers.Values) {
        if ($global -contains $L.Index) { $nGlobalCaches += $L.Passes } else { $nSwaCaches += $L.Passes }
    }

    [pscustomobject]@{
        Arch = $arch; Layers = @($layers.Values | Sort-Object Index); NLayers = $nLayers
        CoreStart = $coreStart; CoreEnd = $coreEnd; Passes = $passes; LoopKeys = $loopKeys
        DenseBytes = $dense; EmbdBytes = $embd; FileBytes = $g.FileSize
        HeadKv = $headKv; HeadDim = $headDim; Swa = $swa
        GlobalCaches = $nGlobalCaches; SwaCaches = $nSwaCaches
        Meta = $g.Meta
    }
}

# q8_0 K and V: 34 bytes per 32 values. Each loop pass keeps its own cache.
function Get-KvBytes($map, [int]$ctx) {
    $perTok = 2 * $map.HeadKv * $map.HeadDim * 34.0 / 32.0
    $swaTok = [math]::Min($ctx, $map.Swa + 512)
    [long]($perTok * ($map.GlobalCaches * $ctx + $map.SwaCaches * $swaTok))
}

# --------------------------------------------------------------------------- placement

# Order in which layers' experts earn a GPU slot.
#   loop-aware: per-token CPU traffic saved = passes x bytes, so looped layers first.
#   naive: what llama.cpp's --n-cpu-moe does (first N layers on CPU, i.e. the GPU gets the last ones).
function Get-GpuPriority($map, [bool]$naive) {
    if ($naive) { return @($map.Layers | Sort-Object Index -Descending) }
    @($map.Layers | Sort-Object @{ e = { $_.Passes }; Descending = $true }, @{ e = { $_.ExpertBytes }; Descending = $false }, Index)
}

function Get-Placement($map, [int]$k, [bool]$naive) {
    $gpu = @(Get-GpuPriority $map $naive | Select-Object -First $k)
    $gpuIdx = @($gpu | ForEach-Object { $_.Index })
    $cpu = @($map.Layers | Where-Object { $gpuIdx -notcontains $_.Index } | ForEach-Object { $_.Index })
    $cpuEvals = 0; $cpuBytesPerTok = 0.0
    foreach ($L in $map.Layers) {
        if ($gpuIdx -contains $L.Index) { continue }
        $cpuEvals += $L.Passes
        $cpuBytesPerTok += $L.Passes * $L.ExpertBytes * 8.0 / 128.0   # 8 of 128 experts per token
    }
    $ot = $null
    if ($cpu.Count -gt 0) { $ot = 'blk\.(?:' + ($cpu -join '|') + ')\.[^.]*_exps\.=CPU' }
    [pscustomobject]@{
        K = $k; Naive = $naive; GpuLayers = @($gpuIdx | Sort-Object)
        GpuExpertBytes = [long](($gpu | Measure-Object ExpertBytes -Sum).Sum)
        CpuLayerEvals = $cpuEvals; CpuBytesPerToken = [long]$cpuBytesPerTok
        Override = $ot
    }
}

$ReserveMiB = 150   # safety margin (the CUDA context is already excluded from the free figure)

# Compute buffers grow with context. Measured on q2 (VRAM used minus weights and KV cache):
# 353 MiB at 16K, 467 at 32K, 691 at 64K, i.e. ~7 MiB per 1K tokens beyond 16K.
function Get-ComputeMiB([int]$ctx) { [int](380 + 7 * [math]::Max(0, $ctx - 16384) / 1024) }

function Get-BudgetK($map, [int]$ctx, [int]$freeMiB) {
    $avail = $freeMiB * 1MB - $ReserveMiB * 1MB - (Get-ComputeMiB $ctx) * 1MB - $map.DenseBytes - (Get-KvBytes $map $ctx)
    $k = 0; $sum = 0
    foreach ($L in (Get-GpuPriority $map $false)) {
        if ($sum + $L.ExpertBytes -gt $avail) { break }
        $sum += $L.ExpertBytes; $k++
    }
    [pscustomobject]@{ K = $k; AvailBytes = [long]$avail }
}

# --------------------------------------------------------------------------- arguments

# Runtime knobs that decide how much the engine competes with your other work.
#   Threads:  CPU threads for generation. Measured: 4 threads reach ~98% of 8-thread speed,
#             because generation is limited by RAM bandwidth, not cores.
#   Poll:     0 = threads sleep while the GPU works; 50 = busy-spin (llama.cpp default, burns cores).
#   Prio:     -1 = below-normal priority, so the editor/compiler win when both want the CPU.
#   LoadMode: mmap keeps CPU weights file-backed, so Windows can drop and re-read them under
#             memory pressure; none copies them into RAM (+5% speed, but they go to the pagefile).
# Prompt processing (-tb) always uses every core: it is a short burst and does scale with cores.
function New-Runtime([int]$threads, [int]$poll, [int]$prio, [string]$loadMode = 'mmap') {
    [pscustomobject]@{ Threads = $threads; Poll = $poll; Prio = $prio; LoadMode = $loadMode }
}

function Get-DefaultRuntime([string]$mode) {
    $cores = Get-PhysicalCores
    if ($mode -eq 'max') { return New-Runtime $cores 0 0 'none' }
    New-Runtime ([math]::Max(2, [math]::Floor($cores / 2))) 0 -1 'mmap'
}

function Get-ModelArgs($placement, [int]$ctx, $rt) {
    # -fit off: placement is ours; don't let llama.cpp re-fit it.
    # --no-op-offload: for big batches llama.cpp would copy CPU experts to the GPU, which for this
    #   looped graph needs a 5.6 GB buffer; the 4 GB card can't hold it, so prompts stay on the CPU.
    $a = @('-m', $ModelPath, '-dev', 'CUDA0', '-ngl', '99', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
           '-c', "$ctx", '-t', "$($rt.Threads)", '-tb', "$(Get-PhysicalCores)", '--poll', "$($rt.Poll)",
           '--prio', "$($rt.Prio)", '-lm', $rt.LoadMode, '--no-op-offload', '-fit', 'off')
    if ($placement.Override) { $a += @('-ot', $placement.Override) }
    $a
}

# Server-side memory caps. Defaults would let a long chat grow to ~12 GB of extra RAM:
#   -ctxcp: SWA context checkpoints, ~130 MB each for this model (default 32 per slot).
#   -cram:  RAM prompt cache across conversations (default 8 GiB).
function Get-ServerMemArgs { @('-np', '1', '-ctxcp', '4', '-cram', '1024') }

# Reasoning budget: the model card warns of long reasoning loops; cap thinking so a turn
# can't stall for minutes at laptop speeds. -Budget -1 removes the cap.
function Get-EffortArgs([string]$effort) {
    @('--reasoning-effort', $effort, '--reasoning-budget', "$Budget")
}

function Get-Tuned {
    if (-not (Test-Path $TunedFile)) { return $null }
    Get-Content $TunedFile -Raw | ConvertFrom-Json
}

# Use the tuned config when it covers this context; otherwise plan one on the fly.
function Resolve-Config([int]$ctx) {
    $map = Get-ModelMap
    $t = Get-Tuned
    if ($t -and -not $Naive -and $t.ModelFile -eq $Model.File -and $t.Modes) {
        $m = $t.Modes.$Mode
        $rt = New-Runtime ([int]$m.Threads) ([int]$m.Poll) ([int]$m.Prio) ([string]$m.LoadMode)
        if ($Threads -gt 0) { $rt.Threads = $Threads }
        $spec = 'none'; if ($t.Spec) { $spec = [string]$t.Spec }
        if ($spec -like 'dspark*' -and -not (Test-Path $DrafterPath)) { $spec = 'none' }
        $k = [int]$t.K; $note = ''
        # A bigger context than tuned (agents want 32K-64K) needs a bigger KV cache on the GPU:
        # keep the tuned threads, but re-plan how many expert layers still fit (never more than tuned).
        if ($t.Ctx -lt $ctx) {
            $b = Get-BudgetK $map $ctx (Get-GpuMemory).FreeMiB
            $k = [math]::Min($k, $b.K); $note = ", expert layers re-planned for ctx $ctx"
        }
        return [pscustomobject]@{
            Placement = (Get-Placement $map $k $false); Runtime = $rt; Spec = $spec
            Source = "tuned $($t.TunedAt): $Mode mode ~$($m.TgTps) tok/s at ctx $($t.Ctx), speculative=$spec$note"
        }
    }
    $gpu = Get-GpuMemory
    $b = Get-BudgetK $map $ctx $gpu.FreeMiB
    $rt = Get-DefaultRuntime $Mode
    if ($Threads -gt 0) { $rt.Threads = $Threads }
    [pscustomobject]@{ Placement = (Get-Placement $map $b.K ([bool]$Naive)); Runtime = $rt; Spec = 'none'; Source = 'planned (run "inkling tune" to benchmark)' }
}

function Get-ServeArgs($cfg, [bool]$sleep) {
    $a = (Get-ModelArgs $cfg.Placement $Ctx $cfg.Runtime) + (Get-EffortArgs $Effort) + $Sampling + (Get-SpecArgs $cfg.Spec) + (Get-ServerMemArgs)
    if ($Vision) {
        if (-not (Test-Path $MmprojPath)) { throw 'Vision encoder missing. Run: inkling setup -Vision' }
        # Image encoder on the CPU keeps the 4 GB of VRAM for experts.
        $a += @('--mmproj', $MmprojPath, '--no-mmproj-offload')
    }
    # Unload the model after a quiet spell, which hands ~10 GiB of RAM and the GPU back to
    # your other work. The next request reloads it (~15-30 s).
    if ($sleep -and $IdleUnload -gt 0) { $a += @('--sleep-idle-seconds', "$IdleUnload") }
    # A clean model ID for agent harnesses (pi, opencode, Hermes) instead of the file path.
    $a + @('--alias', 'inkling-2-mini', '--host', '127.0.0.1', '--port', "$Port")
}

function Describe-Config($cfg) {
    "mode=$Mode  effort=$Effort  ctx=$Ctx  threads=$($cfg.Runtime.Threads)  prio=$($cfg.Runtime.Prio)  load=$($cfg.Runtime.LoadMode)  GPU expert layers [$($cfg.Placement.GpuLayers -join ',')]"
}

# --------------------------------------------------------------------------- server control

function Start-Server([string[]]$argList, [int]$port, [string]$tag) {
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $log = Join-Path $LogDir "server-$tag.log"
    $full = $argList + (Get-ServerMemArgs) + @('--host', '127.0.0.1', '--port', "$port")
    $p = Start-Process -FilePath (Join-Path $BinDir 'llama-server.exe') -ArgumentList (Join-NativeArgs $full) `
        -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
    if (Wait-Healthy $p $port 300) { return [pscustomobject]@{ Process = $p; Ok = $true; Log = $log } }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    [pscustomobject]@{ Process = $p; Ok = $false; Log = $log }
}

function Wait-Healthy($p, [int]$port, [int]$seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 1000
        if ($p.HasExited) { return $false }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$port/health"
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
    }
    $false
}

function Stop-Server($s) {
    if ($s -and $s.Process -and -not $s.Process.HasExited) {
        Stop-Process -Id $s.Process.Id -Force -ErrorAction SilentlyContinue
        $s.Process.WaitForExit(15000) | Out-Null
    }
    Start-Sleep -Seconds 2
}

$BenchPrompt = (@(
    'The history of computing is a story of abstraction layered on abstraction. Early machines were programmed by rewiring;',
    'stored programs replaced the wires, assemblers replaced raw opcodes, compilers replaced assemblers, and operating systems',
    'hid the hardware behind files and processes. Each layer traded a little efficiency for a large gain in what one person',
    'could build. Modern machine learning systems continue the pattern: kernels hide the hardware, graphs hide the kernels,',
    'and models hide the graphs. Write a detailed essay that continues this story, covering the next fifty years.'
) -join ' ') * 3

# Generation speed plus footprint: average CPU cores busy during the request and the
# server's resident RAM, so the tuner can trade a little speed for a usable machine.
function Measure-Server($proc, [int]$port) {
    $warm = @{ prompt = 'Hello'; n_predict = 8; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/completion" -Body $warm -ContentType 'application/json' -TimeoutSec 600 | Out-Null
    $body = @{ prompt = $BenchPrompt; n_predict = 128; temperature = 0; ignore_eos = $true; cache_prompt = $false } | ConvertTo-Json
    $p0 = Get-Process -Id $proc.Id; $cpu0 = $p0.TotalProcessorTime.TotalSeconds; $w0 = Get-Date
    $r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/completion" -Body $body -ContentType 'application/json' -TimeoutSec 900
    $p1 = Get-Process -Id $proc.Id; $cpu1 = $p1.TotalProcessorTime.TotalSeconds; $wall = ((Get-Date) - $w0).TotalSeconds
    [pscustomobject]@{
        TgTps   = [math]::Round([double]$r.timings.predicted_per_second, 2)
        PpTps   = [math]::Round([double]$r.timings.prompt_per_second, 1)
        Cores   = [math]::Round(($cpu1 - $cpu0) / $wall, 1)
        RamGiB  = [math]::Round($p1.WorkingSet64 / 1GB, 1)
        FreeGiB = Get-FreeRamGiB
    }
}

# Real chat requests (model-card sampling, temperature 1.0) for judging speculative decoding,
# whose payoff depends on how often drafts are accepted: code, prose, and a code rewrite.
$ChatBench = @(
    'Write a Python class LRUCache with get(key) and put(key, value), both O(1), using OrderedDict. Code only.',
    'In one short paragraph, explain what a hash map is and when to use one.',
    'Rewrite with async/await, keep behaviour identical, code only: function load(u){ return fetch(u).then(r=>r.json()).then(d=>{ console.log(d); return d; }).catch(e=>console.error(e)); }'
)

function Measure-Chat([int]$port) {
    $tps = @(); $drafted = 0; $accepted = 0
    foreach ($q in $ChatBench) {
        $body = @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = 320 } | ConvertTo-Json -Depth 4
        $r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/v1/chat/completions" -Body $body -ContentType 'application/json' -TimeoutSec 900
        $tps += [double]$r.timings.predicted_per_second
        if ($r.timings.draft_n) { $drafted += [int]$r.timings.draft_n; $accepted += [int]$r.timings.draft_n_accepted }
    }
    [pscustomobject]@{
        TgTps  = [math]::Round(($tps | Measure-Object -Average).Average, 2)
        Accept = $(if ($drafted -gt 0) { [math]::Round($accepted / $drafted, 2) } else { $null })
    }
}

$DrafterPath = Join-Path $ModelDir 'dspark-Inkling-2-Mini-Q8_0.gguf'

# Speculative decoding options. Each forward pass here pays a fixed ~50 ms of CPU<->GPU handoffs
# and kernel launches, so verifying several drafted tokens in one pass can win even at modest
# acceptance. 'dspark' is Inkling's own 3-layer block drafter; 'ngram' drafts from repeats in the
# context (free, strongest on code edits).
function Get-SpecArgs([string]$spec) {
    switch ($spec) {
        'ngram'   { return @('--spec-type', 'ngram-mod') }
        'dspark3' { return @('-md', $DrafterPath, '--spec-type', 'draft-dspark', '--spec-draft-n-max', '3', '-ngld', '99') }
        'dspark5' { return @('-md', $DrafterPath, '--spec-type', 'draft-dspark', '--spec-draft-n-max', '5', '-ngld', '99') }
        default   { return @() }
    }
}

# --------------------------------------------------------------------------- commands

function Invoke-Setup {
    New-Item -ItemType Directory -Force $ModelDir | Out-Null

    if (Test-Path (Join-Path $BinDir 'llama-server.exe')) {
        Write-Step "Runtime: llama.cpp $Release already installed"
    } else {
        $dl = Join-Path $Root 'runtime\_dl'
        New-Item -ItemType Directory -Force $dl, $BinDir | Out-Null
        Write-Step "Runtime: downloading llama.cpp $Release CUDA build (360 MiB, 32 connections)"
        $zip = Join-Path $dl 'llama-cuda.zip'
        Invoke-ParallelDownload $LlamaZipUrl $zip $LlamaZipSize 32
        Expand-Archive -Force $zip $BinDir

        Write-Step 'Runtime: CUDA 12 runtime libraries from conda-forge (~0.5 GB)'
        if (-not (Test-Path $Micromamba)) {
            $mmDir = Join-Path $Root 'runtime\micromamba'
            New-Item -ItemType Directory -Force $mmDir | Out-Null
            $tb = Join-Path $mmDir 'micromamba.tar.bz2'
            Invoke-Download $MicromambaUrl $tb
            Invoke-Native { tar.exe -xjf $tb -C $mmDir }
            Remove-Item $tb
        }
        $env:MAMBA_ROOT_PREFIX = Join-Path $Root 'runtime\mamba'
        $cudaEnv = Join-Path $Root 'runtime\cuda'
        Invoke-Native { & $Micromamba create -y -q -p $cudaEnv -c conda-forge --override-channels @CudaSpec }
        if ($LASTEXITCODE -ne 0) { throw "micromamba failed ($LASTEXITCODE)" }
        Get-ChildItem (Join-Path $cudaEnv 'Library\bin') -Filter 'cu*64_12*.dll' | Copy-Item -Destination $BinDir -Force
        Invoke-Native { & $Micromamba clean -a -y -q }
    }
    $dev = & (Join-Path $BinDir 'llama-server.exe') --list-devices 2>&1 | Out-String
    $cuda = ($dev -split "`r?`n" | Where-Object { $_ -match 'CUDA0' } | Select-Object -First 1)
    if (-not $cuda) { throw "llama.cpp does not see the NVIDIA GPU. Output:`n$dev" }
    Write-Note $cuda.Trim()

    if (Test-Path $ModelPath) {
        Write-Step "Model: $($Model.File) present"
    } else {
        Write-Step "Model: downloading $($Model.File) ($(Format-GiB $Model.Size), 8 connections)"
        Invoke-ParallelDownload $Model.Url $ModelPath $Model.Size 8
    }
    $len = (Get-Item $ModelPath).Length
    if ($len -ne $Model.Size) { throw "Model size $len != expected $($Model.Size). Delete it and rerun setup." }
    $mark = "$ModelPath.verified"
    if (-not (Test-Path $mark)) {
        Write-Step 'Model: verifying SHA-256 (about a minute)'
        $h = (Get-FileHash -Algorithm SHA256 $ModelPath).Hash.ToLower()
        if ($h -ne $Model.Sha256) { throw "Checksum mismatch: $h. Delete the model and rerun setup." }
        Set-Content -Encoding ascii $mark $h
    }
    Write-Note 'checksum OK'

    if ($Vision -and -not (Test-Path $MmprojPath)) {
        Write-Step 'Vision: downloading image encoder (0.6 GiB)'
        Invoke-Download $Mmproj.Url $MmprojPath
    }
    Write-Step 'Setup complete. Next: inkling tune   (then: inkling start / inkling chat)'
}

function Invoke-Plan {
    Assert-Installed
    $map = Get-ModelMap
    $gpu = Get-GpuMemory
    Write-Step "Model: $($Model.File)  arch=$($map.Arch)  layers=$($map.NLayers)"
    Write-Note "loop core: layers $($map.CoreStart)-$($map.CoreEnd - 1) x$($map.Passes) passes   ($(($map.Layers | Measure-Object Passes -Sum).Sum) layer evaluations / token)"
    Write-Note "dense (GPU): $(Format-MiB $map.DenseBytes)   input embedding (CPU): $(Format-MiB $map.EmbdBytes)"
    Write-Note "experts:     $(Format-GiB (($map.Layers | Measure-Object ExpertBytes -Sum).Sum))"
    Write-Host ''
    Write-Host '    layer  passes  expert MiB'
    foreach ($L in $map.Layers) { Write-Host ('    {0,5}  {1,6}  {2,10:N0}' -f $L.Index, $L.Passes, ($L.ExpertBytes / 1MB)) }
    Write-Host ''
    $kv = Get-KvBytes $map $Ctx
    Write-Step "VRAM: $($gpu.FreeMiB) MiB free of $($gpu.TotalMiB) MiB (as CUDA sees it)"
    Write-Note "reserve $ReserveMiB MiB + compute $(Get-ComputeMiB $Ctx) MiB + dense $(Format-MiB $map.DenseBytes) + KV@$Ctx $(Format-MiB $kv)"
    $b = Get-BudgetK $map $Ctx $gpu.FreeMiB
    Write-Note "left for experts: $(Format-MiB $b.AvailBytes) -> $($b.K) layer(s)"
    foreach ($naive in @($true, $false)) {
        $p = Get-Placement $map $b.K $naive
        $label = 'loop-aware'; if ($naive) { $label = 'naive     ' }
        Write-Host ('    {0}  GPU layers [{1}]  CPU layer-evals/token {2}  CPU expert traffic {3}/token' -f `
            $label, ($p.GpuLayers -join ','), $p.CpuLayerEvals, (Format-MiB $p.CpuBytesPerToken))
    }
}

function Invoke-Tune {
    Assert-Installed
    $map = Get-ModelMap
    $gpu = Get-GpuMemory
    $cores = Get-PhysicalCores
    $b = Get-BudgetK $map $Ctx $gpu.FreeMiB
    Write-Step "Tuning for ctx=$Ctx  (VRAM free $($gpu.FreeMiB) MiB, RAM free $(Get-FreeRamGiB) GiB, $cores cores)"
    Write-Note 'Plug in the charger and pick Turbo/Performance mode in Armoury Crate; results depend on it.'
    Write-Note "planner estimate: $($b.K) expert layer(s) fit on the GPU"

    $results = New-Object System.Collections.ArrayList
    $port = 18080
    $runOne = {
        param([int]$k, [bool]$naive, $rt, [string]$phase)
        $p = Get-Placement $map $k $naive
        $order = 'loop'; if ($naive) { $order = 'naive' }
        $label = "k=$k $order t=$($rt.Threads) poll=$($rt.Poll) $($rt.LoadMode)"
        Write-Host ("    {0,-26}" -f $label) -NoNewline
        $s = Start-Server (Get-ModelArgs $p $Ctx $rt) $port 'tune'
        if (-not $s.Ok) {
            Write-Host 'failed to load (likely out of VRAM)' -ForegroundColor Yellow
            Stop-Server $s
            return
        }
        try {
            $vram = Get-VramUsedMiB
            $m = Measure-Server $s.Process $port
            Write-Host ("gen {0,5} tok/s  prompt {1,6} tok/s  CPU {2,4} cores  RAM {3} GiB  VRAM {4} MiB" -f `
                $m.TgTps, $m.PpTps, $m.Cores, $m.RamGiB, $vram)
            [void]$results.Add([pscustomobject]@{
                Phase = $phase; K = $k; Naive = $naive; Threads = $rt.Threads; Poll = $rt.Poll; LoadMode = $rt.LoadMode
                TgTps = $m.TgTps; PpTps = $m.PpTps; Cores = $m.Cores; RamGiB = $m.RamGiB; VramMiB = $vram; FreeGiB = $m.FreeGiB
            })
        } catch {
            Write-Host "benchmark error: $($_.Exception.Message)" -ForegroundColor Yellow
        } finally { Stop-Server $s }
    }

    # Phase 1: how many expert layers on the GPU, and in which order.
    Write-Step 'Phase 1: GPU placement'
    $full = New-Runtime $cores 0 0 'mmap'
    $kMax = [math]::Min($map.NLayers, $b.K + 1)
    $ks = @($kMax, ($kMax - 1), ($kMax - 2), 0) | Where-Object { $_ -ge 0 } | Select-Object -Unique
    foreach ($k in $ks) { & $runOne $k $false $full 'placement' }
    if ($b.K -gt 0) { & $runOne $b.K $true $full 'placement' }
    # Reject placements that spill VRAM into shared memory. Windows does that silently, and it shows
    # up first in prompt speed (measured on q2: k=6 gave 15.6 tok/s generation but 7 tok/s prompts,
    # k=5 gave 14.6 / 45). A placement must keep >= 60% of the best prompt speed.
    # Also keep VRAM headroom: on q2, runs at >= 3365 MiB spilled in 2 of ~9 tries (prompt speed
    # fell to 7-8 tok/s), depending on what else held VRAM at the time. So stay at least 100 MiB
    # under the free VRAM CUDA reported before loading, which buys ~250 MiB of margin in practice.
    $vramCeil = $gpu.FreeMiB - 100
    $loopRows = @($results | Where-Object { -not $_.Naive })
    $ppBest = ($loopRows | Measure-Object PpTps -Maximum).Maximum
    $bestP = $loopRows | Where-Object { $_.PpTps -ge 0.6 * $ppBest -and $_.VramMiB -le $vramCeil } | Sort-Object TgTps -Descending | Select-Object -First 1
    if (-not $bestP) { $bestP = $loopRows | Sort-Object VramMiB | Select-Object -First 1 }
    if (-not $bestP) { throw 'No configuration loaded. Check logs\server-tune.log' }
    $K = $bestP.K

    # Phase 2: CPU footprint at that placement. Prio only matters under contention, so it is
    # not benchmarked: background mode always runs below normal.
    Write-Step "Phase 2: CPU footprint at k=$K"
    $half = [int][math]::Floor($cores / 2)
    foreach ($rt in @((New-Runtime ($cores - 2) 0 0), (New-Runtime $half 0 0), (New-Runtime ($half - 1) 0 0), (New-Runtime $half 50 0))) {
        if ($rt.Threads -ge 2) { & $runOne $K $false $rt 'footprint' }
    }

    $atK = @($results | Where-Object { $_.K -eq $K -and -not $_.Naive })
    $max = $atK | Sort-Object TgTps -Descending | Select-Object -First 1
    # Max mode also copies the CPU experts into RAM (-lm none); keep it only if it measures faster.
    Write-Step 'Phase 3: max mode with weights loaded into RAM'
    & $runOne $K $false (New-Runtime $max.Threads $max.Poll 0 'none') 'max'
    $maxNone = $results | Where-Object { $_.Phase -eq 'max' } | Select-Object -First 1
    if ($maxNone -and $maxNone.TgTps -gt $max.TgTps) { $max = $maxNone }
    # Background: leave at least 2 cores free; among those, the fewest threads (and no spinning)
    # that stay within 7% of the best such config.
    $bgPool = @($atK | Where-Object { $_.Threads -le ($cores - 2) })
    $bgBest = ($bgPool | Measure-Object TgTps -Maximum).Maximum
    $bg = $bgPool | Where-Object { $_.TgTps -ge 0.93 * $bgBest } | Sort-Object Threads, Poll, @{ e = { $_.TgTps }; Descending = $true } | Select-Object -First 1
    if (-not $bg) { $bg = $max }
    $naiveRow = $results | Where-Object { $_.Naive } | Select-Object -First 1
    $zeroRow = $results | Where-Object { $_.K -eq 0 -and $_.Phase -eq 'placement' } | Select-Object -First 1

    # Phase 4: speculative decoding, judged on real chat requests in background mode.
    # The drafter needs ~0.5 GB of VRAM, so DSpark is tried with one expert layer fewer on the GPU.
    Write-Step 'Phase 4: speculative decoding (real chat requests, temperature 1.0)'
    $bgRt = New-Runtime $bg.Threads $bg.Poll -1 'mmap'
    $specRows = New-Object System.Collections.ArrayList
    $specCands = @(@{ Spec = 'none'; K = $K }, @{ Spec = 'ngram'; K = $K })
    # (On q3, DSpark lost: 6.8 tok/s with 3-token drafts, 5.9 with 5, vs 8.9 plain, at 36-46%
    #  acceptance. Verifying a draft batch reads the union of its tokens' experts from RAM.)
    if (Test-Path $DrafterPath) { $specCands += @(@{ Spec = 'dspark3'; K = [math]::Max(0, $K - 1) }) }
    foreach ($c in $specCands) {
        Write-Host ("    {0,-8} k={1,-3}" -f $c.Spec, $c.K) -NoNewline
        $p = Get-Placement $map $c.K $false
        $s = Start-Server ((Get-ModelArgs $p $Ctx $bgRt) + (Get-EffortArgs 'low') + $Sampling + (Get-SpecArgs $c.Spec)) $port 'tune'
        if (-not $s.Ok) { Write-Host 'failed to load' -ForegroundColor Yellow; Stop-Server $s; continue }
        try {
            $m = Measure-Chat $port
            $acc = ''; if ($null -ne $m.Accept) { $acc = "  draft acceptance $([int]($m.Accept * 100))%" }
            Write-Host ("chat gen {0,5} tok/s{1}" -f $m.TgTps, $acc)
            [void]$specRows.Add([pscustomobject]@{ Spec = $c.Spec; K = $c.K; TgTps = $m.TgTps; Accept = $m.Accept })
        } catch { Write-Host "error: $($_.Exception.Message)" -ForegroundColor Yellow } finally { Stop-Server $s }
    }
    $specBase = $specRows | Where-Object { $_.Spec -eq 'none' } | Select-Object -First 1
    $specBest = $specRows | Sort-Object TgTps -Descending | Select-Object -First 1
    $Spec = 'none'; $specK = $K
    if ($specBest -and $specBase -and $specBest.TgTps -gt 1.05 * $specBase.TgTps) { $Spec = $specBest.Spec; $specK = $specBest.K }

    $out = [ordered]@{
        ModelFile = $Model.File; Ctx = $Ctx; K = $specK; Spec = $Spec; SpecRuns = $specRows
        GpuLayers = (Get-Placement $map $specK $false).GpuLayers
        Modes = [ordered]@{
            background = [ordered]@{ Threads = $bg.Threads; Poll = $bg.Poll; Prio = -1; LoadMode = 'mmap'; TgTps = $bg.TgTps; PpTps = $bg.PpTps; Cores = $bg.Cores; RamGiB = $bg.RamGiB }
            max        = [ordered]@{ Threads = $max.Threads; Poll = $max.Poll; Prio = 0; LoadMode = $max.LoadMode; TgTps = $max.TgTps; PpTps = $max.PpTps; Cores = $max.Cores; RamGiB = $max.RamGiB }
        }
        NaiveTgTps = $(if ($naiveRow) { $naiveRow.TgTps } else { $null })
        NoGpuExpertsTgTps = $(if ($zeroRow) { $zeroRow.TgTps } else { $null })
        TunedAt = (Get-Date -Format 'yyyy-MM-dd HH:mm'); Runs = $results
    }
    $out | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $TunedFile

    Write-Step "Placement: $specK expert layers on the GPU [$($out.GpuLayers -join ',')]"
    if ($Spec -ne 'none') { Write-Step "Speculative decoding: $Spec ($($specBest.TgTps) vs $($specBase.TgTps) tok/s on real chats)" }
    elseif ($specBase) { Write-Note "speculative decoding: no option beat plain decoding by 5%, left off" }
    if ($naiveRow) {
        $gain = [math]::Round(100 * ($bestP.TgTps / $naiveRow.TgTps - 1), 1)
        Write-Note "llama.cpp's default layer order at the same VRAM: $($naiveRow.TgTps) tok/s vs loop-aware $($bestP.TgTps) tok/s ($gain%)"
    }
    Write-Step ("max mode:        {0} tok/s, {1} threads, ~{2} cores busy" -f $max.TgTps, $max.Threads, $max.Cores)
    Write-Step ("background mode: {0} tok/s, {1} threads, ~{2} cores busy, below-normal priority" -f $bg.TgTps, $bg.Threads, $bg.Cores)
    Write-Note "saved to $TunedFile"
}

function Invoke-Chat {
    Assert-Installed
    $cfg = Resolve-Config $Ctx
    Write-Step "Inkling 2 Mini  |  $(Describe-Config $cfg)"
    Write-Note $cfg.Source
    Write-Note 'Type to chat. /exit or Ctrl+C to quit. -Effort high for hard problems, -Mode max for full speed.'
    $a = (Get-ModelArgs $cfg.Placement $Ctx $cfg.Runtime) + (Get-EffortArgs $Effort) + $Sampling + (Get-SpecArgs $cfg.Spec)
    if ($Vision -and (Test-Path $MmprojPath)) { $a += @('--mmproj', $MmprojPath, '--no-mmproj-offload') }
    $p = Start-Process -FilePath (Join-Path $BinDir 'llama-cli.exe') -ArgumentList (Join-NativeArgs $a) -NoNewWindow -Wait -PassThru
    exit $p.ExitCode
}

function Invoke-Serve {
    Assert-Installed
    $cfg = Resolve-Config $Ctx
    $a = Get-ServeArgs $cfg $true
    Write-Step "Serving on http://127.0.0.1:$Port  (web chat UI + OpenAI-compatible API at /v1)"
    Write-Note "$(Describe-Config $cfg)  ($($cfg.Source))"
    if ($IdleUnload -gt 0) { Write-Note "model unloads after $IdleUnload s idle and reloads on the next request" }
    Write-Note 'Ctrl+C to stop.'
    $p = Start-Process -FilePath (Join-Path $BinDir 'llama-server.exe') -ArgumentList (Join-NativeArgs $a) -NoNewWindow -Wait -PassThru
    exit $p.ExitCode
}

function Get-RunningServer {
    if (-not (Test-Path $PidFile)) { return $null }
    $id = [int](Get-Content $PidFile -Raw)
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'llama-server') { return $p }
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    $null
}

# Launch fully detached: WMI creates the process, so it inherits no handles from this shell (an
# inherited pipe kept callers waiting forever) and is not attached to this console (closing the
# terminal would otherwise kill the server). Output goes to llama-server's own --log-file.
function Start-Detached([string]$exe, [string[]]$argList) {
    $cmdLine = '"' + $exe + '" ' + (Join-NativeArgs $argList)
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmdLine; CurrentDirectory = $Root; ProcessStartupInformation = $si }
    if ($r.ReturnValue -ne 0) { throw "could not launch llama-server (WMI error $($r.ReturnValue))" }
    Get-Process -Id $r.ProcessId
}

# Background server: no window, survives closing the terminal, unloads itself when idle.
function Invoke-Start {
    Assert-Installed
    $running = Get-RunningServer
    if ($running) { Write-Step "Already running (pid $($running.Id)) at http://127.0.0.1:$Port"; return }
    $cfg = Resolve-Config $Ctx
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $log = Join-Path $LogDir 'server.log'
    Remove-Item $log -ErrorAction SilentlyContinue
    $a = (Get-ServeArgs $cfg $true) + @('--log-file', $log)
    $p = Start-Detached (Join-Path $BinDir 'llama-server.exe') $a
    Set-Content -Encoding ascii $PidFile $p.Id
    Write-Step "Starting in the background (pid $($p.Id)) ..."
    Write-Note (Describe-Config $cfg)
    if (Wait-Healthy $p $Port 300) {
        Write-Step "Ready: http://127.0.0.1:$Port   (chat UI)   |   http://127.0.0.1:$Port/v1   (OpenAI API)"
        if ($IdleUnload -gt 0) { Write-Note "unloads after $IdleUnload s idle; first request after that takes ~15-30 s" }
        Write-Note 'inkling stop to shut it down'
    } else {
        Get-Content $log -Tail 15 | Write-Host
        throw "server did not come up, see $log"
    }
}

function Invoke-Stop {
    $p = Get-RunningServer
    if (-not $p) { Write-Step 'Not running'; return }
    Stop-Process -Id $p.Id -Force
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    Write-Step "Stopped (pid $($p.Id))"
}

function Invoke-Test {
    Assert-Installed
    $cfg = Resolve-Config $Ctx
    Write-Step "Smoke test  |  $(Describe-Config $cfg)"
    Write-Note $cfg.Source
    $a = (Get-ModelArgs $cfg.Placement $Ctx $cfg.Runtime) + (Get-EffortArgs $Effort) + $Sampling + (Get-SpecArgs $cfg.Spec)
    $port = 18081
    $t0 = Get-Date
    $s = Start-Server $a $port 'test'
    if (-not $s.Ok) { Get-Content $s.Log -Tail 20 | Write-Host; throw "server failed to start, see $($s.Log)" }
    Write-Note ("loaded in {0:N0} s, VRAM used {1} MiB, RAM free {2} GiB" -f ((Get-Date) - $t0).TotalSeconds, (Get-VramUsedMiB), (Get-FreeRamGiB))
    try {
        $questions = @(
            'What is 84 * 3 / 2? Answer with the number only.',
            'In two sentences, explain why the sky is blue.',
            'Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Code only.'
        )
        foreach ($q in $questions) {
            $body = @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = 2000 } | ConvertTo-Json -Depth 4
            $r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/v1/chat/completions" -Body $body -ContentType 'application/json' -TimeoutSec 900
            $m = $r.choices[0].message
            Write-Host ''
            Write-Host "Q: $q" -ForegroundColor Yellow
            if ($m.reasoning_content) {
                $th = ([string]$m.reasoning_content) -replace '\s+', ' '
                if ($th.Length -gt 300) { $th = $th.Substring(0, 300) + ' ...' }
                Write-Host "   (thinking) $th" -ForegroundColor DarkGray
            }
            Write-Host "A: $(([string]$m.content).Trim())" -ForegroundColor Green
            Write-Note ("{0} tokens at {1:N1} tok/s  (prompt {2:N0} tok/s)" -f $r.timings.predicted_n, $r.timings.predicted_per_second, $r.timings.prompt_per_second)
        }
    } finally { Stop-Server $s }
}

function Invoke-Status {
    $gpu = Get-GpuMemory
    Write-Step 'Inkling Engine status'
    Write-Note ("runtime : {0}" -f $(if (Test-Path (Join-Path $BinDir 'llama-server.exe')) { "llama.cpp $Release" } else { 'missing (inkling setup)' }))
    Write-Note ("model   : {0}" -f $(if (Test-Path $ModelPath) { "$($Model.File) ($(Format-GiB (Get-Item $ModelPath).Length))" } else { 'missing (inkling setup)' }))
    Write-Note ("vision  : {0}" -f $(if (Test-Path $MmprojPath) { 'installed' } else { 'not installed (inkling setup -Vision)' }))
    $srv = Get-RunningServer
    Write-Note ("server  : {0}" -f $(if ($srv) { "running (pid $($srv.Id), RAM $([math]::Round($srv.WorkingSet64 / 1GB, 1)) GiB) at http://127.0.0.1:$Port" } else { 'stopped (inkling start)' }))
    Write-Note "GPU     : $($gpu.FreeMiB) MiB free of $($gpu.TotalMiB) MiB"
    Write-Note "RAM     : $(Get-FreeRamGiB) GiB free"
    $t = Get-Tuned
    if ($t -and $t.Modes) {
        Write-Note "tuned   : $($t.TunedAt), ctx $($t.Ctx), $($t.K) expert layers on GPU"
        Write-Note "          background $($t.Modes.background.TgTps) tok/s ($($t.Modes.background.Threads) threads) | max $($t.Modes.max.TgTps) tok/s ($($t.Modes.max.Threads) threads)"
    } else { Write-Note 'tuned   : not yet (inkling tune)' }
}

function Show-Help {
    @"
Inkling Engine - Inkling-2-Mini on this laptop

  inkling setup [-Vision]        download runtime + model (and image encoder), verify checksum
  inkling tune  [-Ctx 16384]     benchmark placements and CPU footprint, save both modes
  inkling start                  run in the background: chat UI + OpenAI API on 127.0.0.1:8080
  inkling stop                   stop the background server
  inkling chat                   chat in this terminal
  inkling serve                  like start, but in the foreground (Ctrl+C stops)
  inkling test                   load, ask three questions, print answers + speed
  inkling plan                   show the model's tensor map and the VRAM plan
  inkling status                 what is installed, running, and how fast it is

  -Mode    background|max        background (default): fewer threads, low priority, no spinning
  -Quant   q2|q3                 q2 (default): 8.5 GiB, light on RAM; q3: 12.7 GiB, better quality
  -Effort  none|minimal|low|medium|high|xhigh|max   reasoning depth (default low)
  -Budget  max thinking tokens per reply (default 4096, -1 = unlimited)
  -Ctx     context length in tokens (default 16384)
  -IdleUnload  seconds idle before the server frees RAM/VRAM (default 600, 0 = never)
  -Vision  enable image input
"@ | Write-Host
}

switch ($Command) {
    'setup'  { Invoke-Setup }
    'plan'   { Invoke-Plan }
    'tune'   { Invoke-Tune }
    'chat'   { Invoke-Chat }
    'serve'  { Invoke-Serve }
    'start'  { Invoke-Start }
    'stop'   { Invoke-Stop }
    'status' { Invoke-Status }
    'test'   { Invoke-Test }
    default  { Show-Help }
}
