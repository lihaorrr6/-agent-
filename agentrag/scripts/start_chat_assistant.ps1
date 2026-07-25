param(
    [int]$ApiPort = 8000,
    [int]$UiPort = 8510,
    [int]$McpPort = 8765,
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = "D:\Anaconda_envs\envs\py3.10\python.exe"
$RagPython = $Python  # Use same conda env for RAG-Anything MCP

if (-not (Test-Path $Python)) {
    throw "Conda Python not found: $Python"
}

$LogDir = Join-Path $Root "data\mrag\logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null

function Get-CommandLineForPid {
    param([int]$ProcessId)
    $ProcessInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" `
        -ErrorAction SilentlyContinue
    if ($ProcessInfo) {
        return [string]$ProcessInfo.CommandLine
    }
    return ""
}

function Stop-StaleAquaBioPortProcess {
    param(
        [int]$Port,
        [string]$ExpectedRoot
    )
    $Connections = Get-NetTCPConnection `
        -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($Connection in $Connections) {
        $OwnerPid = [int]$Connection.OwningProcess
        if (-not $OwnerPid) {
            continue
        }
        $CommandLine = Get-CommandLineForPid $OwnerPid
        $LooksLikeAquaBio = (
            $CommandLine -like "*api_app:app*" -or
            $CommandLine -like "*mrag_app.py*" -or
            $CommandLine -like "*aquabio_raganything.mcp_server*" -or
            $CommandLine -like "*AquaBio-AgentRAG*"
        )
        if (-not $LooksLikeAquaBio) {
            throw "Port $Port is occupied by a non-AquaBio process PID $OwnerPid. Command: $CommandLine"
        }
        Write-Warning "Restarting existing AquaBio process on port $Port, PID $OwnerPid."
        Stop-Process -Id $OwnerPid -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 500
    }
}

$ExistingApi = Get-NetTCPConnection `
    -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1
$ExistingUi = Get-NetTCPConnection `
    -LocalPort $UiPort -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1
$ExistingMcp = Get-NetTCPConnection `
    -LocalPort $McpPort -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1

if ($ExistingApi -and $ExistingUi -and $ExistingMcp) {
    try {
        $Health = Invoke-RestMethod `
            "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 5
    } catch {
        $Health = $null
    }
    if ($Health.status -eq "ok") {
        Write-Host "AquaBio chat assistant is already running."
        Write-Host "API PID: $($ExistingApi.OwningProcess)"
        Write-Host "UI PID:  $($ExistingUi.OwningProcess)"
        Write-Host "MCP PID: $($ExistingMcp.OwningProcess)"
        Write-Host "API: http://127.0.0.1:$ApiPort/docs"
        Write-Host "UI:  http://127.0.0.1:$UiPort"
        Write-Host "MCP: http://127.0.0.1:$McpPort/mcp"
        exit 0
    }
}
if ($ExistingApi -or $ExistingUi -or $ExistingMcp) {
    Stop-StaleAquaBioPortProcess -Port $ApiPort -ExpectedRoot $Root
    Stop-StaleAquaBioPortProcess -Port $UiPort -ExpectedRoot $Root
    Stop-StaleAquaBioPortProcess -Port $McpPort -ExpectedRoot $Root
    Start-Sleep -Seconds 2
}

# Start RAG-Anything MCP Server
$env:AQUABIO_RAG_MCP_TRANSPORT = "streamable-http"
$env:AQUABIO_RAG_MCP_PORT = "$McpPort"
$env:PYTHONPATH = (Join-Path $Root "src")
$env:HUGGINGFACE_HUB_CACHE = ""
$env:HF_HUB_OFFLINE = "0"
$env:TRANSFORMERS_OFFLINE = "0"

if ($Visible) {
    $McpCommand = (
        "title AquaBio RAG-Anything MCP && " +
        "cd /d `"$Root`" && " +
        "set `"AQUABIO_RAG_MCP_TRANSPORT=streamable-http`" && " +
        "set `"AQUABIO_RAG_MCP_PORT=$McpPort`" && " +
        "set `"PYTHONPATH=$Root\src`" && " +
        "`"$Python`" -m aquabio_raganything.mcp_server"
    )
    $McpLauncher = Start-Process `
        -FilePath "cmd.exe" `
        -ArgumentList @("/k", $McpCommand) `
        -WorkingDirectory $Root `
        -PassThru
} else {
    $McpLauncher = Start-Process `
        -FilePath $Python `
        -ArgumentList @("-m", "aquabio_raganything.mcp_server") `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "mcp.stdout.log") `
        -RedirectStandardError (Join-Path $LogDir "mcp.stderr.log") `
        -PassThru
}

# Start FastAPI Backend
if ($Visible) {
    $ApiCommand = (
        "title AquaBio FastAPI Backend && " +
        "cd /d `"$Root`" && " +
        "`"$Python`" -m uvicorn api_app:app " +
        "--host 127.0.0.1 --port $ApiPort"
    )
    $ApiLauncher = Start-Process `
        -FilePath "cmd.exe" `
        -ArgumentList @("/k", $ApiCommand) `
        -WorkingDirectory $Root `
        -PassThru
} else {
    $ApiLauncher = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m", "uvicorn", "api_app:app",
            "--host", "127.0.0.1",
            "--port", "$ApiPort"
        ) `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "api.stdout.log") `
        -RedirectStandardError (Join-Path $LogDir "api.stderr.log") `
        -PassThru
}

# Start Streamlit Frontend
$env:AQUABIO_API_URL = "http://127.0.0.1:$ApiPort"
if ($Visible) {
    $UiCommand = (
        "title AquaBio Streamlit Frontend && " +
        "cd /d `"$Root`" && " +
        "set `"AQUABIO_API_URL=http://127.0.0.1:$ApiPort`" && " +
        "`"$Python`" -m streamlit run mrag_app.py " +
        "--server.port $UiPort --server.headless true " +
        "--browser.gatherUsageStats false"
    )
    $UiLauncher = Start-Process `
        -FilePath "cmd.exe" `
        -ArgumentList @("/k", $UiCommand) `
        -WorkingDirectory $Root `
        -PassThru
} else {
    $UiLauncher = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m", "streamlit", "run", "mrag_app.py",
            "--server.port", "$UiPort",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ) `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "ui.stdout.log") `
        -RedirectStandardError (Join-Path $LogDir "ui.stderr.log") `
        -PassThru
}

# Wait for services
$Deadline = (Get-Date).AddSeconds(120)
do {
    Start-Sleep -Milliseconds 500
    $ApiConnection = Get-NetTCPConnection `
        -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $UiConnection = Get-NetTCPConnection `
        -LocalPort $UiPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $McpConnection = Get-NetTCPConnection `
        -LocalPort $McpPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
} while (
    (
        -not $ApiConnection -or
        -not $UiConnection
    ) -and
    (Get-Date) -lt $Deadline
)

if (-not $ApiConnection -or -not $UiConnection) {
    throw "API or UI did not start within 120 seconds. Check data\mrag\logs."
}
if (-not $McpConnection) {
    Write-Warning (
        "RAG-Anything MCP did not open port $McpPort within 120 seconds. " +
        "API/UI will continue to run; graph/PDF-image MCP retrieval will be marked unavailable."
    )
}

try {
    $Health = Invoke-RestMethod `
        "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 10
} catch {
    throw "FastAPI opened port $ApiPort but health check failed: $($_.Exception.Message)"
}
if ($Health.status -ne "ok") {
    throw "FastAPI health check returned an unexpected response."
}

@{ 
    api_pid = $ApiConnection.OwningProcess
    ui_pid = $UiConnection.OwningProcess
    api_launcher_pid = $ApiLauncher.Id
    ui_launcher_pid = $UiLauncher.Id
    mcp_pid = if ($McpConnection) { $McpConnection.OwningProcess } else { 0 }
    mcp_launcher_pid = $McpLauncher.Id
    api_url = "http://127.0.0.1:$ApiPort"
    ui_url = "http://127.0.0.1:$UiPort"
    mcp_url = "http://127.0.0.1:$McpPort/mcp"
} | ConvertTo-Json | Set-Content `
    (Join-Path $LogDir "chat_processes.json") -Encoding UTF8

Write-Host "AquaBio chat assistant started."
Write-Host "Backend and frontend consoles are visible: $Visible"
Write-Host "API: http://127.0.0.1:$ApiPort/docs"
Write-Host "UI:  http://127.0.0.1:$UiPort"
Write-Host "MCP: http://127.0.0.1:$McpPort/mcp"
