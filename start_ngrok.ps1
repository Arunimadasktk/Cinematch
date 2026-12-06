# =============================================================
# CineMatch — expose Flask on port 5000 through ngrok
# Run this in Terminal 2 AFTER run_local.ps1 is running
# =============================================================

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  CineMatch — ngrok Tunnel" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# --- Check ngrok is installed ---
$ngrok = Get-Command ngrok -ErrorAction SilentlyContinue

if (-not $ngrok) {
    Write-Host "ERROR: ngrok is not found in PATH." -ForegroundColor Red
    Write-Host ""
    Write-Host "To install ngrok:" -ForegroundColor Yellow
    Write-Host "  1. Go to https://ngrok.com/download" -ForegroundColor Yellow
    Write-Host "  2. Download the Windows ZIP" -ForegroundColor Yellow
    Write-Host "  3. Extract ngrok.exe to a folder, e.g. C:\ngrok\" -ForegroundColor Yellow
    Write-Host "  4. Add that folder to your system PATH, OR" -ForegroundColor Yellow
    Write-Host "     copy ngrok.exe into this project folder" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "After installing, authenticate once with your ngrok token:" -ForegroundColor Yellow
    Write-Host "  ngrok config add-authtoken YOUR_TOKEN" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Get your free token at: https://dashboard.ngrok.com/get-started/your-authtoken" -ForegroundColor Yellow
    exit 1
}

Write-Host "ngrok:   found at $($ngrok.Source)" -ForegroundColor Green

# --- Check Flask is responding on port 5000 ---
Write-Host "Checking Flask is running on port 5000 ..." -ForegroundColor Gray
try {
    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:5000/api/health" -TimeoutSec 10
    if ($response.StatusCode -eq 200) {
        Write-Host "Flask:   responding on port 5000" -ForegroundColor Green
    }
} catch {
    Write-Host ""
    Write-Host "WARNING: Flask does not appear to be running on port 5000." -ForegroundColor Yellow
    Write-Host "Make sure run_local.ps1 is running in Terminal 1 first." -ForegroundColor Yellow
    Write-Host "Waiting 10 seconds and trying anyway ..." -ForegroundColor Yellow
    Write-Host ""
    Start-Sleep -Seconds 10
}

# --- Start ngrok tunnel ---
Write-Host ""
Write-Host "Starting ngrok tunnel on port 5000 ..." -ForegroundColor Cyan
Write-Host ""
Write-Host "Once ngrok starts, look for a line like:" -ForegroundColor Gray
Write-Host "  Forwarding   https://a1b2c3d4.ngrok-free.app -> http://localhost:5000" -ForegroundColor Gray
Write-Host ""
Write-Host "That HTTPS URL is your public website address." -ForegroundColor Green
Write-Host "Share it with anyone — it works as long as both terminals are open." -ForegroundColor Green
Write-Host ""
Write-Host "Press Ctrl+C to stop the tunnel." -ForegroundColor Gray
Write-Host ""

ngrok http 5000
