# =============================================================
# CineMatch - start the Flask development server
# Run this in Terminal 1 before starting ngrok
# =============================================================

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host ''
Write-Host '==========================================' -ForegroundColor Cyan
Write-Host '  CineMatch - Flask Server' -ForegroundColor Cyan
Write-Host '==========================================' -ForegroundColor Cyan
Write-Host ''

# --- Check Python is available ---
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host 'ERROR: Python is not found in PATH.' -ForegroundColor Red
    Write-Host 'Install Python 3.11 from https://www.python.org/downloads/' -ForegroundColor Yellow
    exit 1
}
$pyVersion = python --version 2>&1
Write-Host "Python:  $pyVersion" -ForegroundColor Green

# --- Load .env file ---
$envFile = Join-Path $ProjectRoot '.env'
if (Test-Path $envFile) {
    Write-Host '.env:    found, loading environment variables...' -ForegroundColor Green
    foreach ($line in Get-Content $envFile) {
        # Skip blank lines and comment lines
        if ($line.Trim() -eq '' -or $line.TrimStart().StartsWith('#')) {
            continue
        }
        # Split on the first = only
        $eqPos = $line.IndexOf('=')
        if ($eqPos -gt 0) {
            $key   = $line.Substring(0, $eqPos).Trim()
            $value = $line.Substring($eqPos + 1).Trim()
            [System.Environment]::SetEnvironmentVariable($key, $value, 'Process')
        }
    }
} else {
    Write-Host ''
    Write-Host 'WARNING: .env file not found.' -ForegroundColor Yellow
    Write-Host 'Create a .env file in the project root containing:' -ForegroundColor Yellow
    Write-Host '  TMDB_ACCESS_TOKEN=your_token_here' -ForegroundColor Yellow
    Write-Host ''
}

# --- Check TMDB token is set ---
if (-not $env:TMDB_ACCESS_TOKEN) {
    Write-Host 'ERROR: TMDB_ACCESS_TOKEN is not set.' -ForegroundColor Red
    Write-Host 'Add it to your .env file:' -ForegroundColor Yellow
    Write-Host '  TMDB_ACCESS_TOKEN=your_token_here' -ForegroundColor Yellow
    exit 1
}
Write-Host 'TMDB:    token loaded (not displayed)' -ForegroundColor Green

# --- Check all 7 model files are present ---
$modelDir = Join-Path $ProjectRoot 'models'
$required = @(
    'recommendation_model_dataset.csv',
    'movie_embeddings.npy',
    'tfidf_vectorizer.pkl',
    'tfidf_matrix.npz',
    'genre_sets.pkl',
    'final_hybrid_config.pkl',
    'hybrid_config.pkl'
)
$missing = @()
foreach ($f in $required) {
    if (-not (Test-Path (Join-Path $modelDir $f))) {
        $missing += $f
    }
}
if ($missing.Count -gt 0) {
    Write-Host ''
    Write-Host 'ERROR: Missing model files in models\:' -ForegroundColor Red
    foreach ($f in $missing) {
        Write-Host "  - $f" -ForegroundColor Red
    }
    Write-Host ''
    Write-Host 'Run download_models.py to fetch them from Hugging Face:' -ForegroundColor Yellow
    Write-Host '  python download_models.py' -ForegroundColor Yellow
    exit 1
}
Write-Host 'Models:  all 7 files present' -ForegroundColor Green

# --- Start Flask ---
Write-Host ''
Write-Host 'Starting Flask on http://127.0.0.1:5000 ...' -ForegroundColor Cyan
Write-Host 'Press Ctrl+C to stop the server.' -ForegroundColor Gray
Write-Host ''

$env:PORT = '5000'
python backend/app.py
