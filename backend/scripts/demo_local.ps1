<#
.SYNOPSIS
  Levanta el backend de Argo en este PC (con GPU si hay) y lo publica en
  internet con Cloudflare Tunnel, sin cuenta ni tarjeta.

.DESCRIPTION
  1. Arranca uvicorn en http://127.0.0.1:<Puerto> con el modelo real.
  2. Espera a que /health responda.
  3. Abre un túnel rápido de Cloudflare e imprime la URL https pública.
  Ctrl+C detiene los dos procesos. Los logs quedan en backend/data/logs/.

  La URL *.trycloudflare.com cambia cada vez que se reinicia el túnel: el día
  de la demo, arrancarlo temprano y no cerrarlo.

.EXAMPLE
  .\backend\scripts\demo_local.ps1 -Front "https://argo-front.vercel.app"

.EXAMPLE
  .\backend\scripts\demo_local.ps1 -SinTunel      # solo local (plan B sin internet)
#>
param(
  [string]$Front = "",                          # URL del front desplegado, para CORS
  [string]$Venv = "C:\Users\Diego\venvs\argo",  # entorno con torch
  [int]$Puerto = 8000,
  [string]$ApiKey = "",                         # vacío = API abierta
  [switch]$SinTunel
)

$ErrorActionPreference = "Stop"
$backend = Split-Path $PSScriptRoot -Parent
$python = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $python)) { throw "No encuentro $python. Pasa -Venv con la ruta del entorno." }

# Configuración del backend (la heredan los procesos hijos)
$origenes = @("http://localhost:3000")
if ($Front) { $origenes += $Front.TrimEnd("/") }
$env:ARGO_CORS_ORIGINS = $origenes -join ","
$env:ARGO_API_KEY = $ApiKey
$env:ARGO_SIMULADO = "0"

$logs = Join-Path $backend "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null

$api = $null
$tunel = $null
try {
  Write-Host "Arrancando backend en http://127.0.0.1:$Puerto ..."
  $api = Start-Process $python -WorkingDirectory $backend -PassThru -NoNewWindow `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Puerto" `
    -RedirectStandardOutput (Join-Path $logs "api.out.log") `
    -RedirectStandardError (Join-Path $logs "api.err.log")

  $salud = $null
  for ($i = 0; $i -lt 180 -and -not $salud; $i++) {
    if ($api.HasExited) { throw "El backend se cerró. Revisa $logs\api.err.log" }
    try { $salud = Invoke-RestMethod "http://127.0.0.1:$Puerto/health" -TimeoutSec 2 } catch { Start-Sleep 1 }
  }
  if (-not $salud) { throw "El backend no respondió en 3 minutos. Revisa $logs\api.err.log" }
  Write-Host ("Backend listo: estado={0}, modo={1}, dispositivo={2}" -f $salud.status, $salud.mode, $salud.device)
  if ($salud.status -ne "ok") { Write-Warning "El modelo no cargó: $($salud.error)" }
  Write-Host "CORS: $env:ARGO_CORS_ORIGINS"

  if (-not $SinTunel) {
    $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cf) { $cf = "C:\Program Files (x86)\cloudflared\cloudflared.exe" }
    if (-not (Test-Path $cf)) { throw "Falta cloudflared: winget install --id Cloudflare.cloudflared" }

    $logTunel = Join-Path $logs "tunel.log"
    Remove-Item $logTunel -ErrorAction SilentlyContinue
    Write-Host "Abriendo túnel de Cloudflare ..."
    $tunel = Start-Process $cf -PassThru -NoNewWindow `
      -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Puerto" `
      -RedirectStandardOutput (Join-Path $logs "tunel.out.log") -RedirectStandardError $logTunel

    $url = $null
    for ($i = 0; $i -lt 60 -and -not $url; $i++) {
      Start-Sleep 1
      if (Test-Path $logTunel) {
        $m = Select-String -Path $logTunel -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
      }
    }
    if (-not $url) { throw "No obtuve la URL del túnel. Revisa $logTunel" }

    Write-Host ""
    Write-Host "  URL pública del backend: $url" -ForegroundColor Green
    Write-Host "  En Vercel: NEXT_PUBLIC_API_URL=$url  (y volver a desplegar el front)"
    Write-Host "  Prueba:    $url/health   |   documentación: $url/docs"
    Write-Host ""
  }

  Write-Host "Corriendo. Ctrl+C para detener."
  Wait-Process -Id $api.Id
}
finally {
  foreach ($p in @($tunel, $api)) {
    if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
  }
  Write-Host "Backend y túnel detenidos."
}
