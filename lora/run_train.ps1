$ErrorActionPreference = 'Stop'

$workspace = Split-Path -Parent $PSScriptRoot
Set-Location $workspace

& D:\anconda\envs\lora\python.exe -u ".\lora\train_lora_dinov3.py"
