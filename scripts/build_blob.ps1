param(
    [Parameter(Mandatory = $true)]
    [string]$InputMlir,
    [Parameter(Mandatory = $true)]
    [string]$OutputBlob,
    [string]$VpuxBinDir = ".",
    [string]$Arch = "NPU40XX"
)

$ErrorActionPreference = "Stop"

$vpuxOpt = Join-Path $VpuxBinDir "vpux-opt.exe"
$vpuxTranslate = Join-Path $VpuxBinDir "vpux-translate.exe"
$elfMlir = [System.IO.Path]::ChangeExtension($OutputBlob, ".elf.mlir")

Write-Host "[1/2] Lowering $InputMlir -> NPU ELF dialect ($Arch)..."
& $vpuxOpt "--vpu-arch=$Arch" "--default-hw-mode" $InputMlir -o $elfMlir

Write-Host "[2/2] Exporting vpux-elf binary blob -> $OutputBlob"
& $vpuxTranslate "--vpu-arch=$Arch" "--export-ELF" $elfMlir -o $OutputBlob

Write-Host "Done: $OutputBlob"
