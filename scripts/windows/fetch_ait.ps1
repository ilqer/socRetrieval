# Downloads the AIT-LDS archives without packet captures from Zenodo into <data root>\ait_lds,
# resuming partial files and checking each MD5. -DataRoot: default $env:BAKEOFF_DATA_ROOT, else
# $HOME\bakeoff-data.
param([string]$DataRoot)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\common.ps1"
$dest = "$(Resolve-DataRoot $DataRoot)\ait_lds"
New-Item -ItemType Directory -Force $dest | Out-Null
$r = Invoke-RestMethod https://zenodo.org/api/records/19483937
$files = $r.files | Where-Object { $_.key -like '*_no-pcaps.zip' }
foreach ($f in $files) {
    $out = Join-Path $dest $f.key
    $want = $f.checksum -replace '^md5:', ''
    if ((Test-Path $out) -and ((Get-Item $out).Length -eq $f.size) -and ((Get-FileHash $out -Algorithm MD5).Hash.ToLower() -eq $want)) {
        Write-Output "ok (already) $($f.key)"; continue
    }
    for ($try = 1; $try -le 5; $try++) {
        & curl.exe -L -sS --retry 5 --retry-delay 10 -C - -o $out $f.links.self
        if ((Test-Path $out) -and (Get-Item $out).Length -eq $f.size) { break }
        Write-Output "retry $try $($f.key)"
    }
    $got = (Get-FileHash $out -Algorithm MD5).Hash.ToLower()
    if ($got -ne $want) { throw "MD5 mismatch $($f.key): $got != $want" }
    Write-Output "ok $($f.key) $($f.size)"
}
Write-Output "ALL DONE"
