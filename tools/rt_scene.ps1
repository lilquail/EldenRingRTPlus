# Launches a playable Elden Ring RT test profile with an isolated save per scene.
# Works via: .\quick-launch.cmd -Scene <Scene> [-PrepareOnly] [-RayReconstruction 0|1] [-CustomTracer 0|1]
param(
  [Parameter(Mandatory)]
  [ValidateSet('Cave','Forest','Cliff','Field','Dense','Grove','Rain','Night',
               'Siofra','Nokron','Mohgwyn','Leyndell','Roundtable','Catacombs','Liurnia','ShadowRealm','Custom')]
  [string]$Scene,
  [string]$SavePath,
  [string]$SaveDirectory,
  [string]$RuntimeDirectory,
  [string]$ScenePackage,
  [ValidateSet(-1, 0, 1)][int]$RayReconstruction = -1,
  [ValidateSet(-1, 0, 1)][int]$CustomTracer = -1,
  [switch]$PrepareOnly,
  [switch]$Describe
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$art = Join-Path $root 'build'

$scenes = @{
  Cave   = @('rt-ao/emissive-world/private-torch-seed.sl2', 'rt-ao/emissive-world/still')
  Forest = @('rt-ao/torch-shadow-fill/forest-lit.sl2',      'rt-scenes/scene-b-20261127-165715/environment-Cloudless')
  Cliff  = @('rt-ao/cliff-field/scene.sl2',                 'rt-scenes/scene-b-20261127-165715/environment-Cloudless')
  Field  = @('rt-tail/20261127-161630/seed/scene-a.sl2',    'rt-scenes/scene-b-20261127-165715/environment-Cloudless')
  Dense  = @('rt-scenes/scene-b-20261127-165715/scene-b.sl2', 'rt-scenes/scene-b-20261127-165715/environment-Cloudless')
  Grove  = @('rt-ao/flame-transport/roam-foot.sl2',         '')
  Rain   = @('rt-scenes/scene-b-20261127-165715/scene-b.sl2', 'rt-scenes/scene-b-20261127-165715/environment-Rain')
  Night  = @('rt-scenes/scene-b-20261127-165715/scene-b.sl2', 'rt-scenes/rtgi-destinations/Night')
}
foreach ($dest in 'Siofra','Nokron','Mohgwyn','Leyndell','Roundtable','Catacombs','Liurnia','ShadowRealm') {
  $scenes[$dest] = @('rt-ao/cliff-field/scene.sl2', "rt-scenes/rtgi-destinations/$dest")
}

if ($scenes.ContainsKey($Scene)) {
  if (!$SavePath) { $SavePath = Join-Path $art $scenes[$Scene][0] }
  if (!$ScenePackage -and $scenes[$Scene][1]) { $ScenePackage = Join-Path $art $scenes[$Scene][1] }
}
if (!$SavePath -or !(Test-Path -LiteralPath $SavePath -PathType Leaf)) {
  throw "Scene seed missing ($SavePath). Supply a local .sl2 with -Scene Custom -SavePath."
}
if ($ScenePackage) { $ScenePackage = (Resolve-Path -LiteralPath $ScenePackage).Path }
if ($Describe) {
  [pscustomobject]@{ scene = $Scene; seed = (Resolve-Path -LiteralPath $SavePath).Path; package = $ScenePackage } |
    ConvertTo-Json -Compress
  return
}

if (!$SaveDirectory) {
  $accounts = @(Get-ChildItem "$env:APPDATA/EldenRing" -Directory | Where-Object Name -Match '^\d+$')
  if ($accounts.Count -gt 1) {
    $projectAccounts = @($accounts | Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'EldenRingDLSS-Roam.sl2') })
    if ($projectAccounts.Count -eq 1) { $accounts = $projectAccounts }
  }
  if ($accounts.Count -ne 1) { throw 'Choose the intended Elden Ring account folder with -SaveDirectory.' }
  $SaveDirectory = $accounts[0].FullName
}
$SaveDirectory = (Resolve-Path -LiteralPath $SaveDirectory).Path

if (!$RuntimeDirectory) {
  $profiles = Join-Path $env:LOCALAPPDATA 'garyttierney/me3/config/profiles/natives'
  $RuntimeDirectory = @("$profiles/EldenRingDLSS-roam", "$profiles/EldenRingDLSS-dev", "$profiles/EldenRingDLSS",
                        "$art/rt-ao/emissive-world/native") |
    Where-Object { Test-Path "$_/ReShade64.asi" } | Select-Object -First 1
}
if (!$RuntimeDirectory -or !(Test-Path "$RuntimeDirectory/nvngx_dlss.dll")) {
  throw 'Supply -RuntimeDirectory pointing to the installed ReShade64.asi and DLSS runtimes.'
}

$addon = Join-Path $art 'EldenRingDLSS.addon64'
if (!(Test-Path -LiteralPath $addon)) { & "$root/build.ps1" | Out-Host }
if (Get-Process eldenring -ErrorAction SilentlyContinue) { throw 'Close the running game before launching another scene.' }

$play = Join-Path $art 'rt-play'
$native = Join-Path $play 'native'
$null = New-Item -ItemType Directory -Force $native
foreach ($file in Get-ChildItem -LiteralPath $RuntimeDirectory -File) {
  if ($file.Name -match '^(ReShade64\.asi|ReShade\.ini|nvngx_.*\.dll|sl\..*\.dll)$') {
    $dest = Join-Path $native $file.Name
    if (!(Test-Path -LiteralPath $dest) -or (Get-Item -LiteralPath $dest).LastWriteTimeUtc -ne $file.LastWriteTimeUtc) {
      Copy-Item -LiteralPath $file.FullName -Destination $dest
    }
  }
}
Copy-Item -LiteralPath $addon -Destination $native -Force

$ini = Join-Path $native 'EldenRingDLSS.ini'
if (!(Test-Path -LiteralPath $ini)) {
  $settings = (Get-Content "$root/package/EldenRingDLSS.ini" -Raw) -replace '(?m)^RayReconstruction=0', 'RayReconstruction=1'
  if ($settings -notmatch '(?m)^RtCustomTracer=') { $settings = $settings.TrimEnd() + "`r`nRtCustomTracer=1`r`n" }
  Set-Content -LiteralPath $ini -Value $settings -Encoding ascii
}
if ($RayReconstruction -ge 0 -or $CustomTracer -ge 0) {
  $settings = Get-Content -LiteralPath $ini -Raw
  if ($RayReconstruction -ge 0) {
    $settings = if ($settings -match '(?m)^RayReconstruction=') {
      $settings -replace '(?m)^RayReconstruction=\d+', "RayReconstruction=$RayReconstruction"
    } else { $settings.TrimEnd() + "`r`nRayReconstruction=$RayReconstruction`r`n" }
  }
  if ($CustomTracer -ge 0) {
    $settings = if ($settings -match '(?m)^RtCustomTracer=') {
      $settings -replace '(?m)^RtCustomTracer=\d+', "RtCustomTracer=$CustomTracer"
    } else { $settings.TrimEnd() + "`r`nRtCustomTracer=$CustomTracer`r`n" }
  }
  Set-Content -LiteralPath $ini -Value $settings -Encoding ascii
}

$saveName = "ERDLSS-RT-$Scene.sl2"
if ($Scene -eq 'Custom') {
  $saveName = 'ERDLSS-RT-' + (Get-FileHash -LiteralPath $SavePath).Hash.Substring(0, 12) + '.sl2'
}
$copy = Join-Path $SaveDirectory $saveName
if (!(Test-Path -LiteralPath $copy)) { [IO.File]::Copy((Resolve-Path -LiteralPath $SavePath).Path, $copy, $false) }

$profile = Join-Path $play ([IO.Path]::GetFileNameWithoutExtension($saveName) + '.me3')
$config = @(
  'profileVersion = "v1"',
  "savefile = `"$saveName`"",
  'start_online = false',
  '',
  '[[supports]]',
  'game = "eldenring"',
  '',
  '[[natives]]',
  'enabled = true',
  'load_early = true',
  "path = 'native/ReShade64.asi'"
)
if ($ScenePackage) {
  $path = $ScenePackage.Replace('\', '/').Replace('"', '\"')
  $config += @('', '[[packages]]', "id = 'scene'", "path = `"$path`"")
}
Set-Content -LiteralPath $profile -Value $config -Encoding utf8NoBOM
if ($PrepareOnly) { Write-Output $profile; return }

$quick = Join-Path $art 'quick-start/Release/EldenRingQuickStart.dll'
if (!(Test-Path -LiteralPath $quick)) { throw 'Run quick-launch.cmd -Scene to build the quick-start DLL.' }
& me3 launch --online=false -g eldenring -p $profile --native $quick
exit $LASTEXITCODE
