# Packs a release zip from the built add-on: dist\EldenRingRTPlus-<release>.zip with an me3 profile, the add-on folder
# (add-on, NVIDIA's release DLSS DLLs, default settings) and the licenses. ReShade is not included; the user adds
# ReShade64.asi (INSTALL.txt). Build first (build.ps1); the upstream base version comes from CMakeLists.txt.
$ErrorActionPreference = 'Stop'

$root = Resolve-Path (Join-Path $PSScriptRoot '..')
$version = [regex]::Match((Get-Content (Join-Path $root 'CMakeLists.txt') -Raw), 'project\(EldenRingDLSS VERSION ([\d.]+)').Groups[1].Value
$addon = Join-Path $root 'build\EldenRingDLSS.addon64'
if ((Get-Item $addon).VersionInfo.FileVersion -ne $version) { throw "build\EldenRingDLSS.addon64 is not version $version; run build.ps1." }

$releaseId = 'Preview1'
$releaseLabel = 'RT+ Preview 1'
$name = "EldenRingRTPlus-$releaseId"
$stage = Join-Path $root "dist\$name"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
$folder = Join-Path $stage 'EldenRingRTPlus'
$licenses = Join-Path $stage 'licenses'
New-Item -ItemType Directory -Force $folder, $licenses | Out-Null

$package = Join-Path $root 'package'
Copy-Item (Join-Path $package 'EldenRingRTPlus.me3') $stage
(Get-Content (Join-Path $package 'INSTALL.txt') -Raw).Replace('@VERSION@', $version).Replace('@RELEASE_LABEL@', $releaseLabel) |
  Set-Content (Join-Path $stage 'INSTALL.txt') -Encoding utf8NoBOM -NoNewline
Copy-Item $addon, (Join-Path $package 'EldenRingDLSS.ini'), (Join-Path $package 'ReShade.ini') $folder
Copy-Item (Join-Path $root 'third_party\dlss\bin\rel\nvngx_dlss.dll'), (Join-Path $root 'third_party\dlss\bin\rel\nvngx_dlssd.dll') $folder
# Streamline for frame generation (tools\fetch_streamline.ps1): NVIDIA's signed DLLs as they come.
$streamline = Join-Path $root 'third_party\streamline'
foreach ($dll in 'sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll', 'nvngx_dlssg.dll') {
  Copy-Item (Join-Path $streamline "bin\$dll") $folder
}

Copy-Item (Join-Path $root 'LICENSE') (Join-Path $licenses 'LICENSE.txt')
Copy-Item (Join-Path $root 'third_party\dlss\LICENSE.txt') (Join-Path $licenses 'NVIDIA-RTX-SDKs-LICENSE.txt')
Copy-Item (Join-Path $root 'third_party\reshade\LICENSE.md') (Join-Path $licenses 'ReShade-LICENSE.md')
Copy-Item (Join-Path $root 'third_party\imgui\LICENSE.txt') (Join-Path $licenses 'ImGui-LICENSE.txt')
Copy-Item (Join-Path $root 'third_party\nvapi\License.txt') (Join-Path $licenses 'NVAPI-LICENSE.txt')
Copy-Item (Join-Path $root 'third_party\minhook\LICENSE.txt') (Join-Path $licenses 'MinHook-LICENSE.txt')
# Streamline's own license; nvngx_dlssg.dll comes under the RTX SDKs license above, Reflex under its own.
Copy-Item (Join-Path $streamline 'LICENSE.txt') (Join-Path $licenses 'Streamline-LICENSE.txt')
Copy-Item (Join-Path $streamline 'reflex.license.txt') (Join-Path $licenses 'Reflex-LICENSE.txt')

$zip = Join-Path $root "dist\$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -CompressionLevel Optimal
Get-Item $zip | Select-Object Name, Length
(Get-FileHash $zip -Algorithm SHA256).Hash
