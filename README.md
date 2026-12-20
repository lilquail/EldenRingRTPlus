# Elden Ring RT+ (`RT+ Preview 1`)

**Vanilla+ DXR 1.1 Ray Tracing & NVIDIA DLSS for ELDEN RING**. A fork of [Elden Ring DLSS](https://github.com/masonpetrosky/EldenRingDLSS) by Mason Petrosky (based on upstream `0.4.1`).

This mod is hopefully an improvement of Elden Ring's RT that adds new and cool effects whilst being more performant than vanilla! Waow!!!
Works as a ReShade add-on and comes with 3 quality presets.

> **"Mandatory offline only disclaimer":** Run ELDEN RING without Easy Anti-Cheat (for example through [me3](https://github.com/garyttierney/me3)).
>
> **Note:** This project is provided **as-is** and is **not actively maintained**. Feel free to fork it or build on top of it!

---

## Features

### New in Elden Ring RT+ (Vanilla+ DXR 1.1 Ray Tracing)
Requires ELDEN RING's in-game **Ray Tracing Quality** enabled in Graphics Settings (DLSS and all non-RT features continue working cleanly when Game RT is off).

- **Enhanced Ambient Occlusion:** Full-resolution AO instead of the half-res AO that Vanilla ER has — still the same speed or faster! Has alpha-tested foliage support which basically means it lets light through leaves so bushes don't get unnaturally dark! Automatically skips the game's built-in half-res RTAO pass and denoiser while active.
- **Better Sun & Sun Shadows:** Soft (or hard!) shadows controlled by a degrees slider. `0.53°` is the default (the real angular width of the sun, giving natural soft shadows), or if you put it to `0.00°` you get razor-sharp shadows! The new sun also has better specular details and a lot better performance than vanilla shadows (automatically skipping the game's built-in sun shadow pass). You can also remove the artificial shadow fill that makes characters look illuminated at all times.
- **Local Light Shadows:** RT Shadows for torches, lanterns, braziers, and spell lights. Also replaces the pixelated lighting that the grace in the Roundtable Hold has and similar light sources! Yay!
- **Hybrid Glossy Reflections (Opaque):** Cool new reflections that remove the silly "sheen" that a lot of textures have! Makes wet stone, armor, metal, and marble look a lot more like they're part of the scene! They aren't mirror reflections though, so it doesn't make water reflect your character and stuff sadly...
- **Foliage Translucency:** Makes grass and leaves let light through! Works for the RT Sun and RT Local Lights.
- **Various Improvements & Engine Optimizations:**
  - More geometry in the RT scene which makes distant structures cast shadows! Vanilla has a cutoff at 110 m and this adds stuff beyond that, plus extra stuff like bones on the ground, and lets off-screen geometry cast shadows too!
  - Extended tree shadow range! Gives trees shadows beyond the vanilla limit! Pretty CPU intensive because of ER's animations, so there is a slider to change the distance where trees stop being animated.
  - Biggest performance optimization in forests is the batched animated BLAS refits! Saves a looooot of performance because it lets the GPU animate the RT geometry in batches!
  - Includes an engine parallel job-list CPU optimization (`OptimizeEngineJobList`) to cut down CPU overhead.

### DLSS (from Mason Petrosky's Elden Ring DLSS)
- **DLSS / DLAA & Upscaling:** Replaces TAA with DLSS!
- **DLSS Ray Reconstruction:** DLSS-RR to denoise the RT effects together. Pretty expensive performance-wise, but worth it I think!
- **DLSS Frame Generation & NVIDIA Reflex:** Frame generation and Reflex!
- **Vegetation & Character Motion Vectors + Native Water SSR:** Generates missing motion vectors for swaying grass, trees, enemies, and NPCs so DLSS stays sharp in motion, and keeps water reflections at native detail while upscaling.
- **Image Quality Controls:** Lets you toggle chromatic aberration in-game and object-only motion blur! :D

---

## Presets

Press **F8** or use **Ray Tracing -> Enable RT+** in the ReShade add-on menu to compare your preset with the game's own ray tracing. Press again to restore your settings.

With RT+ off, the game handles lighting, denoising, geometry range and BLAS updates. DLSS, Ray Reconstruction, Frame Generation, render scale and the CPU job optimization keep their current settings. The add-on stays loaded and existing static BLASes can remain in memory. For comparisons, hold the camera still and allow a few seconds after each switch for geometry and frame times to settle. The live GPU profiler starts a fresh average at each switch.

| Setting | Performance | Balanced *(default)* | Quality |
| --- | --- | --- | --- |
| Enhanced Ambient Occlusion | On (`6 m`, `100%`) | On (`6 m`, `100%`) | On (`6 m`, `100%`) |
| Sun Shadows | On (`0.53°`, `All`) | On (`0.53°`, `All`) | On (`0.53°`, `All`) |
| Local Light Shadows | Off | On (`1 ray/px`) | On (`2 rays/px`) |
| Hybrid Glossy Reflections (Opaque) | Off | On (`0.65` rough, `200 m`) | On (`0.85` rough, `400 m`) |
| Foliage & Cloth Translucency | Off | On | On |
| Expanded World Geometry | `250 m` (props) | `1000 m` (props + cliffs) | `All` (props + cliffs) |
| Tree Shadow Range / Wind Freeze | `120 m` / `50 m` | `180 m` / `60 m` | `250 m` / `80 m` |
| Distant Foliage Refit Throttle | Every 2 frames (`20–50 m`) | Every frame | Every frame |

---

## Requirements

- Windows 10/11, an NVIDIA RTX GPU with DXR 1.1 and SM 6.6+ support. Frame Generation requires RTX 40/50 and Hardware-Accelerated GPU Scheduling.
- ELDEN RING (Steam), App Ver. `1.17.2` or `1.17.1` (`eldenring.exe` `2.7.2.0` or `2.7.1.0`).
- [ReShade](https://reshade.me) 6.8 or newer **with full add-on support**.
- [me3 (ModEngine3)](https://github.com/garyttierney/me3) or another offline loader without Easy Anti-Cheat.
- To build from source: Visual Studio 2022+ (MSVC x64, C++20), CMake, Ninja, Windows SDK (`fxc`, `dxc`), and PowerShell 7.

---

## Installing

1. Download `EldenRingRTPlus-Preview1.zip` and extract it (e.g., into `%LOCALAPPDATA%\garyttierney\me3\config\profiles`). It uses its own `EldenRingRTPlus/` folder and `EldenRingRTPlus.me3` profile so it will not overwrite an existing `EldenRingDLSS` install.
2. Extract `ReShade64.dll` from the ReShade 6.8+ **full add-on support** installer (open the `.exe` with 7-Zip), place it inside the `EldenRingRTPlus` folder, and rename it to `ReShade64.asi`.
3. Launch offline via `EldenRingRTPlus.me3` (do not load both upstream `EldenRingDLSS` and `EldenRingRTPlus` in the same profile).
4. Press **Home** in game -> **Add-ons** -> **Elden Ring RT+** to adjust settings, or **F9** to toggle DLSS.

See [`package/INSTALL.txt`](package/INSTALL.txt) for full install, troubleshooting, and uninstall instructions, and [`CHANGELOG.md`](CHANGELOG.md) for release history.

---

## Building & Testing

```powershell
pwsh tools/fetch_dlss_sdk.ps1      # NVIDIA DLSS SDK headers, static lib, and DLLs (third_party/dlss)
pwsh tools/fetch_nvapi.ps1         # NVIDIA NVAPI for standalone Reflex (third_party/nvapi)
pwsh tools/fetch_streamline.ps1    # NVIDIA Streamline for Frame Generation (third_party/streamline)
pwsh build.ps1 -Tests              # builds EldenRingDLSS.addon64 + erdlss_regressions.exe and runs CPU checks
.\build\erdlss_regressions.exe --rt  # runs D3D12 debug-layer + DXR 1.1 GPU regression suite
pwsh tools/package.ps1             # creates dist\EldenRingRTPlus-Preview1.zip
```

> Always close `eldenring.exe` before building or deploying (the add-on binary is locked while the game runs).

---

## Settings (`EldenRingDLSS.ini`)

All player-facing settings are editable live in the ReShade overlay and saved to `EldenRingDLSS.ini`. Shipped Balanced defaults live in [`package/EldenRingDLSS.ini`](package/EldenRingDLSS.ini):

| Key | Packaged Default | Meaning |
| --- | --- | --- |
| `Enabled` | `1` | DLSS on (`1`) or game TAA (`0`). `F9` toggles and saves. |
| `Preset` / `RrPreset` | `0` / `0` | DLSS SR preset (`0` default, `5` E, `10` J, `11` K, `12` L, `13` M) and RR preset (`0` F/RR2, `4` D, `5` E, `6` F). |
| `RenderScale` | `1.00` | Render resolution scale per axis (`0.33`–`1.00`; `1.00` = DLAA, `0.67` Quality, `0.58` Balanced, `0.50` Performance). |
| `RayReconstruction` | `1` | DLSS Ray Reconstruction while Game RT is active. |
| `GameSharpening` / `SharpenStrength` | `0` / `0.25` | Apply game TAA sharpening on top of DLSS (`0.00`–`0.50`). |
| `FrameGeneration` / `Reflex` | `0` / `0` | DLSS Frame Generation (`0`, `2`–`6`, `-1` dynamic; restart to enable) and NVIDIA Reflex. |
| `WindMotion` / `WindTrees` / `NpcMotion` | `1` / `1` / `1` | Motion vectors for grass/bushes, SpeedTree trees, and enemies/NPCs/animals. |
| `WaterReflections` / `ChromaticAberration` / `ObjectBlur` | `1` / `1` / `0` | Native-resolution water SSR, game chromatic aberration, and object-only motion blur. |
| `RtAo` / `RtAoRadius` / `RtAoStrength` | `1` / `6.00` / `1.00` | Full-res first-hit binary RTAO (`1`–`30 m` base radius, scales to `150 m` on far landmarks; automatically skips ER's half-res RTAO + denoiser). |
| `RtSun` / `RtSunVisMode` / `RtSunAngularDeg` / `RtSunMaxDist` / `RtSunDropFakeFill` | `1` / `2` / `0.53` / `0.00` / `1` | Physical soft sun shadows (`RtSunMaxDist=0` = unlimited `All`; automatically skips ER's sun shadow pass + denoiser while tracing). |
| `RtLocal` / `RtLocalRays` | `1` / `1` | RT local light shadows (`1` or `2` rays/px). |
| `RtRefl` / `RtReflBlend` / `RtReflMaxRoughness` / `RtReflMaxDist` / `RtReflScreenHistory` / `RtReflSurfaceCache` | `1` / `1.00` / `0.65` / `200.00` / `1` / `1` | Hybrid glossy reflections on opaque surfaces. |
| `RtTransmittance` | `1` | Backlit sun & local-light transmittance on foliage, grass, and cloth. |
| `RtAddStaticProps` / `RtStaticPropsRange` / `RtPropsIncludeTerrain` / `RtPropsKeepOffscreen` / `RtPropsMergeChunks` | `1` / `1000.00` / `1` / `1` / `1` | Expanded static world geometry (`RtStaticPropsRange=0` = unlimited `All`). |
| `RtActivateRange` / `RtBakeTreesDist` | `180.00` / `60.00` | Extended tree shadow range (`0`–`600 m`) and distant tree wind freeze (`0`–`300 m`). |
| `RtBlasBatchMode` / `RtBlasGroupCap` / `RtRefitEvery` / `RtDistNear` / `RtDistFar` | `3` / `128` / `1` / `0.00` / `50.00` | Batched BLAS refits and optional distant foliage refit throttling. |
| `OptimizeEngineJobList` | `1` | Fixes an `O(N²)` CPU worker job-list bottleneck in `eldenring.exe`. |

---

## Known Limitations

- **Game version specific:** Engine pattern hooks target Steam App Ver. `1.17.1` / `1.17.2`; future game updates may fall back safely to DLAA / vanilla behavior (logged in `ReShade.log`).
- **Reflections:** Hybrid Glossy Reflections enhance opaque glossy surfaces using screen history + simplified off-screen geometry/cache. So not full 1:1 mirror RT reflections or ray-traced water.
- **Frame Generation:** Not available under Wine/Proton; pauses when the game window loses focus.
- **Exit WER report:** ELDEN RING's known benign shutdown crash report predates this add-on.

## Research & Developer Notes

- [`docs/recon.md`](docs/recon.md) — Engine reverse-engineering log (TAA, motion vectors, dynamic resolution, post-processing).
- [`docs/raytracing.md`](docs/raytracing.md) — Elden Ring's native RT pipeline, BLAS refits, and Ray Reconstruction notes.
- [`docs/mesh-lods.md`](docs/mesh-lods.md) — FLVER / RT BLAS LOD analysis.
- Remote dev commands (`remote.txt` -> `remote.done` via `tools/remote.ps1`): see `OnReshadePresent` in [`src/addon_ui.cpp`](src/addon_ui.cpp) and `TryHandleRtRemoteCommand` in [`src/rt_remote.cpp`](src/rt_remote.cpp).

## Support & Bug Reports

This mod is provided **as-is** and is **not actively maintained**, so fixes and updates for future game patches aren't guaranteed. If you share feedback or issues on the Elden Ring RT+ release page, attaching `EldenRingRTPlus\ReShade.log`, your GPU, driver version, resolution, and settings helps others help out. **Please do not report RT+ issues to the upstream Elden Ring DLSS repository.**

---

## Credits & Licenses

- **Elden Ring RT+** by Leputen IV (MIT License, [`LICENSE`](LICENSE)).
- Original project: **[Elden Ring DLSS](https://github.com/masonpetrosky/EldenRingDLSS)** by Mason Petrosky (MIT License, [`LICENSE`](LICENSE)).
- [ReShade](https://reshade.me) add-on headers by Patrick Mours (`third_party/reshade`, BSD-3-Clause / MIT).
- [Dear ImGui](https://github.com/ocornut/imgui) headers (`third_party/imgui`, MIT).
- [MinHook](https://github.com/TsudaKageyu/minhook) (`third_party/minhook`, BSD-2-Clause).
- [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) (NVIDIA RTX SDKs License), NVIDIA NVAPI (MIT), and NVIDIA Streamline (MIT) — fetched via `tools/fetch_*.ps1`.

Not affiliated with or endorsed by FromSoftware, Bandai Namco, or NVIDIA. ELDEN RING is a trademark of its owners; NVIDIA and DLSS are trademarks of NVIDIA Corporation.
