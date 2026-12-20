# AGENTS.md — EldenRingDLSS Development Guide

This repository builds `EldenRingDLSS.addon64`, a ReShade 6.8 Direct3D 12 add-on for **ELDEN RING** (App Ver. 1.17.1 / 1.17.2) that replaces the game's TAA with NVIDIA DLSS / DLAA (plus upscaling, Ray Reconstruction, Frame Generation, Reflex, wind/NPC motion vectors, native-size water SSR) and adds a Vanilla+ DXR 1.1 ray-tracing stack (Full-Res Closest-Hit RTAO, Physical Direct Sun, Native ER RT Local Light Shadows, 2-pass GGX RT Reflections with 5 cm Surface Cache & Layer 1 Screen History, Alpha-Aware RT, and a persistent expanded world TLAS).

---

## 1. Hard Operational Rules

- **Never build while `eldenring.exe` is running.** The build output (`build/EldenRingDLSS.addon64`) is symlinked directly into the game's active mod profile; linking fails or corrupts the binary if the game holds the DLL open. Always check first:
  ```powershell
  if (Get-Process -Name eldenring -ErrorAction SilentlyContinue) { "ER_RUNNING" } else { "ER_CLOSED" }
  ```
- **Never launch `eldenring.exe`.** In-game verification is always performed by the user.
- **Never commit or push** without explicit user confirmation (typically after live in-game verification).
- **Do not edit `third_party/`** (DLSS SDK, Streamline, NVAPI, ReShade headers, ImGui, MinHook).
- **Zero warnings policy:** MSVC compiles at `/W4 /permissive-` (C++20). Fix every compiler and shader warning before finishing.

---

## 2. Engineering & Code Hygiene Standards

- **Replace, don't pile on.** Fix root causes by replacing flawed logic in-place rather than layering workarounds, special-case branches, "smart" heuristics, or extra tuning sliders on top.
- **No legacy compatibility scaffolding.** When replacing an old system, format, or code path, delete the old path cleanly. Do **not** add shims, dual code paths, migration flags, or fallback branches to preserve compatibility with code that is being replaced.
- **Single source of truth.** Keep shared math, PBR, material decoding, sampling, ray bias, and D3D12 helpers in one canonical header (`rt_pbr.hlsli`, `rt_material.hlsli`, `rt_sampling.hlsli`, `rt_indirect_common.hlsli`, `rt_sun_common.hlsli`, `d3d12_util.hpp`, `pe_pattern.hpp`) rather than duplicating variants across passes.
- **Delete dead code immediately.** Remove unused functions, shaders, structs, INI keys, remote commands, and obsolete tests in the same change that supersedes them.
- **Keep UI & config lean.** Do not leave internal implementation details or temporary A/B diagnostic toggles in the overlay or `.ini` once a fix is verified.
- **Read live engine state over magic numbers.** Prefer reading actual engine constants (e.g., `l_rayGenCB` ray bias, `cbLightAccParam` camera matrices, `cbLight` sun data) instead of hardcoding empirical biases or hacks.
- **Prove fixes with focused tests.** Add targeted CPU or DXR 1.1 debug-layer GPU checks that directly verify the bug fix or physical invariant, reusing existing fixtures instead of duplicating boilerplate.

---

## 3. Build & Verification Commands

All builds use Ninja + MSVC x64 (Visual Studio 2022 Community). Wrap `cmake --build` with `vcvars64.bat`:

```powershell
# Build both the ReShade add-on and the regression executable
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake --build build --target EldenRingDLSS erdlss_regressions -j 8'

# Run CPU regression suite
.\build\erdlss_regressions.exe

# Run D3D12 GPU + DXR 1.1 regression suite (D3D12 debug layer enabled)
.\build\erdlss_regressions.exe --rt
```

### Shader Compilation (`CMakeLists.txt`)
Shaders compile to embedded C++ byte-array headers in `build/shaders/`:
- `shader(NAME FILE PROFILE ENTRY [DEFINES...])` — compiles SM 5.0 DXBC via `fxc`.
- `dxil_shader(NAME FILE PROFILE ENTRY [DEFINES...])` — compiles SM 6.x DXIL via `dxc -HV 2018`.
- `dxil_library(NAME FILE [PROFILE])` — compiles DXR shader libraries (`lib_6_3` / `lib_6_5`).
- **`SHADER_INCLUDES`**: If you add or include a new `.hlsli` file (like `src/rt_indirect_common.hlsli`), add it to `SHADER_INCLUDES` in `CMakeLists.txt` so Ninja automatically rebuilds dependent shaders.

---

## 4. Codebase Architecture & Module Map

### Core Add-on & Shared Infrastructure
| File(s) | Responsibility |
| --- | --- |
| `src/addon.cpp` | Lean ReShade add-on glue (~2.1k L): shared state definitions, D3D12/ReShade binding & state-restoration helpers, and top-level ReShade event dispatchers (`OnInitDevice`, `OnInitPipeline`, `OnDrawIndexed`, `OnDraw`, `OnDispatch`, `OnPresent`, `DllMain`). |
| `src/addon_state.hpp` | Internal shared header (`namespace erdlss::addon`) declaring shared structs (`Pass`, `CmdData`, `SceneParams`, etc.), `extern` state globals, inline templates (`EditBoundConstants`, `DualDraw`, `SsrWaterDraw`, `SsrMipDraw`), and cross-module prototypes. |
| `src/addon_config.{hpp,cpp}` | `AddonConfig` struct and `EldenRingDLSS.ini` load/save (shared with `RtSettings`). |
| `src/addon_pass.cpp` | Pipeline shader classification (`Classify` -> `Pass`), `cbSceneParam` readback, and material name identification. |
| `src/addon_dlss.cpp` | DLSS/TAA replacement (`ReplaceTaa`, `FinishUpscale`), Ray Reconstruction guide pass, stochastic AO upscale, vegetation mask, exposure, sharpening, chromatic aberration, object blur, and Frame Gen UI capture. |
| `src/addon_upscale.cpp` | Dynamic-resolution render-scale tracking, jitter counter validation, post-TAA buffer stretch, particle-size & viewport fixups, dual command-list GPU predication, and list-kind learning. |
| `src/addon_motion.cpp` | Grass/SpeedTree wind and enemy/NPC skinned motion-vector pipeline compilation, stream-output replay, and stats. |
| `src/addon_water_ssr.cpp` | Native-resolution water screen-space reflection hook orchestration (`StartSsrChain`, `SsrLitDraw`, `RedirectShaderResource`). |
| `src/addon_rt_as.cpp` | ER TLAS VA tracking, prop BLAS draw capture, RT module initializers, `MakeRtDrawHost` / `MakeRtRayGenHost`, and `OnCopyAccelerationStructure` / `OnBuildAccelerationStructure` / `OnDispatchRays`. |
| `src/addon_ui.cpp` | Main ReShade ImGui overlay (`OnOverlay`, `FrameGenerationOverlay`, `DrawWorldTileBordersOverlay`), hotkeys, screenshots, and remote command dispatcher (`OnReshadePresent`). |
| `src/cmd_state.{hpp,cpp}` | Native D3D12 command-list state tracking (RTVs, DSV, viewports, descriptor heaps/tables, resource barriers). |
| `src/descriptors.{hpp,cpp}` | Descriptor heap/CBV/SRV/UAV/root-signature tracking and CPU constant-buffer readback. |
| `src/d3d12_util.hpp` | **Shared D3D12 utilities:** `Release`, `AlignUp32/64/256/64K`, `Transition`, `UavBarrier`, `DepthSrvFormat`, `ColorSrvFormat`, `SrgbColorSrvFormat`, `WriteTex2DSrv/Uav`, `WriteNullSrv`, `WriteCubeSrv`, `WriteTlasSrv`, `WriteRawBufSrv/Uav`, `WriteStructBufSrv/Uav`, `MakeStaticSampler`, `CreateBuffer`, `CreateTex2D`, `CreateRenderTarget`, `CreateComputePso`, `CreateRootSignature/11`, `DeferredReleaseList`, `DeferredRetireQueue`. |
| `src/pe_pattern.hpp` | **Shared PE executable pattern scanner & SEH memory helper:** `FindUniqueExecPattern`, `GuardedCopy` (used by engine hooks). |
| `src/dred.{hpp,cpp}` | DRED breadcrumbs, `erdlss::Marker(...)`, and device-removed diagnostics. |
| `src/cpu_prof.hpp`, `src/gpu_profiler.{hpp,cpp}` | Low-overhead CPU RDTSC profiler and GPU timestamp profiler. |
| `src/diag_capture.{hpp,cpp}` | Multi-frame diagnostic PNG capture and lock-free event timeline ring buffer. |

### DLSS, Upscaling, Motion Vectors & Engine Fixes
| File(s) | Responsibility |
| --- | --- |
| `src/dlss.{hpp,cpp}` | NVIDIA NGX DLSS / DLAA / Ray Reconstruction lifecycle & evaluation. |
| `src/frame_generation.{hpp,cpp}` | NVIDIA Streamline DLSS-G Frame Generation + Reflex integration. |
| `src/reflex.{hpp,cpp}` | Standalone NVAPI Reflex sleep injection when Streamline is inactive. |
| `src/engine_resolution.*`, `src/render_scale.*`, `src/stretch.*`, `src/pre_lists.*` | Console dynamic-resolution hook, post-TAA viewport/constant fixes, GPU-predicated dual command lists. |
| `src/taa_jitter.*`, `src/rr_guides.*`, `src/ao_upscale.*` | TAA Halton jitter counter read, Ray Reconstruction G-buffer guide extraction, AO upscale. |
| `src/water_ssr.*`, `src/wind.*`, `src/wind_port.*`, `src/skin_motion.*`, `src/object_blur.*` | Native-res water SSR, grass/tree wind motion vectors, enemy/NPC skinned motion vectors, object-only motion blur. |
| `src/er_cpu_opt.{hpp,cpp}` | Engine parallel worker job-list optimization (`O(N^2)` -> `O(N)`). |

### Ray Tracing Pipeline & Acceleration Structures
| File(s) | Responsibility |
| --- | --- |
| `src/rt_settings.hpp` | All RT runtime parameters (`RtSettings` atomics). |
| `src/rt_pipeline.*`, `src/rt_raygen_route.*`, `src/rt_extra_pass.*` | State-object augmentation, custom blue-noise shadow/AO raygen routing, extra ray passes. |
| `src/rt_as_schedule.*`, `src/rt_blas_arena.*`, `src/rt_blas_batch.*`, `src/rt_blas_hooks.*`, `src/rt_blas_scratch.*` | Distance-tiered BLAS refit throttling, BLAS arena allocation, batched BLAS builds & D3D12 hook plumbing. |
| `src/rt_tlas_add.{hpp,cpp}` | Unified persistent `fixed_tlas_` builder combining native ER BLASes (with sticky static retention) and custom Prop/Terrain BLASes. |
| `src/rt_prop_blas.{hpp,cpp}`, `src/rt_prop_blas_sync.cpp`, `src/rt_prop_blas_chunks.cpp`, `src/rt_prop_blas_internal.hpp`, `src/rt_prop_capture.*`, `src/rt_prop_dump.*` | Depth-pass static prop/terrain geometry capture, floating-origin chunk tracking, persistent BLAS builds, and prop dumping. |
| `src/rt_category_map.*`, `src/rt_lod_hook.*`, `src/rt_range_hook.*` | Material/category classification and engine RT LOD/range hooks. |

### RT Lighting, Secondary-Hit Shading & Shaders
| File(s) | Responsibility |
| --- | --- |
| `src/rt_draw_hooks.{hpp,cpp}` | LightAcc deferred pass hooks extracted from `addon.cpp`: shared `RtDeferredFrame` capture, RT sun dispatch, RT local light dispatch, envmap capture, hit-scene light extraction, Full-Res RTAO + GGX reflections + composite HDR capture. |
| `src/rt_sun.{hpp,cpp,hlsl}`, `src/rt_sun_common.hlsli` | Physical Direct Sun replacing `GXLightAcc_DDirLightShadowed1` in-place (0.53° solar disk, alpha-cutout traversal, ER-matched back-face culling + live `l_rayGenCB` bias, `geomN` terminator, wrap-SSS/transmittance). |
| `src/rt_local.{hpp,cpp,hlsl}` | Native ER RT Local Light Shadows replacing `GXRend_TileBasedLighting` (`t59..t62`) and hero point/spot lights (`b1`) in-place (Frostbite sphere form factor, Turquin GGX, RIS shadows, alpha cutouts, transmittance). |
| `src/rt_indirect.{hpp,cpp,hlsl}`, `src/rt_indirect_common.hlsli` | Vanilla+ Full-Res Closest-Hit RTAO + 2-pass opaque GGX RT Reflections sharing Layer 1 Screen History (`prev_hdr_`/`prev_depth_`), `RtSurfaceCache`, `RtEnvMap`, and DLSS-RR `SpecularHitDistance`. |
| `src/rt_surface_cache.{hpp,cpp,hlsl,hlsli}` | SM 6.6 5 cm floating-origin-invariant off-screen surface material & `t8` emission cache. |
| `src/rt_pbr.hlsli`, `src/rt_material.hlsli`, `src/rt_sampling.hlsli`, `src/rt_er_light.hlsli`, `src/rt_light_sampling.hlsli` | Canonical shared HLSL headers for Turquin GGX + Fresnel diffuse + Beer-Lambert transmittance, G-buffer material decode, RNG/ONB/ray-origin bias, ER point/spot decode, and weighted RIS light sampling. |
| `src/rt_envmap.{hpp,cpp,hlsl}` | Directional environment cubemap bake, mip downsample, and sky/exposure calibration. |
| `src/rt_hit_scene.{hpp,cpp,hlsl}`, `src/rt_hit_geometry.hlsli`, `src/rt_hit_scene_internal.hpp`, `src/rt_native_material.cpp`, `src/rt_hit_scene_albedo.cpp`, `src/rt_hit_scene_alpha.cpp`, `src/rt_hit_scene_lights.cpp` | Secondary-hit geometry/bindless VB+IB+transform tables, native/prop material binding, zero-transition albedo palette baking, alpha-cutout traversal, and GPU sun/hero/tile light extraction. |
| `src/rt_debug_display.*`, `src/rt_debug_hooks.*`, `src/rt_timer.*` | Fullscreen RT debug visualizer, debug pass hooks, and per-stage GPU timer queries. |

### UI & Remote Commands
| File(s) | Responsibility |
| --- | --- |
| `src/rt_overlay.{hpp,cpp}` | Modular ImGui RT controls (`DrawRtControls` split into per-section helpers) & live GPU/CPU telemetry. |
| `src/rt_tile_overlay.{hpp,cpp}` | 3D projected world-tile & 32 m floating-origin border HUD drawn on ImGui's background draw list. |
| `src/rt_remote.{hpp,cpp}` | Localhost/command-file remote control interface for automated testing and live parameter toggling. |

### Regression Tests (`tests/`)
| File(s) | Scope |
| --- | --- |
| `tests/regressions.cpp` | Main test runner + CPU addon regression tests (**directly `#include "../src/addon.cpp"`**). |
| `tests/rt_test_fixture.{hpp,cpp}` | Shared D3D12 debug-layer device/queue/command-list harness and check macros. |
| `tests/rt_blas_tests.cpp` | BLAS batching, hazards, replay, and fence recycling. |
| `tests/rt_feature_tests.cpp` | Entry point `CheckRtGpuSuite`, PBR/geometry probes, and RT feature checks. |
| `tests/rt_pipeline_tlas_tests.cpp` | RT pipeline state objects, extra passes, debug display, and TLAS add-on. |
| `tests/rt_d3d12_hooks_tests.cpp` | Native D3D12 hook state & scheduling checks. |
| `tests/rt_surface_tests.cpp` | 5 cm `RtSurfaceCache` GPU tests. |
| `tests/rt_indirect_tests.cpp` | Full-Res RTAO, GGX Reflections, `SpecularHitDistance`, `RrGuides::PatchSkyAlbedo`, and +32 m snap GPU tests. |
| `tests/rt_sun_tests.cpp` | Physical Direct Sun visibility, alpha cutouts, back-face culling, `geomN` bevels, wrap-SSS/transmittance, and solar disk penumbra GPU tests. |
| `tests/rt_local_tests.cpp` | Native ER RT Local Light Shadows parity, RIS convergence, alpha cutouts, fixture clearance, and transmittance GPU tests. |
| `tests/rt_hit_scene_tests.cpp` | Secondary-hit bindless geometry, albedo baking, and light extraction. |
| `tests/rt_prop_blas_tests.cpp` | Persistent static prop/terrain BLAS capture & floating-origin chunks. |

---

## 5. Critical Invariants & Pitfalls

1. **`tests/regressions.cpp` includes `../src/addon.cpp` directly.**
   - Every `.cpp` referenced by `src/addon.cpp` (including all `src/addon_*.cpp` modules) MUST be listed in `ERDLSS_RUNTIME_SOURCES` in `CMakeLists.txt` so both `EldenRingDLSS` and `erdlss_regressions` link it.
   - Add-on internal modules (`src/addon_*.cpp`) share state via `src/addon_state.hpp` (`namespace erdlss::addon`); standalone reusable RT modules (`RtDrawHost`, `RtRemoteContext`, `RtRayGenHost`) receive dependencies through a lightweight host struct so they remain decoupled and directly unit-testable.

2. **ImGui in separate `.cpp` translation units.**
   - Always include headers in this exact order:
     ```cpp
     #define ImTextureID ImU64
     #include <imgui.h>
     #include <reshade.hpp>
     ```
   - `<reshade.hpp>` wires ImGui calls to ReShade's inline function-table shims. Omitting it causes `LNK2019` unresolved external symbols in both targets.

3. **`ImGui::SliderFloat` format strings.**
   - Always include a `%` float format specifier (e.g. `"%.2f"`, `"%.0f m"`). A literal string without `%` crashes ImGui at runtime.

4. **Never call `IUnknown::Release()` while holding a resource/device mutex.**
   - Releasing a COM object can synchronously trigger ReShade's `OnDestroyResource` callback on the same thread and deadlock.
   - Always collect objects to release (e.g. via `DeferredReleaseList` declared before the lock or `DeferredRetireQueue::CollectInto` / `DrainInto`), unlock the mutex, and release afterward.

5. **Parallel command-list recording & zero-transition discipline.**
   - Elden Ring records command lists across multiple worker threads concurrently.
   - Never rely on `g_scene` camera state from another thread inside deferred lighting passes when `cbLightAccParam` (`b0`) is bound on the current command list (`CaptureLightAccFrame` / `ReadLightAccCamera`).
   - Avoid transitioning game-owned textures unless strictly required, and always restore exact prior states (and call `restore_taa_state` after injecting custom draws/dispatches into a game command list).

6. **Elden Ring Coordinate & RT Conventions.**
   - **Depth:** Reversed-Z (`1.0` = near, `0.0` = far/sky).
   - **Floating origin:** The engine snaps world coordinates in multiples of 8 / 16 / 32 / 256 m as the player moves. Always feed `RtPropBlas::GetOriginAccum` into world-space caches (`RtIndirect`, `RtSurfaceCache`, `RtTileOverlay`, and DLSS-RR `WorldToView`).
   - **Persistent TLAS VA:** `RtTlasAdd` maintains a single persistent `fixed_tlas_` GPU virtual address so cached SRV descriptors and `RtHitScene` remain synchronized across frames.
   - **Reuse shared helpers:** Use `src/d3d12_util.hpp` for D3D12 views/barriers/textures/PSOs/retirement and `src/pe_pattern.hpp` for executable pattern scans instead of adding local copies.
