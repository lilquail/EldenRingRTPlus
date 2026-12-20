cmake_minimum_required(VERSION 3.24)
project(EldenRingDLSS VERSION 0.4.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_compile_definitions(UNICODE _UNICODE)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive-> /utf-8)

# NVIDIA's DLSS SDK is downloaded by tools/fetch_dlss_sdk.ps1 and stays under NVIDIA's license.
set(DLSS_SDK_DIR ${CMAKE_SOURCE_DIR}/third_party/dlss CACHE PATH "NVIDIA DLSS SDK directory")
if(NOT EXISTS ${DLSS_SDK_DIR}/lib/nvsdk_ngx_s.lib)
  message(FATAL_ERROR "DLSS SDK not found in ${DLSS_SDK_DIR}. Run tools/fetch_dlss_sdk.ps1 first.")
endif()
# NVIDIA's NVAPI (MIT, Reflex low-latency sleep), downloaded by tools/fetch_nvapi.ps1.
set(NVAPI_DIR ${CMAKE_SOURCE_DIR}/third_party/nvapi)
if(NOT EXISTS ${NVAPI_DIR}/amd64/nvapi64.lib)
  message(FATAL_ERROR "NVAPI not found in ${NVAPI_DIR}. Run tools/fetch_nvapi.ps1 first.")
endif()
# NVIDIA's Streamline SDK (MIT; DLSS Frame Generation), downloaded by tools/fetch_streamline.ps1. Only its headers are
# used at build time: the add-on loads sl.interposer.dll at run time.
set(STREAMLINE_DIR ${CMAKE_SOURCE_DIR}/third_party/streamline)
if(NOT EXISTS ${STREAMLINE_DIR}/include/sl.h)
  message(FATAL_ERROR "Streamline not found in ${STREAMLINE_DIR}. Run tools/fetch_streamline.ps1 first.")
endif()

# ReShade API headers (native command-list state tracking lives in src/cmd_state.cpp).
add_library(reshade_utils INTERFACE)
target_include_directories(reshade_utils INTERFACE third_party/reshade)

# MinHook (BSD-2-Clause): x64 inline function hooks (RT scene-gather range hook).
add_library(minhook STATIC
            third_party/minhook/src/buffer.c
            third_party/minhook/src/hook.c
            third_party/minhook/src/trampoline.c
            third_party/minhook/src/hde/hde64.c)
target_include_directories(minhook PUBLIC third_party/minhook/include)
target_compile_options(minhook PRIVATE /W0)

# Shaders are compiled to DXBC headers with the Windows SDK's fxc: shader(<symbol> <file> <profile> <entry> [defines])
# writes ${SHADER_DIR}/<symbol>.h with the bytecode array <symbol>. dxil_shader() does the same with the SDK's dxc
# for shaders that join the game's own (DXIL) shaders in one pipeline; dxc signs them with the dxil.dll next to it.
find_program(FXC fxc REQUIRED)
get_filename_component(SDK_BIN_DIR ${FXC} DIRECTORY)
find_program(DXC dxc HINTS ${SDK_BIN_DIR} NO_DEFAULT_PATH)
find_program(DXC dxc REQUIRED)
set(SHADER_DIR ${CMAKE_BINARY_DIR}/shaders)
set(SHADER_HEADERS)
set(SHADER_INCLUDES src/wind_common.hlsli src/rt_hit_geometry.hlsli src/rt_surface_cache.hlsli src/rt_material.hlsli src/rt_light_sampling.hlsli src/rt_er_light.hlsli src/rt_pbr.hlsli src/rt_sampling.hlsli src/rt_sun_common.hlsli src/rt_indirect_common.hlsli)
function(shader symbol file profile entry)
  set(defines)
  foreach(define ${ARGN})
    list(APPEND defines /D ${define})
  endforeach()
  set(header ${SHADER_DIR}/${symbol}.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
    COMMAND ${FXC} /nologo /T ${profile} /E ${entry} /O3 ${defines} /Vn ${symbol} /Fh ${header}
            ${CMAKE_SOURCE_DIR}/src/${file}
    DEPENDS src/${file} ${SHADER_INCLUDES}
    VERBATIM)
  set(SHADER_HEADERS ${SHADER_HEADERS} ${header} PARENT_SCOPE)
endfunction()
function(dxil_shader symbol file profile entry)
  set(defines)
  foreach(define ${ARGN})
    list(APPEND defines -D ${define})
  endforeach()
  set(extra_flags)
  if(profile MATCHES "_6_[6-9]$")
    list(APPEND extra_flags -enable-16bit-types)
  endif()
  set(header ${SHADER_DIR}/${symbol}.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
    COMMAND ${DXC} -nologo -T ${profile} -E ${entry} -O3 -HV 2018 ${extra_flags} ${defines} -Vn ${symbol} -Fh ${header}
            ${CMAKE_SOURCE_DIR}/src/${file}
    DEPENDS src/${file} ${SHADER_INCLUDES}
    VERBATIM)
  set(SHADER_HEADERS ${SHADER_HEADERS} ${header} PARENT_SCOPE)
endfunction()

# dxil_library(<symbol> <file> [profile]): a DXIL library of ray tracing shaders (default lib_6_3, ER's model).
function(dxil_library symbol file)
  set(profile lib_6_3)
  if(ARGC GREATER 2)
    set(profile ${ARGV2})
  endif()
  set(header ${SHADER_DIR}/${symbol}.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
    COMMAND ${DXC} -nologo -T ${profile} -O3 -HV 2018 -Vn ${symbol} -Fh ${header} ${CMAKE_SOURCE_DIR}/src/${file}
    DEPENDS src/${file} ${SHADER_INCLUDES}
    VERBATIM)
  set(SHADER_HEADERS ${SHADER_HEADERS} ${header} PARENT_SCOPE)
endfunction()

shader(kVegetationMaskCs vegetation_mask.hlsl cs_5_0 main)
shader(kWindResolveVs wind_resolve.hlsl vs_5_0 VSMain)
shader(kWindResolvePs wind_resolve.hlsl ps_5_0 PSMain)
shader(kWindResolveArgsCs wind_resolve.hlsl cs_5_0 ArgsMain)
shader(kWindPatchCs wind_patch.hlsl cs_5_0 main)
shader(kWindMergeVs wind_merge.hlsl vs_5_0 VSMain)
shader(kWindMergePs wind_merge.hlsl ps_5_0 PSMain)
shader(kStretchVs stretch.hlsl vs_5_0 VSMain)
shader(kStretchPsColor stretch.hlsl ps_5_0 PSColor)
shader(kStretchPsDepth stretch.hlsl ps_5_0 PSDepth)
shader(kWaterSsrVs water_ssr.hlsl vs_5_0 VSMain)
shader(kWaterSsrPs water_ssr.hlsl ps_5_0 PSMain)
shader(kRrGuidesVs rr_guides.hlsl vs_5_0 VSMain)
shader(kRrGuidesPs rr_guides.hlsl ps_5_0 PSMain)
shader(kRrSkyAlbedoCs rr_guides.hlsl cs_5_0 CSSkyAlbedo RR_SKY_ALBEDO)
shader(kAoUpscaleVs ao_upscale.hlsl vs_5_0 VSMain)
shader(kAoUpscalePs ao_upscale.hlsl ps_5_0 PSMain)
shader(kRtDebugDisplayVs rt_debug_display.hlsl vs_5_0 VSMain)
shader(kRtDebugDisplayPs rt_debug_display.hlsl ps_5_0 PSMain)
foreach(cat_id RANGE 0 5)
  shader(kRtCatPs${cat_id} rt_cat_ps.hlsl ps_5_0 PSCat${cat_id})
  dxil_shader(kRtCatPs${cat_id}Dxil rt_cat_ps.hlsl ps_6_0 PSCat${cat_id})
endforeach()
shader(kTreeWindPatchCs tree_wind.hlsl cs_5_0 Patch)
shader(kTreeWindClearCs tree_wind.hlsl cs_5_0 Clear)
shader(kTreeWindAdvanceCs tree_wind.hlsl cs_5_0 Advance)
shader(kTreeWindVerifyCs tree_wind.hlsl cs_5_0 Verify)
shader(kObjectBlurVs object_blur.hlsl vs_5_0 VSMain)
shader(kObjectBlurPs object_blur.hlsl ps_5_0 PSMain)
shader(kSkinMotionLookupCs skin_motion.hlsl cs_5_0 Lookup)
shader(kSkinMotionResolveCs skin_motion.hlsl cs_5_0 Resolve)
shader(kSkinMotionClearCs skin_motion.hlsl cs_5_0 Clear)
shader(kSkinMotionAdvanceCs skin_motion.hlsl cs_5_0 Advance)
shader(kUiAlphaCs ui_alpha.hlsl cs_5_0 main)
# Ported grass shaders: per material a fused (default), an unfused and a static vertex shader (the latter two for cost
# measurements), and the alpha-tested pixel shaders.
foreach(variant FUSED UNFUSED STATIC)
  set(suffix "")
  set(extra "")
  if(NOT variant STREQUAL "FUSED")
    string(TOLOWER ${variant} lower)
    string(SUBSTRING ${lower} 0 1 first)
    string(TOUPPER ${first} first)
    string(SUBSTRING ${lower} 1 -1 rest)
    set(suffix "${first}${rest}")
    set(extra ${variant}=1)
  endif()
  shader(kWindPortVsGrass2${suffix} wind_port.hlsl vs_5_0 VSMain PHASE_COMP=y BEND_COMP=z ${extra})
  shader(kWindPortVsVesitation${suffix} wind_port.hlsl vs_5_0 VSMain PHASE_COMP=x BEND_COMP=w ${extra})
  shader(kWindPortVsGrass2Lod1${suffix} wind_port.hlsl vs_5_0 VSMain LOD1=1 ${extra})
endforeach()
shader(kWindPortPs wind_port.hlsl ps_5_0 PSMain)
shader(kWindPortPsDiscard wind_port.hlsl ps_5_0 PSDiscard)
shader(kWindPortPsGrass2 wind_port.hlsl ps_5_0 PSMain ALPHA_TEST=1)
shader(kWindPortPsVesitation wind_port.hlsl ps_5_0 PSMain ALPHA_TEST=2)
shader(kWindPortPsLod1 wind_port.hlsl ps_5_0 PSMain ALPHA_TEST=3)
# Replacement pixel shaders for the grass depth prepasses.
dxil_shader(kWindPrepassPsGrass2 wind_prepass.hlsl ps_6_0 PSMain ALPHA_TEST=1 PHASE_COMP=y BEND_COMP=z)
dxil_shader(kWindPrepassPsVesitation wind_prepass.hlsl ps_6_0 PSMain ALPHA_TEST=2 PHASE_COMP=x BEND_COMP=w)
# Ray generation shaders added to the game's ray tracing pipeline.
dxil_library(kRtExtraRays rt_extra_rays.hlsl lib_6_5)
# Clean-room Vanilla+ Full-Res RTAO & 2-pass RT GGX Reflections (SM 6.6).
dxil_shader(kRtIndirectCapCompCs rt_indirect.hlsl cs_6_6 CSIndirectCapComposite RT_INDIRECT_CAP_COMPOSITE=1)
dxil_shader(kRtIndirectCapDepthCs rt_indirect.hlsl cs_6_6 CSIndirectCapDepth RT_INDIRECT_CAP_DEPTH=1)
dxil_shader(kRtIndirectAoTraceCs rt_indirect.hlsl cs_6_6 CSIndirectAoTrace RT_INDIRECT_AO_TRACE=1)
dxil_shader(kRtIndirectReflTraceCs rt_indirect.hlsl cs_6_6 CSIndirectReflTrace RT_INDIRECT_REFL_TRACE=1)
dxil_shader(kRtIndirectReflArgsCs rt_indirect.hlsl cs_6_6 CSIndirectReflArgs RT_INDIRECT_REFL_ARGS=1)
dxil_shader(kRtIndirectReflShadeCs rt_indirect.hlsl cs_6_6 CSIndirectReflShade RT_INDIRECT_REFL_SHADE=1)
dxil_shader(kRtIndirectGiBlitVs rt_indirect.hlsl vs_6_6 VSIndirectGiBlit RT_INDIRECT_GI_BLIT=1)
dxil_shader(kRtIndirectGiBlitPs rt_indirect.hlsl ps_6_6 PSIndirectGiBlit RT_INDIRECT_GI_BLIT=1)
dxil_shader(kRtIndirectAoBlitPs rt_indirect.hlsl ps_6_6 PSIndirectAoBlit RT_INDIRECT_GI_BLIT=1)
# Step 1 & Step 2 Physical Direct Sun (SM 6.6 physical BRDF + optional DXR 1.1 hard visibility).
dxil_shader(kRtSunVs rt_sun.hlsl vs_6_6 VSRtSun)
dxil_shader(kRtSunPs rt_sun.hlsl ps_6_6 PSRtSun RT_SUN_TRACE=0)
dxil_shader(kRtSunTracePs rt_sun.hlsl ps_6_6 PSRtSun RT_SUN_TRACE=1)
# Native ER RT Local Light Shadows (SM 6.6 tiled t59..t62 + hero b1).
dxil_shader(kRtLocalVs rt_local.hlsl vs_6_6 VSRtLocal)
dxil_shader(kRtLocalPs rt_local.hlsl ps_6_6 PSRtLocal)
dxil_shader(kRtLocalHeroPs rt_local.hlsl ps_6_6 PSRtLocalHero RT_LOCAL_HERO=1)
# Optional 5 cm static SurfaceCache for off-screen reflection emission & material observation.
dxil_shader(kRtSurfClearCs rt_surface_cache.hlsl cs_6_6 CSSurfClear)
dxil_shader(kRtSurfObserveDefCs rt_surface_cache.hlsl cs_6_6 CSSurfObserveDeferred)
dxil_shader(kRtSurfObserveEmisCs rt_surface_cache.hlsl cs_6_6 CSSurfObserveEmissive)
dxil_shader(kRtSurfVoteCs rt_surface_cache.hlsl cs_6_6 CSSurfVote)
dxil_shader(kRtSurfPublishCs rt_surface_cache.hlsl cs_6_6 CSSurfPublish)
# Stage 2: Directional Environment Radiance (PS cubemap bake + CS mip downsample / calibration).
shader(kRtEnvBakeVs rt_envmap.hlsl vs_5_0 VSEnvBake RTENVMAP_BAKE_ONLY=1)
shader(kRtEnvBakePs rt_envmap.hlsl ps_5_0 PSEnvBake RTENVMAP_BAKE_ONLY=1)
dxil_shader(kRtEnvDownsampleCs rt_envmap.hlsl cs_6_5 CSEnvDownsample)
dxil_shader(kRtEnvCalibrateCs rt_envmap.hlsl cs_6_5 CSEnvCalibrate)
# Stage 4: Secondary-hit geometry/albedo/sun/local-light helpers (zero-transition PS albedo baker, GPU sun & tile light extractors).
shader(kRtHitAlbedoBakeVs rt_hit_scene.hlsl vs_5_0 VSBakeAlbedo RTHITSCENE_BAKE_ONLY=1)
shader(kRtHitAlbedoBakePs rt_hit_scene.hlsl ps_5_0 PSBakeAlbedo RTHITSCENE_BAKE_ONLY=1)
dxil_shader(kRtHitCaptureSunVs rt_hit_scene.hlsl vs_6_5 VSCaptureDirLight RTHITSCENE_SUN_ONLY=1)
dxil_shader(kRtHitCaptureSunPs rt_hit_scene.hlsl ps_6_5 PSCaptureDirLight RTHITSCENE_SUN_ONLY=1)
dxil_shader(kRtHitExtractLightsVs rt_hit_scene.hlsl vs_6_5 VSExtractHitLights)
dxil_shader(kRtHitMarkLightsPs rt_hit_scene.hlsl ps_6_5 PSMarkActiveTileLights)
dxil_shader(kRtHitExtractLightsPs rt_hit_scene.hlsl ps_6_5 PSExtractHitLights)

configure_file(src/version.rc.in ${CMAKE_BINARY_DIR}/version.rc @ONLY)

set(ERDLSS_RUNTIME_SOURCES src/addon_config.cpp src/addon_dlss.cpp src/addon_motion.cpp src/addon_pass.cpp src/addon_rt_as.cpp src/addon_ui.cpp src/addon_upscale.cpp src/addon_water_ssr.cpp src/cmd_state.cpp src/descriptors.cpp src/er_cpu_opt.cpp src/dlss.cpp src/wind.cpp src/wind_port.cpp
            src/rt_draw_hooks.cpp src/rt_overlay.cpp src/rt_tile_overlay.cpp
            src/engine_resolution.cpp src/render_scale.cpp src/stretch.cpp src/water_ssr.cpp src/taa_jitter.cpp src/rr_guides.cpp src/ao_upscale.cpp
            src/diag_capture.cpp src/rt_pipeline.cpp src/rt_extra_pass.cpp src/rt_tlas_add.cpp src/rt_envmap.cpp src/rt_hit_scene.cpp src/rt_native_material.cpp src/rt_hit_scene_albedo.cpp src/rt_hit_scene_alpha.cpp src/rt_hit_scene_lights.cpp src/rt_indirect.cpp src/rt_sun.cpp src/rt_local.cpp src/rt_surface_cache.cpp src/rt_blas_arena.cpp src/rt_prop_blas.cpp src/rt_prop_blas_sync.cpp src/rt_prop_blas_chunks.cpp src/rt_prop_capture.cpp src/rt_prop_dump.cpp src/rt_remote.cpp src/rt_debug_hooks.cpp src/rt_range_hook.cpp src/rt_lod_hook.cpp src/rt_category_map.cpp src/rt_as_schedule.cpp src/rt_raygen_route.cpp src/rt_blas_batch.cpp src/rt_blas_hooks.cpp src/rt_blas_scratch.cpp src/rt_timer.cpp src/rt_debug_display.cpp src/skin_motion.cpp src/dred.cpp src/object_blur.cpp src/reflex.cpp src/gpu_profiler.cpp src/frame_generation.cpp src/pre_lists.cpp)
add_library(EldenRingDLSS SHARED src/addon.cpp ${ERDLSS_RUNTIME_SOURCES} ${CMAKE_BINARY_DIR}/version.rc ${SHADER_HEADERS})
target_include_directories(EldenRingDLSS PRIVATE src third_party/imgui ${SHADER_DIR})
target_include_directories(EldenRingDLSS SYSTEM PRIVATE ${DLSS_SDK_DIR}/include ${NVAPI_DIR} ${STREAMLINE_DIR}/include)
target_link_libraries(EldenRingDLSS PRIVATE reshade_utils minhook ${DLSS_SDK_DIR}/lib/nvsdk_ngx_s.lib
                      ${NVAPI_DIR}/amd64/nvapi64.lib d3d12 dxgi)
set_target_properties(EldenRingDLSS PROPERTIES SUFFIX ".addon64")

# Development tool: times DLSS outside the game (tools/dlss_bench/dlss_bench.cpp).
add_executable(dlss_bench tools/dlss_bench/dlss_bench.cpp)
target_include_directories(dlss_bench SYSTEM PRIVATE ${DLSS_SDK_DIR}/include)
target_link_libraries(dlss_bench PRIVATE ${DLSS_SDK_DIR}/lib/nvsdk_ngx_s.lib d3d12 dxgi)

# Development tool: runs frame generation outside the game in a window of its own (tools/fg_smoke/fg_smoke.cpp).
add_executable(fg_smoke tools/fg_smoke/fg_smoke.cpp src/frame_generation.cpp src/dlss.cpp ${SHADER_DIR}/kUiAlphaCs.h)
target_include_directories(fg_smoke PRIVATE src third_party/reshade ${SHADER_DIR})
target_include_directories(fg_smoke SYSTEM PRIVATE ${STREAMLINE_DIR}/include ${DLSS_SDK_DIR}/include)
target_link_libraries(fg_smoke PRIVATE ${DLSS_SDK_DIR}/lib/nvsdk_ngx_s.lib d3d12 dxgi)

# Opt-in regression checks exercise addon helpers without loading or controlling the game.
option(ERDLSS_BUILD_TESTS "Build standalone addon regression checks" OFF)
if(ERDLSS_BUILD_TESTS)
  enable_testing()
  dxil_shader(kTestPbrCs ../tests/rt_pbr_probe.hlsl cs_6_5 main)
  dxil_shader(kTestGeometryCs ../tests/rt_geometry_probe.hlsl cs_6_5 main)
  dxil_shader(kTestSurfProbeQueryCs ../tests/rt_surface_probe.hlsl cs_6_6 CSSurfProbeQuery)
  set(TEST_BLAS_PROBE_HDR ${SHADER_DIR}/kTestBlasProbeCs.h)
  add_custom_command(
    OUTPUT ${TEST_BLAS_PROBE_HDR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
    COMMAND ${DXC} -nologo -T cs_6_5 -E main -O3 -HV 2018 -Vn kTestBlasProbeCs -Fh ${TEST_BLAS_PROBE_HDR}
            ${CMAKE_SOURCE_DIR}/tests/blas_probe.hlsl
    DEPENDS tests/blas_probe.hlsl
    VERBATIM)
  set(TEST_GAME_RT_HDR ${SHADER_DIR}/kTestGameRtLib.h)
  add_custom_command(
    OUTPUT ${TEST_GAME_RT_HDR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
    COMMAND ${DXC} -nologo -T lib_6_3 -O3 -HV 2018 -Vn kTestGameRtLib -Fh ${TEST_GAME_RT_HDR}
            ${CMAKE_SOURCE_DIR}/tests/test_game_rt.hlsl
    DEPENDS tests/test_game_rt.hlsl
    VERBATIM)
  add_executable(erdlss_regressions
                 tests/regressions.cpp tests/rt_test_fixture.cpp tests/rt_blas_tests.cpp tests/rt_feature_tests.cpp
                 tests/rt_pipeline_tlas_tests.cpp tests/rt_d3d12_hooks_tests.cpp
                 tests/rt_hit_scene_tests.cpp
                 tests/rt_prop_blas_tests.cpp tests/rt_surface_tests.cpp tests/rt_indirect_tests.cpp tests/rt_sun_tests.cpp tests/rt_local_tests.cpp
                 ${ERDLSS_RUNTIME_SOURCES} ${SHADER_HEADERS} ${TEST_BLAS_PROBE_HDR} ${TEST_GAME_RT_HDR})
  target_include_directories(erdlss_regressions PRIVATE src third_party/imgui ${SHADER_DIR})
  target_compile_definitions(erdlss_regressions PRIVATE ERDLSS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  target_include_directories(erdlss_regressions SYSTEM PRIVATE ${DLSS_SDK_DIR}/include ${NVAPI_DIR}
                             ${STREAMLINE_DIR}/include)
  target_link_libraries(erdlss_regressions PRIVATE reshade_utils minhook ${DLSS_SDK_DIR}/lib/nvsdk_ngx_s.lib
                        ${NVAPI_DIR}/amd64/nvapi64.lib d3d12 dxgi)
  add_test(NAME addon_regressions COMMAND erdlss_regressions)
endif()
