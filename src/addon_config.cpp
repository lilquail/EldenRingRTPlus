// Add-on configuration INI load/save implementation.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "addon_config.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cwchar>
#include <string>

#include "er_cpu_opt.hpp"
#include "rt_blas_batch.hpp"
#include "rt_prop_blas.hpp"
#include "rt_settings.hpp"

namespace erdlss {
namespace {

int ReadIniInt(const wchar_t* ini_path, const wchar_t* key, int fallback) {
  return static_cast<int>(GetPrivateProfileIntW(L"EldenRingDLSS", key, fallback, ini_path));
}

void WriteIniInt(const wchar_t* ini_path, const wchar_t* key, int value) {
  WritePrivateProfileStringW(L"EldenRingDLSS", key, std::to_wstring(value).c_str(), ini_path);
}

float ReadIniFloat(const wchar_t* ini_path, const wchar_t* key, float fallback) {
  wchar_t text[32] = {};
  GetPrivateProfileStringW(L"EldenRingDLSS", key, L"", text, 32, ini_path);
  wchar_t* end = nullptr;
  const float value = std::wcstof(text, &end);
  return end != text ? value : fallback;
}

void WriteIniFloat(const wchar_t* ini_path, const wchar_t* key, float value) {
  wchar_t text[32];
  std::swprintf(text, 32, L"%.2f", value);
  WritePrivateProfileStringW(L"EldenRingDLSS", key, text, ini_path);
}

struct RtPresetSpec {
  RtQualityPreset id;
  bool rt_ao;
  float rt_ao_radius;
  float rt_ao_strength;
  bool rt_sun;
  int rt_sun_vis_mode;
  float rt_sun_angular_deg;
  float rt_sun_max_dist;
  bool rt_sun_drop_fake_fill;
  bool rt_local;
  int rt_local_rays;
  bool rt_refl;
  float rt_refl_blend;
  float rt_refl_max_roughness;
  float rt_refl_max_dist;
  bool rt_refl_screen_history;
  bool rt_refl_surface_cache;
  bool rt_transmittance;
  bool add_static_props;
  float static_props_range;
  bool props_include_terrain;
  bool props_keep_offscreen;
  bool props_merge_chunks;
  float rt_activate_range;
  float rt_bake_trees_dist;
  uint32_t refit_every;
  float dist_near;
  float dist_far;
};

constexpr RtPresetSpec kRtPresets[3] = {
    // Performance: Full-Res RTAO + Soft RT Sun + 250 m expanded geometry + 120 m tree shadows + refit throttling.
    {
        RtQualityPreset::kPerformance,
        /*rt_ao*/ true,  6.0f,  1.0f,
        /*rt_sun*/ true, 2,     0.53f, 0.0f,  true,
        /*rt_local*/ false, 1,
        /*rt_refl*/ false,  1.0f, 0.55f, 120.0f, true, false,
        /*rt_transmittance*/ false,
        /*props*/ true,  250.0f, false, true, true,
        /*trees*/ 120.0f, 50.0f,
        /*refits*/ 2u,   20.0f, 50.0f,
    },
    // Balanced (shipped default): Full Vanilla+ stack (RTAO, Sun, Local, Opaque Reflections, Translucency, 1 km props).
    {
        RtQualityPreset::kBalanced,
        /*rt_ao*/ true,  6.0f,  1.0f,
        /*rt_sun*/ true, 2,     0.53f, 0.0f,  true,
        /*rt_local*/ true,  1,
        /*rt_refl*/ true,   1.0f, 0.65f, 200.0f, true, true,
        /*rt_transmittance*/ true,
        /*props*/ true,  1000.0f, true, true, true,
        /*trees*/ 180.0f, 60.0f,
        /*refits*/ 1u,   0.0f,  50.0f,
    },
    // Quality: Extended reflection/tree distances, unlimited expanded geometry, rougher glossy reflections, 2 local rays/px.
    {
        RtQualityPreset::kQuality,
        /*rt_ao*/ true,  6.0f,  1.0f,
        /*rt_sun*/ true, 2,     0.53f, 0.0f,  true,
        /*rt_local*/ true,  2,
        /*rt_refl*/ true,   1.0f, 0.85f, 400.0f, true, true,
        /*rt_transmittance*/ true,
        /*props*/ true,  0.0f,  true,  true, true,
        /*trees*/ 250.0f, 80.0f,
        /*refits*/ 1u,   0.0f,  50.0f,
    },
};

bool ApproxEq(float a, float b, float eps = 1e-2f) { return std::fabs(a - b) <= eps; }

bool RangeEq(float a, float b, float eps = 1.0f) {
  if (b <= 0.0f) return a <= 0.0f;
  return a > 0.0f && ApproxEq(a, b, eps);
}

}  // namespace

void LoadAddonConfig(const std::filesystem::path& ini_path, AddonConfig& cfg, RtSettings& rt_settings,
                     RtBlasBatch& rt_blas_batch, RtPropBlas& rt_prop_blas, std::atomic<int>& rr_preset,
                     std::atomic<int>& npc_stage, std::atomic<bool>& track_resource_states) {
  const wchar_t* const p = ini_path.c_str();
  auto ri = [p](const wchar_t* k, int d) { return ReadIniInt(p, k, d); };
  auto rf = [p](const wchar_t* k, float d) { return ReadIniFloat(p, k, d); };

  cfg.enabled = ri(L"Enabled", 1) != 0;
  cfg.preset = ri(L"Preset", 0);
  cfg.render_scale = std::clamp(rf(L"RenderScale", 1.0f), kMinRenderScale, 1.0f);
  cfg.toggle_key = ri(L"ToggleKey", VK_F9);
  cfg.game_sharpening = ri(L"GameSharpening", 0) != 0;
  cfg.sharpen_strength = std::clamp(rf(L"SharpenStrength", 0.25f), 0.0f, 0.5f);
  cfg.game_exposure = ri(L"GameExposure", 1) != 0;
  cfg.mip_bias = rf(L"MipBias", -1.0f);
  cfg.chromatic_aberration = ri(L"ChromaticAberration", 1) != 0;
  cfg.vegetation_mask = rf(L"VegetationMask", 0.0f);
  cfg.wind_motion = ri(L"WindMotion", 1) != 0;
  cfg.wind_capacity = std::clamp(ri(L"WindCapacity", 8), 1, 24);
  cfg.wind_mode = ri(L"WindMode", 1) == 0 ? 0 : 1;
  cfg.wind_prepass = ri(L"WindPrepass", 0) != 0;
  cfg.wind_trees = ri(L"WindTrees", 1) != 0;
  cfg.npc_motion = ri(L"NpcMotion", 1) != 0;
  cfg.object_blur = ri(L"ObjectBlur", 0) != 0;
  cfg.reflex = ri(L"Reflex", 0) != 0;
  const int frame_generation = ri(L"FrameGeneration", 0);
  cfg.frame_generation = frame_generation < 0 ? -1 : frame_generation < 2 ? 0 : std::min(frame_generation, 6);
  cfg.water_reflections = ri(L"WaterReflections", 1) != 0;
  cfg.optimize_job_list = ri(L"OptimizeEngineJobList", 1) != 0;
  ErCpuOpt::SetEnabled(cfg.optimize_job_list);
  npc_stage = std::clamp(ri(L"NpcStage", 3), 1, 3);
  cfg.dred = ri(L"Dred", 0) != 0;
  cfg.ray_reconstruction = ri(L"RayReconstruction", 1) != 0;
  {
    const int rrp = ri(L"RrPreset", 0);
    rr_preset = (rrp == 4 || rrp == 5 || rrp == 6) ? rrp : 0;
  }
  rt_blas_batch.SetMode(RtBlasBatch::NormalizeMode(ri(L"RtBlasBatchMode", 3)));
  rt_blas_batch.SetGroupCap(static_cast<uint32_t>(std::clamp(ri(L"RtBlasGroupCap", 128), 1, 256)));
  rt_settings.refit_every = static_cast<uint32_t>(std::clamp(ri(L"RtRefitEvery", 1), 1, 8));
  const float dist_near = std::max(0.0f, rf(L"RtDistNear", 0.0f));
  rt_settings.dist_near = dist_near;
  rt_settings.dist_far = std::max(dist_near, rf(L"RtDistFar", 50.0f));
  rt_settings.add_static_props = ri(L"RtAddStaticProps", 1) != 0;
  const float raw_props_range = rf(L"RtStaticPropsRange", 1000.0f);
  const float props_range = (raw_props_range <= 0.0f || raw_props_range >= RtPropBlas::kMaxRangeMeters)
                                ? 0.0f
                                : std::clamp(raw_props_range, RtPropBlas::kMinRangeMeters, RtPropBlas::kMaxRangeMeters);
  rt_settings.static_props_range = props_range;
  rt_settings.props_include_terrain = ri(L"RtPropsIncludeTerrain", 1) != 0;
  rt_settings.props_keep_offscreen = ri(L"RtPropsKeepOffscreen", 1) != 0;
  rt_settings.props_merge_chunks = ri(L"RtPropsMergeChunks", 1) != 0;
  rt_settings.rt_activate_range = std::clamp(rf(L"RtActivateRange", 180.0f), 0.0f, 600.0f);
  rt_settings.rt_bake_trees_dist = std::clamp(rf(L"RtBakeTreesDist", 60.0f), 0.0f, 300.0f);
  rt_settings.rt_ao = ri(L"RtAo", 1) != 0;
  rt_settings.rt_ao_radius = std::clamp(rf(L"RtAoRadius", 6.0f), 1.0f, 30.0f);
  rt_settings.rt_ao_strength = std::clamp(rf(L"RtAoStrength", 1.0f), 0.0f, 1.0f);
  rt_settings.rt_refl = ri(L"RtRefl", 1) != 0;
  rt_settings.rt_refl_blend = std::clamp(rf(L"RtReflBlend", 1.0f), 0.0f, 1.0f);
  rt_settings.rt_refl_max_roughness = std::clamp(rf(L"RtReflMaxRoughness", 0.65f), 0.05f, 1.0f);
  rt_settings.rt_refl_max_dist = std::clamp(rf(L"RtReflMaxDist", 200.0f), 20.0f, 500.0f);
  rt_settings.rt_refl_screen_history = ri(L"RtReflScreenHistory", 1) != 0;
  rt_settings.rt_refl_surface_cache = ri(L"RtReflSurfaceCache", 1) != 0;
  rt_settings.rt_sun = ri(L"RtSun", 1) != 0;
  rt_settings.rt_sun_vis_mode = std::clamp(ri(L"RtSunVisMode", 2), 0, 2);
  rt_settings.rt_sun_angular_deg = std::clamp(rf(L"RtSunAngularDeg", 0.53f), 0.0f, 3.0f);
  const float raw_sun_dist = rf(L"RtSunMaxDist", 0.0f);
  rt_settings.rt_sun_max_dist =
      (raw_sun_dist <= 0.0f || raw_sun_dist >= 6000.0f) ? 0.0f : std::clamp(raw_sun_dist, 80.0f, 6000.0f);
  rt_settings.rt_sun_drop_fake_fill = ri(L"RtSunDropFakeFill", 1) != 0;
  rt_settings.rt_transmittance = ri(L"RtTransmittance", 1) != 0;
  rt_settings.rt_local = ri(L"RtLocal", 1) != 0;
  rt_settings.rt_local_rays = std::clamp(ri(L"RtLocalRays", 1), 1, 2);
  rt_prop_blas.SetMaxDistance(props_range);
  rt_prop_blas.SetKeepOffscreen(rt_settings.props_keep_offscreen.load());
  rt_prop_blas.SetMergeChunks(rt_settings.props_merge_chunks.load());
  cfg.wind_tree_capacity = std::clamp(ri(L"WindTreeCapacity", 4), 1, 16);
  cfg.flip_jitter_x = ri(L"FlipJitterX", 0) != 0;
  cfg.flip_jitter_y = ri(L"FlipJitterY", 0) != 0;
  cfg.flip_motion = ri(L"FlipMotion", 0) != 0;
  cfg.use_depth_copy = ri(L"UseDepthCopy", 0) != 0;
  track_resource_states = cfg.render_scale < 1.0f || cfg.object_blur || cfg.frame_generation != 0;
}

void SaveAddonConfig(const std::filesystem::path& ini_path, const AddonConfig& cfg, const RtSettings& rt_settings,
                     const RtBlasBatch& rt_blas_batch, int rr_preset) {
  const wchar_t* const p = ini_path.c_str();
  auto wi = [p](const wchar_t* k, int v) { WriteIniInt(p, k, v); };
  auto wf = [p](const wchar_t* k, float v) { WriteIniFloat(p, k, v); };

  wi(L"Enabled", cfg.enabled.load() ? 1 : 0);
  wi(L"Preset", cfg.preset);
  wf(L"RenderScale", cfg.render_scale.load());
  wi(L"ToggleKey", cfg.toggle_key);
  wi(L"GameSharpening", cfg.game_sharpening ? 1 : 0);
  wf(L"SharpenStrength", cfg.sharpen_strength);
  wi(L"GameExposure", cfg.game_exposure ? 1 : 0);
  wf(L"MipBias", cfg.mip_bias);
  wi(L"ChromaticAberration", cfg.chromatic_aberration ? 1 : 0);
  wf(L"VegetationMask", cfg.vegetation_mask);
  wi(L"WindMotion", cfg.wind_motion ? 1 : 0);
  wi(L"WindCapacity", cfg.wind_capacity);
  wi(L"WindMode", cfg.wind_mode);
  wi(L"WindPrepass", cfg.wind_prepass ? 1 : 0);
  wi(L"WindTrees", cfg.wind_trees ? 1 : 0);
  wi(L"NpcMotion", cfg.npc_motion ? 1 : 0);
  wi(L"ObjectBlur", cfg.object_blur ? 1 : 0);
  wi(L"Reflex", cfg.reflex ? 1 : 0);
  wi(L"FrameGeneration", cfg.frame_generation);
  wi(L"WaterReflections", cfg.water_reflections ? 1 : 0);
  wi(L"OptimizeEngineJobList", cfg.optimize_job_list ? 1 : 0);
  wi(L"RayReconstruction", cfg.ray_reconstruction.load() ? 1 : 0);
  wi(L"RrPreset", rr_preset);
  wi(L"RtBlasBatchMode", static_cast<int>(rt_blas_batch.GetMode()));
  wi(L"RtBlasGroupCap", static_cast<int>(rt_blas_batch.GetGroupCap()));
  wi(L"RtRefitEvery", static_cast<int>(rt_settings.refit_every.load()));
  wf(L"RtDistNear", rt_settings.dist_near.load());
  wf(L"RtDistFar", rt_settings.dist_far.load());
  wi(L"RtAddStaticProps", rt_settings.add_static_props.load() ? 1 : 0);
  wf(L"RtStaticPropsRange", rt_settings.static_props_range.load());
  wi(L"RtPropsIncludeTerrain", rt_settings.props_include_terrain.load() ? 1 : 0);
  wi(L"RtPropsKeepOffscreen", rt_settings.props_keep_offscreen.load() ? 1 : 0);
  wi(L"RtPropsMergeChunks", rt_settings.props_merge_chunks.load() ? 1 : 0);
  wf(L"RtActivateRange", rt_settings.rt_activate_range.load());
  wf(L"RtBakeTreesDist", rt_settings.rt_bake_trees_dist.load());
  wi(L"RtAo", rt_settings.rt_ao.load() ? 1 : 0);
  wf(L"RtAoRadius", rt_settings.rt_ao_radius.load());
  wf(L"RtAoStrength", rt_settings.rt_ao_strength.load());
  wi(L"RtRefl", rt_settings.rt_refl.load() ? 1 : 0);
  wf(L"RtReflBlend", rt_settings.rt_refl_blend.load());
  wf(L"RtReflMaxRoughness", rt_settings.rt_refl_max_roughness.load());
  wf(L"RtReflMaxDist", rt_settings.rt_refl_max_dist.load());
  wi(L"RtReflScreenHistory", rt_settings.rt_refl_screen_history.load() ? 1 : 0);
  wi(L"RtReflSurfaceCache", rt_settings.rt_refl_surface_cache.load() ? 1 : 0);
  wi(L"RtSun", rt_settings.rt_sun.load() ? 1 : 0);
  wi(L"RtSunVisMode", rt_settings.rt_sun_vis_mode.load());
  wf(L"RtSunAngularDeg", rt_settings.rt_sun_angular_deg.load());
  wf(L"RtSunMaxDist", rt_settings.rt_sun_max_dist.load());
  wi(L"RtSunDropFakeFill", rt_settings.rt_sun_drop_fake_fill.load() ? 1 : 0);
  wi(L"RtTransmittance", rt_settings.rt_transmittance.load() ? 1 : 0);
  wi(L"RtLocal", rt_settings.rt_local.load() ? 1 : 0);
  wi(L"RtLocalRays", rt_settings.rt_local_rays.load());
  wi(L"WindTreeCapacity", cfg.wind_tree_capacity);
  wi(L"FlipJitterX", cfg.flip_jitter_x ? 1 : 0);
  wi(L"FlipJitterY", cfg.flip_jitter_y ? 1 : 0);
  wi(L"FlipMotion", cfg.flip_motion ? 1 : 0);
  wi(L"UseDepthCopy", cfg.use_depth_copy ? 1 : 0);
}

void ApplyRtQualityPreset(RtQualityPreset preset, RtSettings& rt_settings, RtBlasBatch& rt_blas_batch,
                          RtPropBlas& rt_prop_blas) {
  const int idx = static_cast<int>(preset);
  if (idx < 0 || idx >= 3) return;
  const RtPresetSpec& s = kRtPresets[idx];

  rt_settings.rt_ao = s.rt_ao;
  rt_settings.rt_ao_radius = s.rt_ao_radius;
  rt_settings.rt_ao_strength = s.rt_ao_strength;

  rt_settings.rt_sun = s.rt_sun;
  rt_settings.rt_sun_vis_mode = s.rt_sun_vis_mode;
  rt_settings.rt_sun_angular_deg = s.rt_sun_angular_deg;
  rt_settings.rt_sun_max_dist = s.rt_sun_max_dist;
  rt_settings.rt_sun_drop_fake_fill = s.rt_sun_drop_fake_fill;

  rt_settings.rt_local = s.rt_local;
  rt_settings.rt_local_rays = s.rt_local_rays;

  rt_settings.rt_refl = s.rt_refl;
  rt_settings.rt_refl_blend = s.rt_refl_blend;
  rt_settings.rt_refl_max_roughness = s.rt_refl_max_roughness;
  rt_settings.rt_refl_max_dist = s.rt_refl_max_dist;
  rt_settings.rt_refl_screen_history = s.rt_refl_screen_history;
  rt_settings.rt_refl_surface_cache = s.rt_refl_surface_cache;

  rt_settings.rt_transmittance = s.rt_transmittance;

  rt_settings.add_static_props = s.add_static_props;
  rt_settings.static_props_range = s.static_props_range;
  rt_settings.props_include_terrain = s.props_include_terrain;
  rt_settings.props_keep_offscreen = s.props_keep_offscreen;
  rt_settings.props_merge_chunks = s.props_merge_chunks;
  rt_settings.rt_activate_range = s.rt_activate_range;
  rt_settings.rt_bake_trees_dist = s.rt_bake_trees_dist;

  rt_settings.refit_every = s.refit_every;
  rt_settings.dist_near = s.dist_near;
  rt_settings.dist_far = s.dist_far;

  rt_blas_batch.SetMode(RtBlasBatch::Mode::kGroupBarriers);
  rt_blas_batch.SetGroupCap(128u);
  rt_prop_blas.SetMaxDistance(s.static_props_range);
  rt_prop_blas.SetKeepOffscreen(s.props_keep_offscreen);
  rt_prop_blas.SetMergeChunks(s.props_merge_chunks);
}

RtQualityPreset DetectRtQualityPreset(const RtSettings& rt_settings, const RtBlasBatch& rt_blas_batch) {
  if (rt_blas_batch.GetMode() != RtBlasBatch::Mode::kGroupBarriers || rt_blas_batch.GetGroupCap() != 128u) {
    return RtQualityPreset::kCustom;
  }
  const bool ao = rt_settings.rt_ao.load(std::memory_order_relaxed);
  const bool sun = rt_settings.rt_sun.load(std::memory_order_relaxed);
  const bool local = rt_settings.rt_local.load(std::memory_order_relaxed);
  const bool refl = rt_settings.rt_refl.load(std::memory_order_relaxed);
  const bool trans = rt_settings.rt_transmittance.load(std::memory_order_relaxed);
  const bool props = rt_settings.add_static_props.load(std::memory_order_relaxed);

  for (const RtPresetSpec& s : kRtPresets) {
    if (ao != s.rt_ao || sun != s.rt_sun || local != s.rt_local || refl != s.rt_refl || trans != s.rt_transmittance ||
        props != s.add_static_props) {
      continue;
    }
    if (ao && (!ApproxEq(rt_settings.rt_ao_radius.load(), s.rt_ao_radius) ||
               !ApproxEq(rt_settings.rt_ao_strength.load(), s.rt_ao_strength))) {
      continue;
    }
    if (sun && (rt_settings.rt_sun_vis_mode.load() != s.rt_sun_vis_mode ||
                !ApproxEq(rt_settings.rt_sun_angular_deg.load(), s.rt_sun_angular_deg) ||
                !RangeEq(rt_settings.rt_sun_max_dist.load(), s.rt_sun_max_dist, 1.0f) ||
                rt_settings.rt_sun_drop_fake_fill.load() != s.rt_sun_drop_fake_fill)) {
      continue;
    }
    if (local && rt_settings.rt_local_rays.load() != s.rt_local_rays) {
      continue;
    }
    if (refl && (!ApproxEq(rt_settings.rt_refl_blend.load(), s.rt_refl_blend) ||
                 !ApproxEq(rt_settings.rt_refl_max_roughness.load(), s.rt_refl_max_roughness) ||
                 !ApproxEq(rt_settings.rt_refl_max_dist.load(), s.rt_refl_max_dist, 1.0f) ||
                 rt_settings.rt_refl_screen_history.load() != s.rt_refl_screen_history ||
                 rt_settings.rt_refl_surface_cache.load() != s.rt_refl_surface_cache)) {
      continue;
    }
    if (props && (!RangeEq(rt_settings.static_props_range.load(), s.static_props_range, 1.0f) ||
                  rt_settings.props_include_terrain.load() != s.props_include_terrain ||
                  rt_settings.props_keep_offscreen.load() != s.props_keep_offscreen ||
                  rt_settings.props_merge_chunks.load() != s.props_merge_chunks)) {
      continue;
    }
    if (rt_settings.refit_every.load() != s.refit_every || !ApproxEq(rt_settings.dist_near.load(), s.dist_near, 0.5f) ||
        !ApproxEq(rt_settings.dist_far.load(), s.dist_far, 0.5f) ||
        !ApproxEq(rt_settings.rt_activate_range.load(), s.rt_activate_range, 1.0f) ||
        !ApproxEq(rt_settings.rt_bake_trees_dist.load(), s.rt_bake_trees_dist, 1.0f)) {
      continue;
    }
    return s.id;
  }
  return RtQualityPreset::kCustom;
}

void RestoreAddonDefaults(AddonConfig& cfg, RtSettings& rt_settings, RtBlasBatch& rt_blas_batch,
                          RtPropBlas& rt_prop_blas, std::atomic<int>& rr_preset) {
  cfg.enabled = true;
  cfg.preset = 0;
  cfg.render_scale = 1.0f;
  cfg.toggle_key = VK_F9;
  cfg.game_sharpening = false;
  cfg.sharpen_strength = 0.25f;
  cfg.game_exposure = true;
  cfg.mip_bias = -1.0f;
  cfg.chromatic_aberration = true;
  cfg.vegetation_mask = 0.0f;
  cfg.wind_motion = true;
  cfg.wind_capacity = 8;
  cfg.wind_mode = 1;
  cfg.wind_prepass = false;
  cfg.wind_trees = true;
  cfg.wind_tree_capacity = 4;
  cfg.npc_motion = true;
  cfg.object_blur = false;
  cfg.reflex = false;
  cfg.frame_generation = 0;
  cfg.water_reflections = true;
  cfg.optimize_job_list = true;
  ErCpuOpt::SetEnabled(true);
  cfg.ray_reconstruction = true;
  rr_preset = 0;
  cfg.flip_jitter_x = false;
  cfg.flip_jitter_y = false;
  cfg.flip_motion = false;
  cfg.use_depth_copy = false;

  // Reset session-only debug modes to normal and apply the shipped Balanced RT preset.
  rt_settings.skip_mask = 0;
  rt_settings.feedback = 0.0f;
  rt_settings.constrain = -1;
  rt_settings.raw = false;
  rt_settings.capture_scene = false;
  rt_settings.range_mode = 0;
  rt_settings.rt_ao_debug_mode = 0;
  rt_settings.rt_refl_debug_mode = 0;
  rt_settings.rt_sun_debug_mode = 0;
  rt_settings.rt_local_debug_mode = 0;
  rt_settings.rt_local_trace_shadows = true;
  rt_settings.lod_dist_scale = 1.0f;
  rt_settings.lod_force = -1;
  rt_settings.lod_disable_crossfade = false;
  rt_settings.rt_blas_lod_step = 0;
  rt_settings.rt_blas_lod0_on_load = false;
  ApplyRtQualityPreset(RtQualityPreset::kBalanced, rt_settings, rt_blas_batch, rt_prop_blas);
}

}  // namespace erdlss
