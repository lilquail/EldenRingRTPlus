// Standalone regressions for the addon callbacks and native wrappers. Including the event implementation keeps
// these checks on the actual helpers without exporting a test-only interface from the addon.
// SPDX-License-Identifier: MIT
#include "../src/addon.cpp"
#include "../src/pe_pattern.hpp"
#include "../src/rt_prop_capture.hpp"
#include "../src/rt_hit_scene_internal.hpp"
#include "test_common.hpp"

#include <DirectXPackedVector.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <barrier>
#include <cstdio>
#include <cwchar>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

// Dlss's log callback normally runs inside ReShade. Only logging is provided in this standalone process.
extern "C" __declspec(dllexport) void ReShadeRegisterAddon() {}
extern "C" __declspec(dllexport) void ReShadeUnregisterAddon() {}
extern "C" __declspec(dllexport) void ReShadeLogMessage(void*, int, const char*) {}

namespace erdlss_test {
namespace {
int g_checks = 0;
}  // namespace

void Check(bool ok, const char* description) {
  if (!ok) throw std::runtime_error(description);
  ++g_checks;
}

int CheckCount() { return g_checks; }
}  // namespace erdlss_test

namespace {
using erdlss_test::Check;

void CheckPropShaders() {
  using erdlss::RtPropShader;
  const auto classify = [](std::string_view code) {
    shader_desc ps = {code.data(), code.size()};
    return PropShader(&ps);
  };
  Check(classify("M[AMSN_V]_Gbuf.ppo.pdb") == RtPropShader::kAmsn &&
            classify("M[AMSN_V]_Gbuf_[A].ppo.pdb") == RtPropShader::kAmsn,
        "Standard AMSN uses t1 color and t0 surface data");
  Check(classify("M[AMSN_V][cheap_A]_Gbuf_[A].ppo.pdb") == RtPropShader::kCheapA,
        "Packed AMSN LOD uses a single linear texture");
  const auto shader = classify("M[AMSN_V][Mb3][3Mask][Ov_N2]_Gbuf_[A].ppo.pdb");
  const auto mb3 = erdlss::PropMaps(shader);
  const std::string shared_vs = "M[AMSN_V][Mb4][3Mask][Ov_N2]_Fwd@[cl]";
  Check(erdlss::RtPropBlas::IsEligibleMaterial(shared_vs, true, shader) &&
            !erdlss::RtPropBlas::IsEligibleMaterial(shared_vs, false, shader) &&
            !erdlss::RtPropBlas::IsEligibleMaterial(shared_vs, true),
        "The verified G-buffer PS admits a shared forward VS only with terrain enabled");
  Check(mb3.count == 3 && mb3.colors[2] == 9 && mb3.surfaces[0] == 6 && mb3.mask == 0 && mb3.detail == 4,
        "Masked Mb3 selects the archived G-buffer texture layout");
  const auto ch2 = classify("path\\M[AMSN_V][Mb4_Ch2][3Mask][Ov_AN]_Gbuf.ppo.pdb");
  const auto mb4 = erdlss::PropMaps(ch2);
  Check(ch2 == RtPropShader::kMb4Ch2MaskAN && mb4.count == 4 && mb4.colors[2] == 11 && mb4.surfaces[3] == 5 &&
            mb4.overlay == 3 && mb4.detail == 7, "Ch2 distinguishes overlay and detail registers");
  Check(erdlss::RtVertexWeights(classify("M[AMSN_V][Mb2][Ov_AN]_Gbuf.ppo.pdb")) &&
            erdlss::RtVertexWeights(classify("M[AMSN_V][Mb3]_Gbuf.ppo.pdb")) && !erdlss::RtVertexWeights(ch2),
        "Only verified vertex blend layouts consume UNORM weights");
  Check(classify("M[AMSN_V][cheap_C]_Gbuf_[A].ppo.pdb") == RtPropShader::kCheapC &&
            classify("M[AMSN_V][Mb4][3Mask][Far_AN][cheap_A]_Gbuf.ppo.pdb") == RtPropShader::kMb4FarAN &&
            classify("M[AMSN_V][Mb4][3Mask][Snow]_Gbuf.ppo.pdb") == RtPropShader::kUnknown,
        "Recognize the two archived LOD shaders and reject unverified snow variants");
  using namespace erdlss::hit_scene_internal;
  const float scroll[] = {2, -1, 0.25f, -0.5f}, tile[] = {4, 3, 0.5f, 0.25f};
  const auto map = BindPropMap(3, scroll, tile);
  Check(map.scale == PackHalf2(8, -3) && map.bias == PackHalf2(1.5f, -1.25f),
        "Apply vertex scroll before per-texture tiling");
  DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
  Check(ResolveAlphaTexSrvFormat(DXGI_FORMAT_BC4_TYPELESS, &format) && format == DXGI_FORMAT_BC4_UNORM &&
            ResolveAlphaTexSrvFormat(DXGI_FORMAT_BC4_UNORM, &format) && format == DXGI_FORMAT_BC4_UNORM,
        "BC4 detail maps use a linear single-channel view");
  Check(classify("M[AMSN_V][cheap_C]_Gbuf.ppo.pdb") == RtPropShader::kUnknown &&
            classify("M[Mb2]_Gbuf.ppo.pdb") == RtPropShader::kUnknown &&
            PropShader(nullptr) == RtPropShader::kUnknown, "Unverified layouts do not guess a color slot");
}

void CheckCavernShellExclusion() {
  // Siofra G-buffer draw from rtprop frame 1594, with combined FLVER index and vertex data.
  constexpr std::string_view code = "M[AMSN_V][Ov_N]_Gbuf.ppo.pdb";
  shader_desc ps = {code.data(), code.size()};
  erdlss::RtPropMaterialInfo mat;
  mat.shader = PropShader(&ps);
  mat.pos_slot = 0;
  erdlss::RtPropCaptureDraw draw;
  draw.index_va = 0x3f6ce0000ull;
  draw.index_avail = 453328;
  draw.index_size = 2;
  draw.index_count = 66675;
  draw.instance_count = 1;
  draw.vbs[0] = {0x3f6d008f0ull, 319968, 28};
  Check(!draw.StaticPropVertices(mat), "Exclude AEG230_990 before prop capture");
  draw.index_va += 0x200000ull;
  draw.vbs[0].va += 0x200000ull;
  Check(!draw.StaticPropVertices(mat), "Cavern shell exclusion survives buffer relocation");

  auto other = draw;
  other.vbs[0].avail += 16;
  other.index_avail += 16;
  Check(other.StaticPropVertices(mat) != nullptr, "Keep another mesh with the same shader and index count");
  other = draw;
  other.vbs[0].va += 16;
  Check(other.StaticPropVertices(mat) != nullptr, "Keep a mesh with a different FLVER stream offset");
  other = draw;
  other.index_count = 6960;
  other.index_avail = 91008;
  other.vbs[0] = {other.index_va + 0x5d20, 67168, 28};
  Check(other.StaticPropVertices(mat) != nullptr, "Keep the nearby Siofra prop using the same overlay material");
  mat.shader = erdlss::RtPropShader::kAmsn;
  Check(draw.StaticPropVertices(mat) != nullptr, "Keep unrelated materials with matching buffer sizes");
}

void CheckLegacyLightingProfile() {
  const auto name = "erdlss_sun_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(GetTickCount64());
  const auto ini = std::filesystem::temp_directory_path() / (name + ".ini");
  erdlss::AddonConfig cfg;
  erdlss::RtSettings settings;
  auto batch = std::make_unique<erdlss::RtBlasBatch>();
  auto props = std::make_unique<erdlss::RtPropBlas>();
  std::atomic<int> preset{}, stage{};
  std::atomic<bool> track{};
  const bool jobs = erdlss::ErCpuOpt::Enabled();
  auto load = [&] {
    erdlss::LoadAddonConfig(ini, cfg, settings, *batch, *props, preset, stage, track);
    erdlss::ErCpuOpt::SetEnabled(jobs);
  };
  load();
  Check(!settings.capture_scene, "Fresh profiles skip diagnostic scene capture");
  Check(settings.rt_refl_screen_history && settings.rt_refl_surface_cache,
        "RT reflection screen history and surface cache default to on");
  for (auto key : {L"RtGiEnabled", L"RtReflEnabled", L"RtLocalShadows", L"RtHitShade", L"RtShadowRayGen"})
    Check(WritePrivateProfileStringW(L"EldenRingDLSS", key, L"1", ini.c_str()) != 0, "Write legacy RT profile");
  load();
  Check(!settings.capture_scene, "Legacy lighting settings do not activate scene capture");
  settings.capture_scene = true;
  settings.rt_ao = true;
  settings.rt_ao_radius = 6.5f;
  settings.rt_ao_strength = 0.70f;
  settings.rt_refl = true;
  settings.rt_refl_screen_history = false;
  settings.rt_refl_surface_cache = false;
  erdlss::SaveAddonConfig(ini, cfg, settings, *batch, preset.load());
  Check(GetPrivateProfileIntW(L"EldenRingDLSS", L"RtGiEnabled", 0, ini.c_str()) == 1,
        "Saving the new profile leaves previous branch settings intact");
  settings.rt_ao = false;
  settings.rt_ao_radius = 4.0f;
  settings.rt_ao_strength = 0.85f;
  settings.rt_refl = false;
  settings.rt_refl_screen_history = true;
  settings.rt_refl_surface_cache = true;
  load();
  Check(settings.rt_ao && std::fabs(settings.rt_ao_radius.load() - 6.5f) < 1e-3f &&
            std::fabs(settings.rt_ao_strength.load() - 0.70f) < 1e-3f,
        "RT Ambient Occlusion settings round-trip cleanly");
  Check(settings.rt_refl && !settings.rt_refl_screen_history && !settings.rt_refl_surface_cache,
        "RT reflection screen history and surface cache settings round-trip cleanly");
  std::filesystem::remove(ini);
}

void CheckRtPresetsAndDefaults() {
  erdlss::AddonConfig cfg;
  erdlss::RtSettings settings;
  auto batch = std::make_unique<erdlss::RtBlasBatch>();
  auto props = std::make_unique<erdlss::RtPropBlas>();
  std::atomic<int> rr_preset{0};

  // F10 burst capture hotkey must be opt-in by default for release builds.
  erdlss::DiagCapture diag;
  Check(!diag.ui_hotkey_enabled.load(), "F10 diagnostic burst capture hotkey defaults to off");

  // Applying each preset must round-trip through DetectRtQualityPreset and leave render_scale untouched.
  cfg.render_scale = 0.67f;
  constexpr float kExpectedTreeRange[3] = {120.0f, 180.0f, 250.0f};
  constexpr float kExpectedTreeBake[3] = {50.0f, 60.0f, 80.0f};
  constexpr float kExpectedPropsRange[3] = {250.0f, 1000.0f, 0.0f};
  for (int i = 0; i < 3; ++i) {
    const auto p = static_cast<erdlss::RtQualityPreset>(i);
    erdlss::ApplyRtQualityPreset(p, settings, *batch, *props);
    Check(erdlss::DetectRtQualityPreset(settings, *batch) == p, "Applied RT preset detects cleanly");
    Check(settings.rt_sun.load() && settings.rt_sun_vis_mode.load() == 2,
          "RT preset enables traced RT sun visibility (not ER shadow mask)");
    Check(std::fabs(settings.rt_ao_radius.load() - 6.0f) < 1e-4f, "RT preset defaults AO radius to 6 m");
    Check(std::fabs(settings.rt_ao_strength.load() - 1.0f) < 1e-4f, "RT preset defaults AO strength to 100%");
    Check(settings.rt_sun_drop_fake_fill.load(), "RT preset removes artificial shadow fill by default");
    Check(settings.add_static_props.load() &&
              std::fabs(settings.static_props_range.load() - kExpectedPropsRange[i]) < 1e-3f,
          "RT preset sets preset-specific expanded TLAS range (250 m / 1000 m / All)");
    Check(settings.rt_sun_max_dist.load() == 0.0f,
          "RT preset defaults sun shadow distance to unlimited (All)");
    Check(batch->GetGroupCap() == 128u, "RT preset sets BLAS refit batch cap to 128");
    Check(std::fabs(settings.rt_activate_range.load() - kExpectedTreeRange[i]) < 1e-3f &&
              std::fabs(settings.rt_bake_trees_dist.load() - kExpectedTreeBake[i]) < 1e-3f,
          "RT preset sets preset-specific tree shadow and distant wind-freeze ranges");
    Check(std::fabs(cfg.render_scale.load() - 0.67f) < 1e-4f, "RT preset leaves DLSS render scale independent");
  }

  // Going at/beyond 6 km maps to 0.0f (All / unlimited) in RtPropBlas, and coarse capture must NOT clip unlimited to 40 m.
  props->SetMaxDistance(6500.0f);
  Check(props->MaxDistance() == 0.0f && props->Status().find(", all)") != std::string::npos,
        "RtPropBlas maps distances >= 6 km to unlimited (All)");
  Check(erdlss::RtPropBlas::WithinCoarseCaptureRange(0.0f, 100.0f * 100.0f) &&
            erdlss::RtPropBlas::WithinCoarseCaptureRange(0.0f, 12000.0f * 12000.0f),
        "RtPropBlas coarse capture range allows all distances when MaxDistance == 0 (All)");
  Check(erdlss::RtPropBlas::WithinCoarseCaptureRange(250.0f, 289.0f * 289.0f) &&
            !erdlss::RtPropBlas::WithinCoarseCaptureRange(250.0f, 291.0f * 291.0f),
        "RtPropBlas coarse capture range enforces MaxDistance + 40 m margin for finite ranges");
  props->SetMaxDistance(500.0f);
  Check(std::fabs(props->MaxDistance() - 500.0f) < 1e-3f, "RtPropBlas preserves finite distances below 6 km");
  props->SetMaxDistance(0.0f);
  Check(props->MaxDistance() == 0.0f, "RtPropBlas treats 0 as unlimited (All)");

  // Presets are non-locking: modifying any single toggle, slider, or BLAS batching setting switches detection to Custom.
  erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kBalanced, settings, *batch, *props);
  settings.rt_local = false;
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kCustom,
        "Disabling a single toggle switches preset detection to Custom");
  settings.rt_local = true;
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kBalanced,
        "Restoring the toggle returns detection to Balanced");
  settings.rt_ao_radius = 7.5f;
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kCustom,
        "Editing an Advanced slider switches preset detection to Custom");
  settings.rt_ao_radius = 6.0f;
  batch->SetGroupCap(32u);
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kCustom,
        "Changing BLAS batch group cap switches preset detection to Custom");
  batch->SetGroupCap(128u);
  batch->SetMode(erdlss::RtBlasBatch::Mode::kNative);
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kCustom,
        "Changing BLAS batch mode switches preset detection to Custom");
  batch->SetMode(erdlss::RtBlasBatch::Mode::kGroupBarriers);
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kBalanced,
        "Restoring BLAS batch settings returns detection to Balanced");

  // Performance preset ignores sub-settings of disabled features (rt_refl/rt_local).
  erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kPerformance, settings, *batch, *props);
  settings.rt_refl_max_dist = 450.0f;
  settings.rt_local_rays = 2;
  Check(erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kPerformance,
        "Performance preset stays matched when disabled feature sub-settings differ");

  // RestoreAddonDefaults must match the exact shipped package/EldenRingDLSS.ini defaults.
  erdlss::RestoreAddonDefaults(cfg, settings, *batch, *props, rr_preset);
  Check(cfg.enabled.load() && cfg.ray_reconstruction.load() && cfg.wind_motion && cfg.wind_trees && cfg.npc_motion &&
            cfg.water_reflections && cfg.chromatic_aberration && !cfg.object_blur &&
            erdlss::DetectRtQualityPreset(settings, *batch) == erdlss::RtQualityPreset::kBalanced,
        "RestoreAddonDefaults applies shipped Balanced defaults");

  // Missing INI must also fall back to the exact shipped Balanced defaults (not silently disable features).
  {
    const auto missing_ini = std::filesystem::temp_directory_path() /
                             ("erdlss_missing_" + std::to_string(GetCurrentProcessId()) + ".ini");
    std::error_code ec;
    std::filesystem::remove(missing_ini, ec);
    erdlss::AddonConfig miss_cfg;
    erdlss::RtSettings miss_rt;
    auto miss_batch = std::make_unique<erdlss::RtBlasBatch>();
    auto miss_props = std::make_unique<erdlss::RtPropBlas>();
    std::atomic<int> miss_rrp{0}, miss_stage{3};
    std::atomic<bool> miss_track{false};
    const bool jobs = erdlss::ErCpuOpt::Enabled();
    erdlss::LoadAddonConfig(missing_ini, miss_cfg, miss_rt, *miss_batch, *miss_props, miss_rrp, miss_stage, miss_track);
    erdlss::ErCpuOpt::SetEnabled(jobs);
    Check(miss_cfg.enabled.load() && miss_cfg.ray_reconstruction.load() && miss_cfg.wind_motion &&
              miss_cfg.wind_trees && miss_cfg.npc_motion &&
              erdlss::DetectRtQualityPreset(miss_rt, *miss_batch) == erdlss::RtQualityPreset::kBalanced,
          "Missing INI falls back to shipped Balanced defaults");
  }

  // Restore Defaults must not disable live resource-state tracking, and enabling Frame Generation must enable it.
  {
    const bool prev_track = g_track_resource_states.load();
    const int prev_fg = g_config.frame_generation;
    g_track_resource_states = false;
    SetFrameGeneration(2);
    Check(g_config.frame_generation == 2 && g_track_resource_states.load(),
          "Enabling Frame Generation turns on resource-state tracking");
    erdlss::RestoreAddonDefaults(g_config, settings, *batch, *props, rr_preset);
    Check(g_config.frame_generation == 0 && g_track_resource_states.load(),
          "RestoreAddonDefaults preserves active resource-state tracking");
    g_config.frame_generation = prev_fg;
    g_track_resource_states = prev_track;
  }

  // ToggleKey formatting must dynamically reflect the configured virtual key rather than hardcoding F9.
  Check(FormatVirtualKey(VK_F9) == "F9" && FormatVirtualKey(VK_F10) == "F10" && FormatVirtualKey(0) == "None",
        "FormatVirtualKey formats configured ToggleKey dynamically");

  const std::filesystem::path pkg_ini = std::filesystem::path(ERDLSS_SOURCE_DIR) / "package" / "EldenRingDLSS.ini";
  Check(std::filesystem::exists(pkg_ini), "Packaged EldenRingDLSS.ini is found regardless of test working directory");
  {
    erdlss::AddonConfig pkg_cfg;
    erdlss::RtSettings pkg_rt;
    auto pkg_batch = std::make_unique<erdlss::RtBlasBatch>();
    auto pkg_props = std::make_unique<erdlss::RtPropBlas>();
    std::atomic<int> pkg_rrp{0}, pkg_stage{3};
    std::atomic<bool> pkg_track{false};
    erdlss::LoadAddonConfig(pkg_ini, pkg_cfg, pkg_rt, *pkg_batch, *pkg_props, pkg_rrp, pkg_stage, pkg_track);
    Check(erdlss::DetectRtQualityPreset(pkg_rt, *pkg_batch) == erdlss::RtQualityPreset::kBalanced,
          "Packaged EldenRingDLSS.ini loads as the Balanced RT preset");
    Check(pkg_batch->GetGroupCap() == 128u && std::fabs(pkg_props->MaxDistance() - 1000.0f) < 1e-3f &&
              pkg_rt.rt_sun_max_dist.load() == 0.0f && pkg_rt.rt_sun_drop_fake_fill.load() &&
              std::fabs(pkg_rt.rt_ao_strength.load() - 1.0f) < 1e-4f,
          "Packaged EldenRingDLSS.ini matches all updated RT defaults");
    Check(pkg_cfg.enabled.load() == cfg.enabled.load() &&
              pkg_cfg.ray_reconstruction.load() == cfg.ray_reconstruction.load() &&
              pkg_cfg.wind_motion == cfg.wind_motion && pkg_cfg.wind_trees == cfg.wind_trees &&
              pkg_cfg.npc_motion == cfg.npc_motion && pkg_cfg.water_reflections == cfg.water_reflections &&
              pkg_cfg.chromatic_aberration == cfg.chromatic_aberration && pkg_cfg.object_blur == cfg.object_blur,
          "Packaged EldenRingDLSS.ini matches RestoreAddonDefaults exactly");
  }
}

void CheckRtPlusComparison() {
  erdlss::RtSettings cfg;
  auto batch = std::make_unique<erdlss::RtBlasBatch>(cfg.rt_plus_enabled);
  auto props = std::make_unique<erdlss::RtPropBlas>();
  erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kBalanced, cfg, *batch, *props);
  cfg.refit_every = 3;
  cfg.dist_near = 12.0f;
  cfg.capture_scene = true;
  cfg.raw = true;
  cfg.rt_blas_lod_step = 1;
  batch->SetGroupCap(16);
  std::atomic<const erdlss::RtSettings*> bound{&cfg};
  cfg.rt_plus_enabled = false;
  const auto& game = cfg.ForRendering();
  Check(!game.rt_ao && !game.rt_sun && !game.rt_local && !game.rt_refl && !game.rt_transmittance &&
            !game.WantSceneCapture() && !game.add_static_props && game.RawMode(true) == 0,
        "RT+ off bypasses lighting, scene capture, expanded geometry and raw denoisers");
  Check(erdlss::RtSettings::ForHook(bound) == &game && game.rt_activate_range == 0.0f &&
            game.rt_bake_trees_dist == 0.0f && game.rt_blas_lod_step == 0 && !erdlss::RtAsSchedule::Throttling(game),
        "RT+ off restores the native tree range, wind, LOD and refit schedule");
  using Mode = erdlss::RtBlasBatch::Mode;
  Check(batch->ActiveMode() == Mode::kNative && batch->GetMode() == Mode::kGroupBarriers,
        "RT+ off bypasses batching without changing the saved mode");
  cfg.rt_plus_enabled = true;
  Check(erdlss::RtSettings::ForHook(bound) == &cfg && cfg.rt_sun && cfg.rt_ao && cfg.WantSceneCapture() &&
            cfg.RawMode(true) == 2 && cfg.rt_blas_lod_step == 1 && erdlss::RtAsSchedule::Throttling(cfg) &&
            batch->ActiveMode() == Mode::kGroupBarriers && batch->GetGroupCap() == 16,
        "RT+ on restores preset and custom overrides");
  const int toggle_key = g_config.toggle_key;
  g_config.toggle_key = VK_F8;
  Check(RtPlusToggleKey() == VK_F7, "RT+ hotkey avoids F8 if assigned to DLSS");
  g_config.toggle_key = toggle_key;
}

void CheckRrTransitions() {
  g_config.enabled = true;
  g_config.ray_reconstruction = true;
  g_config.render_scale = 0.5f;
  g_frame = 100;
  g_recreate = false;
  g_upscale_at_composite = false;
  g_rt_settings.raw = false;
  g_rt_settings.rr_raw_mode = 1;
  auto success = [] { RrEvaluation evaluation; evaluation.Complete(true); };
  success();
  Check(RawMode() == 1, "successful RR should enable its raw lighting");
  g_reset = false;
  SetRtPlusEnabled(false);
  Check(!RtPlusEnabled() && RawMode() == 0 && RrProcessingActive() && g_config.render_scale == 0.5f &&
            g_reset && !SkipErSunActive() && !SkipErRtaoActive(),
        "RT+ off restores game lighting and resets history while keeping RR and render scale");
  g_reset = false;
  SetRtPlusEnabled(false);
  Check(!g_reset, "repeating RT+ off leaves history intact");
  SetRtPlusEnabled(true);
  Check(RtPlusEnabled() && RawMode() == 1 && g_reset, "RT+ on resets history and restores RR raw lighting");
  SetDlssEnabled(false);
  Check(!g_rr_active && RawMode() == 0, "F9/overlay/remote disable must restore game lighting");
  SetDlssEnabled(true);
  Check(RawMode() == 0, "reenabling DLSS must wait for successful RR");
  success();
  g_config.ray_reconstruction = false;
  Check(RawMode() == 0, "RR off must override a previously active feature");
  g_config.ray_reconstruction = true;
  g_recreate = true;
  Check(RawMode() == 0, "feature recreation must restore denoising");
  g_recreate = false;
  g_frame = 101;
  Check(RawMode() == 1, "RR can supply the next frame's lighting");
  g_frame = 103;
  Check(RawMode() == 0, "menus/loading must expire the previous RR result");
  success();
  g_config.render_scale = 0.67f;
  Check(RawMode() == 0, "changed render scale must not reuse previous RR eligibility");
  g_config.render_scale = 0.5f;
  { RrEvaluation failed; }
  Check(!g_rr_active && RawMode() == 0, "early return/evaluation failure must clear RR state");
  success();
  { RrEvaluation sr; sr.Complete(false); }
  Check(RawMode() == 0, "SR must keep the game's denoisers");
  g_rt_settings.raw = true;
  Check(RawMode() == 2, "explicit development raw override should remain available");
  g_rt_settings.raw = false;
}

void CheckNativeDxrInputs() {
  // ReShade 6.9.1 crash capture: IndexCount and IndexFormat occupied the bytes that
  // the old event decoder dereferenced as ID3D12Resource* (0x0000002a0000003c).
  D3D12_RAYTRACING_GEOMETRY_DESC geometries[2] = {};
  geometries[0].Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
  auto& tri = geometries[1].Triangles;
  geometries[1].Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
  tri.VertexBuffer = {0x309060000ull, 32};
  tri.IndexBuffer = 0x300000080ull;
  tri.IndexCount = 60;
  tri.IndexFormat = DXGI_FORMAT_R32_UINT;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
  inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  inputs.NumDescs = 2;
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  inputs.pGeometryDescs = geometries;
  erdlss::BlasGeomSrc geom;
  Check(!DecodeNativeBlasGeom(inputs, 0, geom) && !DecodeNativeBlasGeom(inputs, 2, geom),
        "skip AABBs and invalid indices without shifting BLAS geometry slots");
  Check(DecodeNativeBlasGeom(inputs, 1, geom) && geom.ib_va == tri.IndexBuffer && geom.vb_va == tri.VertexBuffer.StartAddress &&
            geom.vb_stride == 32 && geom.index_count == 60 && geom.ib_is_32bit,
        "read native DXR triangle addresses without interpreting index metadata as a COM object");
  const D3D12_RAYTRACING_GEOMETRY_DESC* ptrs[] = {nullptr, &geometries[1]};
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
  inputs.ppGeometryDescs = ptrs;
  tri.IndexFormat = DXGI_FORMAT_R16_UINT;
  Check(!DecodeNativeBlasGeom(inputs, 0, geom) && DecodeNativeBlasGeom(inputs, 1, geom) &&
            geom.ib_va == tri.IndexBuffer && !geom.ib_is_32bit, "native pointer-array BLAS supports 16-bit indices");
  tri.IndexCount = 0;
  Check(DecodeNativeBlasGeom(inputs, 1, geom) && !geom.ib_va, "non-indexed geometry has no index address");
  inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  inputs.InstanceDescs = 0x300000000ull;
  Check(!DecodeNativeBlasGeom(inputs, 0, geom), "never interpret a TLAS instance address as a geometry array");

  auto desc = std::make_unique<erdlss::Descriptors>();
  desc->TrackBuffer(0x1234, 0x300000000ull, 4096);
  for (int i = 0; i < 2; ++i) {
    uint64_t bytes = 0;
    const auto range = desc->ResolveBufferVa(tri.IndexBuffer, 240, &bytes);
    Check(range.buffer.handle == 0x1234 && range.offset == 128 && bytes == 4096,
          "dynamic IB registration retains the full allocation on lookup and cache hit");
  }
  desc->UntrackBuffer(0x1234, 0x300000000ull);
  const resource upload{0x5678};
  g_upload_buffers.push_back({0x500000000ull, 96, upload});
  resource found = {};
  uint64_t va = 0x500000040ull;
  Check(ResolveUpload(&found, &va, 32) && found == upload && va == 64, "resolve small shader record at upload end");
  va = 0x500000040ull;
  Check(!ResolveUpload(&found, &va, 33), "reject shader record extending past upload");
  va = UINT64_MAX - 8;
  Check(!ResolveUpload(&found, &va, 32), "reject shader record wrapping past VA limit");
  OnDestroyResource(nullptr, upload);
}

void CheckResourceDestruction() {
  const resource destroyed{0x12345000}, other{0x23456000};
  g_depth = g_depth_copy = g_motion_src = g_emissive = g_half_depth = g_taa_source = destroyed.handle;
  g_upload_buffers.push_back({0x1000, 65536, destroyed});
  g_upload_buffers.push_back({0x2000, 65536, other});
  Watch(destroyed.handle);
  Watch(other.handle);
  g_track_resource_states = true;
  const resource_usage read = resource_usage::shader_resource;
  auto notify_read = [](resource r) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = reinterpret_cast<ID3D12Resource*>(r.handle);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    OnNativeResourceBarriers(1, &b);
  };
  notify_read(destroyed);
  notify_read(other);
  g_reset = false;
  g_rr_active = true;
  // Native resource destruction can reenter the callback from a guarded pass.
  {
    std::lock_guard lock(g_resource_cache_mutex);
    OnDestroyResource(nullptr, destroyed);
  }
  Check(g_depth == 0 && g_depth_copy == 0 && g_motion_src == 0 && g_emissive == 0 && g_half_depth == 0 &&
            g_taa_source == 0, "destroyed resource must be removed from all texture caches");
  Check(WatchedUsage(destroyed.handle) == resource_usage::undefined, "destroyed resource must lose tracked state");
  Check(WatchedUsage(other.handle) == read, "unrelated resource state must survive invalidation");
  Check(g_upload_buffers.size() == 1 && g_upload_buffers[0].buffer == other, "only destroyed upload entry is removed");
  Check(g_reset && !g_rr_active, "target recreation must reset temporal history and raw RR lighting");
  Watch(destroyed.handle);
  Check(WatchedUsage(destroyed.handle) == resource_usage::undefined, "reused resource address must start with no state");
  OnDestroyResource(nullptr, other);
  OnDestroyResource(nullptr, destroyed);
}

void CheckScaleTransitions() {
  Check(FeatureRenderSize(3840, 1920, 0.67f) == 2572 && FeatureRenderSize(2160, 1080, 0.67f) == 1448,
        "50% input must create a 67% feature at the requested size");
  Check(!AtRequestedRenderSize(3840, 1920, 0.67f), "transitional old size must not trigger shrinking the new feature");
  Check(AtRequestedRenderSize(3840, 2572, 0.67f), "new scale should settle at the engine's rounded dimensions");
  Check(FeatureRenderSize(3840, 2572, 0.5f) == 1920, "scale decreases must not retain the old larger creation size");
  Check(FeatureRenderSize(3840, 3840, 0.5f) == 1920, "native/loading input must still create the requested scaled feature");
  Check(FeatureRenderSize(3840, 1920, 1.0f) == 3840, "returning to DLAA must create native input capacity");
  Check(FeatureRenderSize(3840, 2224, 0.58f) >= 2224, "engine width rounding must remain accepted");
  Check(TargetJitterPhases(false, 0.67f, 0) == 0, "disabling DLSS must release TAA jitter hold");
  Check(TargetJitterPhases(true, 1.0f, 0) == 32, "DLAA must use >= 32 Halton jitter phases");
  Check(TargetJitterPhases(true, 0.67f, 0) == 32, "DLSS Quality must use >= 32 Halton jitter phases");
  Check(TargetJitterPhases(true, 0.50f, 0) == 32, "DLSS Performance must use 32 Halton jitter phases");
  Check(TargetJitterPhases(true, 0.33f, 0) == 64, "DLSS Ultra Performance must scale up to 64 Halton jitter phases");
  Check(TargetJitterPhases(true, 1.0f, 48) == 48, "explicit jitter phase override must be honored");

  // SceneBokeh_SimpleBlur* reads dynamicScreenPercentage[4] from CB_BOKEH_PARAM (pixel b0 +144) instead of b4.
  float bokeh3[16] = {
      0.5f, 0.5f, 1.0f / 1280.0f, 1.0f / 720.0f,
      0.5f, 0.5f, 1.0f / 640.0f,  1.0f / 360.0f,
      0.5f, 0.5f, 1.0f / 320.0f,  1.0f / 180.0f,
      0.0f, 0.0f, 0.0f,           0.0f,
  };
  Check(PatchSceneBokehPercentages(bokeh3), "3-level SceneBokeh percentages must be promoted to full screen");
  Check(bokeh3[0] == 1.0f && bokeh3[1] == 1.0f && bokeh3[2] == 1.0f / 1280.0f && bokeh3[3] == 1.0f / 720.0f &&
            bokeh3[4] == 1.0f && bokeh3[5] == 1.0f && bokeh3[8] == 1.0f && bokeh3[9] == 1.0f &&
            bokeh3[12] == 0.0f && bokeh3[13] == 0.0f,
        "SceneBokeh patch must preserve texel reciprocals and unused slots");
  Check(!PatchSceneBokehPercentages(bokeh3), "already-promoted SceneBokeh percentages must be idempotent");

  float bokeh4[16] = {
      0.67f, 0.67f, 1.0f / 1280.0f, 1.0f / 720.0f,
      0.67f, 0.67f, 1.0f / 640.0f,  1.0f / 360.0f,
      0.67f, 0.67f, 1.0f / 320.0f,  1.0f / 180.0f,
      0.67f, 0.67f, 1.0f / 160.0f,  1.0f / 90.0f,
  };
  Check(PatchSceneBokehPercentages(bokeh4) && bokeh4[12] == 1.0f && bokeh4[13] == 1.0f &&
            bokeh4[14] == 1.0f / 160.0f && bokeh4[15] == 1.0f / 90.0f,
        "4-level SceneBokeh fade variant must promote all four pyramid slots");
}

void CheckLiveBlur() {
  g_config.render_scale = 1.0f;
  g_config.object_blur = false;
  g_track_resource_states = false;
  const resource motion{0x34567000};
  g_motion_src = motion.handle;
  Watch(motion.handle);
  const resource_usage read = resource_usage::shader_resource;
  auto notify_read = [](resource r) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = reinterpret_cast<ID3D12Resource*>(r.handle);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    OnNativeResourceBarriers(1, &b);
  };
  notify_read(motion);
  Check(WatchedUsage(motion.handle) == resource_usage::undefined, "unused barrier listener should be dormant");
  SetObjectBlur(true);
  notify_read(motion);
  Check(g_config.object_blur && WatchedUsage(motion.handle) == read,
        "enabling object blur at native size must start tracking motion state");
  SetObjectBlur(false);
  Check(!g_config.object_blur, "live object blur disable must apply");
  OnDestroyResource(nullptr, motion);
}

void CheckGpuWrappers(const std::wstring& sdk_dir) {
  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
  Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                     IID_PPV_ARGS(&adapter))), "select GPU");
  Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))), "create D3D12 device");
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
  Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
  Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))), "create allocator");
  Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&list))), "create list");
  Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");
  erdlss::Dlss dlss;
  const fs::path logs = fs::temp_directory_path() / L"erdlss-regressions";
  fs::create_directories(logs);
  Check(dlss.Init(device.Get(), sdk_dir, logs.wstring()), dlss.status().c_str());
  Check(dlss.Create(list.Get(), 3840, 2160, FeatureRenderSize(3840, 1920, 0.67f),
                    FeatureRenderSize(2160, 1080, 0.67f), 0.67f, 13, true, false), dlss.status().c_str());
  Check(dlss.accepts(2572, 1448), "real NGX feature must accept the requested 67% input");
  Check(std::clamp(0.67f, dlss.min_scale(), dlss.max_scale()) > 0.66f,
        "real NGX scale clamp must allow the increase from 50% to 67%");
  Check(SUCCEEDED(list->Close()), "close feature creation list");
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 1)), "signal feature creation");
  HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr, "create completion event");
  Check(SUCCEEDED(fence->SetEventOnCompletion(1, event)), "set completion event");
  const DWORD wait = WaitForSingleObject(event, 10000);
  CloseHandle(event);
  Check(wait == WAIT_OBJECT_0, "wait for feature creation before release");
  Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset creation list");
  Check(dlss.rr_available(), "Ray Reconstruction must be available for the GPU checks");
  Check(dlss.Create(list.Get(), 3840, 2160, FeatureRenderSize(3840, 1920, 0.67f),
                    FeatureRenderSize(2160, 1080, 0.67f), 0.67f, 0, true, false, true), dlss.status().c_str());
  Check(dlss.feature_rr() && dlss.accepts(2572, 1448), "real RR feature must accept the increased render size");
  Check(SUCCEEDED(list->Close()), "close RR creation list");
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 2)), "signal RR creation");
  event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr, "create RR completion event");
  Check(SUCCEEDED(fence->SetEventOnCompletion(2, event)), "set RR completion event");
  const DWORD rr_wait = WaitForSingleObject(event, 10000);
  CloseHandle(event);
  Check(rr_wait == WAIT_OBJECT_0, "wait for RR creation before release");

  // Scales in 72%..99% must map to Quality (never unsupported UltraQuality) and succeed in both DLSS-SR and DLSS-RR.
  uint64_t next_fence = 3;
  for (const float scale : {0.72f, 0.85f, 0.99f}) {
    const uint32_t rw = FeatureRenderSize(2560, 2560, scale);
    const uint32_t rh = FeatureRenderSize(1440, 1440, scale);
    for (const bool use_rr : {false, true}) {
      Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)),
            "reset list for high-scale DLSS check");
      Check(dlss.Create(list.Get(), 2560, 1440, rw, rh, scale, 0, true, false, use_rr), dlss.status().c_str());
      Check(dlss.accepts(rw, rh), "high-scale DLSS feature must accept its requested render size");
      Check(SUCCEEDED(list->Close()), "close high-scale DLSS creation list");
      queue->ExecuteCommandLists(1, lists);
      Check(SUCCEEDED(queue->Signal(fence.Get(), next_fence)), "signal high-scale DLSS creation");
      HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      Check(ev != nullptr, "create high-scale completion event");
      Check(SUCCEEDED(fence->SetEventOnCompletion(next_fence++, ev)), "set high-scale completion event");
      const DWORD w = WaitForSingleObject(ev, 10000);
      CloseHandle(ev);
      Check(w == WAIT_OBJECT_0, "wait for high-scale DLSS creation");
    }
  }
  dlss.Shutdown();

  erdlss::SkinMotion skin;
  Check(skin.Init(device.Get()), skin.status().c_str());
  const uint64_t scope_a = skin.BeginList(), scope_b = skin.BeginList();
  erdlss::SkinMotion::Job a, b, a_second;
  // These input addresses are used only for CPU job planning; they are never submitted to the GPU.
  auto prepare = [&](uint64_t scope, uint32_t part, erdlss::SkinMotion::Job* job) {
    return skin.PrepareJob(0x100000, 4096, 0x200000, 4096, 0x300000, 0x400000, 4096, 1, part, 100, scope, job);
  };
  Check(prepare(scope_a, 1, &a) && prepare(scope_b, 2, &b) && prepare(scope_a, 3, &a_second), "prepare parallel NPC jobs");
  Check(a.prev != b.prev && a.store_offset != b.store_offset, "parallel lists must not alias previous-pose windows");
  Check(a_second.prev == a.prev && a_second.store_offset == a.store_offset,
        "draws within a list should still share their window");
  Check(!prepare(0, 1, &a), "an unscoped NPC job must be rejected");
  skin.Shutdown();
}

// The water reflections' depth pass on a synthetic depth buffer, with the D3D12 debug layer when it is installed.
void CheckWaterSsr() {
  Microsoft::WRL::ComPtr<ID3D12Debug> debug;
  const bool validated = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
  if (validated) debug->EnableDebugLayer();
  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
  Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                     IID_PPV_ARGS(&adapter))), "select GPU");
  Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))), "create D3D12 device");
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
  Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
  Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))), "create allocator");
  Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&list))), "create list");
  Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");

  erdlss::WaterSsr ssr;
  using Target = erdlss::WaterSsr::Target;
  Check(ssr.Init(device.Get()), ssr.status().c_str());
  Check(!ssr.Prepare(1920, 1080, 1.0f, 1.0f, 1), "a whole share needs no textures");
  Check(ssr.Prepare(1920, 1080, 0.5f, 0.5f, 1) && ssr.width() == 3840 && ssr.height() == 2160 &&
            ssr.share_width() == 1920.0f && ssr.share_height() == 1080.0f,
        "at 50% the share of the textures must be the engine's whole half size");
  Check(ssr.Prepare(1920, 1080, 0.67f, 0.67f, 2) && ssr.width() == 2880 && ssr.height() == 1632 &&
            ssr.share_width() >= 1920.0f && ssr.share_height() >= 1080.0f,
        "at 67% the textures must round up to multiples of 32 and cover the engine's half size");
  Check(ssr.MipWidth(5) == 90 && ssr.MipHeight(5) == 51 && erdlss::WaterSsr::Level(Target::kBlur, 1) == 0,
        "mip sizes and the blur texture's levels");

  // A 4K depth buffer at 0.25 with one nearer texel (0.75) at (101, 51); reversed Z, so the nearer one must win.
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = 3840;
  desc.Height = 2160;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
  desc.SampleDesc.Count = 1;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  D3D12_CLEAR_VALUE clear = {};
  clear.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  Microsoft::WRL::ComPtr<ID3D12Resource> depth;
  Check(SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                                  &clear, IID_PPV_ARGS(&depth))), "create the source depth");
  Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> dsv_heap;
  const D3D12_DESCRIPTOR_HEAP_DESC dsv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  Check(SUCCEEDED(device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsv_heap))), "create a DSV heap");
  D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
  dv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
  device->CreateDepthStencilView(depth.Get(), &dv, dsv);
  list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25f, 0, 0, nullptr);
  const D3D12_RECT near_texel = {101, 51, 102, 52};
  list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.75f, 0, 1, &near_texel);
  constexpr D3D12_RESOURCE_STATES kRead =
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  D3D12_RESOURCE_BARRIER barrier = erdlss::Transition(depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, kRead);
  list->ResourceBarrier(1, &barrier);
  const float depth_param[2] = {-5.00679e-06f, 19.9731f};  // g_vDepthComputeParam .x and .z from the 67% capture
  Check(ssr.ConvertDepth(list.Get(), depth.Get(), depth_param), "run the depth pass");
  // The other entry points' transitions, for the debug layer.
  ssr.BeginWater(list.Get(), 0, 1);
  ssr.EndWater(list.Get());
  Check(!ssr.BeginChain(list.Get(), Target::kBlur, 0), "the blur texture has no top mip");
  for (uint32_t mip = 1; mip < erdlss::WaterSsr::kMips; ++mip)
    for (const Target target : {Target::kReflection, Target::kBlur}) {
      Check(ssr.BeginChain(list.Get(), target, mip), "begin a mip draw");
      ssr.EndChain(list.Get(), target, mip);
    }

  // Read back the linear depth and the depth plane.
  struct Readback {
    ID3D12Resource* texture;
    D3D12_RESOURCE_STATES state;
    DXGI_FORMAT format;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT64 bytes;
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
  };
  Readback reads[2] = {{ssr.linear_depth(), kRead, DXGI_FORMAT_R16_FLOAT, {}, 0, nullptr},
                       {ssr.depth(), D3D12_RESOURCE_STATE_DEPTH_WRITE, DXGI_FORMAT_R32_TYPELESS, {}, 0, nullptr}};
  for (Readback& r : reads) {
    const D3D12_RESOURCE_DESC td = r.texture->GetDesc();
    device->GetCopyableFootprints(&td, 0, 1, 0, &r.footprint, nullptr, nullptr, &r.bytes);
    r.buffer.Attach(erdlss::CreateBuffer(device.Get(), r.bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
    Check(r.buffer != nullptr, "create a readback buffer");
    barrier = erdlss::Transition(r.texture, r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &barrier);
    D3D12_TEXTURE_COPY_LOCATION dst = {r.buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = r.footprint;
    D3D12_TEXTURE_COPY_LOCATION src = {r.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    barrier = erdlss::Transition(r.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, r.state);
    list->ResourceBarrier(1, &barrier);
  }
  Check(SUCCEEDED(list->Close()), "close the depth pass list");
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 1)), "signal the depth pass");
  HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr && SUCCEEDED(fence->SetEventOnCompletion(1, event)) &&
            WaitForSingleObject(event, 10000) == WAIT_OBJECT_0, "wait for the depth pass");
  CloseHandle(event);

  const auto texel = [](const Readback& r, uint32_t x, uint32_t y) {
    void* data = nullptr;
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(r.bytes)};
    Check(SUCCEEDED(r.buffer->Map(0, &range, &data)) && data != nullptr, "map a readback buffer");
    const auto* row = static_cast<const uint8_t*>(data) + static_cast<size_t>(y) * r.footprint.Footprint.RowPitch;
    float value;
    if (r.format == DXGI_FORMAT_R16_FLOAT) {
      uint16_t half;
      std::memcpy(&half, row + x * 2, 2);
      value = DirectX::PackedVector::XMConvertHalfToFloat(half);
    } else {
      std::memcpy(&value, row + x * 4, 4);  // the depth plane of D32S8 copies as R32
    }
    const D3D12_RANGE none = {0, 0};
    r.buffer->Unmap(0, &none);
    return value;
  };
  const Readback& lin = reads[0];
  const Readback& dep = reads[1];
  const auto linear = [&](float d) { return -(depth_param[1] * (depth_param[0] - d)); };
  const auto close = [](float a, float b, float tolerance) { return std::fabs(a - b) <= tolerance; };
  // (76, 38) covers the source texel (101, 51): 101.5 / (3840 / 2880) and 51.5 / (2160 / 1632).
  Check(close(texel(dep, 76, 38), 0.75f, 1e-6f) && close(texel(dep, 75, 38), 0.25f, 1e-6f) &&
            close(texel(dep, 77, 38), 0.25f, 1e-6f) && close(texel(dep, 76, 37), 0.25f, 1e-6f) &&
            close(texel(dep, 76, 39), 0.25f, 1e-6f),
        "the nearest full-size texel must win, in the texel that covers it");
  Check(close(texel(lin, 76, 38), linear(0.75f), 0.02f) && close(texel(lin, 75, 38), linear(0.25f), 0.01f),
        "the linear depth must follow GXSsrConvertDepth's formula");
  // The share is 1930 x 1094 texels (67% of 2880 x 1632, rounded up), then a far border of 2 texels.
  Check(close(texel(dep, 1929, 1093), 0.25f, 1e-6f) && texel(dep, 1930, 500) == 0.0f &&
            texel(dep, 1931, 500) == 0.0f && texel(dep, 500, 1095) == 0.0f,
        "the share must hold the scene and the border the far plane");
  Check(close(texel(lin, 1931, 500), linear(0.0f), 1e-6f), "the border's linear depth must be the far plane's");

  if (validated) {
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
    if (SUCCEEDED(device.As(&info))) {
      uint64_t errors = 0;
      for (UINT64 i = 0, n = info->GetNumStoredMessages(); i < n; ++i) {
        SIZE_T size = 0;
        info->GetMessage(i, nullptr, &size);
        std::vector<uint8_t> buffer(size);
        auto* const message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
        if (FAILED(info->GetMessage(i, message, &size)) || message->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
        std::fprintf(stderr, "D3D12: %s\n", message->pDescription);
        ++errors;
      }
      Check(errors == 0, "the D3D12 debug layer must report no errors");
    }
  }
  std::printf("water reflections checked (D3D12 debug layer %s)\n", validated ? "on" : "not installed");
  ssr.Shutdown();
}

// A D3D12 device with the debug layer when it is installed, a direct queue and one list for the GPU checks below.
struct GpuTest {
  bool validated = false;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  HANDLE event = nullptr;
  uint64_t fence_value = 0;

  GpuTest() {
    Microsoft::WRL::ComPtr<ID3D12Debug> debug;
    validated = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
    if (validated) debug->EnableDebugLayer();
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
    Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                       IID_PPV_ARGS(&adapter))), "select GPU");
    Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))),
          "create D3D12 device");
    const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
    Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))),
          "create allocator");
    Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&list))), "create list");
    Check(SUCCEEDED(list->Close()), "close the new list");
    Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");
    event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Check(event != nullptr, "create completion event");
  }
  ~GpuTest() {
    if (event != nullptr) CloseHandle(event);
  }

  ID3D12GraphicsCommandList* Begin() {
    Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset the list");
    return list.Get();
  }
  // Closes and executes the list, then waits until the GPU is done with everything on the queue.
  void Finish(const char* what) {
    Check(SUCCEEDED(list->Close()), "close the list");
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    Wait(what);
  }
  // Waits until the GPU is done with everything on the queue.
  void Wait(const char* what) {
    ++fence_value;
    Check(SUCCEEDED(queue->Signal(fence.Get(), fence_value)) &&
              SUCCEEDED(fence->SetEventOnCompletion(fence_value, event)) &&
              WaitForSingleObject(event, 10000) == WAIT_OBJECT_0,
          what);
  }
  void CheckDebugLayer() {
    if (!validated) return;
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
    if (FAILED(device.As(&info))) return;
    uint64_t errors = 0;
    for (UINT64 i = 0, n = info->GetNumStoredMessages(); i < n; ++i) {
      SIZE_T size = 0;
      info->GetMessage(i, nullptr, &size);
      std::vector<uint8_t> buffer(size);
      auto* const message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
      if (FAILED(info->GetMessage(i, message, &size)) || message->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
      std::fprintf(stderr, "D3D12: %s\n", message->pDescription);
      ++errors;
    }
    Check(errors == 0, "the D3D12 debug layer must report no errors");
  }
};

// The NPC previous poses on the GPU (skin_motion.hlsl). 16 characters of one model share a bone window and stand still
// 1.5 m apart, each drawn as two mesh parts in a shuffled order, while the bone pool lists them in a new order every
// frame. Every character must get its own bones from the frame before. The lookups of a list run together, so this
// also catches entries lost between them (2026-10-21: soldiers at a castle took their neighbors' poses).
void CheckSkinMotion() {
  GpuTest gpu;
  erdlss::SkinMotion skin;
  Check(skin.Init(gpu.device.Get()), skin.status().c_str());
  erdlss::PreLists pre;

  // Per frame in an upload buffer: the bone window (cbObjMatrix), the instance data (cbInstanceData, 13 float4s per
  // character), one cbInstanceIdxParam per character and the index buffer (g_InstanceIndexBuffer).
  constexpr uint32_t kChars = 16, kBones = 10, kFrames = 12, kFloats = kBones * 12;
  constexpr uint32_t kWindow = kChars * kBones * 48, kInstanceData = kChars * 13 * 16;
  constexpr uint32_t kInstancesAt = kWindow, kIdxAt = kInstancesAt + kInstanceData, kIndexAt = kIdxAt + kChars * 256;
  constexpr uint32_t kFrameBytes = kIndexAt + 256;
  static_assert(kWindow % 256 == 0 && kInstanceData % 256 == 0, "constant buffer views start at multiples of 256");
  Microsoft::WRL::ComPtr<ID3D12Resource> inputs, readback;
  inputs.Attach(erdlss::CreateBuffer(gpu.device.Get(), uint64_t{kFrames} * kFrameBytes, D3D12_HEAP_TYPE_UPLOAD,
                                     D3D12_RESOURCE_STATE_GENERIC_READ));
  readback.Attach(erdlss::CreateBuffer(gpu.device.Get(), kWindow, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_STATE_COPY_DEST));
  Check(inputs != nullptr && readback != nullptr, "create the NPC input and readback buffers");
  uint8_t* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  Check(SUCCEEDED(inputs->Map(0, &none, reinterpret_cast<void**>(&mapped))), "map the NPC inputs");
  const auto bone_value = [](uint32_t frame, uint32_t character, uint32_t value) {
    return static_cast<float>(frame * 10000 + character * 100 + value / 12) + static_cast<float>(value % 12) / 16.0f;
  };

  std::mt19937 random(7);
  std::vector<uint32_t> slot_of(kChars);  // the character's place in this frame's bone pool
  uint32_t mismatches = 0;
  for (uint32_t frame = 0; frame < kFrames; ++frame) {
    std::vector<uint32_t> pool(kChars);
    std::iota(pool.begin(), pool.end(), 0u);
    std::shuffle(pool.begin(), pool.end(), random);
    uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes;
    for (uint32_t slot = 0; slot < kChars; ++slot) {
      const uint32_t character = pool[slot];
      slot_of[character] = slot;
      auto* const bones = reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kFloats;
      for (uint32_t v = 0; v < kFloats; ++v) bones[v] = bone_value(frame, character, v);
      // PerInstanceData: mWorld's translation in the .w of its rows, matricesData (the first bone) in row 4.
      auto* const instance = reinterpret_cast<float*>(base + kInstancesAt) + static_cast<size_t>(slot) * 13 * 4;
      std::fill(instance, instance + 13 * 4, 0.0f);
      instance[3] = static_cast<float>(character % 4) * 1.5f;
      instance[7] = 0.0f;
      instance[11] = static_cast<float>(character / 4) * 1.5f;
      const uint32_t first = slot * kBones;
      std::memcpy(&instance[16], &first, 4);
    }
    for (uint32_t character = 0; character < kChars; ++character) {
      const int32_t offset = static_cast<int32_t>(character);  // VC_InstanceIdxOffset: the draw's index entry
      std::memcpy(base + kIdxAt + character * 256, &offset, 4);
      std::memcpy(base + kIndexAt + character * 4, &slot_of[character], 4);
    }

    const D3D12_GPU_VIRTUAL_ADDRESS va = inputs->GetGPUVirtualAddress() + uint64_t{frame} * kFrameBytes;
    const uint64_t scope = skin.BeginList();
    std::vector<erdlss::SkinMotion::Job> jobs;
    for (const uint32_t part : {0x51u, 0x52u})
      for (uint32_t character = 0; character < kChars; ++character) {
        erdlss::SkinMotion::Job job;
        Check(skin.PrepareJob(va, kWindow, va + kInstancesAt, kInstanceData, va + kIdxAt + character * 256,
                              va + kIndexAt, kChars * 4, 1, part, 100 + frame, scope, &job),
              "plan an NPC job");
        jobs.push_back(job);
      }
    std::shuffle(jobs.begin(), jobs.end(), random);
    Check(std::all_of(jobs.begin(), jobs.end(), [&](const auto& job) { return job.prev == jobs[0].prev; }),
          "the draws of one window and list share its previous pose");
    Check(pre.Run(gpu.queue.Get(),
                  [&](ID3D12GraphicsCommandList* cmd, int slot) { return skin.RecordJobs(cmd, slot, jobs); }),
          "submit the NPC jobs");

    // The frame's end (the add-on records it at the TAA), and the previous-pose window for checking.
    ID3D12GraphicsCommandList* const list = gpu.Begin();
    skin.RecordFrameEnd(list);
    list->CopyBufferRegion(readback.Get(), 0, skin.prev_buffer(),
                           jobs[0].prev - skin.prev_buffer()->GetGPUVirtualAddress(), kWindow);
    gpu.Finish("wait for the NPC frame");

    void* data = nullptr;
    const D3D12_RANGE all = {0, kWindow};
    Check(SUCCEEDED(readback->Map(0, &all, &data)) && data != nullptr, "map the readback");
    const auto* const prev = static_cast<const float*>(data);
    for (uint32_t character = 0; character < kChars; ++character) {
      const float* const bones = prev + static_cast<size_t>(slot_of[character]) * kFloats;
      for (uint32_t v = 0; v < kFloats; ++v)
        if (bones[v] != bone_value(frame > 0 ? frame - 1 : 0, character, v)) {
          std::fprintf(stderr, "frame %u: character %u has %.4f where %.4f belongs (frame * 10000 + character * 100)\n",
                       frame, character, bones[v], bone_value(frame > 0 ? frame - 1 : 0, character, v));
          ++mismatches;
          break;
        }
    }
    readback->Unmap(0, &none);
  }
  inputs->Unmap(0, nullptr);
  std::printf("NPC previous poses: %u of %u characters wrong over %u frames\n", mismatches, kChars * kFrames, kFrames);
  Check(mismatches == 0, "every character must get its own bones from the frame before");
  gpu.CheckDebugLayer();
  pre.Shutdown();
  skin.Shutdown();
}

// The SpeedTree wind patches (tree_wind.hlsl). 24 trees of one shader stand still 7 m apart and are drawn in four draws
// that group and order them anew every frame, each tree at a shuffled place of its draw's windows (through the index
// buffer at an offset). The patches of a frame run together before its lists, as the add-on runs them, and every third
// frame inline with barriers ("treebatch off"). Every tree's patched entry must be its wind from the frame before.
// The patches that run before their lists are checked at their draws ("treebatch verify"), which must find nothing
// wrong, except in one frame where the game's wind and a tree's position change between the patches and the draws.
void CheckTreeWind() {
  GpuTest gpu;
  erdlss::WindMotion wind;
  Check(wind.Init(gpu.device.Get(), 3000), wind.status().c_str());
  wind.set_tree_verify(true);
  erdlss::PreLists pre;
  uint32_t counts[7] = {}, last_counts[7] = {};

  constexpr uint32_t kTrees = 24, kDraws = 4, kPerDraw = kTrees / kDraws, kFrames = 12, kEntry = 17 * 16;
  constexpr uint32_t kIdxOffset = 3, kIndexEntries = 16, kModel = 0x5EED, kChangedFrame = 7;
  // Per draw: its cbSpeedTreeWind and cbInstanceData windows, cbInstanceIdxParam and g_InstanceIndexBuffer.
  constexpr uint32_t kWindBytes = (kPerDraw * kEntry + 255) & ~255u, kInstanceBytes = (kPerDraw * 13 * 16 + 255) & ~255u;
  constexpr uint32_t kInstancesAt = kWindBytes, kIdxAt = kInstancesAt + kInstanceBytes, kIndexAt = kIdxAt + 256;
  constexpr uint32_t kDrawBytes = kIndexAt + 256, kFrameBytes = kDraws * kDrawBytes;
  Microsoft::WRL::ComPtr<ID3D12Resource> inputs, readback;
  inputs.Attach(erdlss::CreateBuffer(gpu.device.Get(), uint64_t{kFrames} * kFrameBytes, D3D12_HEAP_TYPE_UPLOAD,
                                     D3D12_RESOURCE_STATE_GENERIC_READ));
  readback.Attach(erdlss::CreateBuffer(gpu.device.Get(), kDraws * kWindBytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_STATE_COPY_DEST));
  Check(inputs != nullptr && readback != nullptr, "create the tree input and readback buffers");
  uint8_t* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  Check(SUCCEEDED(inputs->Map(0, &none, reinterpret_cast<void**>(&mapped))), "map the tree inputs");
  const auto wind_value = [](uint32_t frame, uint32_t tree, uint32_t value) {
    return static_cast<float>(frame * 100000 + tree * 1000 + value);
  };

  {
    erdlss::WindMotion::TreeJob job;
    const D3D12_GPU_VIRTUAL_ADDRESS va = inputs->GetGPUVirtualAddress();
    Check(!wind.PrepareTreeJob(va, kWindBytes, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                               kIndexEntries * 4, 0, kModel, &job) &&
              !wind.PrepareTreeJob(va, 65536 + 256, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                                   kIndexEntries * 4, kPerDraw, kModel, &job),
          "tree jobs without instances or with a window over 64 KB are refused");
  }

  std::mt19937 random(11);
  uint32_t mismatches = 0;
  for (uint32_t frame = 0; frame < kFrames; ++frame) {
    std::vector<uint32_t> order(kTrees);  // the trees of draw d are order[d * kPerDraw ...]
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), random);
    std::vector<std::vector<uint32_t>> place(kDraws, std::vector<uint32_t>(kPerDraw));  // instance -> window index
    std::vector<erdlss::WindMotion::TreeJob> jobs(kDraws);
    const D3D12_GPU_VIRTUAL_ADDRESS frame_va = inputs->GetGPUVirtualAddress() + uint64_t{frame} * kFrameBytes;
    for (uint32_t d = 0; d < kDraws; ++d) {
      uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes + static_cast<size_t>(d) * kDrawBytes;
      std::iota(place[d].begin(), place[d].end(), 0u);
      std::shuffle(place[d].begin(), place[d].end(), random);
      std::memset(base, 0, kDrawBytes);
      for (uint32_t k = 0; k < kPerDraw; ++k) {
        const uint32_t tree = order[d * kPerDraw + k], idx = place[d][k];
        auto* const entry = reinterpret_cast<float*>(base) + static_cast<size_t>(idx) * 17 * 4;
        for (uint32_t v = 0; v < 17 * 4; ++v) entry[v] = wind_value(frame, tree, v);
        // PerInstanceData: the tree's position in the .w of mWorld's rows.
        auto* const instance = reinterpret_cast<float*>(base + kInstancesAt) + static_cast<size_t>(idx) * 13 * 4;
        instance[3] = static_cast<float>(tree % 6) * 7.0f;
        instance[7] = 0.5f;
        instance[11] = static_cast<float>(tree / 6) * 7.0f;
        std::memcpy(base + kIndexAt + (kIdxOffset + k) * 4, &idx, 4);
      }
      const int32_t offset = kIdxOffset;  // VC_InstanceIdxOffset
      std::memcpy(base + kIdxAt, &offset, 4);
      const D3D12_GPU_VIRTUAL_ADDRESS va = frame_va + uint64_t{d} * kDrawBytes;
      Check(wind.PrepareTreeJob(va, kWindBytes, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                                kIndexEntries * 4, kPerDraw, kModel, &jobs[d]),
            "plan a tree job");
    }

    const bool inline_patches = frame % 3 == 2;
    if (!inline_patches)
      Check(pre.Run(gpu.queue.Get(),
                    [&](ID3D12GraphicsCommandList* cmd, int) { return wind.RecordTreeJobs(cmd, jobs); }),
            "submit the tree jobs");
    if (frame == kChangedFrame) {
      // After the patches, before the draws: draw 1's wind and the position of draw 2's first tree change.
      gpu.Wait("wait for the tree patches");
      uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes;
      for (uint32_t idx = 0; idx < kPerDraw; ++idx)
        reinterpret_cast<float*>(base + kDrawBytes + idx * kEntry)[0] += 0.5f;
      reinterpret_cast<float*>(base + 2 * kDrawBytes + kInstancesAt + place[2][0] * 13 * 16)[3] += 100.0f;
    }
    // Each draw: an inline patch, or the check of its patch from before the list.
    ID3D12GraphicsCommandList* const list = gpu.Begin();
    for (uint32_t d = 0; d < kDraws; ++d) wind.RecordTreeWind(list, jobs[d], d == 0, !inline_patches);
    // The frame's end (the add-on records it at the TAA), and the patched copies for checking. Inline patches and
    // checks leave the ring as constant buffers.
    wind.RecordFrameEnd(list);
    ID3D12Resource* const ring = wind.tree_ring_buffer();
    {
      const D3D12_RESOURCE_BARRIER to = erdlss::Transition(ring, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
      list->ResourceBarrier(1, &to);
    }
    for (uint32_t d = 0; d < kDraws; ++d)
      list->CopyBufferRegion(readback.Get(), uint64_t{d} * kWindBytes, ring,
                             jobs[d].copy - ring->GetGPUVirtualAddress(), kPerDraw * kEntry);
    gpu.Finish("wait for the tree frame");

    void* data = nullptr;
    const D3D12_RANGE all = {0, kDraws * kWindBytes};
    Check(SUCCEEDED(readback->Map(0, &all, &data)) && data != nullptr, "map the readback");
    for (uint32_t d = 0; d < kDraws; ++d)
      for (uint32_t k = 0; k < kPerDraw; ++k) {
        const uint32_t tree = order[d * kPerDraw + k];
        const float* const entry =
            static_cast<const float*>(data) + (static_cast<size_t>(d) * kWindBytes + place[d][k] * kEntry) / 4;
        for (uint32_t v = 0; v < 17 * 4; ++v)
          if (entry[v] != wind_value(frame > 0 ? frame - 1 : 0, tree, v)) {
            std::fprintf(stderr, "frame %u (%s): tree %u has %.0f where %.0f belongs (frame * 100000 + tree * 1000)\n",
                         frame, inline_patches ? "inline" : "batched", tree, entry[v],
                         wind_value(frame > 0 ? frame - 1 : 0, tree, v));
            ++mismatches;
            break;
          }
      }
    readback->Unmap(0, &none);

    // The checks of this frame's patches: trees checked, with last frame's entry, with a differing copy (and an
    // entry), with this frame's entry differing from the draw's wind, missing from this frame's table.
    Check(wind.TreeVerifyCounts(counts), "read the check counts");
    uint32_t delta[7];
    for (int i = 0; i < 7; ++i) delta[i] = counts[i] - last_counts[i];
    std::copy(counts, counts + 7, last_counts);
    const uint32_t checked = inline_patches ? 0 : kTrees, found = frame == 0 ? 0 : checked;
    const bool changed = frame == kChangedFrame;
    const uint32_t expected[7] = {1, checked, found - (changed ? 1 : 0), changed ? 1u : 0u, 0, changed ? kPerDraw : 0,
                                  changed ? 1u : 0u};
    if (!std::equal(delta, delta + 7, expected)) {
      std::fprintf(stderr, "frame %u: check counts %u %u %u %u %u %u %u, expected %u %u %u %u %u %u %u\n", frame,
                   delta[0], delta[1], delta[2], delta[3], delta[4], delta[5], delta[6], expected[0], expected[1],
                   expected[2], expected[3], expected[4], expected[5], expected[6]);
      ++mismatches;
    }
  }
  inputs->Unmap(0, nullptr);
  std::printf("tree wind: %u of %u trees wrong over %u frames (with the checks)\n", mismatches, kTrees * kFrames,
              kFrames);
  Check(mismatches == 0, "every tree must get its own wind from the frame before, and the checks must agree");
  gpu.CheckDebugLayer();
  pre.Shutdown();
  wind.Shutdown();
}

struct MockVolume {
  const void* const* vtbl;
  int result;
};

int __fastcall MockVolumeTest(void* vol, const float*) {
  return static_cast<MockVolume*>(vol)->result;
}

const void* const kMockVolumeVtbl[7] = {
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<const void*>(&MockVolumeTest),
};

struct MockRtInstance {
  bool ready = false;
  float aabb[8] = {};
  uint32_t stamped_cam = 0;
  uint32_t stamped_sun = 0;
};

// Matches ER's GXRtBLASModelInstance::Admit (0x141ac21b0) contract: checks readiness first, then calls vtbl[6] on both
// volumes without short-circuiting, and stamps cam/sun flags when admitted.
__declspec(noinline) uint8_t __fastcall MockAdmitPredicate(void* inst_ptr, void*, void* cam_vol, void* sun_vol) {
  auto* const inst = static_cast<MockRtInstance*>(inst_ptr);
  if (inst == nullptr || !inst->ready) return 0;
  using VolFn = int(__fastcall*)(void*, const float*);
  int in_cam = 0, in_sun = 0;
  if (cam_vol != nullptr) {
    const auto* const vt = *reinterpret_cast<void* const* const*>(cam_vol);
    in_cam = reinterpret_cast<VolFn>(vt[6])(cam_vol, inst->aabb);
  }
  if (sun_vol != nullptr) {
    const auto* const vt = *reinterpret_cast<void* const* const*>(sun_vol);
    in_sun = reinterpret_cast<VolFn>(vt[6])(sun_vol, inst->aabb);
  }
  if (in_cam == 0 && in_sun == 0) return 0;
  if (in_cam != 0) ++inst->stamped_cam;
  if (in_cam != 0 || in_sun != 0) ++inst->stamped_sun;
  return 1;
}

volatile int g_rt_act_sink = 0;
float g_mock_eval_state_last_limit = -1.0f;

__declspec(noinline) uint8_t __fastcall MockEvalRtDist(void* eval, float* out_scaled_dist, const void* obb) {
  g_rt_act_sink += (eval != nullptr) + (obb != nullptr);
  const float d = obb != nullptr ? *reinterpret_cast<const float*>(obb) : 0.0f;
  if (out_scaled_dist != nullptr) *out_scaled_dist = d;
  return d <= 110.0f ? 1u : 0u;
}

__declspec(noinline) uint32_t __fastcall MockEvalRtState(const void* wrapper, uint32_t prev_state, float scaled_dist,
                                                         float limit_override) {
  g_rt_act_sink += static_cast<int>(prev_state) + 1;
  if (wrapper == nullptr) return prev_state;
  const auto* const param = *reinterpret_cast<const uint8_t* const*>(wrapper);
  if (param == nullptr) return prev_state;
  const float limit = limit_override > 0.0f ? limit_override : *reinterpret_cast<const float*>(param + 0x3C);
  g_mock_eval_state_last_limit = limit;
  if (!(limit > 0.0f)) return 1u;  // INACTIVE
  return scaled_dist <= limit ? 0u : 1u;
}

__declspec(noinline) uint8_t __fastcall MockDidSettingsChange(void* self) {
  g_rt_act_sink += (self != nullptr) ? 3 : 1;
  return self != nullptr ? 1u : 0u;
}

__declspec(noinline) float __fastcall MockCalcBucketDist(const void* item, const float* cam_pos, float lod_scale) {
  g_rt_act_sink += (item != nullptr) + (cam_pos != nullptr);
  if (item == nullptr || cam_pos == nullptr) return 0.0f;
  const auto* const bytes = reinterpret_cast<const uint8_t*>(item);
  const auto* const center = reinterpret_cast<const float*>(bytes + 0x40);
  const float dx = cam_pos[0] - center[0];
  const float dy = cam_pos[1] - center[1];
  const float dz = cam_pos[2] - center[2];
  const float dist = std::sqrt(dx * dx + dy * dy + dz * dz) * lod_scale;
  const auto* const param = *reinterpret_cast<const uint8_t* const*>(bytes + 0x50);
  const float authored = param != nullptr ? *reinterpret_cast<const float*>(param + 0x3C) : 0.0f;
  const uint16_t rt_state = *reinterpret_cast<const uint16_t*>(bytes + 0x8A);
  if (rt_state == 1u) return (std::max)(0.0f, dist - authored);
  return (std::max)(0.0f, authored - dist);
}

int g_mock_update_dyn_blas_calls = 0;

__declspec(noinline) uint8_t __fastcall MockUpdateDynamicBlas(void* model, void* cmd_ctx) {
  g_rt_act_sink += (model != nullptr) + (cmd_ctx != nullptr);
  ++g_mock_update_dyn_blas_calls;
  if (model != nullptr) {
    auto* const m = reinterpret_cast<uint8_t*>(model);
    m[0x1A0] = 1u;
    m[0x1A1] = 0u;
    m[0x180] = m[0x160];
    std::memcpy(m + 0x188, m + 0x168, 17);
  }
  return 1u;
}

__declspec(noinline) uint8_t __fastcall MockAllocateTlas(void* self, const erdlss::RtTlasAdd::Allocation* request) {
  if (!self) return 0;
  *static_cast<erdlss::RtTlasAdd::Allocation*>(self) = *request;
  return 1;
}

void CheckTlasAllocation() {
  using Tlas = erdlss::RtTlasAdd;
  constexpr auto capacity = erdlss::RtHitScene::kMaxGpuInsts;
  Tlas::Allocation observed{};
  const Tlas::Allocation game{1000, 1.5f, 2000};
  auto* volatile call = &MockAllocateTlas;
  Check(Tlas::InstallAllocationHook(reinterpret_cast<uintptr_t>(call)), "install TLAS allocation hook");
  Check(call(&observed, &game) && observed.capacity == capacity && observed.limit == capacity &&
            observed.growth == game.growth && Tlas::ReservedInstances() == capacity,
        "ER creates its TLAS with room for the entire instance table");
  const Tlas::Allocation growth{1500, 1.5f, 2000};
  Check(call(&observed, &growth) && observed.capacity == capacity && observed.limit == capacity,
        "ER reallocation keeps the larger TLAS reservation");
  const Tlas::Allocation larger{capacity * 2, 1.25f, capacity * 4};
  Check(call(&observed, &larger) && observed.capacity == larger.capacity && observed.limit == larger.limit,
        "TLAS allocation hook never shrinks a larger game request");
  Check(!call(nullptr, &game) && !Tlas::ReservedInstances(), "failed TLAS allocation reports no reserved space");
  Tlas::RemoveAllocationHook();
  Check(call(&observed, &game) && observed.capacity == 1000 && observed.limit == 2000,
        "removing the TLAS hook restores ER's unmodified allocation request");
}

void CheckRtRangeHook() {
  const float cam[3] = {0.0f, 0.0f, 0.0f};
  const float near_box[8] = {30.0f, -2.0f, -2.0f, 0.0f, 40.0f, 2.0f, 2.0f, 0.0f};
  const float far_box[8] = {80.0f, -2.0f, -2.0f, 0.0f, 90.0f, 2.0f, 2.0f, 0.0f};
  const float containing_box[8] = {-10.0f, -10.0f, -10.0f, 0.0f, 10.0f, 10.0f, 10.0f, 0.0f};
  const float nan_box[8] = {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0, 1, 1, 1, 0};
  Check(erdlss::RtRangeHook::AabbWithinRadius(near_box, cam, 30.0f), "AABB edge at 30m must be within 30m");
  Check(!erdlss::RtRangeHook::AabbWithinRadius(near_box, cam, 29.9f), "AABB edge at 30m must be outside 29.9m");
  Check(erdlss::RtRangeHook::AabbWithinRadius(containing_box, cam, 1.0f), "AABB containing camera must be within 1m");
  Check(!erdlss::RtRangeHook::AabbWithinRadius(nan_box, cam, 100.0f), "NaN AABB must be rejected");

  erdlss::RtSettings settings;
  erdlss::RtRangeHook hook;
  Check(hook.InstallAt(reinterpret_cast<void*>(&MockAdmitPredicate), &settings), hook.status().c_str());
  hook.SetCamera(cam);

  MockVolume vol_pass{kMockVolumeVtbl, 1};
  MockVolume vol_fail{kMockVolumeVtbl, 0};
  MockRtInstance not_ready{false, {}, 0, 0};
  MockRtInstance near_culled{true, {}, 0, 0};
  MockRtInstance far_culled{true, {}, 0, 0};
  MockRtInstance sun_only{true, {}, 0, 0};
  std::memcpy(near_culled.aabb, near_box, sizeof(near_box));
  std::memcpy(far_culled.aabb, far_box, sizeof(far_box));
  std::memcpy(sun_only.aabb, far_box, sizeof(far_box));

  // Mode 0 (off): observe only, no overrides.
  settings.range_mode = 0;
  Check(MockAdmitPredicate(&not_ready, nullptr, &vol_fail, &vol_fail) == 0, "not-ready must fail in off mode");
  Check(MockAdmitPredicate(&near_culled, nullptr, &vol_fail, &vol_fail) == 0, "culled must fail in off mode");
  Check(MockAdmitPredicate(&sun_only, nullptr, &vol_fail, &vol_pass) == 1, "sun-only must pass in off mode");
  Check(sun_only.stamped_cam == 0 && sun_only.stamped_sun == 1, "sun-only must preserve native timestamp");
  auto stats = hook.SnapshotFrame();
  Check(stats.total == 3 && stats.not_ready == 1 && stats.culled == 1 && stats.native_sun == 1 && stats.forced == 0,
        "off-mode counts must match");

  // Mode 1 (radius = 50m): readiness STILL never overridden; near forced, far stays culled, sun-only untouched.
  settings.range_mode = 1;
  settings.range_meters = 50.0f;
  sun_only.stamped_cam = sun_only.stamped_sun = 0;
  Check(MockAdmitPredicate(&not_ready, nullptr, &vol_fail, &vol_fail) == 0, "readiness must NEVER be overridden");
  Check(MockAdmitPredicate(&near_culled, nullptr, &vol_fail, &vol_fail) == 1, "near culled object must be forced");
  Check(MockAdmitPredicate(&far_culled, nullptr, &vol_fail, &vol_fail) == 0, "far culled object must stay culled");
  Check(MockAdmitPredicate(&sun_only, nullptr, &vol_fail, &vol_pass) == 1, "sun-only must pass natively");
  Check(sun_only.stamped_cam == 0 && sun_only.stamped_sun == 1, "sun-only must not be forced when natively admitted");
  stats = hook.SnapshotFrame();
  Check(stats.total == 4 && stats.not_ready == 1 && stats.forced == 1 && stats.culled == 1 && stats.native_sun == 1,
        "radius-mode counts must match");

  // Mode 2 (all): readiness STILL never overridden; far object now forced.
  settings.range_mode = 2;
  Check(MockAdmitPredicate(&not_ready, nullptr, &vol_fail, &vol_fail) == 0, "readiness must NEVER be overridden in all");
  Check(MockAdmitPredicate(&far_culled, nullptr, &vol_fail, &vol_fail) == 1, "far culled object must be forced in all");
  stats = hook.SnapshotFrame();
  Check(stats.total == 2 && stats.not_ready == 1 && stats.forced == 1, "all-mode counts must match");

  // Upstream CSLodItem RT activation hooks (EvalRtDist + EvalRtState + DidSettingsChange + CalcBucketDist).
  Check(hook.InstallActivateAt(reinterpret_cast<void*>(&MockEvalRtDist), reinterpret_cast<void*>(&MockEvalRtState),
                               reinterpret_cast<void*>(&MockDidSettingsChange),
                               reinterpret_cast<void*>(&MockCalcBucketDist), &settings),
        "InstallActivateAt must succeed");
  Check(hook.activate_installed(), "activate_installed() must be true after InstallActivateAt");

  alignas(16) uint8_t param_tree[0x48] = {};
  alignas(16) uint8_t param_grass[0x48] = {};
  alignas(16) uint8_t param_far[0x48] = {};
  const float limit_60 = 60.0f;
  const float limit_0 = 0.0f;
  const float limit_500 = 500.0f;
  std::memcpy(param_tree + 0x3C, &limit_60, sizeof(float));
  std::memcpy(param_grass + 0x3C, &limit_0, sizeof(float));
  std::memcpy(param_far + 0x3C, &limit_500, sizeof(float));
  const void* wrap_tree = param_tree;
  const void* wrap_grass = param_grass;
  const void* wrap_far = param_far;

  // Mock CSLodItem buffers for CalcBucketDist (+0x00 half-extents, +0x40 center, +0x50 param*, +0x8A rt_state).
  auto make_lod_item = [](const void* param_ptr, float cx, uint16_t rt_state) {
    struct MockLodItem {
      alignas(16) uint8_t bytes[0x98] = {};
    } it;
    const float ext[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float ctr[4] = {cx, 0.0f, 0.0f, 1.0f};
    std::memcpy(it.bytes + 0x00, ext, sizeof(ext));
    std::memcpy(it.bytes + 0x40, ctr, sizeof(ctr));
    std::memcpy(it.bytes + 0x50, &param_ptr, sizeof(param_ptr));
    std::memcpy(it.bytes + 0x8A, &rt_state, sizeof(rt_state));
    return it;
  };
  const float cam4[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  const auto item_tree_250 = make_lod_item(param_tree, 250.0f, 1u);
  const auto item_tree_340 = make_lod_item(param_tree, 340.0f, 1u);
  const auto item_grass_250 = make_lod_item(param_grass, 250.0f, 1u);
  const auto item_active_250 = make_lod_item(param_tree, 250.0f, 0u);

  float obb_200 = 200.0f;
  float obb_350 = 350.0f;
  float out_dist = -1.0f;

  // Off (rt_activate_range == 0): native behavior untouched.
  settings.range_mode = 0;
  settings.rt_activate_range = 0.0f;
  Check(MockDidSettingsChange(nullptr) == 0u, "DidSettingsChange must stay 0 when rt_activate_range unchanged at 0");
  Check(MockEvalRtDist(nullptr, &out_dist, &obb_200) == 0 && out_dist == 200.0f,
        "EvalRtDist must stay native when rt_activate_range is 0");
  Check(MockEvalRtState(&wrap_tree, 1u, 200.0f, -1.0f) == 1u && g_mock_eval_state_last_limit == 60.0f,
        "EvalRtState must stay native when rt_activate_range is 0");
  Check(MockCalcBucketDist(item_tree_250.bytes, cam4, 1.0f) == 190.0f,
        "CalcBucketDist must stay native (250-60=190) when rt_activate_range is 0");
  stats = hook.SnapshotFrame();
  Check(stats.act_extended == 0, "act_extended must be 0 when rt_activate_range is 0");

  // Enabled (rt_activate_range == 300m, range_mode == 0):
  settings.rt_activate_range = 300.0f;
  Check(MockDidSettingsChange(nullptr) == 1u,
        "DidSettingsChange must fire once when rt_activate_range changes (flushes static CSLod buckets)");
  Check(MockDidSettingsChange(nullptr) == 0u, "DidSettingsChange must return to native on subsequent frames");
  out_dist = -1.0f;
  Check(MockEvalRtDist(nullptr, &out_dist, &obb_200) == 1u && out_dist == 200.0f,
        "EvalRtDist must extend 200m into 300m range");
  Check(MockEvalRtDist(nullptr, &out_dist, &obb_350) == 0u && out_dist == 350.0f,
        "EvalRtDist must still reject 350m beyond 300m range");
  // Tree (authored 60m) extended to 300m: 200m active (0), 320m inactive (1).
  Check(MockEvalRtState(&wrap_tree, 1u, 200.0f, -1.0f) == 0u && g_mock_eval_state_last_limit == 300.0f,
        "EvalRtState must extend positive authored limit (60m -> 300m)");
  Check(MockEvalRtState(&wrap_tree, 0u, 320.0f, -1.0f) == 1u && g_mock_eval_state_last_limit == 300.0f,
        "EvalRtState must still deactivate past 300m");
  // Non-RT asset (authored 0m, e.g. grass) MUST NEVER be forced active.
  Check(MockEvalRtState(&wrap_grass, 1u, 20.0f, -1.0f) == 1u && g_mock_eval_state_last_limit == 0.0f,
        "EvalRtState must NEVER force non-RT assets with authored limit 0");
  // Far authored asset (500m > 300m) MUST NOT be shrunk.
  Check(MockEvalRtState(&wrap_far, 1u, 450.0f, -1.0f) == 0u && g_mock_eval_state_last_limit == 500.0f,
        "EvalRtState must never shrink authored limit > rt_activate_range");
  // CalcBucketDist: INACTIVE tree at 250m (< 300m) drops to 0m (Bucket 0 -> immediate LOAD),
  // INACTIVE tree at 340m drops from 280m -> 40m (approaches load boundary smoothly),
  // grass (authored 0) and ACTIVE items stay native.
  Check(MockCalcBucketDist(item_tree_250.bytes, cam4, 1.0f) == 0.0f,
        "CalcBucketDist must drop inactive tree inside act_range to 0m for immediate load");
  Check(MockCalcBucketDist(item_tree_340.bytes, cam4, 1.0f) == 40.0f,
        "CalcBucketDist must shrink inactive tree margin relative to act_range (340-300=40)");
  Check(MockCalcBucketDist(item_grass_250.bytes, cam4, 1.0f) == 250.0f,
        "CalcBucketDist must never alter non-RT grass (authored limit 0)");
  Check(MockCalcBucketDist(item_active_250.bytes, cam4, 1.0f) == 0.0f,
        "CalcBucketDist must preserve native margin for already-active items");
  // Admit predicate MUST preserve native frustum/sun culling when range_mode == 0 (no behind-camera blowup!).
  Check(MockAdmitPredicate(&far_culled, nullptr, &vol_fail, &vol_fail) == 0u,
        "Admit must keep native frustum culling when range_mode is 0 even with rt_activate_range set");
  Check(MockAdmitPredicate(&not_ready, nullptr, &vol_fail, &vol_fail) == 0u,
        "Admit must NEVER override readiness when rt_activate_range is set");
  stats = hook.SnapshotFrame();
  Check(stats.act_extended == 1 && stats.forced == 0 && stats.culled == 1 && stats.not_ready == 1,
        "rt_activate_range counters must match with native culling preserved");

  settings.rt_plus_enabled = false;
  Check(MockDidSettingsChange(nullptr) == 1u && MockDidSettingsChange(nullptr) == 0u &&
            MockEvalRtDist(nullptr, &out_dist, &obb_200) == 0 &&
            MockEvalRtState(&wrap_tree, 1u, 200.0f, -1.0f) == 1u &&
            MockCalcBucketDist(item_tree_250.bytes, cam4, 1.0f) == 190.0f,
        "RT+ bypass refreshes the static tree buckets once and restores native visibility distances");
  Check(MockAdmitPredicate(&far_culled, nullptr, &vol_fail, &vol_fail) == 0u && hook.SnapshotFrame().total == 0,
        "RT+ bypass lets the game cull directly without collecting range statistics");
  settings.rt_plus_enabled = true;
  Check(MockDidSettingsChange(nullptr) == 1u && MockDidSettingsChange(nullptr) == 0u &&
            MockEvalRtDist(nullptr, &out_dist, &obb_200) == 1 && settings.rt_activate_range == 300.0f,
        "RT+ re-enable refreshes the tree buckets once at the configured distance");

  // Returning slider to 0 also fires DidSettingsChange once so static buckets unload immediately.
  settings.rt_activate_range = 0.0f;
  Check(MockDidSettingsChange(nullptr) == 1u, "DidSettingsChange must fire once when rt_activate_range returns to 0");
  Check(MockDidSettingsChange(nullptr) == 0u, "DidSettingsChange must settle back to 0");

  // Upstream GXRtBLASModel::UpdateDynamicBlas distant-tree baking hook.
  Check(hook.InstallBakeAt(reinterpret_cast<void*>(&MockUpdateDynamicBlas), &settings),
        "InstallBakeAt must succeed");
  Check(hook.bake_installed(), "bake_installed() must be true after InstallBakeAt");

  alignas(16) uint8_t anim_tree[0x48] = {};
  alignas(16) uint8_t anim_chr[0x48] = {};
  const uint32_t bones_tree = 1u;
  const uint32_t bones_chr = 42u;
  std::memcpy(anim_tree + 0x38, &bones_tree, sizeof(uint32_t));
  std::memcpy(anim_chr + 0x38, &bones_chr, sizeof(uint32_t));
  uint8_t dummy_meshes = 1u;
  uint8_t dummy_cloth = 1u;

  auto make_dyn_model = [&](float x, const void* anim_ptr, void* cloth_ptr, uint8_t built, uint8_t rebuild,
                            uint8_t req_lod, uint8_t built_lod) {
    struct MockDynModel {
      alignas(16) uint8_t bytes[0x210] = {};
    } m;
    const float aabb[8] = {x - 1.0f, -1.0f, -1.0f, 0.0f, x + 1.0f, 5.0f, 1.0f, 0.0f};
    std::memcpy(m.bytes + 0x120, aabb, sizeof(aabb));
    m.bytes[0x144] = 1u;  // is_dynamic
    m.bytes[0x145] = 0u;  // deforming (not rigid-instanced)
    void* mesh_ptr = &dummy_meshes;
    std::memcpy(m.bytes + 0x150, &mesh_ptr, sizeof(mesh_ptr));
    std::memcpy(m.bytes + 0x158, &anim_ptr, sizeof(anim_ptr));
    m.bytes[0x160] = req_lod;
    m.bytes[0x180] = built_lod;
    std::memset(m.bytes + 0x168, 0xFF, 16);
    std::memset(m.bytes + 0x188, 0xFF, 16);
    m.bytes[0x1A0] = built;
    m.bytes[0x1A1] = rebuild;
    std::memcpy(m.bytes + 0x1D8, &cloth_ptr, sizeof(cloth_ptr));
    return m;
  };

  auto far_tree_new = make_dyn_model(150.0f, anim_tree, nullptr, 0u, 1u, 0u, 0xFFu);
  auto far_tree_lod = make_dyn_model(150.0f, anim_tree, nullptr, 1u, 0u, 1u, 0u);
  auto far_speedtree = make_dyn_model(150.0f, anim_tree, &dummy_cloth, 1u, 0u, 0u, 0u);  // +0x1D8 = wind evaluator
  auto near_tree = make_dyn_model(40.0f, anim_tree, &dummy_cloth, 1u, 0u, 0u, 0u);
  auto far_chr = make_dyn_model(150.0f, anim_chr, nullptr, 1u, 0u, 0u, 0u);
  auto far_tree_nan = make_dyn_model(150.0f, anim_tree, nullptr, 1u, 0u, 0u, 0u);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(far_tree_nan.bytes + 0x120, &qnan, sizeof(float));

  // Off (rt_bake_trees_dist == 0): always calls original with zero skipping.
  settings.rt_bake_trees_dist = 0.0f;
  g_mock_update_dyn_blas_calls = 0;
  auto far_tree_ready = make_dyn_model(150.0f, anim_tree, nullptr, 1u, 0u, 0u, 0u);
  Check(MockUpdateDynamicBlas(far_tree_ready.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 1,
        "UpdateDynamicBlas must stay native when rt_bake_trees_dist is 0");
  stats = hook.SnapshotFrame();
  Check(stats.trees_baked == 0 && stats.trees_live == 0 && stats.skinned_live == 0,
        "bake counters must stay 0 when rt_bake_trees_dist is 0");

  // Enabled (rt_bake_trees_dist == 80m):
  settings.rt_bake_trees_dist = 80.0f;
  settings.rt_plus_enabled = false;
  Check(MockUpdateDynamicBlas(far_tree_ready.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 2,
        "RT+ bypass resumes distant tree refits even with wind freeze configured");
  settings.rt_plus_enabled = true;
  g_mock_update_dyn_blas_calls = 0;
  // 1) Brand-new distant tree (has_built_once == 0): must build once first, then freeze on the next frame!
  Check(MockUpdateDynamicBlas(far_tree_new.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 1,
        "unbuilt distant tree must run orig() for its initial BLAS build");
  Check(MockUpdateDynamicBlas(far_tree_new.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 1,
        "distant tree must freeze (skip orig) once built");
  // 2) Distant tree whose LOD changed (req_lod=1 != built_lod=0): rebuilds once, then freezes again!
  Check(MockUpdateDynamicBlas(far_tree_lod.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 2,
        "distant tree with LOD change must run orig() to rebuild at new LOD");
  Check(MockUpdateDynamicBlas(far_tree_lod.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 2,
        "distant tree must freeze again after LOD rebuild");
  // 3) Distant SpeedTree with non-null wind evaluator (+0x1D8 != null, bone_count == 1): MUST freeze!
  Check(MockUpdateDynamicBlas(far_speedtree.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 2,
        "distant SpeedTree with +0x1D8 wind evaluator and bone_count <= 1 must freeze");
  // 4) Near tree (40m <= 80m): stays live.
  Check(MockUpdateDynamicBlas(near_tree.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 3,
        "near tree within bake_dist must stay live");
  // 5) Far skinned character (42 bones): ALWAYS stays live.
  Check(MockUpdateDynamicBlas(far_chr.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 4,
        "distant skinned character (bone_count > 1) must NEVER be frozen");
  // 6) Non-finite AABB: never frozen.
  Check(MockUpdateDynamicBlas(far_tree_nan.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 5,
        "model with non-finite AABB must never be frozen");
  stats = hook.SnapshotFrame();
  Check(stats.trees_baked == 3 && stats.trees_live == 4 && stats.skinned_live == 1,
        "bake counters must match (3 baked, 4 live trees/rebuilds, 1 skinned)");

  // Concurrent SetCamera writers must never corrupt seqlock parity (leaving ReadCamera stuck returning false).
  {
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
      writers.emplace_back([&hook, t]() {
        const float p[3] = {static_cast<float>(t), 0.0f, 0.0f};
        for (int i = 0; i < 2000; ++i) hook.SetCamera(p);
      });
    }
    for (auto& w : writers) w.join();
    hook.SetCamera(cam);
    const float bad_cam[3] = {qnan, 0.0f, 0.0f};
    hook.SetCamera(bad_cam);  // non-finite camera must be ignored
    g_mock_update_dyn_blas_calls = 0;
    Check(MockUpdateDynamicBlas(far_speedtree.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 0,
          "distant SpeedTree must still freeze reliably after concurrent SetCamera stress");
    stats = hook.SnapshotFrame();
    Check(stats.trees_baked == 1 && stats.trees_live == 0, "seqlock must remain even after multi-writer SetCamera");
  }

  // Per-frame pacing of distant tree initial builds (24/f) and distant LOD rebuilds (8/f) prevents camera-swing spikes.
  {
    std::vector<decltype(far_tree_new)> batch_init;
    for (int i = 0; i < 30; ++i) {
      batch_init.push_back(make_dyn_model(160.0f + static_cast<float>(i), anim_tree, nullptr, 0u, 1u, 0u, 0xFFu));
    }
    g_mock_update_dyn_blas_calls = 0;
    uint32_t built_f1 = 0, deferred_f1 = 0;
    for (auto& m : batch_init) {
      if (MockUpdateDynamicBlas(m.bytes, nullptr) != 0u) ++built_f1;
      else ++deferred_f1;
    }
    stats = hook.SnapshotFrame();
    Check(built_f1 == 24u && deferred_f1 == 6u && g_mock_update_dyn_blas_calls == 24 && stats.trees_deferred == 6u,
          "distant unbuilt trees must be paced to 24 initial builds/frame, deferring the rest cleanly");

    // Next frame finishes the remaining 6 unbuilt trees while freezing the 24 already-built ones.
    g_mock_update_dyn_blas_calls = 0;
    for (auto& m : batch_init) Check(MockUpdateDynamicBlas(m.bytes, nullptr) == 1u, "second frame completes remaining trees");
    stats = hook.SnapshotFrame();
    Check(g_mock_update_dyn_blas_calls == 6 && stats.trees_baked == 24u && stats.trees_deferred == 0u,
          "second frame finishes remaining 6 initial builds while freezing the 24 already-built trees");

    // Distant LOD rebuilds are paced to 8/frame while keeping existing valid BLASes live (returning 1u).
    std::vector<decltype(far_tree_lod)> batch_lod;
    for (int i = 0; i < 12; ++i) {
      batch_lod.push_back(make_dyn_model(160.0f + static_cast<float>(i), anim_tree, nullptr, 1u, 0u, 1u, 0u));
    }
    g_mock_update_dyn_blas_calls = 0;
    for (auto& m : batch_lod) {
      Check(MockUpdateDynamicBlas(m.bytes, nullptr) == 1u, "paced distant LOD rebuild must keep existing BLAS live");
    }
    stats = hook.SnapshotFrame();
    Check(g_mock_update_dyn_blas_calls == 8 && stats.trees_live == 8u && stats.trees_baked == 4u,
          "distant LOD rebuilds must be paced to 8/frame while keeping deferred trees live");
  }

  hook.Remove();
  Check(!hook.activate_installed(), "activate_installed() must be false after Remove()");
  Check(!hook.bake_installed(), "bake_installed() must be false after Remove()");
  g_mock_update_dyn_blas_calls = 0;
  Check(MockUpdateDynamicBlas(far_tree_ready.bytes, nullptr) == 1u && g_mock_update_dyn_blas_calls == 1,
        "unhooked UpdateDynamicBlas must restore native");
  Check(MockAdmitPredicate(&near_culled, nullptr, &vol_fail, &vol_fail) == 0, "unhooked predicate must restore native");
  Check(MockEvalRtDist(nullptr, &out_dist, &obb_200) == 0u, "unhooked EvalRtDist must restore native");
  Check(MockEvalRtState(&wrap_tree, 1u, 200.0f, -1.0f) == 1u && g_mock_eval_state_last_limit == 60.0f,
        "unhooked EvalRtState must restore native");
  Check(MockCalcBucketDist(item_tree_250.bytes, cam4, 1.0f) == 190.0f, "unhooked CalcBucketDist must restore native");
}

volatile int g_lod_test_sink = 0;
float g_mock_cf_dist = -1.0f;
float g_mock_hy_dist = -1.0f;
erdlss::RtLodHook::CreateFromFlverDesc g_mock_create_desc{};
erdlss::RtLodHook::RtBlasLodState g_mock_setlod_state{};
int g_mock_setlod_calls = 0;

__declspec(noinline) int __fastcall MockEvalCrossFade(const void* wrapper, float* out_fade_weight, float eff_dist) {
  g_lod_test_sink += 1;
  if (out_fade_weight != nullptr) *out_fade_weight = 0.0f;
  if (wrapper == nullptr || *reinterpret_cast<void* const*>(wrapper) == nullptr) return 0;
  g_mock_cf_dist = eff_dist;
  if (eff_dist < 10.0f) return 0;
  if (eff_dist < 20.0f) {
    if (out_fade_weight != nullptr) *out_fade_weight = (eff_dist - 10.0f) / 10.0f;
    return 0;
  }
  if (eff_dist < 40.0f) return 1;
  if (eff_dist < 50.0f) {
    if (out_fade_weight != nullptr) *out_fade_weight = (eff_dist - 40.0f) / 10.0f;
    return 1;
  }
  return 2;
}

__declspec(noinline) int __fastcall MockEvalHysteresis(const void* wrapper, int prev_lod, float eff_dist) {
  g_lod_test_sink += prev_lod + 2;
  if (wrapper == nullptr || *reinterpret_cast<void* const*>(wrapper) == nullptr) return 0;
  g_mock_hy_dist = eff_dist;
  if (eff_dist < 20.0f) return 0;
  if (eff_dist < 50.0f) return 1;
  return 2;
}

__declspec(noinline) uint8_t __fastcall MockCreateFromFlver(void* model_res, void* rdx, void* flver_model,
                                                            const erdlss::RtLodHook::CreateFromFlverDesc* desc) {
  g_lod_test_sink += (model_res != nullptr) + (rdx != nullptr) + (flver_model != nullptr);
  if (desc == nullptr) return 0;
  g_mock_create_desc = *desc;
  return 1;
}

__declspec(noinline) void __fastcall MockSetLod(void* blas_item, const erdlss::RtLodHook::RtBlasLodState* state) {
  g_lod_test_sink += 3;
  if (blas_item == nullptr || state == nullptr) return;
  auto* const b = reinterpret_cast<uint8_t*>(blas_item);
  b[0x160] = state->lod;
  std::memcpy(b + 0x168, &state->mask_lo, sizeof(state->mask_lo));
  std::memcpy(b + 0x170, &state->mask_hi, sizeof(state->mask_hi));
  b[0x178] = state->flag;
  g_mock_setlod_state = *state;
  ++g_mock_setlod_calls;
}

void CheckRtLodHook() {
  erdlss::RtLodHook::ResetStats();
  erdlss::RtSettings settings;
  erdlss::RtLodHook hook;
  erdlss::RtLodHook::Targets targets;
  targets.eval_crossfade = reinterpret_cast<uintptr_t>(&MockEvalCrossFade);
  targets.eval_hysteresis = reinterpret_cast<uintptr_t>(&MockEvalHysteresis);
  targets.create_from_flver = reinterpret_cast<uintptr_t>(&MockCreateFromFlver);
  targets.set_lod = reinterpret_cast<uintptr_t>(&MockSetLod);
  Check(hook.InstallAt(targets, &settings), hook.status().c_str());
  Check(hook.raster_installed() && hook.rt_create_installed() && hook.rt_set_lod_available(),
        "all 3 RtLodHook subsystems must install");

  int dummy_row = 1;
  void* valid_wrapper = &dummy_row;
  void* null_inner_wrapper = nullptr;

  // Defaults: exact pass-through with zero modification.
  float fade = -1.0f;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 14.0f) == 0 && std::fabs(fade - 0.4f) < 1e-5f,
        "default EvalLodCrossFade must pass through unchanged");
  Check(MockEvalHysteresis(&valid_wrapper, 0, 25.0f) == 1 && std::fabs(g_mock_hy_dist - 25.0f) < 1e-5f,
        "default EvalLodHysteresis must pass through unchanged");
  Check(!erdlss::RtLodHook::NeedsRtBlasLodSync(), "default RT BLAS LOD step must skip sync with zero work");

  erdlss::RtLodHook::CreateFromFlverDesc multi_desc{};
  multi_desc.start_lod = 1;
  multi_desc.total_lods = 3;
  multi_desc.blas_type = 2;
  multi_desc.flag8 = 1;
  Check(MockCreateFromFlver(&dummy_row, nullptr, &dummy_row, &multi_desc) == 1 && g_mock_create_desc.start_lod == 1,
        "default CreateFromFlver must preserve start_lod=1");
  auto st = erdlss::RtLodHook::GetStats();
  Check(st.rt_models_loaded == 1 && st.rt_models_lod0 == 0, "default load increments loaded counter only");

  // Raster LOD distance scale (>1 pushes switches further out, <1 pulls closer).
  settings.lod_dist_scale = 2.0f;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 24.0f) == 0 && std::fabs(fade - 0.2f) < 1e-5f,
        "2x LOD distance scale must evaluate 24m as 12m");
  Check(MockEvalHysteresis(&valid_wrapper, 0, 30.0f) == 0 && std::fabs(g_mock_hy_dist - 15.0f) < 1e-5f,
        "2x LOD distance scale must apply to EvalLodHysteresis");
  settings.lod_dist_scale = 0.5f;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 12.0f) == 1 && fade == 0.0f,
        "0.5x LOD distance scale must evaluate 12m as 24m");
  settings.lod_dist_scale = 1.0f;

  // Disable crossfade: snap at 0.5 midpoint and zero fade weight.
  settings.lod_disable_crossfade = true;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 14.0f) == 0 && fade == 0.0f,
        "disable crossfade must snap <0.5 down and zero fade weight");
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 16.0f) == 1 && fade == 0.0f,
        "disable crossfade must snap >=0.5 up to lod+1 and zero fade weight");
  settings.lod_disable_crossfade = false;

  // Force raster LOD: overrides valid wrappers, preserves null-wrapper safety.
  settings.lod_force = 2;
  fade = 0.75f;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 5.0f) == 2 && fade == 0.0f,
        "force LOD=2 must override EvalLodCrossFade and zero fade");
  Check(MockEvalHysteresis(&valid_wrapper, 0, 5.0f) == 2, "force LOD=2 must override EvalLodHysteresis");
  Check(MockEvalCrossFade(&null_inner_wrapper, &fade, 5.0f) == 0 && MockEvalCrossFade(nullptr, &fade, 5.0f) == 0,
        "force LOD must preserve null-wrapper guard");
  settings.lod_force = -1;

  // CreateFromFlver LOD0 override on load.
  settings.rt_blas_lod0_on_load = true;
  Check(MockCreateFromFlver(&dummy_row, nullptr, &dummy_row, &multi_desc) == 1 && g_mock_create_desc.start_lod == 0 &&
            g_mock_create_desc.total_lods == 3 && g_mock_create_desc.blas_type == 2 && g_mock_create_desc.flag8 == 1,
        "rtlod0 must override start_lod 1->0 while preserving other desc fields");
  erdlss::RtLodHook::CreateFromFlverDesc single_desc{};
  single_desc.start_lod = 0;
  single_desc.total_lods = 1;
  Check(MockCreateFromFlver(&dummy_row, nullptr, &dummy_row, &single_desc) == 1 && g_mock_create_desc.start_lod == 0,
        "single-LOD FLVER must pass through untouched");
  st = erdlss::RtLodHook::GetStats();
  Check(st.rt_models_loaded == 3 && st.rt_models_lod0 == 1, "rtlod0 counter must count only overridden multi-LOD loads");
  settings.rt_blas_lod0_on_load = false;

  // Live native RT BLAS LOD switching via GXRtBLAS::SetLod.
  alignas(16) uint8_t fake_blas_item[0x200] = {};
  uint8_t slot_table[3] = {0, 1, 2};
  int dummy_blas[3] = {10, 20, 30};
  void* blas_ptrs[3] = {&dummy_blas[0], &dummy_blas[1], nullptr};  // slot 2 intentionally null to test guard
  const uint8_t* table_begin = slot_table;
  const uint8_t* table_end = slot_table + 3;
  void* const* arr_ptr = blas_ptrs;
  std::memcpy(fake_blas_item + 0x40, &arr_ptr, sizeof(arr_ptr));
  std::memcpy(fake_blas_item + 0x1b8, &table_begin, sizeof(table_begin));
  std::memcpy(fake_blas_item + 0x1c0, &table_end, sizeof(table_end));
  fake_blas_item[0x160] = 0;
  const uint64_t mask_lo = 0x1122334455667788ull;
  const uint64_t mask_hi = 0x99AABBCCDDEEFF00ull;
  std::memcpy(fake_blas_item + 0x168, &mask_lo, sizeof(mask_lo));
  std::memcpy(fake_blas_item + 0x170, &mask_hi, sizeof(mask_hi));
  fake_blas_item[0x178] = 1;

  g_mock_setlod_calls = 0;
  settings.rt_blas_lod_step = 1;
  Check(erdlss::RtLodHook::NeedsRtBlasLodSync(), "step=1 must activate RT BLAS LOD sync");
  erdlss::RtLodHook::ApplyRtBlasLod(fake_blas_item);
  Check(g_mock_setlod_calls == 1 && fake_blas_item[0x160] == 1 && g_mock_setlod_state.mask_lo == mask_lo &&
            g_mock_setlod_state.mask_hi == mask_hi && g_mock_setlod_state.flag == 1,
        "ApplyRtBlasLod must switch to slot 1 while preserving masks and flag");
  erdlss::RtLodHook::ApplyRtBlasLod(fake_blas_item);
  Check(g_mock_setlod_calls == 1, "ApplyRtBlasLod must be a no-op when already at desired LOD");

  // Null BLAS pointer at slot 2 must be skipped safely without invoking SetLod.
  settings.rt_blas_lod_step = 2;
  erdlss::RtLodHook::ApplyRtBlasLod(fake_blas_item);
  Check(g_mock_setlod_calls == 1 && fake_blas_item[0x160] == 1,
        "ApplyRtBlasLod must skip null BLAS slot safely");

  // Resetting step back to 0 must restore previously switched items back to LOD 0.
  settings.rt_blas_lod_step = 0;
  Check(erdlss::RtLodHook::NeedsRtBlasLodSync(), "ever-overridden flag must stay active to restore LOD 0");
  erdlss::RtLodHook::ApplyRtBlasLod(fake_blas_item);
  Check(g_mock_setlod_calls == 2 && fake_blas_item[0x160] == 0, "resetting step=0 must restore item to LOD 0");

  hook.Remove();
  settings.lod_force = 3;
  Check(MockEvalCrossFade(&valid_wrapper, &fade, 5.0f) == 0, "removed RtLodHook must restore native EvalLodCrossFade");
  Check(!erdlss::RtLodHook::NeedsRtBlasLodSync(), "removed RtLodHook must disable RT BLAS LOD sync");
}

// After a game update: the version-specific lookups (the TAA filter's vtable through the RTTI, the resolution
// scale's code pattern, and the RT scene-gather admit predicate) against an eldenring.exe, mapped as an image.
void CheckGameExe(const std::wstring& path) {
  const HMODULE image = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_AS_IMAGE_RESOURCE);
  if (image == nullptr) throw std::runtime_error("the executable could not be mapped as an image");
  // An image-resource handle has its low bits set.
  const auto* const module = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(image) & ~uintptr_t{3});
  const uintptr_t vtable = erdlss::TaaJitter::FindVtable(module);
  erdlss::RenderScale scale;
  const bool pattern = scale.Find(module);
  const uintptr_t rt_alloc = erdlss::RtTlasAdd::FindAllocationTarget(module);
  const uintptr_t rt_admit = erdlss::RtRangeHook::FindTarget(module);
  const erdlss::RtRangeHook::ActivateTargets rt_act = erdlss::RtRangeHook::FindActivateTargets(module);
  const uintptr_t rt_bake = erdlss::RtRangeHook::FindBakeTarget(module);
  const erdlss::RtLodHook::Targets rt_lod = erdlss::RtLodHook::FindTargets(module);
  const uintptr_t er_job_list = erdlss::ErCpuOpt::FindParallelListJobTarget(module);
  FreeLibrary(image);
  Check(vtable != 0, "the TAA filter's vtable must be found through the RTTI");
  Check(pattern, "the resolution scale's code pattern must match");
  Check(rt_alloc != 0, "the world TLAS allocation pattern must match uniquely");
  Check(rt_admit != 0, "the RT scene-gather admission predicate pattern must match uniquely");
  Check(rt_act.Complete(), "all 4 upstream CSLodItem RT activation hook patterns must match uniquely");
  Check(rt_bake != 0, "the GXRtBLASModel::UpdateDynamicBlas tree-bake hook pattern must match uniquely");
  Check(rt_lod.HasRaster() && rt_lod.HasRtCreate() && rt_lod.HasRtSetLod(),
        "all 4 RT LOD debug hook patterns must match uniquely");
  Check(er_job_list != 0, "the parallel list-job loop pattern must match uniquely");
  const auto mod_base = reinterpret_cast<uintptr_t>(module);
  std::printf("game executable checked: TAA filter vtable at +0x%llX, resolution scale pattern found, TLAS allocator at +0x%llX, RT admit at +0x%llX, "
              "RT act at +0x%llX / +0x%llX / +0x%llX / +0x%llX, RT bake at +0x%llX, LOD hooks at +0x%llX / +0x%llX / +0x%llX / +0x%llX, "
              "ER job-list opt at +0x%llX\n",
              static_cast<unsigned long long>(vtable - mod_base),
              static_cast<unsigned long long>(rt_alloc - mod_base),
              static_cast<unsigned long long>(rt_admit - mod_base),
              static_cast<unsigned long long>(rt_act.eval_dist - mod_base),
              static_cast<unsigned long long>(rt_act.eval_state - mod_base),
              static_cast<unsigned long long>(rt_act.did_settings_change - mod_base),
              static_cast<unsigned long long>(rt_act.calc_bucket_dist - mod_base),
              static_cast<unsigned long long>(rt_bake - mod_base),
              static_cast<unsigned long long>(rt_lod.eval_crossfade - mod_base),
              static_cast<unsigned long long>(rt_lod.eval_hysteresis - mod_base),
              static_cast<unsigned long long>(rt_lod.create_from_flver - mod_base),
              static_cast<unsigned long long>(rt_lod.set_lod - mod_base),
              static_cast<unsigned long long>(er_job_list - mod_base));
}

struct MockListJob {
  using ExecFn = void(__fastcall*)(void* job, void* arg);
  const ExecFn* vtable = nullptr;
  std::atomic<int> hits{0};
  std::atomic<uintptr_t> last_arg{0};

  static void __fastcall Execute(void* self, void* arg) {
    auto* const j = static_cast<MockListJob*>(self);
    j->hits.fetch_add(1, std::memory_order_relaxed);
    j->last_arg.store(reinterpret_cast<uintptr_t>(arg), std::memory_order_relaxed);
  }
};

std::atomic<uint64_t> g_mock_orig_list_calls{0};
__declspec(noinline) void __fastcall MockOrigRunListJobs(void*, const erdlss::ErCpuOpt::ListCtx* list, void** ctx_arg,
                                                         long* counter) {
  g_mock_orig_list_calls.fetch_add(1, std::memory_order_relaxed);
  const uint64_t count = list->size;
  for (;;) {
    const int64_t raw = static_cast<int64_t>(InterlockedExchangeAdd(counter, 1));
    if (raw < 0 || static_cast<uint64_t>(raw) >= count) break;
    const erdlss::ErCpuOpt::ListNode* cur = list->head->next;
    for (int64_t i = 0; i < raw; ++i) cur = cur->next;
    auto* const vt = *reinterpret_cast<MockListJob::ExecFn* const*>(cur->job);
    vt[2](cur->job, *ctx_arg);
  }
}

void CheckErCpuOpt() {
  static const MockListJob::ExecFn kVtable[3] = {nullptr, nullptr, &MockListJob::Execute};
  erdlss::ErCpuOpt opt;
  erdlss::ErCpuOpt::ResetStats();
  Check(opt.InstallAt(reinterpret_cast<uintptr_t>(&MockOrigRunListJobs), true), "ErCpuOpt::InstallAt succeeds");
  Check(opt.installed() && erdlss::ErCpuOpt::Enabled(), "ErCpuOpt starts installed and enabled");

  const uint64_t kSizes[] = {0, 1, 7, 15, 32, 64, 128, 257, 1000};
  for (const uint64_t n : kSizes) {
    erdlss::ErCpuOpt::ListNode sentinel;
    std::vector<erdlss::ErCpuOpt::ListNode> nodes(static_cast<size_t>(n));
    std::vector<MockListJob> jobs(static_cast<size_t>(n));
    sentinel.next = n > 0 ? &nodes[0] : &sentinel;
    for (uint64_t i = 0; i < n; ++i) {
      jobs[static_cast<size_t>(i)].vtable = kVtable;
      nodes[static_cast<size_t>(i)].job = &jobs[static_cast<size_t>(i)];
      nodes[static_cast<size_t>(i)].next = (i + 1u < n) ? &nodes[static_cast<size_t>(i + 1u)] : &sentinel;
    }
    erdlss::ErCpuOpt::ListCtx ctx;
    ctx.head = &sentinel;
    ctx.size = n;

    long counter = 0;
    uintptr_t tag_value = 0x12340000u + static_cast<uintptr_t>(n);
    void* arg_val = reinterpret_cast<void*>(tag_value);
    g_mock_orig_list_calls.store(0);

    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
      workers.emplace_back([&]() { MockOrigRunListJobs(nullptr, &ctx, &arg_val, &counter); });
    }
    for (auto& w : workers) w.join();

    Check(g_mock_orig_list_calls.load() == 0, "ErCpuOpt bypasses O(N^2) original when enabled");
    bool all_once = true;
    for (uint64_t i = 0; i < n; ++i) {
      if (jobs[static_cast<size_t>(i)].hits.load() != 1 ||
          jobs[static_cast<size_t>(i)].last_arg.load() != tag_value) {
        all_once = false;
        break;
      }
    }
    Check(all_once, "ErCpuOpt executes every job exactly once across 8 threads with exact ctx_arg");
  }

  const auto st = erdlss::ErCpuOpt::GetStats();
  Check(st.jobs == (1 + 7 + 15 + 32 + 64 + 128 + 257 + 1000) && st.hops_saved > 500000,
        "ErCpuOpt tracks exact jobs run and significant O(N^2) hops saved");

  // Toggle OFF: must pass through cleanly to original function.
  erdlss::ErCpuOpt::SetEnabled(false);
  erdlss::ErCpuOpt::ListNode sentinel;
  erdlss::ErCpuOpt::ListNode node;
  MockListJob job;
  job.vtable = kVtable;
  node.job = &job;
  node.next = &sentinel;
  sentinel.next = &node;
  erdlss::ErCpuOpt::ListCtx ctx;
  ctx.head = &sentinel;
  ctx.size = 1;
  long counter = 0;
  void* arg_val = reinterpret_cast<void*>(uintptr_t{0xCAFE});
  g_mock_orig_list_calls.store(0);
  MockOrigRunListJobs(nullptr, &ctx, &arg_val, &counter);
  Check(g_mock_orig_list_calls.load() == 1 && job.hits.load() == 1,
        "ErCpuOpt falls through cleanly to original when disabled");

  opt.Remove();
  Check(!opt.installed(), "ErCpuOpt::Remove uninstalls cleanly");
}
void CheckCpuProfiler() {
  erdlss::CpuProfiler prof;
  Check(!prof.Enabled(), "CpuProfiler starts disabled");
  prof.Record(erdlss::CpuBucket::kDrawIndexed, 10000);
  prof.OnFrameEnd();
  Check(prof.GetSnapshot().samples == 0, "disabled CpuProfiler ignores samples");

  prof.SetEnabled(true);
  Check(prof.Enabled(), "CpuProfiler enables cleanly");
  prof.OnFrameEnd();  // prime QPC/TSC baseline
  Sleep(5);
  prof.Record(erdlss::CpuBucket::kDrawIndexed, 500000, 10);
  prof.Record(erdlss::CpuBucket::kPropCap, 300000, 5);
  prof.Record(erdlss::CpuBucket::kCapMap, 200000, 5);
  prof.FlushCurrentThread();
  prof.OnFrameEnd();
  const auto s = prof.GetSnapshot();
  Check(s.samples == 1 && s.wall_ms >= 2.0 && s.addon_total_ms > 0.0,
        "CpuProfiler calibrates RDTSC against QPC and computes positive ms");
  Check(s.calls[static_cast<size_t>(erdlss::CpuBucket::kDrawIndexed)] == 10.0 &&
            s.calls[static_cast<size_t>(erdlss::CpuBucket::kPropCap)] == 5.0 &&
            s.calls[static_cast<size_t>(erdlss::CpuBucket::kCapMap)] == 5.0,
        "CpuProfiler preserves exact bucket call counts");
  // Non-nested total must count DrawIndexed (500k) once and not double-count PropCap/CapMap sub-buckets.
  Check(std::fabs(s.addon_total_ms - s.ms[static_cast<size_t>(erdlss::CpuBucket::kDrawIndexed)]) < 1e-6,
        "CpuProfiler addon_total_ms excludes nested PropCap/CapMap sub-buckets");
  prof.SetEnabled(false);
  Check(prof.GetSnapshot().samples == 0 && prof.Status() == "off", "disabling CpuProfiler resets snapshot");
}

void CheckAsRangesAndRefits() {
  // Compare half-open interval operations to individual bytes, including reversed insertion order,
  // exact endpoints, adjacency, holes and partial release across multiple allocations.
  erdlss::VaRangeSet ranges;
  bool bytes[128]{};
  std::mt19937 rng(179);
  bool equivalent = true;
  for (int step = 0; step < 1000; ++step) {
    const size_t start = rng() % 120;
    const size_t end = start + 1 + rng() % 8;
    const bool add = (rng() & 1u) != 0;
    if (add) ranges.add(start, end);
    else ranges.remove(start, end);
    std::fill(bytes + start, bytes + end, add);
    for (size_t i = 0; i < 120; ++i) {
      const auto* first = bytes + i;
      const auto* last = first + 1 + rng() % 8;
      equivalent &= ranges.overlaps(i, last - bytes) == (std::find(first, last, true) != last);
      equivalent &= ranges.contains(i, last - bytes) == (std::find(first, last, false) == last);
    }
  }
  Check(equivalent, "BLAS read hazards and dynamic IB registration agree with byte-wise coverage");

  erdlss::RtAsSchedule scheduler;
  erdlss::RtSettings cfg;
  cfg.refit_every = 3;
  cfg.dist_near = 10.0f;
  cfg.dist_far = 25.0f;
  const float eye[] = {100.0f, 0.0f, 0.0f};
  D3D12_RAYTRACING_INSTANCE_DESC inst[5]{};
  inst[0].AccelerationStructure = inst[1].AccelerationStructure = 1;
  inst[0].Transform[0][3] = 170.0f;
  inst[1].Transform[0][3] = 102.0f;
  inst[2].AccelerationStructure = 2;
  inst[2].Transform[0][3] = 110.0f;
  inst[3].AccelerationStructure = 3;
  inst[3].Transform[0][3] = 125.0f;
  scheduler.UpdateBlasDistances(inst, cfg, eye);
  Check(scheduler.last_tlas_unique_blas == 3 && scheduler.buckets[0] == 1 && scheduler.buckets[1] == 1 &&
            scheduler.buckets[2] == 1, "Nearest placement wins and null TLAS entries are ignored");
  Check(scheduler.RefitInterval(cfg, 1) == 1 && scheduler.RefitInterval(cfg, 2) == 3 &&
            scheduler.RefitInterval(cfg, 3) == 6, "Refit intervals use camera-relative distance at both tier edges");
  erdlss::RtAsSchedule::GroupState group;
  Check(scheduler.SkipBlas(3, true, 17, 1, cfg, group), "Far unanimated refit can skip");
  group = {};
  Check(!scheduler.HandleAnimationDispatch(true, 17, 1, cfg, group) &&
            !scheduler.SkipBlas(3, true, 17, 1, cfg, group), "A skinned draw overrides the predicted skip interval");
}

void CheckDlssRrCameraMatrices() {
  // Reversed-Z jittered perspective projection in ER column-vector layout (clip = P * view):
  //   P = [[sx, 0, jx, 0], [0, sy, jy, 0], [0, 0, a, b], [0, 0, 1, 0]]
  constexpr double kSx = 1.25;
  constexpr double kSy = 2.222222;
  constexpr double kJx = 0.000342;
  constexpr double kJy = -0.000540;
  constexpr double kNear = 0.1;
  constexpr double kFar = 2000.0;
  constexpr double kA = -kNear / (kFar - kNear);
  constexpr double kB = (kNear * kFar) / (kFar - kNear);
  const float p_jit[16] = {
      static_cast<float>(kSx), 0.0f, static_cast<float>(kJx), 0.0f,
      0.0f, static_cast<float>(kSy), static_cast<float>(kJy), 0.0f,
      0.0f, 0.0f, static_cast<float>(kA), static_cast<float>(kB),
      0.0f, 0.0f, 1.0f, 0.0f,
  };
  double inv_d[4][4];
  Check(erdlss::InvertProj4x4(p_jit, inv_d), "InvertProj4x4 inverts test projection");
  float inv_proj[16] = {};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) inv_proj[r * 4 + c] = static_cast<float>(inv_d[r][c]);

  // Camera yawed 30 deg around Y at world (10, 4, -7) with floating-origin accumulator (32, 0, -16).
  const float cy = std::cos(0.52359878f);
  const float sy = std::sin(0.52359878f);
  const float view_mat[12] = {
      cy, 0.0f, -sy, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      sy, 0.0f, cy, 0.0f,
  };
  const float cam_mat[12] = {
      cy, 0.0f, sy, 10.0f,
      0.0f, 1.0f, 0.0f, 4.0f,
      -sy, 0.0f, cy, -7.0f,
  };
  const float origin_a[3] = {32.0f, 0.0f, -16.0f};
  float w2v[16] = {}, v2c[16] = {};
  Check(erdlss::BuildDlssRrCameraMatrices(inv_proj, view_mat, cam_mat, origin_a, w2v, v2c),
        "BuildDlssRrCameraMatrices succeeds on valid jittered reversed-Z camera");

  // ViewToClip must be unjittered row-major row-vector: m[2][0]=m[2][1]=0, m[2][3]=1, m[3][2]=b.
  Check(std::fabs(v2c[0] - static_cast<float>(kSx)) < 1e-4f && std::fabs(v2c[5] - static_cast<float>(kSy)) < 1e-4f &&
            std::fabs(v2c[8]) < 1e-6f && std::fabs(v2c[9]) < 1e-6f && std::fabs(v2c[11] - 1.0f) < 1e-5f &&
            std::fabs(v2c[14] - static_cast<float>(kB)) < 1e-4f && std::fabs(v2c[15]) < 1e-6f,
        "BuildDlssRrCameraMatrices removes jitter and writes NVIDIA row-major ViewToClip");

  // Project a 3D point at view-space (2, -1, 25) -> stable world -> row-vector WorldToView -> ViewToClip.
  const float vx = 2.0f, vy = -1.0f, vz = 25.0f;
  const float stable_cam[3] = {cam_mat[3] - origin_a[0], cam_mat[7] - origin_a[1], cam_mat[11] - origin_a[2]};
  const float pw[4] = {
      stable_cam[0] + cam_mat[0] * vx + cam_mat[1] * vy + cam_mat[2] * vz,
      stable_cam[1] + cam_mat[4] * vx + cam_mat[5] * vy + cam_mat[6] * vz,
      stable_cam[2] + cam_mat[8] * vx + cam_mat[9] * vy + cam_mat[10] * vz,
      1.0f,
  };
  float pv[4] = {}, pc[4] = {};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) pv[c] += pw[r] * w2v[r * 4 + c];
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) pc[c] += pv[r] * v2c[r * 4 + c];
  const float exp_ndc_x = static_cast<float>((vx * kSx) / vz);
  const float exp_ndc_y = static_cast<float>((vy * kSy) / vz);
  const float exp_ndc_z = static_cast<float>(kA + kB / vz);
  Check(std::fabs(pv[0] - vx) < 1e-4f && std::fabs(pv[1] - vy) < 1e-4f && std::fabs(pv[2] - vz) < 1e-4f &&
            std::fabs(pc[0] / pc[3] - exp_ndc_x) < 1e-4f && std::fabs(pc[1] / pc[3] - exp_ndc_y) < 1e-4f &&
            std::fabs(pc[2] / pc[3] - exp_ndc_z) < 1e-5f,
        "WorldToView * ViewToClip maps stable world points to exact unjittered reversed-Z NDC");

  // Floating-origin snap invariance: shifting both cam_mat and origin_accum by (+32, 0, -16) keeps WorldToView identical.
  float cam_snapped[12];
  std::memcpy(cam_snapped, cam_mat, sizeof(cam_snapped));
  cam_snapped[3] += 32.0f;
  cam_snapped[11] -= 16.0f;
  const float origin_b[3] = {origin_a[0] + 32.0f, origin_a[1], origin_a[2] - 16.0f};
  float w2v_snap[16] = {}, v2c_snap[16] = {};
  Check(erdlss::BuildDlssRrCameraMatrices(inv_proj, view_mat, cam_snapped, origin_b, w2v_snap, v2c_snap),
        "BuildDlssRrCameraMatrices succeeds after floating-origin snap");
  float max_diff = 0.0f;
  for (int i = 0; i < 16; ++i) max_diff = (std::max)(max_diff, std::fabs(w2v[i] - w2v_snap[i]));
  Check(max_diff < 1e-5f, "WorldToView is invariant across ER floating-origin snaps");

  // Degenerate / non-orthonormal inputs must be rejected.
  const float zero_mat[16] = {};
  Check(!erdlss::BuildDlssRrCameraMatrices(zero_mat, view_mat, cam_mat, origin_a, w2v, v2c),
        "BuildDlssRrCameraMatrices rejects singular inv_proj");
  Check(!erdlss::BuildDlssRrCameraMatrices(inv_proj, zero_mat, cam_mat, origin_a, w2v, v2c),
        "BuildDlssRrCameraMatrices rejects degenerate view_mat");
}
}  // namespace

int wmain(int argc, wchar_t** argv) {
  try {
    CheckPropShaders();
    CheckCavernShellExclusion();
    CheckLegacyLightingProfile();
    CheckRtPresetsAndDefaults();
    CheckRtPlusComparison();
    CheckRrTransitions();
    CheckNativeDxrInputs();
    CheckResourceDestruction();
    CheckScaleTransitions();
    CheckLiveBlur();
    CheckTlasAllocation();
    CheckAsRangesAndRefits();
    CheckRtRangeHook();
    CheckRtLodHook();
    CheckCpuProfiler();
    CheckErCpuOpt();
    CheckDlssRrCameraMatrices();
    if (argc == 3 && std::wstring_view(argv[1]) == L"--gpu") CheckGpuWrappers(fs::absolute(argv[2]).wstring());
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--water") CheckWaterSsr();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--npc") CheckSkinMotion();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--trees") CheckTreeWind();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--rt") erdlss_test::CheckRtGpuSuite();
    else if (argc == 3 && std::wstring_view(argv[1]) == L"--exe") CheckGameExe(fs::absolute(argv[2]).wstring());
    else if (argc != 1)
      throw std::runtime_error(
          "usage: erdlss_regressions [--gpu <SDK DLL directory> | --water | --npc | --trees | --rt | --exe <eldenring.exe>]");
    std::printf("PASS: %d regression checks\n", erdlss_test::CheckCount());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
