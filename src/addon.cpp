// Elden Ring DLSS
// ReShade add-on that replaces ELDEN RING's temporal anti-aliasing (TAA) pass with NVIDIA DLSS and adds a
// custom DXR 1.1 ray-tracing stack. This file holds shared state definitions, low-level D3D12/ReShade
// binding helpers, and top-level ReShade event dispatchers; subsystem implementations live in addon_*.cpp.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "rt_pipeline.hpp"

extern "C" __declspec(dllexport) const char* NAME = "Elden Ring RT+";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "RT+ Preview 1 by Leputen IV (fork of Elden Ring DLSS 0.4.1 by Mason Petrosky) - Vanilla+ DXR 1.1 Ray Tracing "
    "(Full-Res RTAO, Soft Sun & Local Light Shadows, Hybrid Glossy Reflections, Translucency, Expanded TLAS) and "
    "NVIDIA DLSS/DLAA/Ray Reconstruction for ELDEN RING. Report RT+ issues on the Elden Ring RT+ release page (not "
    "upstream).";

namespace erdlss::addon {

// --- Shared global state definitions -----------------------------------------------------------------------
Config g_config;
fs::path g_addon_dir;
fs::path g_ini_path;

device* g_device = nullptr;
erdlss::Dlss g_dlss;

// NGX (DLSS) and NVAPI (Reflex) start on a thread of their own once the game's device exists (StartNvidia). ReShade
// reports the device from inside the game's D3D12CreateDevice, and under Proton NGX's start never returned there
// (GitHub issue #1). Until g_nvidia_ready, g_dlss and g_reflex belong to that thread and the game keeps its TAA.
std::thread g_nvidia_thread;
std::atomic<bool> g_nvidia_ready{false};
std::atomic<uint64_t> g_nvidia_start_ms{0};  // GetTickCount64() when the thread started

std::mutex g_wind_mutex;
std::unordered_map<uint64_t, WindSource> g_wind_sources;
erdlss::WindMotion g_wind;
erdlss::WindPort g_wind_port;
std::atomic<bool> g_wind_ready{false};
std::atomic<bool> g_port_ready{false};
std::atomic<bool> g_wind_failed{false};
std::atomic<bool> g_trees_failed{false};
erdlss::SkinMotion g_skin;  // NPC motion vectors: previous-pose bones for the stream-output path
erdlss::PreLists g_pre;     // the tree wind and NPC patches, run right before the command list that planned them
// Development (remote "treebatch"): where tree wind patches run. 1 (default): before the command list that drew them;
// 0 ("off"): inline at their draws, as before 2026-10-21; 2 ("verify"): before the list and checked at each draw;
// 3 ("alternate"): before the list in odd frames and inline in even ones, for A/B dumps of neighboring frames.
std::atomic<int> g_tree_mode{1};
std::atomic<uint64_t> g_tree_jobs_before{0}, g_tree_jobs_inline{0};    // tree patches recorded, by placement
std::atomic<uint64_t> g_tree_frame_before{0}, g_tree_frame_inline{0};  // of those, the frame's (at its TAA)
std::atomic<bool> g_skin_failed{false};
std::atomic<int> g_npc_stage{3};  // development (ini NpcStage, remote "npcstage"): see StreamSkinDraw
// Development counts of skinned main-camera draws: seen, left to the game (velocity), and where the others stopped.
NpcCounts g_npc_counts;
// Mesh parts (PartKey) that the game draws velocity for, with the frame it last did: the player's always; with the
// game's motion blur on, also nearby creatures, which the game may stop drawing velocity for. The player's are left to
// the game while it does (StreamSkinDraw).
std::shared_mutex g_velocity_mutex;
std::unordered_map<uint32_t, uint64_t> g_velocity_parts;
// Skinned pipelines that write the stencil's object class (the top two bits, replaced by the reference value), with
// their material names; read at every skinned draw the game also draws velocity for.
std::shared_mutex g_stencil_writers_mutex;
std::unordered_map<uint64_t, std::string> g_stencil_writers;
erdlss::ObjectBlur g_object_blur;
std::atomic<bool> g_object_blur_failed{false};
erdlss::Reflex g_reflex;
// DLSS Frame Generation through Streamline (ini FrameGeneration); while Streamline runs, its Reflex replaces g_reflex.
erdlss::FrameGeneration g_fg;
erdlss::GpuProfiler g_profiler;  // dev remote "gpuprofile"
std::atomic<uint64_t> g_blur_frame{0};  // g_frame of the game's last motion blur (0: not seen)
std::atomic<uint64_t> g_wind_errors{0};
std::atomic<uint64_t> g_wind_resolves{0};
std::string g_wind_error;  // first error, under g_wind_mutex
std::mutex g_dlss_mutex;

std::shared_mutex g_pipeline_mutex;
std::unordered_map<uint64_t, Pass> g_pipelines;
std::unordered_map<uint64_t, ComputeKind> g_compute_kinds;
std::atomic<uint64_t> g_pipeline_meta_gen{1};

std::mutex g_scene_mutex;
SceneParams g_scene;  // most recent valid scene constants, for command lists without their own
std::atomic<uint64_t> g_scene_rejected{0};  // scene constants of the right size from other cameras (other depth)
std::atomic<uint64_t> g_scene_accept_frame{0};
std::atomic<uint64_t> g_depth{0};
std::atomic<uint64_t> g_depth_copy{0};
std::atomic<uint32_t> g_render_width{0};   // the TAA's target size (= output size)
std::atomic<uint32_t> g_render_height{0};
std::atomic<uint32_t> g_input_width{0};    // the scene's top-left share of it at the last TAA
std::atomic<uint32_t> g_input_height{0};

// The engine's dynamic-resolution scale, held at the render scale while DLSS is on, and the TAA's jitter cycle,
// lengthened while upscaling.
erdlss::RenderScale g_render_scale;
erdlss::TaaJitter g_taa_jitter;
bool g_render_scale_missing = false;  // the pattern was not found
bool g_render_scale_set = false;      // a scale below 1 was written
bool g_mv_full_basis = false;         // development: motion vectors in output instead of render heights

UpscaleInputs g_upscale;                     // under g_dlss_mutex
std::atomic<uint64_t> g_last_upscale{0};     // g_frame of the last upscaled frame (either path)
// g_frame when DLSS last asked for the render scale without upscaling: when the feature was created, and when the
// engine renders at full size with a feature for the scale (e.g. after a loading screen, where nothing upscaled and
// the scale went back to 1). The feature only takes the scaled size, so the engine switches first.
std::atomic<uint64_t> g_scale_requested{0};
bool g_upscale_at_composite = false;         // development (remote "upscaleat"): the composite path above
std::atomic<uint32_t> g_jitter_phases{0};   // development (remote "jitter <phases>"; 0 = from the scale)

// Upscaling at the TAA (the default, NVIDIA's placement): DLSS runs where DLAA does. The engine queues the passes
// after the TAA with render-size viewports and constants before the TAA even runs (docs/recon.md, round 4), so each
// one recorded after the TAA in its command list is corrected as it is recorded (CorrectPostPass), and the buffers
// they read that the scene rendered at the render size are stretched to full size first (stretch.hpp).
erdlss::Stretch g_stretch;
bool g_stretch_failed = false;
bool g_post_fix = true;                       // development (remote "postfix on|off")
bool g_stretch_inputs = true;                 // development (remote "stretch on|off")
// Ray Reconstruction (MakeRrGuides, ReplaceTaa): its guide buffers, drawn at the sun light pass, and whether the last
// TAA ran it (the game's ray tracing denoiser passes its input through meanwhile).
erdlss::RrGuides g_rr_guides;
bool g_rr_guides_failed = false;
std::atomic<uint64_t> g_guides_frame{0}, g_guides_runs{0};
std::atomic<bool> g_rr_active{false};
std::atomic<uint64_t> g_rr_last_frame{0};
std::atomic<float> g_rr_scale{1.0f};
std::atomic<int> g_rr_preset{0};  // remote "rrpreset 0|4|5|6": NVIDIA's default (F), D, E (transformer) or F
// The frame of the last DispatchRays: Ray Reconstruction only runs while the game's ray tracing is on (without it
// there is nothing to denoise and DLSS super resolution is cheaper).
std::atomic<uint64_t> g_last_rays_frame{0};
// The scene color the TAA reads (its SourceTex), for the pass log. (Not a rule for corrections: the game draws into it
// again after the TAA.)
std::atomic<uint64_t> g_taa_source{0};
// Command list kinds: the pipeline name of each signature, for logs.
std::mutex g_kind_names_mutex;
std::unordered_map<uint64_t, std::string> g_kind_names;
// The main camera's position (SC_CameraPos) from the last accepted scene constants, for the ray tracing refit schedule.
std::mutex g_camera_mutex;
float g_camera_pos[3] = {0, 0, 0};
bool g_camera_valid = false;
// Lock-free seqlock mirror of g_camera_pos/g_camera_valid so parallel G-buffer worker threads never contend on g_camera_mutex.
std::atomic<uint32_t> g_cam_seq{0};
float g_cam_fast[3] = {0, 0, 0};
std::atomic<bool> g_cam_fast_valid{false};

bool ReadCameraPosFast(float out[3]) {
  if (!g_cam_fast_valid.load(std::memory_order_acquire)) return false;
  for (int tries = 0; tries < 8; ++tries) {
    const uint32_t s0 = g_cam_seq.load(std::memory_order_acquire);
    if ((s0 & 1u) != 0) continue;
    out[0] = g_cam_fast[0];
    out[1] = g_cam_fast[1];
    out[2] = g_cam_fast[2];
    std::atomic_thread_fence(std::memory_order_acquire);
    if (g_cam_seq.load(std::memory_order_relaxed) == s0) return true;
  }
  return false;
}
std::atomic<uint64_t> g_post_fixes{0};        // corrected passes, for the overlay and logs
// The engine records its jobs' command lists in parallel, so the passes after the TAA are mostly in other lists,
std::mutex g_kinds_mutex;
// Signature -> where it was submitted in its last 64 frames with a TAA (bit set = after the TAA). The game does not
// keep every list on one side: the list with the fire's heat distortion and sparks comes after the TAA almost always
// but before it every 10-20 seconds (without upscaling both orders give the same image), and the title screen orders
// some lists differently. The majority decides; a kind marked as both for good stayed uncorrected in the world.
std::unordered_map<uint64_t, ListKind> g_list_kinds;  // under g_kinds_mutex

// This frame's submitted lists (signature, after the TAA), learned at present only if the frame had a TAA: menus and
// loading screens have none.
std::vector<std::pair<uint64_t, bool>> g_frame_lists;  // under g_kinds_mutex
bool g_frame_taa_submitted = false;  // under g_kinds_mutex; reset at the frame's end
bool g_frame_closed_by_ui = false;   // the frame's UI composite list was submitted (under g_kinds_mutex)
uint64_t g_early_list_frames = 0;    // frames whose next-frame lists came before present
std::atomic<float> g_last_post_scale_x{1.0f}, g_last_post_scale_y{1.0f};  // the last upscaled TAA's share
std::atomic<uint32_t> g_last_out_width{0}, g_last_out_height{0};
std::atomic<uint64_t> g_motion_src{0};       // the scene's motion: the motion prep pass's g_MoveTex
std::atomic<uint64_t> g_emissive{0};         // the emissive buffer: EmissiveToGlowPS's source
std::atomic<uint64_t> g_half_depth{0};       // the half-size depth: LensSimu2_ComputeCoCF's

// Water reflections at the native size while upscaling (water_ssr.hpp; docs/recon.md). The engine's chain is recorded
// in one command list: the half-size depth's 2x2 downscale (whose source, a copy of the full-size depth, the add-on's
// depth pass reads), GXSsrConvertDepth (where the add-on decides for the chain and runs that pass), the water's
// reflection draws, then a downscale and two blurs per mip. The water's lighting reads the result in the forward pass,
// recorded in another list.
erdlss::WaterSsr g_water_ssr;  // under g_ssr_mutex
std::mutex g_ssr_mutex;
bool g_ssr_failed = false;                   // its pipeline could not be made (under g_ssr_mutex)
std::atomic<bool> g_ssr_chain{false};        // the latest chain was drawn into the add-on's textures
std::atomic<uint64_t> g_ssr_chain_frame{0};  // g_frame of the latest such chain
std::atomic<uint64_t> g_ssr_prev_full{0};    // g_frame of the latest SampleColor1 that filled its whole target
// The engine's textures: the reflection (g_RLRTexture), the blur's intermediate and the linear depth.
std::atomic<uint64_t> g_ssr_reflection{0}, g_ssr_blur{0}, g_ssr_linear{0};
std::mutex g_ssr_sources_mutex;
std::unordered_map<uint64_t, uint64_t> g_ssr_depth_sources;  // half-size depth -> the full-size depth it came from
std::atomic<uint64_t> g_ssr_chains{0}, g_ssr_water{0}, g_ssr_steps{0}, g_ssr_lit{0}, g_ssr_misses{0};
std::atomic<uint64_t> g_ssr_lit_dual{0};  // of g_ssr_lit, those in lists decided at submission

// Development pass log (remote "passlog"): every draw after the TAA in one frame, with its viewport and targets.
std::mutex g_passlog_mutex;
std::atomic<uint64_t> g_passlog_frame{0};  // the frame to log, 0 = off
std::vector<std::string> g_passlog;
std::shared_mutex g_name_mutex;
std::unordered_map<uint64_t, std::string> g_pipeline_names;  // pixel shader names of non-material pipelines

Watched g_watched[12];
// ReShade calls destroy_resource before Release. Serialize cache use with invalidation; recursive because native
// passes can create/destroy their own resources and reenter the callbacks on the same thread.
std::recursive_mutex g_resource_cache_mutex;
std::atomic<bool> g_track_resource_states{false};

void Watch(uint64_t res) {
  if (res == 0) return;
  std::lock_guard lock(g_resource_cache_mutex);
  for (Watched& w : g_watched)
    if (w.res.load() == res) return;
  for (int round = 0; round < 2; ++round) {
    for (Watched& w : g_watched) {
      uint64_t expected = 0;
      if (w.res.compare_exchange_strong(expected, res)) {
        w.usage = 0;
        return;
      }
    }
    for (Watched& w : g_watched) w.res = 0;  // full: the game recreated its targets; start over
  }
}

resource_usage WatchedUsage(uint64_t res) {
  std::lock_guard lock(g_resource_cache_mutex);
  for (const Watched& w : g_watched)
    if (w.res.load() == res) return static_cast<resource_usage>(w.usage.load());
  return resource_usage::undefined;
}

// resource_usage and D3D12 states share their bits for textures; "general" is COMMON.
D3D12_RESOURCE_STATES ToD3D12(resource_usage usage) {
  const auto v = static_cast<uint32_t>(usage);
  if (v & 0x80000000u) return D3D12_RESOURCE_STATE_COMMON;
  return static_cast<D3D12_RESOURCE_STATES>((v & 0x7FFFu) | ((v & 0x8000u) ? 0x1u : 0u));
}

std::atomic<uint64_t> g_frame{0};
bool RayTracingActive() {
  const uint64_t last = g_last_rays_frame.load();
  return last != 0 && g_frame.load() - last < 30;
}

// 0 unknown, 1 only before the TAA, 2 only after it, 3 both but mostly before, 4 both but mostly after. Kinds 2 and 4
// are corrected. Caller holds g_kinds_mutex.
int KindState(uint64_t signature) {
  const auto it = g_list_kinds.find(signature);
  if (it == g_list_kinds.end() || it->second.count == 0) return 0;
  const uint32_t n = it->second.count;
  const uint64_t mask = n >= 64 ? ~0ull : (1ull << n) - 1;
  const uint32_t after = static_cast<uint32_t>(std::popcount(it->second.history & mask));
  // A kind once seen on both sides keeps being decided at submission (correct on either side): with a plain window
  // the grace flame's list fell back to "before" after 64 frames and flashed in the wrong place when it next came
  // after the TAA.
  if (after == 0) return it->second.mixed ? 3 : 1;
  if (after == n) return it->second.mixed ? 4 : 2;
  return after * 2 > n ? 4 : 3;
}
std::atomic<float> g_frame_time_ms{16.7f};
std::atomic<bool> g_reset{true};
std::atomic<bool> g_recreate{false};

// DLSS writes here (it needs a UAV); the result is then copied into the game's TAA render target.
resource g_output = {0};
uint32_t g_output_width = 0, g_output_height = 0;
format g_output_format = format::unknown;
std::vector<Retired> g_retired;

resource g_exposure = {0};
resource g_exposure_upload = {0};
uint8_t* g_exposure_mapped = nullptr;

// Bias-current-color mask for DLSS, computed from the TAA's stencil copy by vegetation_mask.hlsl.
pipeline_layout g_mask_layout = {0};
pipeline g_mask_pipeline = {0};
bool g_mask_failed = false;
resource g_mask = {0};
resource_view g_mask_uav = {0};
std::unordered_map<uint64_t, resource_view> g_stencil_views;  // stencil copy -> its R8_UINT view

float g_applied_mip_bias = 0.0f;  // bias in effect for this session (fixed at startup)
std::atomic<uint64_t> g_biased_samplers{0};

std::shared_mutex g_material_mutex;
std::unordered_map<uint64_t, MaterialVs> g_material_vs;  // pipeline -> its material vertex shader

// The engine's dynamic-resolution screen percentages.
erdlss::EngineResolution g_engine_res;

std::atomic<uint64_t> g_taa_draws{0};
std::atomic<uint64_t> g_dlss_frames{0};
std::atomic<uint64_t> g_last_dlss_frame{0};
std::atomic<bool> g_dlss_auto_disabled{false};
std::atomic<uint64_t> g_failures{0};
std::mutex g_info_mutex;
std::string g_taa_info = "TAA pass not seen yet.";
std::string g_logged_info;

void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("[ERDLSS] " + message).c_str());
}

erdlss::RtSettings g_rt_settings;
erdlss::RtAsSchedule g_rt_as_schedule;
erdlss::RtRayGenRoute g_rt_raygen_route;
// Private scratch arena & per-worker in-place BLAS refit grouping.
// Ini RtBlasBatchMode (0 native, 1 scratch, 2 group, 3 groupbarriers), RtBlasGroupCap (default 8).
erdlss::RtBlasBatch g_rt_blas_batch(g_rt_settings.rt_plus_enabled);
erdlss::RtTimer g_rt_timer;
erdlss::RtDebugDisplay g_rt_debug_display;
erdlss::RtExtraPass g_rt_extra_pass;
erdlss::RtTlasAdd g_rt_tlas_add;
erdlss::RtPropBlas g_rt_prop_blas;
erdlss::RtEnvMap g_rt_envmap;
erdlss::RtHitScene g_rt_hit_scene;
erdlss::RtIndirect g_rt_indirect;
erdlss::RtSun g_rt_sun;
erdlss::RtLocal g_rt_local;
erdlss::DiagCapture g_diag_capture;
std::mutex g_last_light_cam_mutex;
erdlss::LightAccCamera g_last_light_cam;
uint64_t g_last_light_cam_frame = 0;
std::mutex g_rt_envmap_mutex;
std::atomic<bool> g_rt_envmap_failed{false};
std::mutex g_rt_hit_scene_mutex;
std::atomic<bool> g_rt_hit_scene_failed{false};
std::mutex g_rt_indirect_mutex;
std::atomic<bool> g_rt_indirect_failed{false};
std::mutex g_rt_sun_mutex;
std::atomic<bool> g_rt_sun_failed{false};
std::mutex g_rt_local_mutex;
std::atomic<bool> g_rt_local_failed{false};
erdlss::RtRangeHook g_rt_range_hook;
erdlss::RtLodHook g_rt_lod_hook;
erdlss::ErCpuOpt g_er_cpu_opt;
erdlss::RtCategoryMap g_rt_cat_map;

erdlss::RtPropDump g_rt_prop_dump;

// ER's most recently built TOP_LEVEL acceleration structure VA paired with its build frame and monotonic build
// sequence. Invalidated on buffer destruction.
// - Tolerates ER's 1-frame pipelining where BuildAS(frame N+1) runs before OnPresent(N) increments g_frame and
//   GXLightDeferredAO(frame N+1) runs after OnPresent(N) (zero flicker!).
// - Immediately stops on Frame 1 of any warp / loading screen where BuildAS stops running (zero stale-TLAS TDR!).
std::mutex g_rt_er_tlas_mutex;
uint64_t g_rt_last_er_tlas_va = 0;
uint64_t g_rt_last_er_tlas_frame = 0;
uint64_t g_rt_last_er_tlas_seq = 0;
std::atomic<bool> g_rt_has_er_tlas{false};

erdlss::RtDebugHooks g_rt_debug_hooks;
std::atomic<erdlss::RtDebugView> g_rt_debug_view{erdlss::RtDebugView::kOff};
// Active composite radial fade end (fadeStart + fadeWidth from GXRend_CompositeSeparatedShadowMaskBlendPass2 PS b5).

// Modes 2-4 (1 AO and 1 sun shadow ray per pixel at the render size, unless rtsamples says otherwise) replace the
// game's ray generation only while Ray Reconstruction runs, which denoises them; otherwise the game's own shaders run.
bool RrProcessingActive() {
  return g_config.enabled && g_config.ray_reconstruction && !g_upscale_at_composite && !g_recreate.load() &&
         g_rr_active.load() && g_rr_scale.load() == g_config.render_scale &&
         g_frame.load() <= g_rr_last_frame.load() + 1;
}
int RawMode() { return g_rt_settings.ForRendering().RawMode(RrProcessingActive()); }

void SetRtPlusEnabled(bool enabled) {
  if (g_rt_settings.rt_plus_enabled.exchange(enabled) == enabled) return;
  // Keep the user's preset and DLSS feature. Discard temporal data from the other lighting setup.
  g_reset = true;
  g_rt_as_schedule.Reset();
  if (g_rt_timer.Enabled()) g_rt_timer.ResetStats();
  if (enabled) g_rt_indirect.RequestClearCaches();
}

void SetDlssEnabled(bool enabled) {
  g_rr_active = false;
  if (enabled) g_dlss_auto_disabled = false;
  g_config.enabled = enabled;
  g_reset = true;
}

void SetRayReconstruction(bool enabled) {
  g_rr_active = false;
  g_config.ray_reconstruction = enabled;
  g_recreate = true;
}

void SetObjectBlur(bool enabled) {
  if (enabled) g_track_resource_states = true;
  g_config.object_blur = enabled;
}

void SetFrameGeneration(int mode) {
  g_config.frame_generation = mode < 0 ? -1 : mode < 2 ? 0 : std::min(mode, 6);
  if (g_config.frame_generation != 0) g_track_resource_states = true;
  g_fg.SetMode(g_config.frame_generation);
}

// --- Configuration -----------------------------------------------------------------------------------------

void LoadConfig() {
  erdlss::LoadAddonConfig(g_ini_path, g_config, g_rt_settings, g_rt_blas_batch, g_rt_prop_blas, g_rr_preset,
                          g_npc_stage, g_track_resource_states);
}

void SaveConfig() {
  erdlss::SaveAddonConfig(g_ini_path, g_config, g_rt_settings, g_rt_blas_batch, g_rr_preset.load());
}

std::atomic<int> g_jitter_source{1};  // remote "jittersrc scene|counter"
std::mutex g_jitter_stats_mutex;
uint64_t g_jitter_matches[12] = {};   // (counter offset next/current/previous, flip x, flip y) that matched
uint64_t g_jitter_mismatches = 0, g_jitter_unread = 0;
std::vector<std::string> g_jitter_samples;  // the first mismatches
std::mutex g_particle_slots_mutex;
std::unordered_map<uint64_t, ParticleSlots> g_particle_slots;  // by pipeline
std::atomic<bool> g_particle_sizes{true};
std::atomic<uint64_t> g_particle_size_fixes{0};
std::atomic<uint32_t> g_particle_size_lines{0};

// The screen copy's rectangle of particle effects after the TAA (development switch: remote "prect on|off").
std::atomic<bool> g_screen_rect_fix{true};
Predicates g_predicates;
std::atomic<uint64_t> g_dual_lists{0}, g_dual_after{0}, g_dual_draws{0};
// Lists that landed on the side their (single) correction did not expect: uncorrected after the TAA, or corrected
// before it. The first time a kind changes sides it is one of these; after that it is decided at submission.
std::atomic<uint64_t> g_unhandled_after{0}, g_unhandled_before{0};
std::atomic<bool> g_dual_enabled{true};  // development (remote "dual on|off"): off = the majority rule alone
// Which lists are decided at submission besides the kinds seen on both sides (remote "dualrule 0-3"): 1 adds the
// kinds not seen yet, 2 also the kinds seen only after the TAA, 3 also the particle lists seen only before it. Before,
// a kind's first frames on a side it had not been seen on drew uncorrected after the TAA or corrected before it: its
// particle effect at the wrong size and place for a frame or two (the Nexus report of particles that move the wrong
// way and snap back; 622 such lists in the first 11 minutes of a session on 2026-10-23).
std::atomic<int> g_dual_rule{3};
std::unordered_map<uint64_t, Surprise> g_surprises;
uint32_t g_surprise_lines = 0;  // log lines written so far (capped)
erdlss::AoUpscale g_ao_upscale;
bool g_ao_upscale_failed = false;
std::atomic<uint64_t> g_ao_upscales{0};
std::atomic<uint64_t> g_rt_edits{0};
std::atomic<uint64_t> g_rt_denoise{0};    // denoiser dispatches seen
std::atomic<uint64_t> g_rt_edit_fail[7];  // where the denoiser edit stopped (EditBoundConstants `step`)
std::mutex g_upload_mutex;
std::vector<UploadBuffer> g_upload_buffers;
std::atomic<color_space> g_output_space{color_space::unknown};
thread_local std::vector<PendingEdit>* t_defer = nullptr;

// --- Core binding, state restoration, and resource helpers -------------------------------------------------

resource BoundResource(command_list* cmd_list, shader_stage stage, uint32_t reg) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0) return {0};
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, stage,
                         RegisterKind::kShaderResource, reg, 0, &heap, &offset))
    return {0};
  const resource_view view = descriptors->View(heap, offset);
  return view == 0 ? resource{0} : dev->get_resource_from_view(view);
}

// NGX records its own descriptor heaps, compute root signature and pipeline state into the game's command
// list. Put the game's back: descriptor heaps and compute root signature directly (ReShade still believes the
// game's are bound), then every descriptor table the game has set and its current pipeline.
void RestoreState(command_list* cmd_list, const CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (state == nullptr) return;

  if (state->descriptor_heap_count > 0) {
    native->SetDescriptorHeaps(state->descriptor_heap_count, state->descriptor_heaps);
  } else {
    ID3D12DescriptorHeap* heaps[2] = {};  // CBV/SRV/UAV, sampler
    auto scan_tables = [&](const descriptor_table* tables, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i) {
        if (tables[i] == 0) continue;
        descriptor_heap heap = {0};
        dev->get_descriptor_heap_offset(tables[i], 0, 0, &heap, nullptr);
        auto* const h = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
        if (h == nullptr) continue;
        const int slot = h->GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0;
        if (heaps[slot] == nullptr) heaps[slot] = h;
      }
    };
    scan_tables(state->gfx_tables, state->gfx_table_count);
    scan_tables(state->cmp_tables, state->cmp_table_count);
    ID3D12DescriptorHeap* bound[2];
    UINT count = 0;
    for (ID3D12DescriptorHeap* h : heaps)
      if (h != nullptr) bound[count++] = h;
    if (count != 0) native->SetDescriptorHeaps(count, bound);
  }

  if (state->gfx_layout != 0) {
    native->SetGraphicsRootSignature(reinterpret_cast<ID3D12RootSignature*>(state->gfx_layout.handle));
    for (uint32_t i = 0; i < state->gfx_table_count; ++i)
      if (state->gfx_tables[i] != 0) native->SetGraphicsRootDescriptorTable(i, {state->gfx_tables[i].handle});
  }
  if (state->cmp_layout != 0) {
    native->SetComputeRootSignature(reinterpret_cast<ID3D12RootSignature*>(state->cmp_layout.handle));
    for (uint32_t i = 0; i < state->cmp_table_count; ++i)
      if (state->cmp_tables[i] != 0) native->SetComputeRootDescriptorTable(i, {state->cmp_tables[i].handle});
  }
  if (data.current != 0) native->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(data.current.handle));
}

std::string PipelineName(uint64_t pipeline) {
  std::shared_lock lock(g_name_mutex);
  const auto it = g_pipeline_names.find(pipeline);
  return it == g_pipeline_names.end() ? std::string() : it->second;
}

// The buffer range behind the constant buffer bound to `reg` of `stage`. `at` tells where it stopped: 1 no tracking,
// 2 no bound tables, 3 register not found in the bound tables, 4 no buffer behind the descriptor.
bool BoundConstantRange(command_list* cmd_list, shader_stage stage, uint32_t reg, buffer_range* range, int& at) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  at = 1;
  if (state == nullptr || descriptors == nullptr) return false;
  const bool is_compute = (stage == shader_stage::compute);
  const pipeline_layout layout = is_compute ? state->cmp_layout : state->gfx_layout;
  const descriptor_table* const tables = is_compute ? state->cmp_tables : state->gfx_tables;
  const uint32_t table_count = is_compute ? state->cmp_table_count : state->gfx_table_count;
  at = 2;
  if (layout == 0 || table_count == 0) return false;
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  at = 3;
  if (!descriptors->Find(dev, layout, tables, table_count, stage, RegisterKind::kConstantBuffer, reg, 0, &heap, &slot))
    return false;
  *range = descriptors->Buffer(heap, slot);
  at = 4;
  return range->buffer != 0;
}

bool IsShare(float v) { return v > 0.2f && v < 0.999f; }

// Reads the constant buffer bound to `reg` of `stage` (its first 4 KB at most).
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, std::vector<float>* values) {
  buffer_range range = {};
  int at = 0;
  if (!BoundConstantRange(cmd_list, stage, reg, &range, at)) return false;
  const uint64_t size = (std::min<uint64_t>)(range.size, 4096) & ~uint64_t{3};
  if (size < 8) return false;
  device* const dev = cmd_list->get_device();
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset, size, map_access::read_only, &mapped)) return false;
  values->resize(static_cast<size_t>(size / 4));
  std::memcpy(values->data(), mapped, static_cast<size_t>(size));
  dev->unmap_buffer_region(range.buffer);
  return true;
}

// Puts back the compute root signature and descriptor tables the game had bound, after an add-on compute pass.
void RestoreCompute(command_list* cmd_list) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (state == nullptr || state->cmp_layout == 0) return;
  native->SetComputeRootSignature(reinterpret_cast<ID3D12RootSignature*>(state->cmp_layout.handle));
  for (uint32_t i = 0; i < state->cmp_table_count; ++i)
    if (state->cmp_tables[i] != 0) native->SetComputeRootDescriptorTable(i, {state->cmp_tables[i].handle});
}

// Puts the TAA draw's state back after the wind resolve or merge bound their own.
void RestoreTaaState(command_list* cmd_list, const CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  RestoreState(cmd_list, data);
  D3D12_CPU_DESCRIPTOR_HANDLE rtvs[erdlss::CmdState::kMaxRtvs];
  for (uint32_t i = 0; i < state->rt_count; ++i) rtvs[i] = {static_cast<SIZE_T>(state->render_targets[i].handle)};
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  native->OMSetRenderTargets(state->rt_count, state->rt_count > 0 ? rtvs : nullptr, FALSE,
                             state->depth_stencil != 0 ? &dsv : nullptr);
  if (state->viewport_count > 0) {
    D3D12_VIEWPORT vps[erdlss::CmdState::kMaxViewports];
    for (uint32_t i = 0; i < state->viewport_count; ++i) {
      const viewport& v = state->viewports[i];
      vps[i] = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
    }
    native->RSSetViewports(state->viewport_count, vps);
  }
  if (state->scissor_count > 0) {
    D3D12_RECT scs[erdlss::CmdState::kMaxViewports];
    for (uint32_t i = 0; i < state->scissor_count; ++i) {
      const rect& r = state->scissor_rects[i];
      scs[i] = {r.left, r.top, r.right, r.bottom};
    }
    native->RSSetScissorRects(state->scissor_count, scs);
  }
  if (state->primitive_topology != primitive_topology::undefined) {
    const dynamic_state topology_state = dynamic_state::primitive_topology;
    const auto topology = static_cast<uint32_t>(state->primitive_topology);
    cmd_list->bind_pipeline_states(1, &topology_state, &topology);
  }
}

// Reads `size` bytes at `offset` of the constant buffer bound to `reg` of `stage` (constant buffers live in upload
// memory the CPU can read).
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, void* out,
                        uint32_t size, uint64_t* out_range_size) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const bool is_compute = (stage == shader_stage::compute);
  const pipeline_layout layout = is_compute ? state->cmp_layout : state->gfx_layout;
  const descriptor_table* const tables = is_compute ? state->cmp_tables : state->gfx_tables;
  const uint32_t table_count = is_compute ? state->cmp_table_count : state->gfx_table_count;
  if (layout == 0 || table_count == 0) return false;
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  if (!descriptors->Find(dev, layout, tables, table_count, stage, RegisterKind::kConstantBuffer, reg, 0, &heap, &slot))
    return false;
  const buffer_range range = descriptors->Buffer(heap, slot);
  if (out_range_size != nullptr) *out_range_size = range.size;
  if (range.buffer == 0 || range.size < offset + size) return false;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset + offset, size, map_access::read_only, &mapped)) return false;
  std::memcpy(out, mapped, size);
  dev->unmap_buffer_region(range.buffer);
  return true;
}

void ClearTrackedBuffers() {
  std::lock_guard ulock(g_upload_mutex);
  g_upload_buffers.clear();
}

bool ResolveUpload(resource* buffer, uint64_t* offset, uint64_t size) {
  if (!*offset || !size) return false;
  std::lock_guard lock(g_upload_mutex);
  for (const UploadBuffer& b : g_upload_buffers)
    if (size <= b.size && *offset >= b.address && *offset - b.address <= b.size - size) {
      *buffer = b.buffer;
      *offset -= b.address;
      return true;
    }
  return false;
}

const char* ColorSpaceName(color_space cs) {
  switch (cs) {
    case color_space::srgb_nonlinear: return "SDR (sRGB)";
    case color_space::extended_srgb_linear: return "scRGB (linear HDR)";
    case color_space::hdr10_st2084: return "HDR10 (PQ)";
    case color_space::hdr10_hlg: return "HDR (HLG)";
    default: return "unknown";
  }
}

// Logs the game's output whenever it changes, e.g. when HDR is switched in the game's options.
void LogOutputMode(swapchain* sc) {
  static format last_format = format::unknown;
  static color_space last_space = color_space::unknown;
  const resource back_buffer = sc->get_current_back_buffer();
  if (back_buffer == 0) return;
  const format fmt = sc->get_device()->get_resource_desc(back_buffer).texture.format;
  const color_space space = sc->get_color_space();
  g_output_space = space;
  if (fmt == last_format && space == last_space) return;
  last_format = fmt;
  last_space = space;
  Log(reshade::log::level::info, std::string("Game output: ") + Describe(sc->get_device(), back_buffer) + ", " +
                                     ColorSpaceName(space) + ".");
}

// With DRED on, describes the first device removal in the log and in shots/dred.txt.
void CheckDeviceRemoved() {
  static std::atomic<bool> reported{false};
  if (!g_config.dred || g_device == nullptr || reported.load()) return;
  const std::string report = erdlss::DredReport(reinterpret_cast<ID3D12Device*>(g_device->get_native()));
  if (report.empty() || reported.exchange(true)) return;
  Log(reshade::log::level::error, "DRED report:\n" + report);
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / L"dred.txt", std::ios::app) << "== frame " << g_frame.load() << "\n" << report;
}

void DrawRtDebugView(command_queue* queue, swapchain* sc, uint64_t frame) {
  if (!RtPlusEnabled() || queue == nullptr || !IsTrackedD3D12Device(queue->get_device())) return;
  const int ao_dbg = g_rt_settings.rt_ao.load(std::memory_order_relaxed)
                         ? g_rt_settings.rt_ao_debug_mode.load(std::memory_order_relaxed)
                         : 0;
  const int refl_dbg = g_rt_settings.rt_refl.load(std::memory_order_relaxed)
                           ? g_rt_settings.rt_refl_debug_mode.load(std::memory_order_relaxed)
                           : 0;
  const int sun_dbg = (g_rt_settings.rt_sun.load(std::memory_order_relaxed) &&
                       g_rt_settings.rt_sun_vis_mode.load(std::memory_order_relaxed) > 0)
                          ? g_rt_settings.rt_sun_debug_mode.load(std::memory_order_relaxed)
                          : 0;
  const int local_dbg = g_rt_settings.rt_local.load(std::memory_order_relaxed)
                            ? g_rt_settings.rt_local_debug_mode.load(std::memory_order_relaxed)
                            : 0;
  float scene_exp = 12.0f;
  {
    std::lock_guard slock(g_scene_mutex);
    if (std::isfinite(g_scene.exposure) && g_scene.exposure > 0.5f && g_scene.exposure < 256.0f) {
      scene_exp = g_scene.exposure;
    }
  }
  g_rt_debug_hooks.DrawDebugView(
      queue, sc, frame, g_rt_debug_view.load(std::memory_order_relaxed), g_rt_debug_display, g_rt_raygen_route,
      g_rt_extra_pass, g_rt_indirect, ao_dbg, refl_dbg, g_rt_sun, sun_dbg, g_rt_local, local_dbg, scene_exp,
      [](const std::string& msg) { Log(reshade::log::level::error, msg); });
}


// --- ReShade event callbacks ------------------------------------------------------------------------------

// Remembers the states the game leaves the watched textures in.
void OnNativeResourceBarriers(uint32_t count, const D3D12_RESOURCE_BARRIER* barriers) {
  if (!g_track_resource_states.load(std::memory_order_relaxed) || barriers == nullptr) return;
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kBarrier);
  for (uint32_t i = 0; i < count; ++i) {
    const D3D12_RESOURCE_BARRIER& b = barriers[i];
    if (b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || b.Transition.pResource == nullptr ||
        (b.Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) != 0)
      continue;
    const uint64_t handle = reinterpret_cast<uint64_t>(b.Transition.pResource);
    for (Watched& w : g_watched) {
      if (w.res.load(std::memory_order_relaxed) == handle) {
        std::lock_guard lock(g_resource_cache_mutex);
        if (w.res.load(std::memory_order_relaxed) == handle)
          w.usage.store(static_cast<uint32_t>(erdlss::FromD3d12ResourceState(b.Transition.StateAfter)),
                        std::memory_order_relaxed);
      }
    }
  }
}

void OnInitDevice(device* dev) {
  if (dev->get_api() != device_api::d3d12 || g_device != nullptr) return;
  g_device = dev;
  auto* const native = reinterpret_cast<ID3D12Device*>(dev->get_native());
  erdlss::GlobalCmdState().Init(native, &OnNativeResourceBarriers);
  auto local_rs_query = [dev](ID3D12RootSignature* rs, std::vector<erdlss::rt_pipeline::LocalRootParam>* out) -> bool {
    if (dev == nullptr || rs == nullptr || out == nullptr) return false;
    auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
    if (descriptors == nullptr) return false;
    const auto params = descriptors->Params(pipeline_layout{reinterpret_cast<uint64_t>(rs)});
    if (params.empty()) return false;
    out->clear();
    out->reserve(params.size());
    for (const auto& p : params) {
      erdlss::rt_pipeline::LocalRootParam dst;
      if (p.type == pipeline_layout_param_type::descriptor_table ||
          p.type == pipeline_layout_param_type::descriptor_table_with_flags) {
        dst.type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        for (const auto& r : p.ranges) {
          erdlss::rt_pipeline::LocalRootRange dr;
          switch (r.type) {
            case descriptor_type::constant_buffer: dr.type = D3D12_DESCRIPTOR_RANGE_TYPE_CBV; break;
            case descriptor_type::unordered_access_view:
            case descriptor_type::buffer_unordered_access_view: dr.type = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; break;
            case descriptor_type::sampler: dr.type = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER; break;
            default: dr.type = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; break;
          }
          dr.num_descriptors = r.count;
          dr.base_register = r.dx_register_index;
          dr.register_space = r.dx_register_space;
          dr.offset_in_table = r.binding;
          dst.ranges.push_back(dr);
        }
      } else if (p.type == pipeline_layout_param_type::push_constants && !p.ranges.empty()) {
        dst.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        dst.shader_register = p.ranges[0].dx_register_index;
        dst.register_space = p.ranges[0].dx_register_space;
        dst.num_32bit_values = p.ranges[0].count;
      } else if (p.type == pipeline_layout_param_type::push_descriptors && !p.ranges.empty()) {
        const auto rt = p.ranges[0].type;
        dst.type = rt == descriptor_type::constant_buffer
                       ? D3D12_ROOT_PARAMETER_TYPE_CBV
                       : (rt == descriptor_type::unordered_access_view ||
                          rt == descriptor_type::buffer_unordered_access_view)
                             ? D3D12_ROOT_PARAMETER_TYPE_UAV
                             : D3D12_ROOT_PARAMETER_TYPE_SRV;
        dst.shader_register = p.ranges[0].dx_register_index;
        dst.register_space = p.ranges[0].dx_register_space;
      } else {
        return false;
      }
      out->push_back(std::move(dst));
    }
    return true;
  };
  if (!erdlss::rt_pipeline::InstallHook(native, std::move(local_rs_query)))
    Log(reshade::log::level::warning, "Could not hook CreateStateObject; the shadow ray generation shaders are off.");
  const auto* const game = reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  if (!erdlss::RtTlasAdd::InstallAllocationHook(erdlss::RtTlasAdd::FindAllocationTarget(game)))
    Log(reshade::log::level::warning, "TLAS allocation hook unavailable. ER controls buffer capacity.");
  if (!g_rt_range_hook.Install(&g_rt_settings))
    Log(reshade::log::level::warning, "RT range hook unavailable: " + g_rt_range_hook.status());
  else
    Log(reshade::log::level::info, "RT range hook: " + g_rt_range_hook.status());
  if (!g_rt_lod_hook.Install(&g_rt_settings, nullptr, &g_rt_hit_scene))
    Log(reshade::log::level::warning, "RT LOD debug hooks unavailable: " + g_rt_lod_hook.status());
  else
    Log(reshade::log::level::info, "RT LOD debug hooks: " + g_rt_lod_hook.status());
  if (!g_er_cpu_opt.Install(g_config.optimize_job_list))
    Log(reshade::log::level::warning, "Engine CPU optimization unavailable: " + g_er_cpu_opt.status());
  else
    Log(reshade::log::level::info, "Engine CPU optimization: " + g_er_cpu_opt.status());
  g_rt_blas_batch.SetRequireKnownAnimPso(true);
  if (g_rt_blas_batch.Init(native))
    Log(reshade::log::level::info, "RT BLAS batcher: " + g_rt_blas_batch.Status() + ".");
  else
    Log(reshade::log::level::warning, "RT BLAS batcher unavailable (" + g_rt_blas_batch.Status() + ").");
  if (g_rt_timer.Init(native)) g_rt_blas_batch.SetTimer(&g_rt_timer);
  StartFrameGeneration(native);
  g_nvidia_start_ms = GetTickCount64();
  g_nvidia_thread = std::thread(StartNvidia, native);
}

void OnDestroyDevice(device* dev) {
  if (dev != g_device) return;
  g_rr_active = false;
  // A start that never finished keeps its thread (and NGX) to itself.
  const bool nvidia = g_nvidia_ready.load();
  if (g_nvidia_thread.joinable()) {
    if (nvidia) {
      g_nvidia_thread.join();
    } else {
      Log(reshade::log::level::warning, "NGX and NVAPI never finished starting.");
      g_nvidia_thread.detach();
    }
  }
  {
    std::lock_guard lock(g_dlss_mutex);
    RetireOutput();
  }
  std::vector<Retired> retired_copy;
  resource exp_upload = {0}, exp_res = {0};
  {
    std::lock_guard lock(g_dlss_mutex);
    retired_copy.swap(g_retired);
    exp_upload = g_exposure_upload;
    exp_res = g_exposure;
    g_exposure = g_exposure_upload = {0};
    g_exposure_mapped = nullptr;
  }
  for (const Retired& r : retired_copy) dev->destroy_resource(r.res);
  if (exp_upload != 0) {
    dev->unmap_buffer_region(exp_upload);
    dev->destroy_resource(exp_upload);
  }
  if (exp_res != 0) dev->destroy_resource(exp_res);
  g_rt_blas_batch.SetTimer(nullptr);
  g_rt_timer.Shutdown();
  g_rt_extra_pass.Shutdown();
  erdlss::RtTlasAdd::RemoveAllocationHook();
  g_rt_tlas_add.Shutdown();
  g_rt_prop_blas.Shutdown();
  g_rt_envmap.Shutdown();
  {
    std::lock_guard env_lock(g_rt_envmap_mutex);
    g_rt_envmap_failed = false;
  }
  g_rt_hit_scene.Shutdown();
  {
    std::lock_guard hs_lock(g_rt_hit_scene_mutex);
    g_rt_hit_scene_failed = false;
  }
  g_rt_indirect.Shutdown();
  {
    std::lock_guard ind_lock(g_rt_indirect_mutex);
    g_rt_indirect_failed = false;
  }
  g_rt_sun.Shutdown();
  {
    std::lock_guard sun_lock(g_rt_sun_mutex);
    g_rt_sun_failed = false;
  }
  g_rt_local.Shutdown();
  {
    std::lock_guard local_lock(g_rt_local_mutex);
    g_rt_local_failed = false;
  }
  g_diag_capture.Shutdown();
  g_rt_lod_hook.Remove();
  g_er_cpu_opt.Remove();
  g_rt_range_hook.Remove();
  g_rt_cat_map.Shutdown();
  SetLastErTlas(0, 0);
  erdlss::rt_pipeline::Shutdown();
  g_rt_debug_display.Shutdown();
  g_rt_debug_hooks.Shutdown(dev);
  g_rt_blas_batch.Shutdown();
  erdlss::GlobalCmdState().Shutdown();
  g_rt_as_schedule.Reset();
  g_rt_raygen_route.Shutdown(dev);
  ClearTrackedBuffers();
  DestroyMask(dev);
  if (g_mask_pipeline != 0) dev->destroy_pipeline(g_mask_pipeline);
  if (g_mask_layout != 0) dev->destroy_pipeline_layout(g_mask_layout);
  g_mask_pipeline = {0};
  g_mask_layout = {0};
  {
    std::lock_guard wind_lock(g_wind_mutex);
    g_wind_ready = false;
    g_port_ready = false;
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
  }
  g_wind.Shutdown();
  g_wind_port.Shutdown();
  g_skin.Shutdown();
  g_pre.Shutdown();
  g_object_blur.Shutdown();
  {
    std::lock_guard ssr_lock(g_ssr_mutex);
    g_ssr_chain = false;
  }
  g_water_ssr.Shutdown();
  if (nvidia) g_dlss.Shutdown();
  g_fg.Shutdown();  // after DLSS: Streamline's shutdown ends NGX
  g_device = nullptr;
}

// Material textures use anisotropic or wrapping samplers with a mip chain; post-processing, UI and shadow
// lookups use clamped or comparison samplers, which keep the game's bias.
bool OnCreateSampler(device*, sampler_desc& desc) {
  if (g_applied_mip_bias == 0.0f || desc.max_lod <= 0.0f) return false;
  const auto filter = static_cast<uint32_t>(desc.filter);
  if ((filter & 0x80) != 0) return false;  // comparison filter
  const bool anisotropic = desc.filter == filter_mode::anisotropic ||
                           desc.filter == filter_mode::min_mag_anisotropic_mip_point;
  const bool wraps = desc.address_u == texture_address_mode::wrap || desc.address_v == texture_address_mode::wrap;
  if (!anisotropic && !wraps) return false;
  desc.mip_lod_bias += g_applied_mip_bias;
  ++g_biased_samplers;
  return true;
}

bool IsTrackedD3D12Device(device* dev) {
  return dev != nullptr && dev == g_device && dev->get_api() == device_api::d3d12;
}

static void AttachNativeList(command_list* cmd_list, ID3D12GraphicsCommandList* native) {
  if (!native) return;
  auto* state = erdlss::GlobalCmdState().Find(native);
  if (!state) state = erdlss::GlobalCmdState().AttachCommandList(native);
  if (!state || !g_rt_blas_batch.Ready()) return;
  const auto type = native->GetType();
  if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return;
  // ReShade 6.9 changed both DXR event payloads. Use the original D3D12 descriptors
  // in the existing native hooks, with the ReShade owner of this exact recording list.
  state->dxr = {cmd_list, OnBuildAccelerationStructure, OnDispatchRays};
  if (!g_rt_blas_batch.InstallCommandListHook(native)) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true))
      Log(reshade::log::level::warning, "RT BLAS batcher could not install command-list hooks; leaving native path active.");
  }
}

void OnInitCommandQueue(command_queue* queue) {
  if (queue != nullptr && IsTrackedD3D12Device(queue->get_device()) && g_rt_blas_batch.Ready())
    g_rt_blas_batch.InstallQueueHook(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()));
}

void OnDestroyCommandQueue(command_queue* queue) {
  if (queue != nullptr && IsTrackedD3D12Device(queue->get_device()))
    g_rt_blas_batch.OnQueueDestroyed(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()));
}

void OnInitCommandList(command_list* cmd_list) {
  cmd_list->create_private_data<CmdData>();
  if (cmd_list != nullptr && IsTrackedD3D12Device(cmd_list->get_device())) {
    auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
    AttachNativeList(cmd_list, native);
  }
}

void OnDestroyCommandList(command_list* cmd_list) {
  if (auto* data = cmd_list->get_private_data<CmdData>())
    data->prop_cache.Cleanup(g_rt_prop_blas, /*flush_draws=*/false, g_rt_timer.Enabled());
  if (cmd_list != nullptr && IsTrackedD3D12Device(cmd_list->get_device())) {
    auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
    g_rt_blas_batch.OnCommandListDestroyed(native);
    erdlss::GlobalCmdState().DetachCommandList(native);
  }
  cmd_list->destroy_private_data<CmdData>();
}

void OnResetCommandList(command_list* cmd_list) {
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (IsTrackedD3D12Device(cmd_list->get_device())) {
    // When native Reset is already hooked, HookReset handles OnCommandListReset before Reset and preserves any
    // initial PSO passed to Reset(alloc, pso); calling OnCommandListReset again here would clear that PSO.
    const bool already_hooked = g_rt_blas_batch.IsRegisteredCommandList(native);
    AttachNativeList(cmd_list, native);
    if (!already_hooked && g_rt_blas_batch.Ready()) g_rt_blas_batch.OnCommandListReset(native);
  }
  if (auto* data = cmd_list->get_private_data<CmdData>()) {
    data->prop_cache.Cleanup(g_rt_prop_blas, /*flush_draws=*/false, g_rt_timer.Enabled());
    erdlss::RtPropCmdCache keep = std::move(data->prop_cache);
    *data = CmdData();
    keep.ResetPreserveCapacity();
    data->prop_cache = std::move(keep);
  }
  if (g_profiler.armed()) g_profiler.ListStart(native);
}

void OnCloseCommandList(command_list* cmd_list) {
  if (auto* data = cmd_list->get_private_data<CmdData>())
    data->prop_cache.Cleanup(g_rt_prop_blas, /*flush_draws=*/true, g_rt_timer.Enabled());
  if (erdlss::GlobalCpuProfiler().Enabled()) erdlss::GlobalCpuProfiler().FlushCurrentThread();
  if (!g_profiler.armed()) return;
  auto* const data = cmd_list->get_private_data<CmdData>();
  g_profiler.ListEnd(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()), g_frame.load(),
                     data != nullptr ? data->prof_draws : 0);
}

// Lazily refreshes cached RT/DSV dimensions on CmdData when native OMSetRenderTargets changed targets.
void SyncRtMeta(command_list* cmd_list, CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || !state->rt_dirty) return;
  state->rt_dirty = false;
  data.prof_dirty = true;
  data.bound_rt_count = state->rt_count;
  device* const dev = cmd_list->get_device();
  data.bound_dsv_res =
      (state->depth_stencil != 0 && dev != nullptr) ? dev->get_resource_from_view(state->depth_stencil).handle : 0;
  data.bound_rt0_width = 0;
  data.bound_rt0_height = 0;
  if (state->rt_count == 5 && state->render_targets[0] != 0 && dev != nullptr) {
    const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
    if (rt0 != 0) {
      const D3D12_RESOURCE_DESC d = reinterpret_cast<ID3D12Resource*>(rt0.handle)->GetDesc();
      data.bound_rt0_width = static_cast<uint32_t>(d.Width);
      data.bound_rt0_height = d.Height;
    }
  }
}

// GPU profiler: the label of a segment: its first shader and, for draws, its render targets and depth.
std::string ProfileLabel(command_list* cmd_list, const CmdData& data, int kind) {
  if (kind == 3) return "DispatchRays";
  if (kind == 4) return "AccelerationStructureBuild";
  std::string name;
  {
    std::shared_lock lock(g_material_mutex);
    const auto it = g_material_vs.find(data.current.handle);
    if (it != g_material_vs.end()) name = it->second.name;
  }
  if (name.empty()) name = PipelineName(data.current.handle);
  if (name.empty()) name = "?";
  if (kind == 2) return "CS " + name;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  char targets[128] = "no targets";
  if (state != nullptr) {
    uint32_t w = 0, h = 0, f = 0, dw = 0, dh = 0;
    if (state->rt_count > 0 && state->render_targets[0] != 0) {
      const resource r = dev->get_resource_from_view(state->render_targets[0]);
      if (r != 0) {
        const resource_desc d = dev->get_resource_desc(r);
        w = d.texture.width;
        h = d.texture.height;
        f = static_cast<uint32_t>(d.texture.format);
      }
    }
    if (state->depth_stencil != 0) {
      const resource r = dev->get_resource_from_view(state->depth_stencil);
      if (r != 0) {
        const resource_desc d = dev->get_resource_desc(r);
        dw = d.texture.width;
        dh = d.texture.height;
      }
    }
    std::snprintf(targets, sizeof(targets), "%urt %ux%u f%u ds %ux%u", state->rt_count, w, h, f, dw, dh);
  }
  return name + " | " + targets;
}

// GPU profiler: a timestamp where the game's work changes target or kind (and at every new compute shader and ray
// dispatch), then the work is counted into the current segment.
void ProfileWork(command_list* cmd_list, CmdData& data, int kind) {
  const uint64_t frame = g_frame.load();
  if (!g_profiler.capturing(frame)) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool fresh = data.prof_dirty || kind != data.prof_kind || kind == 3 || g_profiler.TakeForced(native);
  if (kind == 2 && data.current.handle != data.prof_pipeline) fresh = true;
  if (fresh) {
    g_profiler.Boundary(native, frame, ProfileLabel(cmd_list, data, kind), data.prof_draws);
    data.prof_dirty = false;
    data.prof_kind = kind;
    data.prof_pipeline = data.current.handle;
    data.prof_draws = 0;
  }
  ++data.prof_draws;
}

// GPU profiler: the add-on's own passes (from their markers) as segments of their own; the game's next draw starts
// another.
void ProfileMarker(ID3D12GraphicsCommandList* cmd, const wchar_t* text) {
  const std::wstring_view t(text);
  static const wchar_t* const kPasses[] = {L"ERDLSS stream resolve", L"ERDLSS npc frame end", L"ERDLSS tree frame end",
                                           L"ERDLSS object blur motion", L"ERDLSS camera motion copy",
                                           L"ERDLSS tree wind", L"ERDLSS npc patches", L"ERDLSS DLSS",
                                           L"ERDLSS stretch", L"ERDLSS water reflections", L"ERDLSS <end>"};
  if (std::none_of(std::begin(kPasses), std::end(kPasses), [&](const wchar_t* p) { return t == p; })) return;
  std::string label;
  for (const wchar_t c : t) label.push_back(static_cast<char>(c));  // the markers are ASCII
  if (t == L"ERDLSS <end>")
    g_profiler.ListEnd(cmd, g_frame.load(), 0);
  else
    g_profiler.Boundary(cmd, g_frame.load(), label, UINT32_MAX);
  g_profiler.Force(cmd);
}

void OnInitPipeline(device* dev, pipeline_layout layout, uint32_t count, const pipeline_subobject* subobjects,
                    pipeline p) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kInitPipeline);
  bool material = false;
  for (uint32_t i = 0; i < count; ++i) {
    if (subobjects[i].type != pipeline_subobject_type::vertex_shader) continue;
    const auto* vs = static_cast<const shader_desc*>(subobjects[i].data);
    std::string name = MaterialName(vs);
    if (IsTrackedD3D12Device(dev))
      erdlss::RtDebugHooks::RememberCategoryPipeline(g_rt_cat_map, layout, count, subobjects, p, vs, name);
    if (name.empty()) break;
    material = true;
    if (IsWindMaterial(name) || IsSkinMaterial(name)) RememberWindPipeline(dev, layout, count, subobjects, p, vs, name);
    MaterialVs mv;
    mv.name = std::move(name);
    mv.layout = layout;
    mv.reads_time = Contains(vs, "FC_GlobalTime");
    mv.reads_forces = Contains(vs, "g_forceParam");
    uint32_t uv_slot = UINT32_MAX, uv_offset = 0, weight_slot = UINT32_MAX, weight_offset = 0;
    bool uv_pair = false;
    for (uint32_t j = 0; j < count; ++j) {
      const pipeline_subobject& sub = subobjects[j];
      if (sub.count == 0 || sub.data == nullptr) continue;
      if (sub.type == pipeline_subobject_type::input_layout) {
        const auto* elems = static_cast<const input_element*>(sub.data);
        for (uint32_t k = 0; k < sub.count; ++k) {
          if (elems[k].semantic != nullptr && elems[k].semantic_index == 0 &&
              std::strcmp(elems[k].semantic, "POSITION") == 0) {
            mv.pos_slot = static_cast<uint8_t>(elems[k].buffer_binding);
            mv.pos_offset = static_cast<uint16_t>(elems[k].offset);
            mv.pos_format = static_cast<uint32_t>(elems[k].format);
          } else if (elems[k].semantic && std::strcmp(elems[k].semantic, "TEXCOORD") == 0) {
            const auto fmt = static_cast<uint32_t>(elems[k].format);
            if (elems[k].semantic_index == 0 && (fmt == DXGI_FORMAT_R16G16_SINT || fmt == DXGI_FORMAT_R16G16B16A16_SINT)) {
              uv_slot = elems[k].buffer_binding;
              uv_offset = elems[k].offset;
              uv_pair = fmt == DXGI_FORMAT_R16G16B16A16_SINT;
            } else if (elems[k].semantic_index == 1 && fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
              weight_slot = elems[k].buffer_binding;
              weight_offset = elems[k].offset;
            }
          }
        }
      } else if (sub.type == pipeline_subobject_type::depth_stencil_state) {
        const auto* ds = static_cast<const depth_stencil_desc*>(sub.data);
        mv.writes_depth = ds->depth_enable && ds->depth_write_mask;
      } else if (sub.type == pipeline_subobject_type::pixel_shader) {
        const auto* ps = static_cast<const shader_desc*>(sub.data);
        mv.has_dither_fade = Contains(ps, "FC_DitherEnable");
        mv.prop_shader = PropShader(ps);
      }
    }
    if (uv_slot == mv.pos_slot && uv_offset >= mv.pos_offset + 12u && uv_offset < UINT16_MAX &&
        uv_pair == (mv.prop_shader == erdlss::RtPropShader::kMb4Ch2MaskAN) &&
        (!erdlss::RtVertexWeights(mv.prop_shader) || (weight_slot == uv_slot && weight_offset == uv_offset + 4u)))
      mv.prop_uv_offset = static_cast<uint16_t>(uv_offset - mv.pos_offset);
    const bool rigid_geom =
        mv.writes_depth && mv.pos_slot < 4 && mv.pos_format == DXGI_FORMAT_R32G32B32_FLOAT && !mv.reads_time &&
        !mv.reads_forces;
    mv.prop_eligible_base = rigid_geom && erdlss::RtPropBlas::IsEligibleMaterial(mv.name, false, mv.prop_shader);
    mv.prop_eligible_terrain = rigid_geom && erdlss::RtPropBlas::IsEligibleMaterial(mv.name, true, mv.prop_shader);
    mv.is_tree = IsTreeMaterial(mv.name);
    mv.name_hash = static_cast<uint32_t>(std::hash<std::string>()(mv.name));
    {
      std::unique_lock lock(g_material_mutex);
      g_material_vs[p.handle] = std::move(mv);
    }
    g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
    break;
  }
  if (!material) {
    // The pixel (or compute) shader's name from its debug path (...\<name>.ppo.pdb, .cpo.pdb), for the corrections
    // after the TAA and the pass log.
    for (uint32_t i = 0; i < count; ++i) {
      const bool compute = subobjects[i].type == pipeline_subobject_type::compute_shader;
      if (subobjects[i].type != pipeline_subobject_type::pixel_shader && !compute) continue;
      const auto* ps = static_cast<const shader_desc*>(subobjects[i].data);
      if (ps == nullptr || ps->code == nullptr) break;
      const std::string_view code(static_cast<const char*>(ps->code), ps->code_size);
      const size_t end = code.find(compute ? ".cpo.pdb" : ".ppo.pdb");
      if (end == std::string_view::npos) break;
      const size_t start = code.find_last_of("\\/", end);
      if (start == std::string_view::npos) break;
      std::string shader_name(code.substr(start + 1, end - start - 1));
      ComputeKind ckind = ComputeKind::kOther;
      if (compute) {
        if (shader_name.find("_Animation") != std::string::npos) {
          ckind = (shader_name.find("_Skin") != std::string::npos) ? ComputeKind::kAnimSkin : ComputeKind::kAnimNonSkin;
          if (IsTrackedD3D12Device(dev))
            g_rt_blas_batch.RegisterAnimPso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
        } else if (shader_name == "GXRtPost_DenoiseATrousFilter") {
          ckind = ComputeKind::kDenoiseATrous;
          if (IsTrackedD3D12Device(dev))
            g_rt_blas_batch.RegisterDenoisePso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
        } else if (shader_name == "GXRtPost_VarianceGuidedShadow") {
          ckind = ComputeKind::kDenoiseVariance;
          if (IsTrackedD3D12Device(dev))
            g_rt_blas_batch.RegisterDenoisePso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
        } else if (shader_name.rfind("GXRtPost_", 0) == 0) {
          ckind = ComputeKind::kRtPostOther;
          if (IsTrackedD3D12Device(dev))
            g_rt_blas_batch.RegisterDenoisePso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
        }
        if (ckind != ComputeKind::kOther) {
          std::unique_lock plock(g_pipeline_mutex);
          g_compute_kinds[p.handle] = ckind;
          g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
        }
      }
      std::unique_lock lock(g_name_mutex);
      g_pipeline_names[p.handle] = std::move(shader_name);
      break;
    }
  }
  const Pass pass = Classify(count, subobjects);
  if (pass == Pass::kOther) return;
  std::unique_lock lock(g_pipeline_mutex);
  g_pipelines[p.handle] = pass;
  g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
}

void OnDestroyPipeline(device* dev, pipeline p) {
  if (IsTrackedD3D12Device(dev)) {
    g_rt_blas_batch.UnregisterAnimPso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
    g_rt_blas_batch.UnregisterDenoisePso(reinterpret_cast<ID3D12PipelineState*>(p.handle));
    g_rt_cat_map.UnregisterPipeline(p.handle);
  }
  {
    std::unique_lock lock(g_material_mutex);
    g_material_vs.erase(p.handle);
  }
  {
    std::unique_lock lock(g_name_mutex);
    g_pipeline_names.erase(p.handle);
  }
  {
    std::lock_guard lock(g_wind_mutex);
    if (g_wind_sources.erase(p.handle) != 0) {
      g_wind.RemovePipeline(p.handle);
      g_wind_port.RemovePipeline(p.handle);
    }
  }
  {
    std::unique_lock lock(g_stencil_writers_mutex);
    g_stencil_writers.erase(p.handle);
  }
  std::unique_lock lock(g_pipeline_mutex);
  g_pipelines.erase(p.handle);
  g_compute_kinds.erase(p.handle);
  g_pipeline_meta_gen.fetch_add(1, std::memory_order_acq_rel);
}

void OnBindPipeline(command_list* cmd_list, pipeline_stage stage, pipeline p) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kBindPipeline);
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return;
  if (data->current == p) return;
  data->current = p;

  // Lock-free per-thread direct-mapped cache for {Pass, ComputeKind, wind_flags, stream_rs, tree metadata}; eliminates
  // SRWLOCK bounces across OnBindPipeline, OnDrawIndexed, and StreamWindDraw.
  struct TlsPipeEntry {
    uint64_t handle = 0;
    uint64_t gen = 0;
    Pass pass = Pass::kOther;
    ComputeKind compute_kind = ComputeKind::kOther;
    uint8_t wind_flags = 0;
    bool mat_is_tree = false;
    uint32_t mat_name_hash = 0;
    ID3D12RootSignature* stream_rs = nullptr;
  };
  static constexpr size_t kTlsPipeSlots = 256;
  static thread_local TlsPipeEntry tls_pipes[kTlsPipeSlots];

  const uint64_t h = p.handle;
  const uint64_t gen = g_pipeline_meta_gen.load(std::memory_order_acquire);
  const size_t slot = static_cast<size_t>(((h * 0x9E3779B97F4A7C15ull) >> 56) & (kTlsPipeSlots - 1u));
  TlsPipeEntry& entry = tls_pipes[slot];
  if (entry.handle == h && entry.gen == gen) {
    data->pass = entry.pass;
    if (data->pass == Pass::kBlendUi) data->has_ui = true;
    data->compute_kind =
        (stage & pipeline_stage::compute_shader) != pipeline_stage(0) ? entry.compute_kind : ComputeKind::kOther;
    data->wind_flags = entry.wind_flags;
    data->stream_rs = entry.stream_rs;
    data->mat_is_tree = entry.mat_is_tree;
    data->mat_name_hash = entry.mat_name_hash;
    return;
  }

  Pass pass = Pass::kOther;
  ComputeKind ckind = ComputeKind::kOther;
  {
    std::shared_lock lock(g_pipeline_mutex);
    const auto it = g_pipelines.find(h);
    if (it != g_pipelines.end()) pass = it->second;
    const auto cit = g_compute_kinds.find(h);
    if (cit != g_compute_kinds.end()) ckind = cit->second;
  }
  uint8_t wflags = 0;
  ID3D12RootSignature* stream_rs = nullptr;
  bool mat_is_tree = false;
  uint32_t mat_name_hash = 0;
  if (g_wind_ready.load(std::memory_order_relaxed) && g_wind.IsWindPipeline(h)) {
    wflags |= kWindFlagStream;
    stream_rs = g_wind.root_signature(h);
    if (g_wind.IsSkinPipeline(h)) {
      wflags |= kWindFlagSkin;
    } else {
      std::shared_lock mlock(g_material_mutex);
      const auto mit = g_material_vs.find(h);
      if (mit != g_material_vs.end()) {
        mat_is_tree = mit->second.is_tree;
        mat_name_hash = mit->second.name_hash;
      }
    }
  }
  if (g_port_ready.load(std::memory_order_relaxed)) {
    if (g_wind_port.IsReplaceable(h)) wflags |= kWindFlagPortReplace;
    if (g_wind_port.IsPortPipeline(h)) wflags |= kWindFlagPort;
  }

  entry = {h, gen, pass, ckind, wflags, mat_is_tree, mat_name_hash, stream_rs};
  data->pass = pass;
  if (data->pass == Pass::kBlendUi) data->has_ui = true;
  data->compute_kind = (stage & pipeline_stage::compute_shader) != pipeline_stage(0) ? ckind : ComputeKind::kOther;
  data->wind_flags = wflags;
  data->stream_rs = stream_rs;
  data->mat_is_tree = mat_is_tree;
  data->mat_name_hash = mat_name_hash;
}

void OnExecuteCommandList(command_queue* queue, command_list* cmd_list) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kExecCl);
  erdlss::ScopedSuppressCmdState suppress_cmd_state;
  if (queue != nullptr && IsTrackedD3D12Device(queue->get_device()) && g_rt_blas_batch.Ready())
    g_rt_blas_batch.InstallQueueHook(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()));
  if (g_fg.loaded())
    g_fg.OnSubmit();
  else
    g_reflex.OnSubmit();
  auto* const data = cmd_list->get_private_data<CmdData>();
  // The trees' previous wind and the NPCs' previous poses its draws read, written just before them on the same queue.
  if (data != nullptr && (!data->tree_jobs.empty() || !data->skin_jobs.empty())) {
    const bool skin = !data->skin_jobs.empty() && g_skin.ready();
    const bool ran = g_pre.Run(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()),
                               [&](ID3D12GraphicsCommandList* cmd, int slot) {
                                 bool any = !data->tree_jobs.empty() && g_wind.RecordTreeJobs(cmd, data->tree_jobs);
                                 if (skin) any = g_skin.RecordJobs(cmd, slot, data->skin_jobs) || any;
                                 return any;
                               });
    if (!ran) {
      if (skin) ++g_npc_counts.patch;
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true))
        Log(reshade::log::level::warning, "The tree wind and NPC patches could not run before a command list: the "
                                          "motion vectors of its trees and characters can be wrong.");
    }
  }
  if (g_config.render_scale >= 1.0f) return;
  if (data == nullptr || !data->signed_) return;
  std::lock_guard lock(g_kinds_mutex);
  // Counted only while the passes after the TAA are corrected: with DLSS off (F9) none are, on purpose.
  if (!data->dual && data->post_fix != g_frame_taa_submitted && !data->has_taa && !data->has_ui && g_post_fix &&
      g_config.enabled && g_last_out_width.load() != 0) {
    ++(g_frame_taa_submitted ? g_unhandled_after : g_unhandled_before);
    NoteSurpriseLocked(*data, g_frame_taa_submitted);
  }
  if (data->dual && g_predicates.mapped != nullptr) {
    const bool after = g_frame_taa_submitted;
    g_predicates.mapped[data->pred_slot] = after ? 1 : 0;
    if (after) {
      ++g_dual_after;
      device* const dev = cmd_list->get_device();
      for (const PendingEdit& e : data->edits) {
        void* mapped = nullptr;
        if (!dev->map_buffer_region(e.buffer, e.offset, e.count * 4, map_access::write_only, &mapped)) continue;
        std::memcpy(mapped, e.values, e.count * 4);
        dev->unmap_buffer_region(e.buffer);
      }
    }
  }
  g_frame_lists.emplace_back(data->signature, g_frame_taa_submitted);
  if (g_passlog_frame.load() != 0 && g_passlog_frame.load() == g_frame.load()) {
    const int state = KindState(data->signature);
    char text[160];
    std::snprintf(text, sizeof(text), "submit list %04llx sig %04llx kind %d %s%s first target %04llx",
                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cmd_list) & 0xFFFF),
                  static_cast<unsigned long long>(data->signature & 0xFFFF), state,
                  g_frame_taa_submitted ? "after the TAA" : "before the TAA", data->has_taa ? " (has the TAA)" : "",
                  static_cast<unsigned long long>((data->first_target >> 4) & 0xFFFF));
    std::lock_guard passlog_lock(g_passlog_mutex);
    g_passlog.push_back(text);
  }
  if (data->has_taa) g_frame_taa_submitted = true;
  // The UI composite ends the frame. The game submits some of the next frame's lists (scene particles among them)
  // before it presents, so ending the frame at present counted those as post-processing.
  if (data->has_ui) {
    LearnListKindsLocked();
    g_frame_closed_by_ui = true;
  }
}

bool OnDrawIndexed(command_list* cmd_list, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                   int32_t vertex_offset, uint32_t first_instance) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kDrawIndexed);
  erdlss::ScopedSuppressCmdState suppress_cmd_state;
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SyncRtMeta(cmd_list, *data);
  SignList(cmd_list, *data, true);
  ProfileWork(cmd_list, *data, 1);
  if (g_rt_prop_dump.CapturingFrame(g_frame.load(std::memory_order_relaxed)))
    CapturePropDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance);
  const auto& rt = g_rt_settings.ForRendering();
  if (rt.add_static_props.load(std::memory_order_relaxed))
    CapturePropForBlas(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance);
  if ((data->pass == Pass::kEnvMap || data->pass == Pass::kEnvMapLerp) &&
      rt.WantSceneCapture() && RayTracingActive()) {
    if (RunRtEnvMapRegion(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance))
      return true;
  }
  if (data->pass == Pass::kSsrWater && BeforeTaaList(*data))
    SsrWaterDraw(cmd_list, [&](ID3D12GraphicsCommandList* native) {
      native->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
    });
  if (data->pass == Pass::kForward && BeforeTaaList(*data)) SsrLitDraw(cmd_list, *data);
  if (data->pass == Pass::kToneMap && !g_config.chromatic_aberration) RemoveChromaticAberration(cmd_list);
  DrawFix fix;
  if (data->post_fix) CorrectPostPass(cmd_list, *data, false, &fix);
  OnPostPass(cmd_list, *data);
  if ((fix.viewport || fix.scissor) &&
      DualDraw(cmd_list, *data, fix, [&](ID3D12GraphicsCommandList* native) {
        native->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
      }))
    return true;
  if (data->pass == Pass::kBlendUi) return false;
  if ((data->wind_flags & kWindFlagStream) != 0 && (g_config.wind_motion || g_config.npc_motion) &&
      g_wind_ready.load(std::memory_order_relaxed)) {
    erdlss::ScopedCpuProf wind_prof(erdlss::CpuBucket::kWindSkin);
    if ((data->wind_flags & kWindFlagSkin) != 0) {
      if (g_config.npc_motion && g_skin.ready() &&
          StreamSkinDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance)) {
        MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance,
                             false);
        return true;  // drawn by the stream-output copy of the game's pipeline, after the previous pose
      }
    } else if (g_config.wind_motion && (g_config.wind_mode == 0 || g_config.wind_trees) &&
               StreamWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset,
                              first_instance)) {
      MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance,
                           false);
      return true;  // drawn by the stream-output copy of the game's pipeline
    }
  }
  if ((data->wind_flags & kWindFlagPortReplace) != 0 && g_config.wind_motion && g_config.wind_prepass &&
      g_port_ready.load(std::memory_order_relaxed)) {
    erdlss::ScopedCpuProf wind_prof(erdlss::CpuBucket::kWindSkin);
    if (ReplaceWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance)) {
      MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance,
                           false);
      return true;  // the grass prepass, drawn here with a pixel shader that also writes its motion
    }
  }
  if ((data->wind_flags & kWindFlagPort) != 0 && g_config.wind_motion && g_port_ready.load(std::memory_order_relaxed)) {
    erdlss::ScopedCpuProf wind_prof(erdlss::CpuBucket::kWindSkin);
    if (PortWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance)) {
      MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance,
                           false);
      return true;  // drawn here, followed by its motion
    }
  }
  if (data->pass == Pass::kToneMap) return false;
  // The velocity pass (the player's parts): their G-buffer draws keep the game's motion.
  if (data->pass == Pass::kScene && g_config.npc_motion) {
    if (erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list); state != nullptr && state->index_va != 0)
      NoteVelocityPart(PartKey(state->index_va, first_index, index_count));
  }
  if (data->pass != Pass::kScene || data->scene_valid || data->scene_attempts >= 8)
    return MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset,
                                first_instance, true);
  ++data->scene_attempts;
  SceneParams scene;
  if (!ReadSceneParams(cmd_list, &scene))
    return MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset,
                                first_instance, true);
  // Other cameras (shadows, probes) use other sizes; once the TAA size is known, only accept matching ones (the full
  // size or, with dynamic resolution, possibly the render size).
  const uint32_t w = g_render_width.load(), h = g_render_height.load();
  const uint32_t iw = g_input_width.load(), ih = g_input_height.load();
  if (w != 0 && !(scene.width == static_cast<float>(w) && scene.height == static_cast<float>(h)) &&
      !(scene.width == static_cast<float>(iw) && scene.height == static_cast<float>(ih)))
    return MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset,
                                first_instance, true);
  // The size alone is not enough: at 50% the main camera renders at 1920x1080, the size of a half-resolution
  // camera at 4K, and its jitter in DLSS made the image jump a few times a second in some places. The main camera
  // draws into the main depth buffer (the one the motion prep pass reads), other cameras into their own.
  if (const uint64_t main_depth = g_depth.load(); main_depth != 0) {
    const uint64_t bound = data->bound_dsv_res;
    // Safety net: if nothing passed for 30 frames, the main camera draws elsewhere after all; accept and say so.
    if (bound != main_depth) {
      if (g_frame.load() - g_scene_accept_frame.load() < 30) {
        ++g_scene_rejected;
        return false;
      }
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true))
        Log(reshade::log::level::warning, "No scene constants from draws into the main depth buffer for 30 frames; "
                                          "accepting them by size alone.");
    }
  }
  g_scene_accept_frame = g_frame.load();
  data->scene = scene;
  data->scene_valid = true;
  {
    std::lock_guard camera_lock(g_camera_mutex);
    std::memcpy(g_camera_pos, scene.camera, sizeof(g_camera_pos));
    g_camera_valid = true;
    const uint32_t s = g_cam_seq.load(std::memory_order_relaxed);
    g_cam_seq.store(s + 1u, std::memory_order_release);
    g_cam_fast[0] = scene.camera[0];
    g_cam_fast[1] = scene.camera[1];
    g_cam_fast[2] = scene.camera[2];
    g_cam_seq.store(s + 2u, std::memory_order_release);
    g_cam_fast_valid.store(true, std::memory_order_release);
    g_rt_range_hook.SetCamera(scene.camera);
  }
  std::lock_guard lock(g_scene_mutex);
  g_scene = scene;
  LogSceneResolution(cmd_list, scene);
  return MaybeTagCategoryDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance,
                              true);
}

bool OnDraw(command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
            uint32_t first_instance) {
  erdlss::ScopedSuppressCmdState suppress_cmd_state;
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SyncRtMeta(cmd_list, *data);
  SignList(cmd_list, *data, true);
  ProfileWork(cmd_list, *data, 1);
  // Object-only motion blur only while the game's motion blur runs (its passes are skipped when it is off).
  if (data->pass == Pass::kMotionBlur) g_blur_frame = g_frame.load();
  if (data->pass == Pass::kCameraMotion && g_config.object_blur && BlurRunning() &&
      CameraMotionDraw(cmd_list, vertex_count, instance_count, first_vertex, first_instance))
    return true;
  const auto& rt = g_rt_settings.ForRendering();
  if (data->pass == Pass::kDeferredAo) {
    CaptureLightCamera(cmd_list, *data);
    if (rt.WantSceneCapture() && RayTracingActive() &&
        IsTrackedD3D12Device(cmd_list->get_device())) {
      auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
      const uint64_t frame = g_frame.load();
      if (g_rt_envmap.ready()) {
        erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kRtEnvMap);
        g_rt_envmap.Finalize(native, frame);
      }
      if (g_rt_hit_scene.ready()) {
        erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kRtHitScene);
        g_rt_hit_scene.BakePendingMaterials(native, frame);
        g_rt_hit_scene.SyncHeroOnlyLights(native, frame);
      }
      RestoreTaaState(cmd_list, *data);
    }
    if (RunRtDeferred(cmd_list, *data, vertex_count, instance_count, first_vertex, first_instance)) return true;
  }
  if (data->pass == Pass::kTileLighting) {
    if (rt.WantSceneCapture() && RayTracingActive())
      CaptureTileLightsForHitScene(cmd_list, *data);
    if (RunRtLocal(cmd_list, *data)) return true;
  }
  if (data->pass == Pass::kHeroPointLight1 || data->pass == Pass::kHeroSpotLight1) {
    const bool is_spot = data->pass == Pass::kHeroSpotLight1;
    if (rt.WantSceneCapture() && RayTracingActive())
      CaptureHeroLightForHitScene(cmd_list, *data, is_spot);
    if (RunRtLocalHero(cmd_list, *data, is_spot)) return true;
  }
  if (data->pass == Pass::kLightComposite) CaptureRtIndirectComposite(cmd_list, *data);
  if (data->pass == Pass::kLightDir1 || data->pass == Pass::kLightDir) {
    if (rt.WantSceneCapture())
      CaptureDirLightSunForHitScene(cmd_list, *data);
    if (ActiveRtDebugView() == erdlss::RtDebugView::kMask) CaptureShadowMask(cmd_list);
    if (g_config.enabled && g_config.ray_reconstruction && g_nvidia_ready && g_dlss.rr_available() &&
        RayTracingActive())
      MakeRrGuides(cmd_list, *data);
    if (data->pass == Pass::kLightDir1 && RunRtSun(cmd_list, *data)) return true;
  }
  if (data->pass == Pass::kAoUpscale) {
    if (SkipErRtaoActive()) {
      if (erdlss::CmdState* const st = erdlss::GetCmdState(cmd_list);
          st != nullptr && st->rt_count > 0 && st->render_targets[0] != 0) {
        auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
        const float one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        native->ClearRenderTargetView({static_cast<SIZE_T>(st->render_targets[0].handle)}, one, 0, nullptr);
        return true;
      }
    }
    if (RawMode() == 2 && StochasticAoUpscale(cmd_list, *data)) return true;
  }
  if (data->pass == Pass::kMotionPrep) {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    data->depth = BoundResource(cmd_list, shader_stage::pixel, 0);       // g_StencilTexForCopy
    data->depth_copy = BoundResource(cmd_list, shader_stage::pixel, 2);  // g_DepthTex
    if (data->depth != 0) g_depth = data->depth.handle;
    if (data->depth_copy != 0) g_depth_copy = data->depth_copy.handle;
    if (g_config.render_scale < 1.0f || g_config.object_blur || g_config.frame_generation != 0) {
      // The scene's motion (g_MoveTex, R16G16_FLOAT), which the motion blur reads after the TAA. The depth buffers'
      // states are tracked from here on for the stretch and frame generation.
      for (uint32_t reg = 0; reg < 4; ++reg) {
        const resource r = BoundResource(cmd_list, shader_stage::pixel, reg);
        if (r != 0 && cmd_list->get_device()->get_resource_desc(r).texture.format == format::r16g16_float) {
          g_motion_src = r.handle;
          Watch(r.handle);
          break;
        }
      }
      Watch(data->depth.handle);
      Watch(data->depth_copy.handle);
    }
    return false;
  }
  if (BeforeTaaList(*data)) {
    if (data->pass == Pass::kDepthHalf && SsrWanted()) NoteHalfDepth(cmd_list);
    if (data->pass == Pass::kSsrConvert) StartSsrChain(cmd_list, *data);
    if ((data->pass == Pass::kSsrDown || data->pass == Pass::kSsrBlur) &&
        SsrMipDraw(cmd_list, *data, [&](ID3D12GraphicsCommandList* native) {
          native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
        }))
      return true;
  }
  if (data->pass == Pass::kTaa && vertex_count == 3 && instance_count == 1) {
    data->has_taa = true;
    if (g_passlog_frame.load() != 0) LogPass(cmd_list, *data);
    float screen[2] = {1, 1};
    ObserveTaaResolution(cmd_list, screen);
    if ((g_config.wind_motion || g_config.npc_motion) && g_wind_ready.load()) ResolveWind(cmd_list, *data);
    if (g_config.wind_motion && g_port_ready.load()) MergeWind(cmd_list, *data);
    if (g_config.object_blur && BlurRunning()) ObjectBlurTransform(cmd_list, *data);  // before ReplaceTaa's stretch
    return ReplaceTaa(cmd_list, *data, screen);
  }
  if (data->pass == Pass::kToneMap && !g_config.chromatic_aberration) RemoveChromaticAberration(cmd_list);
  DrawFix fix;
  if (data->post_fix) CorrectPostPass(cmd_list, *data, false, &fix);
  if ((fix.viewport || fix.scissor) &&
      DualDraw(cmd_list, *data, fix, [&](ID3D12GraphicsCommandList* native) {
        native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
      })) {
    OnPostPass(cmd_list, *data);
    return true;
  }
  // Its target is the TAA's input, which already holds the image after a pass-through.
  if (data->pass == Pass::kSharpen && data->taa_passthrough) return true;
  if (data->pass == Pass::kSharpen && data->dlss_applied && vertex_count == 3 && instance_count == 1) {
    if (!g_config.game_sharpening) return SkipSharpen(cmd_list);
    SetSharpenStrength(cmd_list, g_config.sharpen_strength);
  }
  OnPostPass(cmd_list, *data);
  if (data->pass == Pass::kBlendUi && instance_count == 1 && g_fg.attached() && !g_upscale_at_composite)
    CaptureUi(cmd_list, *data, vertex_count, instance_count, first_vertex, first_instance);
  return false;
}
void OnInitResource(device* dev, const resource_desc& desc, const subresource_data*, resource_usage, resource res) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kResInit);
  if (desc.type != resource_type::buffer || !IsTrackedD3D12Device(dev)) return;
  auto* const native = reinterpret_cast<ID3D12Resource*>(res.handle);
  if (native == nullptr) return;
  const uint64_t va = native->GetGPUVirtualAddress();
  if (va != 0 && desc.buffer.size >= 64u) {
    g_rt_hit_scene.OnBufferCreated(native, va, desc.buffer.size);
  }
  if (desc.heap == memory_heap::upload && va && desc.buffer.size) {
    std::lock_guard lock(g_upload_mutex);
    g_upload_buffers.push_back({va, desc.buffer.size, res});
  }
}

void OnDestroyResource(device* dev, resource res) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kResDestroy);
  bool is_buffer = false;
  bool maybe_upload = (dev == nullptr);
  if (dev != nullptr && res != 0 && IsTrackedD3D12Device(dev)) {
    const resource_desc rd = dev->get_resource_desc(res);
    auto* const native = reinterpret_cast<ID3D12Resource*>(res.handle);
    if (rd.type == resource_type::buffer) {
      is_buffer = true;
      maybe_upload = rd.heap == memory_heap::upload;
      if (rd.buffer.size > 0 && native != nullptr) {
        const uint64_t va = native->GetGPUVirtualAddress();
        if (va != 0) {
          if (g_rt_has_er_tlas.load(std::memory_order_acquire) ||
              g_rt_prop_blas.cached_blas_count.load(std::memory_order_relaxed) != 0 ||
              g_rt_prop_blas.dynamic_ib_count.load(std::memory_order_relaxed) != 0 ||
              g_rt_settings.add_static_props.load(std::memory_order_relaxed)) {
            InvalidateLastErTlasInRange(va, va + rd.buffer.size);
            g_rt_prop_blas.OnBufferDestroyed(va, va + rd.buffer.size);
          }
          g_rt_tlas_add.OnBufferDestroyed(va, va + rd.buffer.size);
          g_rt_hit_scene.OnResourceDestroyed(native, va, rd.buffer.size);
        }
      }
    } else if (rd.type == resource_type::texture_2d && native != nullptr) {
      g_rt_hit_scene.OnResourceDestroyed(native, 0, 0);
    }
  }
  if (maybe_upload) {
    std::lock_guard lock(g_upload_mutex);
    std::erase_if(g_upload_buffers, [res](const UploadBuffer& b) { return b.buffer == res; });
  }
  if (res == 0 || is_buffer) return;
  // Lock-free pre-check of cached atomic texture handles so unrelated textures never contend on g_resource_cache_mutex.
  const uint64_t h = res.handle;
  bool any_cached =
      g_depth.load(std::memory_order_relaxed) == h || g_depth_copy.load(std::memory_order_relaxed) == h ||
      g_motion_src.load(std::memory_order_relaxed) == h || g_emissive.load(std::memory_order_relaxed) == h ||
      g_half_depth.load(std::memory_order_relaxed) == h || g_taa_source.load(std::memory_order_relaxed) == h ||
      g_ssr_reflection.load(std::memory_order_relaxed) == h || g_ssr_blur.load(std::memory_order_relaxed) == h ||
      g_ssr_linear.load(std::memory_order_relaxed) == h;
  if (!any_cached) {
    for (const Watched& w : g_watched) {
      if (w.res.load(std::memory_order_relaxed) == h) {
        any_cached = true;
        break;
      }
    }
  }
  if (any_cached) {
    std::lock_guard lock(g_resource_cache_mutex);
    bool invalidated = false;
    for (auto* cached : {&g_depth, &g_depth_copy, &g_motion_src, &g_emissive, &g_half_depth, &g_taa_source}) {
      uint64_t expected = h;
      invalidated |= cached->compare_exchange_strong(expected, 0);
    }
    for (Watched& w : g_watched) {
      if (w.res.load() == h) {
        w.res = 0;
        w.usage = 0;
      }
    }
    bool ssr = false;
    for (auto* cached : {&g_ssr_reflection, &g_ssr_blur, &g_ssr_linear}) {
      uint64_t expected = h;
      ssr |= cached->compare_exchange_strong(expected, 0);
    }
    if (ssr) g_ssr_chain = false;
    if (invalidated) {
      g_rr_active = false;
      g_reset = true;
    }
  }
  {
    std::lock_guard sources_lock(g_ssr_sources_mutex);
    if (!g_ssr_depth_sources.empty()) {
      std::erase_if(g_ssr_depth_sources, [h](const auto& entry) {
        return entry.first == h || entry.second == h;
      });
    }
  }
}

// The buffer and offset of `size` bytes at `buffer`/`offset` as ReShade passed them, or false.
bool OnDispatch(command_list* cmd_list, uint32_t, uint32_t, uint32_t) {
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kDispatch);
  erdlss::ScopedSuppressCmdState suppress_cmd_state;
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SignList(cmd_list, *data, false);
  ProfileWork(cmd_list, *data, 2);
  if (data->post_fix) CorrectPostPass(cmd_list, *data, true);
  const ComputeKind ckind = data->compute_kind;
  const auto& rt = g_rt_settings.ForRendering();
  if (ckind == ComputeKind::kAnimNonSkin || ckind == ComputeKind::kAnimSkin) {
    return g_rt_as_schedule.HandleAnimationDispatch(ckind == ComputeKind::kAnimSkin, data->signature,
                                                    g_frame.load(std::memory_order_relaxed), rt,
                                                    data->rt_group);
  } else if (ckind == ComputeKind::kOther) {
    return false;
  } else if ((rt.skip_mask.load(std::memory_order_relaxed) & 8) != 0) {
    return true;  // all remaining ComputeKind values are GXRtPost_*
  } else if (ckind == ComputeKind::kDenoiseATrous) {
    if (SkipErRtaoActive()) return true;  // ER runs ATrous only on half-res AO
    if (RawMode() == 2)
      // g_denoiseParam (b0): blendWeight at byte 136 (1 and 0.4 in the game's two passes); 0 keeps the input
      EditBoundConstants(cmd_list, shader_stage::compute, 0, 136, 1, [](float* v) {
        if (v[0] == 0.0f) return false;
        v[0] = 0.0f;
        return true;
      });
  } else if (ckind == ComputeKind::kDenoiseVariance) {
    // g_denoiseParam (b0) starts with TextureRect (uint2): the render size for the shadows, half of it for the AO.
    const bool skip_ao = SkipErRtaoActive();
    const bool skip_sun = SkipErSunActive();
    bool shadows = true;
    if (RawMode() == 1 || skip_ao || skip_sun) {
      uint32_t width = 0;
      if (ReadBoundConstants(cmd_list, shader_stage::compute, 0, 0, &width, sizeof(width))) {
        shadows = width + 4 >= g_input_width.load();
      }
    }
    if ((skip_ao && !shadows) || (skip_sun && shadows)) return true;
    ++g_rt_denoise;
    const bool pass_raw = RawMode() == 2 || (RawMode() == 1 && shadows);
    const float weight = pass_raw ? 0.0001f : rt.feedback.load();
    const int constrain = pass_raw ? 0 : rt.constrain.load();
    // g_denoiseParam (b0): int enableConstrain at byte 16, int denoiseWidth at 20, float feedbackWeight at 24
    if (weight > 0.0f || constrain >= 0) {
      int step = 0;
      const bool raw = pass_raw;
      if (EditBoundConstants(cmd_list, shader_stage::compute, 0, 16, 3, [weight, constrain, raw](float* v) {
            if (v[2] <= 0.0f || v[2] >= 1.0f) return false;  // not the layout this expects
            if (weight > 0.0f) v[2] = weight;
            if (constrain >= 0) {
              const int32_t value = constrain;
              std::memcpy(&v[0], &value, sizeof(value));
            }
            if (raw) {
              const int32_t width = 0;  // denoiseWidth: no spatial filter either
              std::memcpy(&v[1], &width, sizeof(width));
            }
            return true;
          }, &step))
        ++g_rt_edits;
      else if (++g_rt_edit_fail[std::clamp(step, 0, 6)] == 1) {
        std::string keys;
        if (erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list)) {
          if (state->gfx_layout != 0) keys += " gfx(" + std::to_string(state->gfx_table_count) + ")";
          if (state->cmp_layout != 0) keys += " cmp(" + std::to_string(state->cmp_table_count) + ")";
        }
        Log(reshade::log::level::warning, "Denoiser edit stopped at step " + std::to_string(step) +
                                              "; descriptor table stages tracked:" + keys);
      }
    }
  }
  return false;
}

void OnPresent(command_queue* queue, swapchain* sc, const rect*, const rect*, uint32_t, const rect*) {
  erdlss::ScopedSuppressCmdState suppress_cmd_state;
  const uint64_t cpu_pres_t0 =
      erdlss::GlobalCpuProfiler().Enabled() ? erdlss::CpuProfiler::NowTsc() : 0;
  const uint64_t frame = ++g_frame;
  if (g_profiler.armed()) {
    UINT64 ticks = 0;
    if (SUCCEEDED(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native())->GetTimestampFrequency(&ticks)))
      g_profiler.set_frequency(ticks);
  }
  if (g_rt_timer.Enabled() && IsTrackedD3D12Device(queue->get_device()))
    g_rt_timer.OnFrameEnd(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()));
  g_rt_cat_map.CollectRetired(frame);
  const bool rt_active = RayTracingActive();
  if (!rt_active) {
    g_rt_range_hook.ClearSnapshot();
    g_rt_extra_pass.ClearStats();
  } else if (ActiveRtDebugView() != erdlss::RtDebugView::kMissing) {
    g_rt_extra_pass.ClearStats();
  }
  if (!g_rt_settings.ForRendering().add_static_props.load(std::memory_order_relaxed) || !rt_active) {
    g_rt_prop_blas.ReleaseWhenIdle(frame);
  }
  DrawRtDebugView(queue, sc, frame);
  CheckDeviceRemoved();
  if (sc != nullptr) LogOutputMode(sc);
  static bool nvidia_late = false;
  if (!nvidia_late && !g_nvidia_ready && g_nvidia_start_ms != 0 && GetTickCount64() > g_nvidia_start_ms + 20000) {
    nvidia_late = true;
    Log(reshade::log::level::warning, "NGX and NVAPI have not finished starting after 20 s; the game's TAA runs "
                                      "until they do.");
  }
  static LARGE_INTEGER frequency = {}, last = {};
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  if (frequency.QuadPart == 0) QueryPerformanceFrequency(&frequency);
  if (last.QuadPart != 0)
    g_frame_time_ms = static_cast<float>(1000.0 * (now.QuadPart - last.QuadPart) / frequency.QuadPart);
  last = now;

  // Not with Alt, Ctrl or Shift held: Alt+F9 is the NVIDIA App's record shortcut.
  const bool modifier =
      ((GetAsyncKeyState(VK_MENU) | GetAsyncKeyState(VK_CONTROL) | GetAsyncKeyState(VK_SHIFT)) & 0x8000) != 0;
  if (KeyPressed(RtPlusToggleKey()) && !modifier && sc && sc->get_hwnd() == GetForegroundWindow()) {
    SetRtPlusEnabled(!RtPlusEnabled());
    Log(reshade::log::level::info, RtPlusEnabled() ? "RT+ enabled." : "RT+ disabled for comparison.");
  }
  if (KeyPressed(g_config.toggle_key) && !modifier) {
    SetDlssEnabled(!g_config.enabled);
    SaveConfig();
    Log(reshade::log::level::info, g_config.enabled ? "DLSS on." : "DLSS off (game TAA).");
  }
  if (g_diag_capture.ui_hotkey_enabled.load(std::memory_order_relaxed) && KeyPressed(VK_F10) && !modifier) {
    const uint32_t n = g_diag_capture.ui_burst_frames.load(std::memory_order_relaxed);
    const uint32_t mask = erdlss::DiagCapture::kDefaultChannels;
    const bool full = g_diag_capture.ui_full_res.load(std::memory_order_relaxed);
    if (g_diag_capture.StartBurst(g_addon_dir / L"shots", frame + 1, n, mask, full)) {
      Log(reshade::log::level::info, "Diagnostics burst started (F10): " + std::to_string(n) + " frames.");
    }
  }
  {
    uint64_t tlas_va = 0, tlas_f = 0, tlas_seq = 0;
    GetLastErTlasSnapshot(&tlas_va, &tlas_f, &tlas_seq);
    g_diag_capture.RecordEvent(erdlss::DiagCategory::kPresent, "Present", frame, tlas_seq,
                               static_cast<uint32_t>(tlas_f), g_frame_time_ms.load());

    if (g_diag_capture.BurstActive()) {
      erdlss::DiagFrameMeta m;
      m.frame = frame;
      m.tlas_seq = tlas_seq;
      m.tlas_frame = tlas_f;
      m.tlas_va = tlas_va;
      m.dlss_frames = g_dlss_frames.load(std::memory_order_relaxed);
      m.rt_active = rt_active;
      {
        std::lock_guard slock(g_scene_mutex);
        m.exposure = g_scene.exposure;
        std::memcpy(m.cam, g_scene.camera, sizeof(m.cam));
      }
      uint64_t orig_epoch = 0;
      g_rt_prop_blas.GetOriginAccum(frame, m.origin_accum, &orig_epoch);
      g_diag_capture.RecordFrameMeta(m);
    }
    if (const std::string done = g_diag_capture.TickPresent(frame); !done.empty()) {
      Log(reshade::log::level::info, "Diagnostics burst complete: " + done);
    }
  }

  if (g_recreate.exchange(false) && g_nvidia_ready) {
    g_rr_active = false;
    queue->wait_idle();
    std::lock_guard lock(g_dlss_mutex);
    g_dlss.ReleaseFeature();
  }
  LearnListKinds();
  ApplyRenderScale();
  if (g_rt_prop_dump.Armed()) {
    float cam[3] = {};
    bool cam_ok = false;
    {
      std::lock_guard lock(g_camera_mutex);
      cam_ok = g_camera_valid;
      if (cam_ok) std::memcpy(cam, g_camera_pos, sizeof(cam));
    }
    g_rt_prop_dump.FlushIfReady(frame, g_addon_dir, cam, cam_ok, g_rt_prop_blas,
                                [](const std::string& msg) { Log(reshade::log::level::info, msg); });
  }
  const uint64_t passlog = g_passlog_frame.load();
  if (passlog != 0 && frame > passlog) {
    std::lock_guard lock(g_passlog_mutex);
    std::ofstream out(g_addon_dir / L"shots" / L"passlog.txt");
    out << "frame " << passlog << ", render scale " << g_config.render_scale << ", rendering "
        << g_input_width.load() << "x" << g_input_height.load() << "\n";
    for (const std::string& line : g_passlog) out << line << "\n";
    Log(reshade::log::level::info, "Pass log: " + std::to_string(g_passlog.size()) + " draws in shots/passlog.txt");
    g_passlog.clear();
    g_passlog_frame = 0;
  }
  if (g_device != nullptr) {
    std::vector<resource> destroy;
    {
      std::lock_guard lock(g_dlss_mutex);
      for (auto it = g_retired.begin(); it != g_retired.end();) {
        if (frame > it->frame + 8) {
          destroy.push_back(it->res);
          it = g_retired.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (resource r : destroy) g_device->destroy_resource(r);
  }
  if (cpu_pres_t0 != 0) {
    const uint64_t t1 = erdlss::CpuProfiler::NowTsc();
    if (t1 > cpu_pres_t0) erdlss::GlobalCpuProfiler().Record(erdlss::CpuBucket::kPresent, t1 - cpu_pres_t0);
    erdlss::GlobalCpuProfiler().OnFrameEnd();
  }
}

void Initialize(HMODULE module) {
  wchar_t path[MAX_PATH] = {};
  GetModuleFileNameW(module, path, MAX_PATH);
  g_addon_dir = fs::path(path).parent_path();
  g_ini_path = g_addon_dir / L"EldenRingDLSS.ini";
  LoadConfig();
  // The bias is baked into samplers as the game creates them, so it follows the DLSS settings at startup. Below full
  // size, textures need log2(render / output) more (NVIDIA's guidance).
  g_applied_mip_bias = g_config.enabled ? g_config.mip_bias + std::log2(g_config.render_scale) : 0.0f;
  char text[160];
  std::snprintf(text, sizeof(text), "Loaded. DLSS %s; render scale %.2f; toggle key %d; texture mip bias %+.2f.",
                g_config.enabled ? "on" : "off", g_config.render_scale.load(), g_config.toggle_key, g_applied_mip_bias);
  Log(reshade::log::level::info, text);
}

// DRED has to be on before the device exists, and its debug interface cannot be loaded from DllMain.
bool OnCreateDevice(device_api api, uint32_t&) {
  static bool tried = false;
  if (api == device_api::d3d12 && g_config.dred && !tried) {
    tried = true;
    const bool on = erdlss::EnableDred();
    Log(on ? reshade::log::level::info : reshade::log::level::warning,
        on ? "DRED on: breadcrumbs and page faults are reported if the GPU stops."
           : "DRED unavailable (no D3D12 debug interface).");
  }
  return false;  // the API version stays as it is
}

}  // namespace erdlss::addon

using namespace erdlss::addon;

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID reserved) {
  switch (reason) {
    case DLL_PROCESS_ATTACH:
      if (!reshade::register_addon(module)) return FALSE;
      Initialize(module);
      erdlss::Descriptors::RegisterEvents();
      reshade::register_event<reshade::addon_event::create_device>(OnCreateDevice);
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::init_command_queue>(OnInitCommandQueue);
      reshade::register_event<reshade::addon_event::destroy_command_queue>(OnDestroyCommandQueue);
      reshade::register_event<reshade::addon_event::init_command_list>(OnInitCommandList);
      reshade::register_event<reshade::addon_event::destroy_command_list>(OnDestroyCommandList);
      reshade::register_event<reshade::addon_event::reset_command_list>(OnResetCommandList);
      reshade::register_event<reshade::addon_event::close_command_list>(OnCloseCommandList);
      reshade::register_event<reshade::addon_event::create_sampler>(OnCreateSampler);
      reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::register_event<reshade::addon_event::bind_pipeline>(OnBindPipeline);
      reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::register_event<reshade::addon_event::draw>(OnDraw);
      reshade::register_event<reshade::addon_event::dispatch>(OnDispatch);
      reshade::register_event<reshade::addon_event::copy_acceleration_structure>(OnCopyAccelerationStructure);
      reshade::register_event<reshade::addon_event::init_resource>(OnInitResource);
      reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      reshade::register_event<reshade::addon_event::execute_command_list>(OnExecuteCommandList);
      reshade::register_event<reshade::addon_event::present>(OnPresent);
      // After every other present callback, right before the swap chain presents, and right after it.
      reshade::register_event<reshade::addon_event::present>(
          [](command_queue*, swapchain*, const rect*, const rect*, uint32_t, const rect*) {
            if (g_fg.loaded())
              g_fg.BeforePresent();
            else
              g_reflex.BeforePresent();
          });
      reshade::register_event<reshade::addon_event::finish_present>([](command_queue*, swapchain*) {
        if (g_fg.loaded())
          g_fg.AfterPresent();
        else
          g_reflex.AfterPresent();
      });
      // Frame generation pauses around fullscreen changes and resizes.
      reshade::register_event<reshade::addon_event::set_fullscreen_state>([](swapchain*, bool, void*) {
        g_fg.HoldOff();
        return false;
      });
      reshade::register_event<reshade::addon_event::destroy_swapchain>([](swapchain*, bool resize) {
        if (resize) g_fg.HoldOff();
      });
      reshade::register_event<reshade::addon_event::reshade_present>(OnReshadePresent);
      reshade::register_event<reshade::addon_event::reshade_overlay>(DrawWorldTileBordersOverlay);
      reshade::register_overlay(nullptr, OnOverlay);
      break;
    case DLL_PROCESS_DETACH:
      // Skip MinHook teardown during process termination (reserved != nullptr): SuspendThread under OS loader lock
      // can deadlock, and OnDestroyDevice already removes hooks on normal device shutdown.
      if (reserved == nullptr) {
        g_rt_lod_hook.Remove();
        g_er_cpu_opt.Remove();
        erdlss::RtTlasAdd::RemoveAllocationHook();
        g_rt_range_hook.Remove();
        erdlss::rt_pipeline::RemoveHook();
        erdlss::CmdStateTracker::RemoveHooks();
        erdlss::Descriptors::RemoveNativeHooks();
        erdlss::FrameGeneration::RemoveHooks();
      }
      reshade::unregister_addon(module);
      break;
  }
  return TRUE;
}
