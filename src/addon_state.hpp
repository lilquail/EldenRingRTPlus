// Shared internal types, state declarations, and cross-module helpers for EldenRingDLSS addon modules.
// SPDX-License-Identifier: MIT

#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <windows.h>

#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "addon_config.hpp"
#include "ao_upscale.hpp"
#include "cmd_state.hpp"
#include "cpu_prof.hpp"
#include "descriptors.hpp"
#include "diag_capture.hpp"
#include "dlss.hpp"
#include "dred.hpp"
#include "engine_resolution.hpp"
#include "er_cpu_opt.hpp"
#include "frame_generation.hpp"
#include "gpu_profiler.hpp"
#include "object_blur.hpp"
#include "pre_lists.hpp"
#include "reflex.hpp"
#include "render_scale.hpp"
#include "rr_guides.hpp"
#include "rt_as_schedule.hpp"
#include "rt_blas_batch.hpp"
#include "rt_category_map.hpp"
#include "rt_debug_display.hpp"
#include "rt_debug_hooks.hpp"
#include "rt_draw_hooks.hpp"
#include "rt_envmap.hpp"
#include "rt_extra_pass.hpp"
#include "rt_hit_scene.hpp"
#include "rt_indirect.hpp"
#include "rt_local.hpp"
#include "rt_lod_hook.hpp"
#include "rt_prop_blas.hpp"
#include "rt_prop_capture.hpp"
#include "rt_prop_dump.hpp"
#include "rt_range_hook.hpp"
#include "rt_raygen_route.hpp"
#include "rt_settings.hpp"
#include "rt_sun.hpp"
#include "rt_timer.hpp"
#include "rt_tlas_add.hpp"
#include "skin_motion.hpp"
#include "stretch.hpp"
#include "taa_jitter.hpp"
#include "water_ssr.hpp"
#include "wind.hpp"
#include "wind_port.hpp"

namespace erdlss::addon {

namespace fs = std::filesystem;
using namespace reshade::api;
using erdlss::kMinRenderScale;
using erdlss::RegisterKind;
using Config = erdlss::AddonConfig;

// Passes recognized by the shader debug names the game ships in its bytecode.
enum class Pass : uint8_t {
  kOther, kScene, kMotionPrep, kTaa, kSharpen, kToneMap, kBlendUi,
  kEmissiveGlow,    // the glow pass that reads the scene's emissive buffer
  kDofCoc,          // the depth of field pass that reads the half-size depth
  kEnvMap,          // GXEnvMapRegion[Box][DiffSpc] / [LerpDiff] (single t25 cubemap)
  kEnvMapLerp,      // GXEnvMapRegion[Box][DiffSpc][Lerp] (two cubemaps t25 + t26 lerped by b3[104])
  kDeferredAo,      // GXLightDeferredAO / GXLightDeferredAOWithSsr (indirect diffuse + specular IBL * AO)
  kLightDir1,       // GXLightAcc_DDirLightShadowed1 (verified 2x224B cbLight layout: RR guides + Physical Sun)
  kLightDir,        // other GXLightAcc_DDirLightShadowed* variants (RR guides & sun capture only)
  kTileLighting,    // GXRend_TileBasedLighting (tiled point/spot lights -> replaced by RT Local Light Shadows)
  kHeroPointLight1, // GXLightAcc_DPointLightShadowed1 (hero shadow-mapped point light -> replaced by RT Local Light Shadows)
  kHeroSpotLight1,  // GXLightAcc_DSpotLightShadowed1 (hero shadow-mapped spot light -> replaced by RT Local Light Shadows)
  kLightComposite,  // GXLightComposite (sums diffuse + specular + emissive into pre-fog opaque HDR 45512)
  kAoUpscale,       // the AO chain's bilateral upscale to full size
  kCameraMotion,    // MotionBlurWriteCMBVelocity: the camera's motion from depth, under the velocity draws
  kMotionBlur,      // the motion blur's first pass after the TAA (runs only with the game's motion blur on)
  // Water screen-space reflections (water_ssr.hpp).
  kDepthHalf, kSsrConvert, kSsrWater, kSsrDown, kSsrBlur, kForward,
};

// cbSceneParam, bound at vertex shader register b8 by the scene shaders. Offsets are in floats.
constexpr uint32_t kSceneParamRegister = 8;
constexpr uint32_t kSceneParamBytes = 1424;
constexpr size_t kScreenSize = 16 / 4;           // float4 FC_ScreenSize
constexpr size_t kCameraPos = 48 / 4;            // float4 SC_CameraPos (the map's coordinates)
constexpr size_t kMatrixProj = 256 / 4;          // float4x4 FC_MatrixProj, column-major
constexpr size_t kMatrixViewProj = 384 / 4;      // float4x4 VC_MatrixViewProj, relative to SC_CameraPos
constexpr size_t kPrevCameraPos = 448 / 4;       // float4 SC_PrevCameraPos
constexpr size_t kPrevMatrixViewProj = 464 / 4;  // float4x4 VC_PrevMatrixViewProj, relative to SC_CameraPos
constexpr size_t kSceneExposure = 1152 / 4;      // float SC_SceneExposure
constexpr size_t kPreExposure = 1160 / 4;        // float SC_PreExposure
constexpr size_t kScreenPercentage = 1376 / 4;   // float4 SC_DynamicResolution_ScreenPercentage
constexpr size_t kVelocityEncode = 1120 / 4;     // float4 FC_VelocityEncodeParam (scale, bias)

struct SceneParams {
  float width = 0, height = 0;
  float jitter_ndc_x = 0, jitter_ndc_y = 0;
  float exposure = 1, pre_exposure = 1;
  float screen_percentage = 1;
  float percentages[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  float velocity_scale = 1, velocity_bias = 0;
  float camera[3] = {0, 0, 0};
  float depth_scale = 0, depth_bias = 0;
  erdlss::FgCamera fg;
};

struct PendingEdit {
  resource buffer = {0};
  uint64_t offset = 0;
  uint32_t count = 0;
  float values[16] = {};
};

enum class ComputeKind : uint8_t {
  kOther = 0,
  kAnimNonSkin = 1,
  kAnimSkin = 2,
  kRtPostOther = 3,
  kDenoiseATrous = 4,
  kDenoiseVariance = 5,
};

constexpr uint8_t kWindFlagStream = 1u << 0;
constexpr uint8_t kWindFlagSkin = 1u << 1;
constexpr uint8_t kWindFlagPortReplace = 1u << 2;
constexpr uint8_t kWindFlagPort = 1u << 3;

struct __declspec(uuid("2b0f6a0e-6a47-4c2b-9d2a-5b3c6a1f9e11")) CmdData {
  pipeline current = {0};
  Pass pass = Pass::kOther;
  ComputeKind compute_kind = ComputeKind::kOther;
  uint8_t wind_flags = 0;
  int scene_attempts = 0;
  bool scene_valid = false;
  SceneParams scene;
  resource depth = {0};
  resource depth_copy = {0};
  bool dlss_applied = false;
  bool taa_passthrough = false;
  bool post_fix = false;
  float post_scale[2] = {1, 1};
  uint32_t out_width = 0, out_height = 0;
  uint64_t signature = 0;
  bool signed_ = false;
  bool has_taa = false;
  uint64_t first_target = 0;
  int kind_state = -1;
  bool has_ui = false;
  bool dual = false;
  uint32_t pred_slot = 0;
  std::vector<PendingEdit> edits;
  uint64_t wind_scene = 0, wind_frame = 0, wind_prev = 0;
  bool wind_streams_bound = false;
  bool tree_wind_patched = false;
  int tree_batch = -1;
  std::vector<erdlss::WindMotion::TreeJob> tree_jobs;
  std::vector<erdlss::SkinMotion::Job> skin_jobs;
  uint64_t skin_scope = 0;
  uint32_t bound_rt_count = 0;
  uint32_t bound_rt0_width = 0;
  uint32_t bound_rt0_height = 0;
  uint64_t bound_dsv_res = 0;
  ID3D12RootSignature* stream_rs = nullptr;
  bool mat_is_tree = false;
  uint32_t mat_name_hash = 0;
  erdlss::RtPropCmdCache prop_cache;
  bool prof_dirty = true;
  uint32_t prof_draws = 0;
  int prof_kind = 0;
  uint64_t prof_pipeline = 0;
  erdlss::RtAsSchedule::GroupState rt_group;
};

struct WindSource {
  std::string name;
  pipeline_layout layout = {0};
  std::vector<uint8_t> vs, ps;
  std::vector<std::string> semantics;
  std::vector<input_element> elements;
  blend_desc blend;
  rasterizer_desc rasterizer;
  depth_stencil_desc depth_stencil;
  std::vector<format> render_targets;
  format depth_format = format::unknown;
  uint32_t sample_mask = UINT32_MAX, sample_count = 1;
  primitive_topology topology = primitive_topology::triangle_list;
  bool other_stages = false;
};

struct NpcCounts {
  std::atomic<uint64_t> seen{0}, velocity{0}, prepare{0}, inputs{0}, patch{0}, streamed{0}, replaced{0};
  std::atomic<uint64_t> not_player{0};
  std::atomic<uint64_t> forward{0};
};

struct UpscaleInputs {
  resource depth = {0}, motion = {0};
  uint32_t width = 0, height = 0;
  float jitter_x = 0, jitter_y = 0, mv_scale = 0;
  bool reset = false;
  uint64_t frame = 0;
};

struct ListKind {
  uint64_t history = 0;
  uint32_t count = 0;
  uint64_t last_log = 0;
  bool mixed = false;
};

struct Watched {
  std::atomic<uint64_t> res{0};
  std::atomic<uint32_t> usage{0};
};

struct Retired {
  resource res;
  uint64_t frame;
};

struct MaterialVs {
  std::string name;
  pipeline_layout layout = {0};
  bool reads_time = false;
  bool reads_forces = false;
  uint8_t pos_slot = 0xFF;
  uint16_t pos_offset = 0;
  uint32_t pos_format = 0;
  bool writes_depth = false;
  bool has_dither_fade = false;
  erdlss::RtPropShader prop_shader = erdlss::RtPropShader::kUnknown;
  uint16_t prop_uv_offset = 0;
  bool prop_eligible_base = false;
  bool prop_eligible_terrain = false;
  bool is_tree = false;
  uint32_t name_hash = 0;
};

struct SizeSlot {
  shader_stage stage = shader_stage::vertex;
  uint32_t reg = 0, offset = 0;
  bool reciprocal = false;
};

struct ParticleSlots {
  int scans = 0;
  std::vector<SizeSlot> slots;
};

struct Predicates {
  static constexpr uint32_t kSlots = 4096;
  std::mutex mutex;
  ID3D12Resource* buffer = nullptr;
  uint64_t* mapped = nullptr;
  std::atomic<uint32_t> next{0};
  bool failed = false;

  bool Ready(ID3D12Device* device);
};

struct Surprise {
  uint64_t after = 0, before = 0;
  int state = -1;
  uint64_t last_log = 0;
};

struct DrawFix {
  bool viewport = false, scissor = false;
  reshade::api::viewport vp = {};
  rect sc = {};
};

struct UploadBuffer {
  uint64_t address = 0, size = 0;
  resource buffer = {0};
};

// Constants shared across modules.
constexpr uint32_t kExposureSlots = 8;
constexpr uint32_t kExposureSlotBytes = 512;
constexpr uint32_t kVegetationClass = 3;
constexpr uint32_t kRenderSizeSlack = 16;

// --- Shared global state (defined in addon.cpp) ------------------------------------------------------------
extern Config g_config;
extern fs::path g_addon_dir;
extern fs::path g_ini_path;

extern device* g_device;
extern erdlss::Dlss g_dlss;
extern std::thread g_nvidia_thread;
extern std::atomic<bool> g_nvidia_ready;
extern std::atomic<uint64_t> g_nvidia_start_ms;

extern std::mutex g_wind_mutex;
extern std::unordered_map<uint64_t, WindSource> g_wind_sources;
extern erdlss::WindMotion g_wind;
extern erdlss::WindPort g_wind_port;
extern std::atomic<bool> g_wind_ready;
extern std::atomic<bool> g_port_ready;
extern std::atomic<bool> g_wind_failed;
extern std::atomic<bool> g_trees_failed;
extern erdlss::SkinMotion g_skin;
extern erdlss::PreLists g_pre;
extern std::atomic<int> g_tree_mode;
extern std::atomic<uint64_t> g_tree_jobs_before, g_tree_jobs_inline;
extern std::atomic<uint64_t> g_tree_frame_before, g_tree_frame_inline;
extern std::atomic<bool> g_skin_failed;
extern std::atomic<int> g_npc_stage;
extern NpcCounts g_npc_counts;
extern std::shared_mutex g_velocity_mutex;
extern std::unordered_map<uint32_t, uint64_t> g_velocity_parts;
extern std::shared_mutex g_stencil_writers_mutex;
extern std::unordered_map<uint64_t, std::string> g_stencil_writers;
extern erdlss::ObjectBlur g_object_blur;
extern std::atomic<bool> g_object_blur_failed;
extern erdlss::Reflex g_reflex;
extern erdlss::FrameGeneration g_fg;
extern erdlss::GpuProfiler g_profiler;
extern std::atomic<uint64_t> g_blur_frame;
extern std::atomic<uint64_t> g_wind_errors;
extern std::atomic<uint64_t> g_wind_resolves;
extern std::string g_wind_error;
extern std::mutex g_dlss_mutex;

extern std::shared_mutex g_pipeline_mutex;
extern std::unordered_map<uint64_t, Pass> g_pipelines;
extern std::unordered_map<uint64_t, ComputeKind> g_compute_kinds;
extern std::atomic<uint64_t> g_pipeline_meta_gen;

extern std::mutex g_scene_mutex;
extern SceneParams g_scene;
extern std::atomic<uint64_t> g_scene_rejected;
extern std::atomic<uint64_t> g_scene_accept_frame;
extern std::atomic<uint64_t> g_depth;
extern std::atomic<uint64_t> g_depth_copy;
extern std::atomic<uint32_t> g_render_width;
extern std::atomic<uint32_t> g_render_height;
extern std::atomic<uint32_t> g_input_width;
extern std::atomic<uint32_t> g_input_height;

extern erdlss::RenderScale g_render_scale;
extern erdlss::TaaJitter g_taa_jitter;
extern bool g_render_scale_missing;
extern bool g_render_scale_set;
extern bool g_mv_full_basis;

extern UpscaleInputs g_upscale;
extern std::atomic<uint64_t> g_last_upscale;
extern std::atomic<uint64_t> g_scale_requested;
extern bool g_upscale_at_composite;
extern std::atomic<uint32_t> g_jitter_phases;

extern erdlss::Stretch g_stretch;
extern bool g_stretch_failed;
extern bool g_post_fix;
extern bool g_stretch_inputs;
extern erdlss::RrGuides g_rr_guides;
extern bool g_rr_guides_failed;
extern std::atomic<uint64_t> g_guides_frame, g_guides_runs;
extern std::atomic<bool> g_rr_active;
extern std::atomic<uint64_t> g_rr_last_frame;
extern std::atomic<float> g_rr_scale;
extern std::atomic<int> g_rr_preset;
extern std::atomic<uint64_t> g_last_rays_frame;
extern std::atomic<uint64_t> g_taa_source;
extern std::mutex g_kind_names_mutex;
extern std::unordered_map<uint64_t, std::string> g_kind_names;
extern std::mutex g_camera_mutex;
extern float g_camera_pos[3];
extern bool g_camera_valid;
extern std::atomic<uint32_t> g_cam_seq;
extern float g_cam_fast[3];
extern std::atomic<bool> g_cam_fast_valid;
extern std::atomic<uint64_t> g_post_fixes;
extern std::mutex g_kinds_mutex;
extern std::unordered_map<uint64_t, ListKind> g_list_kinds;
extern std::vector<std::pair<uint64_t, bool>> g_frame_lists;
extern bool g_frame_taa_submitted;
extern bool g_frame_closed_by_ui;
extern uint64_t g_early_list_frames;
extern std::atomic<float> g_last_post_scale_x, g_last_post_scale_y;
extern std::atomic<uint32_t> g_last_out_width, g_last_out_height;
extern std::atomic<uint64_t> g_motion_src;
extern std::atomic<uint64_t> g_emissive;
extern std::atomic<uint64_t> g_half_depth;

extern erdlss::WaterSsr g_water_ssr;
extern std::mutex g_ssr_mutex;
extern bool g_ssr_failed;
extern std::atomic<bool> g_ssr_chain;
extern std::atomic<uint64_t> g_ssr_chain_frame;
extern std::atomic<uint64_t> g_ssr_prev_full;
extern std::atomic<uint64_t> g_ssr_reflection, g_ssr_blur, g_ssr_linear;
extern std::mutex g_ssr_sources_mutex;
extern std::unordered_map<uint64_t, uint64_t> g_ssr_depth_sources;
extern std::atomic<uint64_t> g_ssr_chains, g_ssr_water, g_ssr_steps, g_ssr_lit, g_ssr_misses;
extern std::atomic<uint64_t> g_ssr_lit_dual;

extern std::mutex g_passlog_mutex;
extern std::atomic<uint64_t> g_passlog_frame;
extern std::vector<std::string> g_passlog;
extern std::shared_mutex g_name_mutex;
extern std::unordered_map<uint64_t, std::string> g_pipeline_names;

extern Watched g_watched[12];
extern std::recursive_mutex g_resource_cache_mutex;
extern std::atomic<bool> g_track_resource_states;

extern std::atomic<uint64_t> g_frame;
extern std::atomic<float> g_frame_time_ms;
extern std::atomic<bool> g_reset;
extern std::atomic<bool> g_recreate;

extern resource g_output;
extern uint32_t g_output_width, g_output_height;
extern format g_output_format;
extern std::vector<Retired> g_retired;

extern resource g_exposure;
extern resource g_exposure_upload;
extern uint8_t* g_exposure_mapped;

extern pipeline_layout g_mask_layout;
extern pipeline g_mask_pipeline;
extern bool g_mask_failed;
extern resource g_mask;
extern resource_view g_mask_uav;
extern std::unordered_map<uint64_t, resource_view> g_stencil_views;

extern float g_applied_mip_bias;
extern std::atomic<uint64_t> g_biased_samplers;

extern std::shared_mutex g_material_mutex;
extern std::unordered_map<uint64_t, MaterialVs> g_material_vs;

extern erdlss::EngineResolution g_engine_res;

extern std::atomic<uint64_t> g_taa_draws;
extern std::atomic<uint64_t> g_dlss_frames;
extern std::atomic<uint64_t> g_last_dlss_frame;
extern std::atomic<bool> g_dlss_auto_disabled;
extern std::atomic<uint64_t> g_failures;
extern std::mutex g_info_mutex;
extern std::string g_taa_info;
extern std::string g_logged_info;

extern erdlss::RtSettings g_rt_settings;
extern erdlss::RtAsSchedule g_rt_as_schedule;
extern erdlss::RtRayGenRoute g_rt_raygen_route;
extern erdlss::RtBlasBatch g_rt_blas_batch;
extern erdlss::RtTimer g_rt_timer;
extern erdlss::RtDebugDisplay g_rt_debug_display;
extern erdlss::RtExtraPass g_rt_extra_pass;
extern erdlss::RtTlasAdd g_rt_tlas_add;
extern erdlss::RtPropBlas g_rt_prop_blas;
extern erdlss::RtEnvMap g_rt_envmap;
extern erdlss::RtHitScene g_rt_hit_scene;
extern erdlss::RtIndirect g_rt_indirect;
extern erdlss::RtSun g_rt_sun;
extern erdlss::RtLocal g_rt_local;
extern erdlss::DiagCapture g_diag_capture;
extern std::mutex g_last_light_cam_mutex;
extern erdlss::LightAccCamera g_last_light_cam;
extern uint64_t g_last_light_cam_frame;
extern std::mutex g_rt_envmap_mutex;
extern std::atomic<bool> g_rt_envmap_failed;
extern std::mutex g_rt_hit_scene_mutex;
extern std::atomic<bool> g_rt_hit_scene_failed;
extern std::mutex g_rt_indirect_mutex;
extern std::atomic<bool> g_rt_indirect_failed;
extern std::mutex g_rt_sun_mutex;
extern std::atomic<bool> g_rt_sun_failed;
extern std::mutex g_rt_local_mutex;
extern std::atomic<bool> g_rt_local_failed;
extern erdlss::RtRangeHook g_rt_range_hook;
extern erdlss::RtLodHook g_rt_lod_hook;
extern erdlss::ErCpuOpt g_er_cpu_opt;
extern erdlss::RtCategoryMap g_rt_cat_map;
extern erdlss::RtPropDump g_rt_prop_dump;

extern std::mutex g_rt_er_tlas_mutex;
extern uint64_t g_rt_last_er_tlas_va;
extern uint64_t g_rt_last_er_tlas_frame;
extern uint64_t g_rt_last_er_tlas_seq;
extern std::atomic<bool> g_rt_has_er_tlas;

extern erdlss::RtDebugHooks g_rt_debug_hooks;
extern std::atomic<erdlss::RtDebugView> g_rt_debug_view;
inline bool RtPlusEnabled() { return g_rt_settings.rt_plus_enabled.load(std::memory_order_relaxed); }
inline erdlss::RtDebugView ActiveRtDebugView() {
  return RtPlusEnabled() ? g_rt_debug_view.load(std::memory_order_relaxed) : erdlss::RtDebugView::kOff;
}
inline int RtPlusToggleKey() { return g_config.toggle_key == VK_F8 ? VK_F7 : VK_F8; }
void SetRtPlusEnabled(bool enabled);

extern std::atomic<int> g_jitter_source;
extern std::mutex g_jitter_stats_mutex;
extern uint64_t g_jitter_matches[12];
extern uint64_t g_jitter_mismatches, g_jitter_unread;
extern std::vector<std::string> g_jitter_samples;

extern std::mutex g_particle_slots_mutex;
extern std::unordered_map<uint64_t, ParticleSlots> g_particle_slots;
extern std::atomic<bool> g_particle_sizes;
extern std::atomic<uint64_t> g_particle_size_fixes;
extern std::atomic<uint32_t> g_particle_size_lines;
extern std::atomic<bool> g_screen_rect_fix;

extern Predicates g_predicates;
extern std::atomic<uint64_t> g_dual_lists, g_dual_after, g_dual_draws;
extern std::atomic<uint64_t> g_unhandled_after, g_unhandled_before;
extern std::atomic<bool> g_dual_enabled;
extern std::atomic<int> g_dual_rule;
extern std::unordered_map<uint64_t, Surprise> g_surprises;
extern uint32_t g_surprise_lines;

extern erdlss::AoUpscale g_ao_upscale;
extern bool g_ao_upscale_failed;
extern std::atomic<uint64_t> g_ao_upscales;

extern std::atomic<uint64_t> g_rt_edits;
extern std::atomic<uint64_t> g_rt_denoise;
extern std::atomic<uint64_t> g_rt_edit_fail[7];

extern std::mutex g_upload_mutex;
extern std::vector<UploadBuffer> g_upload_buffers;
extern std::atomic<color_space> g_output_space;

extern thread_local std::vector<PendingEdit>* t_defer;

// --- Shared core helpers (defined in addon.cpp) ------------------------------------------------------------
bool ReadCameraPosFast(float out[3]);
void Watch(uint64_t res);
resource_usage WatchedUsage(uint64_t res);
D3D12_RESOURCE_STATES ToD3D12(resource_usage usage);
bool RayTracingActive();
int KindState(uint64_t signature);
void Log(reshade::log::level level, const std::string& message);
bool RrProcessingActive();
int RawMode();

struct RrEvaluation {
  bool applied = false;
  ~RrEvaluation() {
    if (!applied) g_rr_active = false;
  }
  void Complete(bool rr) {
    applied = true;
    g_rr_scale = g_config.render_scale.load();
    g_rr_last_frame = g_frame.load();
    g_rr_active = rr;
  }
};

void SetDlssEnabled(bool enabled);
void SetRayReconstruction(bool enabled);
void SetObjectBlur(bool enabled);
void SetFrameGeneration(int mode);
void LoadConfig();
void SaveConfig();
bool IsTrackedD3D12Device(device* dev);
void RestoreState(command_list* cmd_list, const CmdData& data);
void RestoreTaaState(command_list* cmd_list, const CmdData& data);
void RestoreCompute(command_list* cmd_list);
std::string PipelineName(uint64_t pipeline);
bool BoundConstantRange(command_list* cmd_list, shader_stage stage, uint32_t reg, buffer_range* range, int& at);
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, std::vector<float>* values);
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, void* out,
                        uint32_t bytes, uint64_t* out_range_size = nullptr);
resource BoundResource(command_list* cmd_list, shader_stage stage, uint32_t reg);
bool IsShare(float v);
bool ResolveUpload(resource* buffer, uint64_t* offset, uint64_t size);
void ClearTrackedBuffers();
void ProfileWork(command_list* cmd_list, CmdData& data, int kind);
void ProfileMarker(ID3D12GraphicsCommandList* cmd, const wchar_t* text);
void CheckDeviceRemoved();
void LogOutputMode(swapchain* sc);
void DrawRtDebugView(command_queue* queue, swapchain* sc, uint64_t frame);

template <typename Edit>
bool EditBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, uint32_t count,
                        Edit edit, int* step = nullptr) {
  int unused = 0;
  int& at = step != nullptr ? *step : unused;
  device* const dev = cmd_list->get_device();
  at = 1;
  if (count > 16) return false;
  buffer_range range = {};
  if (!BoundConstantRange(cmd_list, stage, reg, &range, at) || range.size < offset + count * 4) return false;
  void* mapped = nullptr;
  at = 5;
  if (!dev->map_buffer_region(range.buffer, range.offset + offset, count * 4, map_access::read_write, &mapped))
    return false;
  float values[16];
  std::memcpy(values, mapped, count * 4);
  const bool changed = edit(values);
  at = changed ? 0 : 6;
  if (changed && t_defer != nullptr) {
    PendingEdit pending;
    pending.buffer = range.buffer;
    pending.offset = range.offset + offset;
    pending.count = count;
    std::memcpy(pending.values, values, count * 4);
    t_defer->push_back(pending);
  } else if (changed) {
    std::memcpy(mapped, values, count * 4);
  }
  dev->unmap_buffer_region(range.buffer);
  return changed;
}

// --- Extracted subsystem headers (declarations live in their own headers) ----------------------------------
// Pass classification & material/scene helpers (addon_pass.cpp)
bool Contains(const shader_desc* shader, std::string_view needle);
Pass Classify(uint32_t count, const pipeline_subobject* subobjects);
bool ReadSceneParams(command_list* cmd_list, SceneParams* out);
const char* FormatName(format f);
std::string Describe(device* dev, resource res);
void LogSceneResolution(command_list* cmd_list, const SceneParams& scene);
void ObserveTaaResolution(command_list* cmd_list, float screen[2]);
std::string MaterialName(const shader_desc* vs);
erdlss::RtPropShader PropShader(const shader_desc* ps);
bool IsWindMaterial(const std::string& name);
bool IsForwardSkinMaterial(const std::string& name);
bool IsSkinMaterial(const std::string& name);
uint32_t PartKey(uint64_t index_va, uint32_t first_index, uint32_t index_count);
bool IsTreeMaterial(const std::string& name);
bool WantsStreamCopies(const std::string& name);

// Water SSR hooks (addon_water_ssr.cpp)
bool SsrWanted();
bool BeforeTaaList(const CmdData& data);
void SsrMiss(const std::string& what);
bool IsReflectionTexture(device* dev, resource res);
bool RedirectShaderResource(command_list* cmd_list, shader_stage stage, uint32_t reg,
                            D3D12_CPU_DESCRIPTOR_HANDLE srv);
void RestoreTargets(command_list* cmd_list);
void NoteHalfDepth(command_list* cmd_list);
void StartSsrChain(command_list* cmd_list, CmdData& data);
void SsrLitDraw(command_list* cmd_list, const CmdData& data);

template <typename Draw>
void SsrWaterDraw(command_list* cmd_list, Draw draw) {
  const uint64_t full = g_ssr_prev_full.load(), frame = g_frame.load();
  if (full != 0 && full + 2 >= frame)
    EditBoundConstants(cmd_list, shader_stage::pixel, 8, 1392, 4, [](float* v) {
      if (!IsShare(v[2]) || !IsShare(v[3])) return false;
      v[2] = v[3] = 1.0f;
      return true;
    });
  if (!g_ssr_chain.load()) return;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->rt_count == 0 || state->render_targets[0] == 0) return;
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (g_ssr_reflection.load() == 0 && IsReflectionTexture(dev, target)) g_ssr_reflection = target.handle;
  if (target.handle != g_ssr_reflection.load() ||
      BoundResource(cmd_list, shader_stage::pixel, 27).handle != g_ssr_linear.load()) {
    SsrMiss("a water reflection draw with other targets or depth");
    return;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.sized() ||
        !RedirectShaderResource(cmd_list, shader_stage::pixel, 27, g_water_ssr.LinearDepthSrv())) {
      SsrMiss("could not point a water reflection draw at the linear depth");
      return;
    }
    const viewport vp = state->viewport_count == 0 ? viewport{0, 0, 0, 0, 0, 1} : state->viewports[0];
    erdlss::ScopedRtSpan ssr_span(&g_rt_timer, native, erdlss::RtStage::kWaterSsr);
    g_water_ssr.BeginWater(native, vp.min_depth, vp.max_depth);
    draw(native);
    g_water_ssr.EndWater(native);
  }
  RestoreTargets(cmd_list);
  ++g_ssr_water;
}

template <typename Draw>
bool SsrMipDraw(command_list* cmd_list, const CmdData& data, Draw draw) {
  using Target = erdlss::WaterSsr::Target;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (!g_ssr_chain.load() || state == nullptr || state->rt_count == 0 || state->render_targets[0] == 0)
    return false;
  device* const dev = cmd_list->get_device();
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const uint32_t mip = dev->get_resource_view_desc(state->render_targets[0]).texture.first_level;
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 11);
  const bool blur_pass = data.pass == Pass::kSsrBlur;
  if (!blur_pass && g_ssr_reflection.load() == 0 && target == source && IsReflectionTexture(dev, target))
    g_ssr_reflection = target.handle;
  const uint64_t reflection = g_ssr_reflection.load();
  if (blur_pass && reflection != 0 && source.handle == reflection && target.handle != reflection &&
      IsReflectionTexture(dev, target))
    g_ssr_blur = target.handle;
  const uint64_t blur = g_ssr_blur.load();
  const auto which = [&](resource res, Target* out) {
    if (res.handle == reflection && reflection != 0) *out = Target::kReflection;
    else if (res.handle == blur && blur != 0) *out = Target::kBlur;
    else return false;
    return true;
  };
  Target to, from;
  if (!which(target, &to) || !which(source, &from) || mip == 0 || mip >= erdlss::WaterSsr::kMips) {
    SsrMiss("a reflection mip draw with unknown textures");
    return false;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.sized()) return false;
    if (blur_pass) {
      float size[2];
      if (!ReadBoundConstants(cmd_list, shader_stage::pixel, 0, 0, size, sizeof(size)) || size[0] < 1 ||
          size[1] < 1) {
        SsrMiss("the blur constants were not readable");
        return false;
      }
      const float sx = size[0] / static_cast<float>(g_water_ssr.MipWidth(mip));
      const float sy = size[1] / static_cast<float>(g_water_ssr.MipHeight(mip));
      const auto scale = [sx, sy](float* v, int count) {
        for (int i = 0; i < count; ++i) v[4 * i] *= sx, v[4 * i + 1] *= sy;
        return true;
      };
      EditBoundConstants(cmd_list, shader_stage::pixel, 0, 96, 16, [&](float* v) { return scale(v, 4); });
      EditBoundConstants(cmd_list, shader_stage::pixel, 0, 160, 4, [&](float* v) { return scale(v, 1); });
    }
    if (from == Target::kBlur)
      EditBoundConstants(cmd_list, shader_stage::pixel, 0, 20, 1, [](float* v) {
        v[0] -= 1.0f;
        return true;
      });
    erdlss::ScopedRtSpan ssr_span(&g_rt_timer, native, erdlss::RtStage::kWaterSsr);
    if (!RedirectShaderResource(cmd_list, shader_stage::pixel, 11, g_water_ssr.Srv(from)) ||
        !g_water_ssr.BeginChain(native, to, mip)) {
      SsrMiss("could not draw a reflection mip into the add-on's textures");
      return false;
    }
    draw(native);
    g_water_ssr.EndChain(native, to, mip);
  }
  RestoreTargets(cmd_list);
  ++g_ssr_steps;
  return true;
}

// Wind & NPC motion hooks (addon_motion.cpp)
void RememberWindPipeline(device* dev, pipeline_layout layout, uint32_t count, const pipeline_subobject* subobjects,
                          pipeline p, const shader_desc* vs, const std::string& name);
bool StreamWindDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
void NoteVelocityPart(uint32_t part);
bool StreamSkinDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
std::string NpcDrawStats();
bool PortWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                  uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
bool ReplaceWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
void MergeWind(command_list* cmd_list, const CmdData& data);
void ResolveWind(command_list* cmd_list, const CmdData& data);
void StartWind(effect_runtime* runtime);
void StartTrees(effect_runtime* runtime);
void StartSkin();
std::string PortStats();
std::string TreeStats();
std::string WindStats();

// Upscaling, post-TAA fixups, dual predication & list kinds (addon_upscale.cpp)
uint32_t EngineRenderSize(uint32_t size, float scale);
bool AtRequestedRenderSize(uint32_t size, uint32_t input, float scale);
uint32_t FeatureRenderSize(uint32_t size, uint32_t input, float scale);
float Halton(uint32_t index, uint32_t base);
void CheckJitter(float scene_x, float scene_y, float* out_x, float* out_y);
bool PassThroughTaa(command_list* cmd_list, CmdData& data, resource color, resource target, resource motion,
                    const SceneParams& scene, uint32_t width, uint32_t height, uint32_t in_width, uint32_t in_height);
void StretchPostInputs(command_list* cmd_list, CmdData& data, uint32_t width, uint32_t height, uint32_t in_width,
                       uint32_t in_height);
bool PatchSceneBokehPercentages(float* dynamic_screen_percentages);
void CorrectPostPass(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix = nullptr);
void SignList(command_list* cmd_list, CmdData& data, bool draw);
std::string KindName(uint64_t signature);
void NoteSurpriseLocked(const CmdData& data, bool after);
void LearnListKindsLocked();
void LearnListKinds();
void LogPass(command_list* cmd_list, const CmdData& data);
void OnPostPass(command_list* cmd_list, CmdData& data);
uint32_t TargetJitterPhases(bool dlss_active, float scale, uint32_t override_phases);
void ApplyRenderScale();

template <typename Draw>
bool DualDraw(command_list* cmd_list, const CmdData& data, const DrawFix& fix, Draw draw) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || g_predicates.buffer == nullptr) return false;
  if (state->viewport_count == 0 || state->scissor_count == 0) return false;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const UINT64 slot = UINT64{data.pred_slot} * sizeof(uint64_t);
  D3D12_VIEWPORT viewports[erdlss::CmdState::kMaxViewports];
  for (uint32_t i = 0; i < state->viewport_count; ++i) {
    const viewport& v = state->viewports[i];
    viewports[i] = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
  }
  D3D12_RECT scissors[erdlss::CmdState::kMaxViewports];
  for (uint32_t i = 0; i < state->scissor_count; ++i) {
    const rect& r = state->scissor_rects[i];
    scissors[i] = {r.left, r.top, r.right, r.bottom};
  }
  native->SetPredication(g_predicates.buffer, slot, D3D12_PREDICATION_OP_EQUAL_ZERO);
  if (fix.viewport) {
    const D3D12_VIEWPORT v = {fix.vp.x, fix.vp.y, fix.vp.width, fix.vp.height, fix.vp.min_depth, fix.vp.max_depth};
    native->RSSetViewports(1, &v);
  }
  if (fix.scissor) {
    const D3D12_RECT r = {fix.sc.left, fix.sc.top, fix.sc.right, fix.sc.bottom};
    native->RSSetScissorRects(1, &r);
  }
  draw(native);
  native->SetPredication(g_predicates.buffer, slot, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
  native->RSSetViewports(state->viewport_count, viewports);
  native->RSSetScissorRects(state->scissor_count, scissors);
  draw(native);
  native->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
  ++g_dual_draws;
  return true;
}

// DLSS / TAA replacement, RR guides, mask, sharpening, CA, object blur, UI capture (addon_dlss.cpp)
void RetireOutput();
bool EnsureOutput(device* dev, uint32_t width, uint32_t height, format fmt);
bool EnsureExposure(device* dev);
void UploadExposure(command_list* cmd_list, float exposure);
void SetInfo(const std::string& info);
void DestroyMask(device* dev);
bool EnsureMask(device* dev, uint32_t width, uint32_t height);
bool BuildMask(command_list* cmd_list, resource stencil, uint32_t width, uint32_t height);
void TagFrameGeneration(command_list* cmd_list, resource depth, resource motion, const SceneParams& scene,
                        uint32_t height, uint32_t in_width, uint32_t in_height);
bool ReplaceTaa(command_list* cmd_list, CmdData& data, const float screen[2]);
void FinishUpscale(command_list* cmd_list, CmdData& data);
void SetSharpenStrength(command_list* cmd_list, float strength);
bool SkipSharpen(command_list* cmd_list);
void RemoveChromaticAberration(command_list* cmd_list);
void MakeRrGuides(command_list* cmd_list, CmdData& data);
void RetireShadowMaskCopy(resource r, uint64_t frame);
void CaptureShadowMask(command_list* cmd_list);
bool StochasticAoUpscale(command_list* cmd_list, CmdData& data);
bool BlurRunning();
bool CameraMotionDraw(command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                      uint32_t first_instance);
void ObjectBlurTransform(command_list* cmd_list, const CmdData& data);
void CaptureUi(command_list* cmd_list, const CmdData& data, uint32_t vertex_count, uint32_t instance_count,
               uint32_t first_vertex, uint32_t first_instance);
void StartNvidia(ID3D12Device* device);
void StartFrameGeneration(ID3D12Device* device);
std::string DlssStatus();

// RT AS, TLAS, Prop Capture, and DrawHost wiring (addon_rt_as.cpp)
void SetLastErTlas(uint64_t va, uint64_t frame);
void GetLastErTlasSnapshot(uint64_t* out_va, uint64_t* out_frame, uint64_t* out_seq);
void InvalidateLastErTlasInRange(uint64_t va_start, uint64_t va_end);
bool EnsureRtEnvMap(ID3D12Device* dev);
bool EnsureRtHitScene(ID3D12Device* dev);
bool EnsureRtIndirect(ID3D12Device* dev);
bool EnsureRtSun(ID3D12Device* dev);
bool EnsureRtLocal(ID3D12Device* dev);
bool SkipErRtaoActive();
bool SkipErSunActive();
D3D12_GPU_VIRTUAL_ADDRESS PeekActiveTlas(uint64_t frame, uint64_t* out_tlas_frame);
erdlss::RtDrawHost MakeRtDrawHost(const CmdData& data);
erdlss::RtRayGenHost MakeRtRayGenHost();
void CaptureDirLightSunForHitScene(command_list* cmd_list, const CmdData& data);
void CaptureHeroLightForHitScene(command_list* cmd_list, const CmdData& data, bool is_spot);
void CaptureTileLightsForHitScene(command_list* cmd_list, const CmdData& data);
void CaptureRtIndirectComposite(command_list* cmd_list, const CmdData& data);
bool RunRtDeferred(command_list* cmd_list, const CmdData& data, uint32_t vertex_count, uint32_t instance_count,
                   uint32_t first_vertex, uint32_t first_instance);
bool RunRtSun(command_list* cmd_list, const CmdData& data);
bool RunRtLocal(command_list* cmd_list, const CmdData& data);
bool RunRtLocalHero(command_list* cmd_list, const CmdData& data, bool is_spot);
void CaptureLightCamera(command_list* cmd_list, const CmdData& data);
bool RunRtEnvMapRegion(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                       uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
void CapturePropDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
bool LookupPropMaterial(uint64_t pipeline, erdlss::RtPropMaterialInfo* out);
void CapturePropForBlas(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                        uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
bool MaybeTagCategoryDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                          uint32_t first_index, int32_t vertex_offset, uint32_t first_instance,
                          bool emit_game_draw_first);
bool OnCopyAccelerationStructure(command_list* cmd_list, resource_view source, resource_view dest,
                                 acceleration_structure_copy_mode mode);
bool DecodeNativeBlasGeom(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs, uint32_t index,
                          BlasGeomSrc& geom);
bool OnBuildAccelerationStructure(command_list* cmd_list, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& build);
bool OnDispatchRays(command_list* cmd_list, ID3D12GraphicsCommandList4* native, const D3D12_DISPATCH_RAYS_DESC& rays);

// Overlay, hotkeys, screenshots & remote command dispatcher (addon_ui.cpp)
bool KeyPressed(int vk);
std::string FormatVirtualKey(int vk);
std::string CaptureScreenshot(effect_runtime* runtime, const std::string& name);
void FinishRemote(const std::string& request, const std::string& result);
std::string DescribeEngineResolution();
void OnReshadePresent(effect_runtime* runtime);
void FrameGenerationOverlay();
void OnOverlay(effect_runtime*);
void DrawWorldTileBordersOverlay(effect_runtime*);

}  // namespace erdlss::addon
