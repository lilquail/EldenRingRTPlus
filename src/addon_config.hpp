// Add-on configuration struct and INI persistence (EldenRingDLSS.ini).
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <filesystem>

namespace erdlss {

class RtBlasBatch;
class RtPropBlas;
enum class RtQualityPreset : int;
struct RtSettings;

inline constexpr float kMinRenderScale = 0.33f;

struct AddonConfig {
  std::atomic<bool> enabled{false};
  int preset = 0;  // 0 = NGX default, which is preset K for DLAA
  // Share of the output size (per axis) the scene renders at while DLSS is on, through the engine's dynamic
  // resolution (render_scale.hpp); DLSS upscales the rest. 1 = DLAA.
  std::atomic<float> render_scale{1.0f};
  int toggle_key = 0x78;  // VK_F9
  bool game_sharpening = false;  // run the game's TAA sharpening filter on the DLSS output
  float sharpen_strength = 0.25f;  // its strength while DLSS is on (the game uses 0.25)
  bool game_exposure = true;     // give DLSS the tonemapper's exposure instead of letting it estimate one
  // Texture LOD bias for material samplers. NVIDIA's guidance is native bias + log2(render / display) - 1, i.e.
  // -1 for DLAA; the game's own samplers use 0. Samplers are created at startup, so changes need a restart.
  float mip_bias = -1.0f;
  // The game's lens effect that pulls red and blue apart toward the left and right screen edges.
  bool chromatic_aberration = true;
  // Wind sways the game's vegetation without motion vectors. This is the strength of DLSS's bias-current-color mask
  // on the TAA's object class 3 (vegetation and natural rocks): 0 = off, 1 = rely on the current frame there.
  float vegetation_mask = 0.0f;
  bool mask_everything = false;  // development test: mask the whole screen (not saved)
  // Motion vectors for wind-animated vegetation (wind.hpp).
  bool wind_motion = false;
  // 1: ported vertex shader for the grass family (wind_port.hpp); 0: stream output of the game's own shaders for all
  // animated materials (wind.hpp). Read at startup.
  int wind_mode = 1;
  int wind_capacity = 8;  // stream output: millions of streamed vertices per frame
  // Ported path: SpeedTree trees and shrubs through the stream-output path, with last frame's tree wind rebuilt on the
  // GPU (tree_wind.hlsl); WindTreeCapacity is its millions of streamed vertices per frame.
  bool wind_trees = false;
  // DLSS Ray Reconstruction instead of super resolution (docs/raytracing.md).
  std::atomic<bool> ray_reconstruction{false};
  int wind_tree_capacity = 4;
  // Ported path, development option: replace the grass depth prepasses' pixel shader.
  bool wind_prepass = false;
  // Motion vectors for enemies and animals (skin_motion.hpp), through the wind's stream-output path.
  bool npc_motion = false;
  // Object-only motion blur (object_blur.hpp): the game's motion blur without the camera's motion.
  bool object_blur = false;
  bool reflex = false;  // NVIDIA Reflex low-latency mode, injected at the present (reflex.hpp)
  // DLSS Frame Generation (frame_generation.hpp): 0 off, 2 to 6 multiplier, -1 dynamic.
  int frame_generation = 0;
  // While upscaling, the water's screen-space reflections at native size (water_ssr.hpp).
  bool water_reflections = true;
  bool optimize_job_list = true;  // O(N^2)->O(N) cursor + chunked fetch_add for ER's parallel list-job loop
  bool dred = false;  // development: D3D12 crash breadcrumbs (dred.hpp), read at startup
  bool flip_jitter_x = false;
  bool flip_jitter_y = false;
  bool flip_motion = false;
  bool use_depth_copy = false;
};

void LoadAddonConfig(const std::filesystem::path& ini_path, AddonConfig& cfg, RtSettings& rt_settings,
                     RtBlasBatch& rt_blas_batch, RtPropBlas& rt_prop_blas, std::atomic<int>& rr_preset,
                     std::atomic<int>& npc_stage, std::atomic<bool>& track_resource_states);

void SaveAddonConfig(const std::filesystem::path& ini_path, const AddonConfig& cfg, const RtSettings& rt_settings,
                     const RtBlasBatch& rt_blas_batch, int rr_preset);

// Applies one of the 3 built-in Vanilla+ RT presets (kPerformance / kBalanced / kQuality) without locking any
// individual setting; leaves DLSS render scale and post-processing untouched.
void ApplyRtQualityPreset(RtQualityPreset preset, RtSettings& rt_settings, RtBlasBatch& rt_blas_batch,
                          RtPropBlas& rt_prop_blas);

// Detects whether `rt_settings` and `rt_blas_batch` match a built-in RT preset, or returns kCustom if modified.
RtQualityPreset DetectRtQualityPreset(const RtSettings& rt_settings, const RtBlasBatch& rt_blas_batch);

// Restores the exact shipped release defaults (Balanced RT preset + DLSS/RR/motion-vector defaults).
void RestoreAddonDefaults(AddonConfig& cfg, RtSettings& rt_settings, RtBlasBatch& rt_blas_batch,
                          RtPropBlas& rt_prop_blas, std::atomic<int>& rr_preset);

}  // namespace erdlss
