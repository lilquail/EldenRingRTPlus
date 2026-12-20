// Deferred LightAcc pass hooks for RT Sun, Local Light Shadows, Full-Res RTAO, Reflections, and EnvMap.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>
#include <reshade.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>

namespace erdlss {

class DiagCapture;
class RtEnvMap;
class RtHitScene;
class RtIndirect;
class RtLocal;
class RtPropBlas;
class RtSun;
class RtTimer;
struct RtSettings;
struct CmdState;

struct LightAccCamera {
  float view_proj[16] = {};
  float camera[3] = {};
};

// Shared per-command-list deferred LightAcc frame capture reused across RT Sun, Local Lights, RTAO, and Reflections.
struct RtDeferredFrame {
  ID3D12Resource* gbuf0 = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* gbuf1 = nullptr;
  ID3D12Resource* gbuf2 = nullptr;
  ID3D12Resource* shadow_ao = nullptr;
  ID3D12Resource* er_diffuse_ibl = nullptr;  // ER GXLightDeferredAO t6 (unoccluded diffuse IBL, pre-exposed)

  D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
  D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
  DXGI_FORMAT rt0_format = DXGI_FORMAT_UNKNOWN;
  DXGI_FORMAT rt1_format = DXGI_FORMAT_UNKNOWN;

  D3D12_VIEWPORT viewport = {};
  uint32_t active_width = 0;
  uint32_t active_height = 0;

  float inv_proj[16] = {};
  float view_mat[12] = {};
  float cam_mat[16] = {};
  float shadow_color[3] = {1.0f, 1.0f, 1.0f};
  float dyn_scale[2] = {1.0f, 1.0f};
  float pre_exposure = 1.0f;
};

struct RtDrawHost {
  RtEnvMap& rt_envmap;
  RtHitScene& rt_hit_scene;
  RtIndirect& rt_indirect;
  RtSun& rt_sun;
  RtLocal& rt_local;
  RtPropBlas& rt_prop_blas;
  RtTimer& rt_timer;
  DiagCapture* diag_capture;
  const RtSettings& settings;
  const std::atomic<uint64_t>& frame;
  const std::atomic<uint32_t>& render_width;
  const std::atomic<uint32_t>& render_height;
  std::recursive_mutex& resource_cache_mutex;

  std::function<bool(reshade::api::device*)> is_tracked_device;
  std::function<bool()> ray_tracing_active;
  std::function<bool(ID3D12Device*)> ensure_rt_envmap;
  std::function<bool(ID3D12Device*)> ensure_rt_indirect;
  std::function<bool(ID3D12Device*)> ensure_rt_sun;
  std::function<bool(ID3D12Device*)> ensure_rt_local;
  std::function<D3D12_GPU_VIRTUAL_ADDRESS(uint64_t frame, uint64_t* out_tlas_frame)> peek_tlas;
  std::function<bool()> skip_er_sun_active;
  std::function<float()> er_sun_ray_bias;
  std::function<float()> er_ao_ray_bias;
  std::function<reshade::api::resource(reshade::api::command_list*, reshade::api::shader_stage, uint32_t)>
      bound_resource;
  std::function<bool(reshade::api::command_list*, reshade::api::shader_stage, uint32_t, uint32_t, void*, uint32_t)>
      read_bound_constants;
  std::function<bool(reshade::api::command_list*, reshade::api::shader_stage, uint32_t, reshade::api::buffer_range*,
                     int&)>
      bound_constant_range;
  std::function<void(reshade::api::command_list*)> restore_taa_state;
};

// Reads exact current-frame camera & projection directly from GXLightAcc cbLightAccParam (b0).
bool ReadLightAccCamera(const RtDrawHost& host, reshade::api::command_list* cmd_list, LightAccCamera* out);

// Captures current-command-list deferred G-buffer, MRT RTVs, viewport, and camera matrices for any LightAcc pass.
bool CaptureDeferredFrame(const RtDrawHost& host, reshade::api::command_list* cmd_list, RtDeferredFrame* out);

void CaptureDirLightSunForHitScene(const RtDrawHost& host, reshade::api::command_list* cmd_list);
void CaptureHeroLightForHitScene(const RtDrawHost& host, reshade::api::command_list* cmd_list, bool is_spot);
void CaptureTileLightsForHitScene(const RtDrawHost& host, reshade::api::command_list* cmd_list);

// Captures pre-fog diffuse+emissive HDR (t6+t8) at GXLightComposite for Layer 1 Screen History & RtSurfaceCache.
void CaptureRtIndirectComposite(const RtDrawHost& host, reshade::api::command_list* cmd_list);

// Runs ER's GXLightDeferredAO draw, then runs enabled Full-Res RTAO (RT[0]+RT[1]) and/or GGX reflections (RT[1]).
// Returns true when ER's draw was emitted and handled (caller should skip ReShade's original draw).
bool RunRtDeferred(const RtDrawHost& host, reshade::api::command_list* cmd_list, uint32_t vertex_count,
                   uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance);

// Runs Physical Direct Sun in-place for GXLightAcc_DDirLightShadowed1 using ER's t32.a or DXR 1.1 sun visibility.
// Returns true when replaced (caller should suppress ER's original draw).
bool RunRtSun(const RtDrawHost& host, reshade::api::command_list* cmd_list);

// Runs native ER RT Local Light Shadows in-place for GXRend_TileBasedLighting (t59..t62).
// Returns true when replaced (caller should suppress ER's original draw).
bool RunRtLocal(const RtDrawHost& host, reshade::api::command_list* cmd_list);

// Runs native ER RT Local Light Shadows in-place for GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1 (b1).
// Returns true when replaced (caller should suppress ER's original draw).
bool RunRtLocalHero(const RtDrawHost& host, reshade::api::command_list* cmd_list, bool is_spot);

bool RunRtEnvMapRegion(const RtDrawHost& host, reshade::api::command_list* cmd_list, bool is_lerp,
                       uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                       uint32_t first_instance);

}  // namespace erdlss
