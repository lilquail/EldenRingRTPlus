// Native ER RT Local Light Shadows pass (SM 6.6) replacing Elden Ring's GXRend_TileBasedLighting and
// hero point/spot light draws (GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1) in-place.
// Preserves ER's exact vanilla attenuation & area/wrap diffuse equations paired with Turquin multi-scatter
// GGX specular, DXR 1.1 soft local shadows, fixture clearance, alpha cutouts, and transmittance.
// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "d3d12_util.hpp"

namespace erdlss {

class RtHitScene;
struct RtHitSceneView;

struct RtLocalInputs {
  uint64_t frame = 0;

  // Game G-buffer SRVs (read in-place, zero transitions).
  ID3D12Resource* gbuf0 = nullptr;  // world normal * 0.5 + 0.5
  ID3D12Resource* depth = nullptr;  // reversed-Z depth
  ID3D12Resource* gbuf1 = nullptr;  // metallic, smoothness, wrap/10
  ID3D12Resource* gbuf2 = nullptr;  // sRGB linear baseColor, lightGroup

  // Native ER tiled local-light SRVs bound at GXRend_TileBasedLighting (t59..t62, zero transitions).
  ID3D12Resource* light_indices = nullptr;  // t59: StructuredBuffer<uint>
  ID3D12Resource* light_lookup = nullptr;   // t60: StructuredBuffer<uint3>
  ID3D12Resource* er_points = nullptr;      // t61: StructuredBuffer<ErPointLight> (208 B stride)
  ID3D12Resource* er_spots = nullptr;       // t62: StructuredBuffer<ErSpotLight> (192 B stride)
  uint32_t tile_size = 32;
  uint32_t tiles_x = 0;
  uint32_t tile_count = 0;

  D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
  D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
  DXGI_FORMAT rt0_format = DXGI_FORMAT_R11G11B10_FLOAT;
  DXGI_FORMAT rt1_format = DXGI_FORMAT_R11G11B10_FLOAT;

  D3D12_VIEWPORT viewport = {};
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  float inv_proj[16] = {};
  float cam_mat[16] = {};
  float pre_exposure = 1.0f;

  bool trace_shadows = true;         // false = deterministic 100% visibility parity gate (zero shadow rays)
  uint32_t shadow_rays_per_px = 1u;  // 1..2
  bool enable_transmittance = true;  // physically based thin-surface & Beer-Lambert subsurface transmittance
  float er_sun_ray_bias = 0.0f;      // live ER l_rayGenCB ray bias (m); 0 = fallback default (0.007 m)
  int debug_mode = 0;                // 0 = off, 1 = local lighting, 2 = shadow vis, 3 = light count heatmap

  D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;
  uint64_t tlas_frame = 0;
  RtHitScene* hit_scene = nullptr;
};

struct RtLocalHeroInputs {
  uint64_t frame = 0;

  ID3D12Resource* gbuf0 = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* gbuf1 = nullptr;
  ID3D12Resource* gbuf2 = nullptr;

  float pos_world[3] = {};
  float inv_r2 = 0.0f;
  float diff_color[3] = {};
  float inv_a = 1.0f;
  float spec_color[3] = {};
  bool is_spot = false;
  float view_to_light[16] = {};

  D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
  D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
  DXGI_FORMAT rt0_format = DXGI_FORMAT_R11G11B10_FLOAT;
  DXGI_FORMAT rt1_format = DXGI_FORMAT_R11G11B10_FLOAT;

  D3D12_VIEWPORT viewport = {};
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  float inv_proj[16] = {};
  float cam_mat[16] = {};
  float pre_exposure = 1.0f;

  bool trace_shadows = true;
  bool enable_transmittance = true;
  float er_sun_ray_bias = 0.0f;
  int debug_mode = 0;  // 0 = off, 1 = local lighting, 2 = shadow vis

  D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;
  uint64_t tlas_frame = 0;
  RtHitScene* hit_scene = nullptr;
};

class RtLocal {
 public:
  bool Init(ID3D12Device* device);
  void Shutdown();
  bool ready() const { return ready_.load(std::memory_order_acquire); }

  bool Run(ID3D12GraphicsCommandList* cmd, const RtLocalInputs& in);
  bool RunHero(ID3D12GraphicsCommandList* cmd, const RtLocalHeroInputs& in);

  // Returns the latest fullscreen debug visualization texture (PIXEL_SHADER_RESOURCE) when debug_mode != 0 ran.
  bool TryGetDebugOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                         uint32_t* out_h) const;

  std::string Status() const;

  std::atomic<uint64_t> runs{0};
  std::atomic<uint64_t> hero_runs{0};
  std::atomic<uint32_t> last_shadow_rays{1};

 private:
  struct PsoEntry {
    DXGI_FORMAT rt0_fmt = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT rt1_fmt = DXGI_FORMAT_UNKNOWN;
    bool hero = false;
    ID3D12PipelineState* pso = nullptr;
  };

  struct PassBindings {
    D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS cb0_va = 0;
    ID3D12Resource* gbuf0 = nullptr;
    ID3D12Resource* depth = nullptr;
    ID3D12Resource* gbuf1 = nullptr;
    ID3D12Resource* gbuf2 = nullptr;
    ID3D12Resource* light_indices = nullptr;
    ID3D12Resource* light_lookup = nullptr;
    ID3D12Resource* er_points = nullptr;
    ID3D12Resource* er_spots = nullptr;
    uint32_t idx_elems = 1u;
    uint32_t lk_elems = 1u;
    uint32_t pt_elems = 1u;
    uint32_t sp_elems = 1u;
    D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
    D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
    D3D12_VIEWPORT viewport = {};
    uint32_t debug_mode = 0u;
    uint64_t frame = 0;
  };

  ID3D12PipelineState* GetOrCreatePsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool hero);
  bool EnsureDebugTexLocked(uint32_t width, uint32_t height, uint64_t frame);
  void DispatchPassLocked(ID3D12GraphicsCommandList* cmd, ID3D12PipelineState* pso, const RtHitSceneView& hs,
                          D3D12_CPU_DESCRIPTOR_HANDLE pass_cpu, D3D12_GPU_DESCRIPTOR_HANDLE pass_gpu,
                          const PassBindings& b);
  void ShutdownLocked(std::vector<IUnknown*>* to_release);

  static constexpr uint32_t kRingSlots = 64;
  static constexpr uint32_t kCbStride = 512;
  static constexpr uint32_t kPassDescs = 15;  // t0..t13 (14 SRVs) + u0 (1 UAV)
  static constexpr uint64_t kRetireFrames = 6;

  mutable std::mutex mutex_;
  std::atomic<bool> ready_{false};
  ID3D12Device* device_ = nullptr;
  ID3D12RootSignature* root_sig_ = nullptr;
  std::vector<PsoEntry> psos_;
  ID3D12Resource* cb_ring_ = nullptr;
  uint8_t* cb_mapped_ = nullptr;
  uint32_t ring_cursor_ = 0;

  ID3D12Resource* debug_tex_ = nullptr;
  uint32_t debug_w_ = 0;
  uint32_t debug_h_ = 0;
  uint64_t debug_frame_ = 0;
  DeferredRetireQueue retired_;
  std::string init_error_;
};

}  // namespace erdlss
