// Vanilla+ Full-Res RTAO & RT GGX Reflections Backend (RtIndirect, SM 6.6 + float16_t).
// Owns optional RtSurfaceCache (5 cm static material/emission), Layer 1 Screen History (prev_hdr + prev_depth),
// full-res 1-ray/px closest-hit RTAO (modulating ER's unoccluded t6 diffuse IBL & fallback specular IBL),
// and full-res Heitz VNDF + Turquin multi-scatter GGX reflections + DLSS-RR SpecularHitDistance.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_surface_cache.hpp"

namespace erdlss {

class RtEnvMap;
class RtHitScene;
class RtTimer;

struct RtIndirectCompositeInputs {
  ID3D12Resource* diff_post_albedo = nullptr;  // ER Composite t6 (post-albedo diffuse HDR, pre-exposed)
  ID3D12Resource* emissive = nullptr;          // ER Composite t8 (raw emission HDR, pre-exposed; optional)
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  float pre_exposure = 1.0f;
  bool use_surface_cache = true;
  uint64_t frame = 0;
};

struct RtDeferredInputs {
  D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;
  uint64_t tlas_frame = 0;
  uint64_t frame = 0;

  ID3D12Resource* gbuf0 = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* gbuf1 = nullptr;
  ID3D12Resource* gbuf2 = nullptr;
  ID3D12Resource* er_diffuse_ibl = nullptr;  // ER GXLightDeferredAO t6 (unoccluded diffuse IBL, pre-exposed)

  D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
  D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
  DXGI_FORMAT rt0_format = DXGI_FORMAT_R11G11B10_FLOAT;
  DXGI_FORMAT rt1_format = DXGI_FORMAT_R11G11B10_FLOAT;
  D3D12_VIEWPORT viewport = {};
  uint32_t active_width = 0;
  uint32_t active_height = 0;

  float inv_proj[16] = {};
  float view_mat[12] = {};
  float cam_mat[16] = {};
  float origin_accum[3] = {};
  float pre_exposure = 1.0f;

  // Full-Res First-Hit Binary RTAO controls (RT[0] + RT[1] fallback specular)
  bool ao_enabled = false;
  float ao_radius = 6.0f;       // first-hit binary AO ray length (1..30 m, scales up to 150 m on distant landmarks)
  float ao_strength = 1.0f;     // occlusion depth (0 = unoccluded, 1 = full occlusion)
  float er_ao_ray_bias = 0.0f;  // live ER l_rayGenCB.l_aoRayLengthRange.x (m); 0 = 0.015 m default

  // Opaque GGX Reflections controls (RT[1])
  bool refl_enabled = false;
  float refl_blend = 1.0f;           // 0..1 blend over ER RT[1] specular IBL
  float refl_max_roughness = 0.65f;  // perceptual roughness cutoff (0.05..1.00; >=0.995 traces all)
  float refl_max_ray_dist = 200.0f;  // reflection ray tmax (m)
  int refl_debug_mode = 0;           // 0=normal, 1=raw reflections, 2=hit source, 3=perfect mirror (fullscreen)

  // Shared options
  bool use_alpha_test = true;
  bool use_screen_history = true;  // Layer 1 Screen History for Reflections
  bool use_surface_cache = true;
  bool drop_fake_fill = false;

  // Shared scene providers
  RtHitScene* hit_scene = nullptr;
  RtEnvMap* env_map = nullptr;
  RtTimer* timer = nullptr;
};

class RtIndirect {
 public:
  bool Init(ID3D12Device* device);
  void Shutdown();
  bool ready() const { return ready_.load(std::memory_order_acquire); }

  // Captures pre-fog diffuse+emissive HDR (t6+t8) into prev_hdr_ and optionally feeds RtSurfaceCache::ObserveEmissive.
  bool CaptureComposite(ID3D12GraphicsCommandList* cmd, const RtIndirectCompositeInputs& in, RtTimer* timer = nullptr);

  // Updates optional RtSurfaceCache, traces enabled Full-Res RTAO (RT[0]+RT[1]) and/or GGX Reflections (RT[1]),
  // and snapshots reversed-Z depth for next frame's Layer 1 Screen History.
  bool RunDeferred(ID3D12GraphicsCommandList* cmd, const RtDeferredInputs& in);

  // Requests a GPU clear of SurfaceCache on the next RunDeferred call.
  void RequestClearCaches() { clear_requested_.store(true, std::memory_order_release); }

  bool AoRanRecently(uint64_t frame) const {
    const uint64_t last = last_ao_frame_.load(std::memory_order_acquire);
    return last != 0 && frame <= last + 3ull;
  }

  bool TryGetAoOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                      uint32_t* out_h) const;
  bool TryGetReflOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                        uint32_t* out_h) const;
  bool TryGetSpecularHitDistance(uint64_t frame, ID3D12Resource** out_res, uint32_t expected_w = 0,
                                 uint32_t expected_h = 0, uint64_t* out_frame = nullptr) const;
  std::string Status() const;

  std::atomic<uint64_t> ao_runs{0};
  std::atomic<uint64_t> refl_runs{0};
  std::atomic<uint64_t> comp_caps{0};
  std::atomic<float> last_ao_radius{6.0f};

 private:
  struct BlitPsoEntry {
    DXGI_FORMAT rt0_fmt = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT rt1_fmt = DXGI_FORMAT_UNKNOWN;
    bool dual_ao = false;
    ID3D12PipelineState* pso = nullptr;
  };

  bool EnsureRenderTargetsLocked(uint32_t w, uint32_t h, uint64_t frame, std::vector<IUnknown*>* to_release);
  ID3D12PipelineState* GetOrCreateBlitPsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool dual_ao);
  uint32_t AllocLocalDescsLocked(uint32_t count, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                                 D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu);
  void ShutdownLocked(std::vector<IUnknown*>* to_release);

  static constexpr uint32_t kCbRingSlots = 128;
  static constexpr uint32_t kCbStride = 512;
  static constexpr uint32_t kLocalHeapDescs = 4096;
  static constexpr uint32_t kMissRecStride = 64;

  std::atomic<bool> ready_{false};
  std::atomic<bool> clear_requested_{false};
  std::atomic<uint64_t> last_ao_frame_{0};
  std::atomic<uint64_t> last_refl_frame_{0};
  mutable std::mutex mutex_;

  ID3D12Device* device_ = nullptr;
  uint32_t srv_inc_ = 0;

  RtSurfaceCache surf_;

  ID3D12RootSignature* cap_rs_ = nullptr;
  ID3D12PipelineState* cap_comp_pso_ = nullptr;
  ID3D12PipelineState* cap_depth_pso_ = nullptr;

  ID3D12RootSignature* trace_rs_ = nullptr;
  ID3D12PipelineState* ao_trace_pso_ = nullptr;
  ID3D12PipelineState* refl_trace_pso_ = nullptr;
  ID3D12PipelineState* refl_shade_pso_ = nullptr;

  ID3D12RootSignature* args_rs_ = nullptr;
  ID3D12PipelineState* refl_args_pso_ = nullptr;
  ID3D12CommandSignature* dispatch_cmd_sig_ = nullptr;

  ID3D12RootSignature* blit_rs_ = nullptr;
  std::vector<BlitPsoEntry> blit_psos_;

  ID3D12DescriptorHeap* local_heap_ = nullptr;
  uint32_t local_heap_cursor_ = 0;

  ID3D12Resource* cb_ring_ = nullptr;
  uint8_t* cb_mapped_ = nullptr;
  uint32_t cb_cursor_ = 0;

  // Owned per-resolution textures
  uint32_t tex_w_ = 0;
  uint32_t tex_h_ = 0;
  ID3D12Resource* ao_out_ = nullptr;         // resting state: PIXEL_SHADER_RESOURCE (rgba = ao)
  ID3D12Resource* refl_out_ = nullptr;       // resting state: PIXEL_SHADER_RESOURCE
  ID3D12Resource* spec_hit_dist_ = nullptr;  // resting state: NON_PIXEL_SHADER_RESOURCE (R16_FLOAT for DLSS-RR)
  ID3D12Resource* prev_hdr_ = nullptr;       // resting state: NON_PIXEL_SHADER_RESOURCE
  ID3D12Resource* prev_depth_ = nullptr;     // resting state: NON_PIXEL_SHADER_RESOURCE
  ID3D12Resource* miss_queue_ = nullptr;     // resting state: UNORDERED_ACCESS (w * h * 64B)
  ID3D12Resource* miss_meta_ = nullptr;      // resting state: UNORDERED_ACCESS (64B; COPY_DEST until first zero)
  ID3D12Resource* dispatch_args_ = nullptr;  // resting state: INDIRECT_ARGUMENT (64B)
  uint32_t miss_queue_cap_ = 0;
  bool miss_meta_inited_ = false;
  DeferredRetireQueue retired_;

  // Layer 1 previous-frame camera + floating-origin metadata
  bool has_prev_depth_ = false;
  uint64_t prev_hdr_frame_ = 0;
  uint64_t prev_depth_frame_ = 0;
  uint32_t prev_active_w_ = 0;
  uint32_t prev_active_h_ = 0;
  uint32_t last_ao_active_w_ = 0;
  uint32_t last_ao_active_h_ = 0;
  uint32_t last_refl_active_w_ = 0;
  uint32_t last_refl_active_h_ = 0;
  float prev_view_proj_[16] = {};
  float prev_cam_pos_[3] = {};
  float prev_origin_accum_[3] = {};
  float prev_depth_scale_ = 0.0f;
  float prev_depth_bias_ = 1.0f;

  std::string init_error_;
};

}  // namespace erdlss
