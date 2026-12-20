// Physical Direct Sun pass (SM 6.6) replacing Elden Ring's GXLightAcc_DDirLightShadowed1 in-place:
// - ER visibility mode: zero rays, shades with ER's t32.a sun shadow mask + canonical RtEvalSunBrdf.
// - RT visibility mode: DXR 1.1 inline RayQuery (mask 0x02, full-distance UV alpha, ER-matched back-face culling
//   + live l_rayGenCB bias, explicit ER fallback on unresolved metadata) with fullscreen visibility & ER-diff debug.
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

struct RtSunInputs {
  D3D12_GPU_VIRTUAL_ADDRESS cb_light_va = 0;  // ER live cbLight (b5) GPU VA (>= 224 bytes, 256B aligned)
  uint32_t cb_light_size = 0;                 // Valid byte range of ER cbLight CBV (<= 65536, multiple of 256)
  uint64_t frame = 0;

  ID3D12Resource* gbuf0 = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* gbuf1 = nullptr;
  ID3D12Resource* gbuf2 = nullptr;
  ID3D12Resource* shadow_ao = nullptr;  // ER t32 g_ShadowTexture (.a = sun visibility)

  D3D12_CPU_DESCRIPTOR_HANDLE diff_rtv = {};
  D3D12_CPU_DESCRIPTOR_HANDLE spec_rtv = {};
  DXGI_FORMAT rt0_format = DXGI_FORMAT_R11G11B10_FLOAT;
  DXGI_FORMAT rt1_format = DXGI_FORMAT_R11G11B10_FLOAT;

  D3D12_VIEWPORT viewport = {};
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  float inv_proj[16] = {};
  float cam_mat[16] = {};
  float shadow_color[3] = {1.0f, 1.0f, 1.0f};
  float dyn_scale[2] = {1.0f, 1.0f};
  float pre_exposure = 1.0f;

  // Full angular diameter of the sun disk (real sun = 0.53 deg -> 0.265 deg half-angle radius).
  // 0.0 deg = hard sun shadow rays (specular still uses physical 0.53 deg minimum disk).
  float angular_diameter_deg = 0.53f;
  bool drop_fake_fill = false;
  bool enable_transmittance = true;

  // RT visibility inputs (when trace_visibility == true and tlas_va != 0 and hit_scene is ready + alpha_ready).
  bool trace_visibility = false;
  bool native_instances_only = false;
  bool er_sun_skipped = false;  // true when ER's native Sun Shadow RayGen is bypassed (do not read stale t32.a!)
  float er_sun_ray_bias = 0.0f;  // live ER l_rayGenCB.dirShadowRayLengthRange.x (m); 0 = fallback default (0.007 m)
  float max_ray_dist = 0.0f;     // 0 = All / unlimited (100,000 m)
  int debug_mode = 0;  // 0 = off, 1 = RT sun vis, 2 = Vis Diff vs ER
  D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;
  uint64_t tlas_frame = 0;
  RtHitScene* hit_scene = nullptr;
};

class RtSun {
 public:
  static constexpr uint32_t kErDirLightSetStride = 224u;
  static constexpr uint32_t kMaxErDirLightGroups = 256u;

  bool Init(ID3D12Device* device);
  void Shutdown();
  bool ready() const { return ready_.load(std::memory_order_acquire); }

  bool Run(ID3D12GraphicsCommandList* cmd, const RtSunInputs& in);

  // Returns the latest fullscreen debug visualization texture (PIXEL_SHADER_RESOURCE) when debug_mode != 0 ran.
  bool TryGetDebugOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                         uint32_t* out_h) const;

  bool TracedRecently(uint64_t frame) const {
    const uint64_t lt = last_traced_frame.load(std::memory_order_relaxed);
    return lt != 0 && frame <= lt + 3ull;
  }

  std::string Status() const;

  std::atomic<uint64_t> runs{0};
  std::atomic<uint64_t> traced_runs{0};
  std::atomic<uint64_t> last_traced_frame{0};
  std::atomic<bool> last_was_traced{false};
  std::atomic<float> last_angular_deg{0.53f};
  std::atomic<float> last_culled_bias{0.007f};
  std::atomic<bool> last_bias_from_er{false};

 private:
  struct PsoEntry {
    DXGI_FORMAT rt0_fmt = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT rt1_fmt = DXGI_FORMAT_UNKNOWN;
    bool traced = false;
    ID3D12PipelineState* pso = nullptr;
  };

  ID3D12PipelineState* GetOrCreatePsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool traced);
  bool EnsureDebugTexLocked(uint32_t width, uint32_t height, uint64_t frame);
  void ShutdownLocked(std::vector<IUnknown*>* to_release);

  static constexpr uint32_t kRingSlots = 64;
  static constexpr uint32_t kCbStride = 256;
  static constexpr uint32_t kErVisDescsPerSlot = 6;   // b1 (cbLight CBV) + t0..t4 (gbuf0, depth, gbuf1, gbuf2, shadowAo)
  static constexpr uint32_t kTracePassDescs = 13;     // b1 (cbLight CBV) + t0..t10 (11 SRVs) + u0 (1 UAV) in shared_heap
  static constexpr uint64_t kRetireFrames = 8;

  std::atomic<bool> ready_{false};
  mutable std::mutex mutex_;

  ID3D12Device* device_ = nullptr;
  ID3D12RootSignature* root_sig_er_ = nullptr;
  ID3D12RootSignature* root_sig_trace_ = nullptr;
  std::vector<PsoEntry> psos_;
  ID3D12Resource* cb_ring_ = nullptr;
  uint8_t* cb_mapped_ = nullptr;
  ID3D12DescriptorHeap* srv_heap_ = nullptr;
  uint32_t srv_inc_ = 0;
  uint32_t ring_cursor_ = 0;

  // Lazy fullscreen debug texture (allocated only when debug_mode != 0; rest state PIXEL_SHADER_RESOURCE).
  ID3D12Resource* debug_tex_ = nullptr;
  uint32_t debug_w_ = 0;
  uint32_t debug_h_ = 0;
  uint64_t debug_frame_ = 0;
  DeferredRetireQueue retired_;

  std::string init_error_;
};

}  // namespace erdlss
