// Off-Screen Secondary-Hit Surface & Emission Cache (RtSurfaceCache) D3D12 runtime module (SM 6.6).
// Captures sparse (1 pixel per 8x8 tile) visible G-buffer materials in LightAcc and raw t8 emission in Composite
// into parity-indexed staging buffers, pairs them strictly by producer frame & coordinate hash, and publishes a
// read-only 32-byte-per-slot 5 cm surface table via deterministic two-pass single-winner election (Vote -> Publish).
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <cstdint>
#include <string>

#include "d3d12_util.hpp"

namespace erdlss {

struct SurfaceCacheConfig {
  uint32_t capacity = 262144u;  // 262,144 * 32 B = 8 MiB table (+ 1 MiB winner rank).
};

struct SurfaceCacheView {
  ID3D12Resource* table = nullptr;  // StructuredBuffer<RtSurfaceRecord> (stride 32 B, NON_PIXEL_SHADER_RESOURCE)
  uint32_t capacity = 0u;
  bool valid = false;
};

struct SurfaceObserveDeferredInputs {
  ID3D12Resource* gbuf_normal = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* gbuf1 = nullptr;  // optional metalness/smoothness
  ID3D12Resource* gbuf2 = nullptr;  // linear baseColor (required)
  float inv_view_proj[16] = {};
  float cam_pos[3] = {};
  float origin_accum[3] = {};
  float depth_scale = 0.0f;
  float depth_bias = 1.0f;
  float pre_exposure = 1.0f;
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  uint64_t frame = 0;
};

struct SurfaceObserveEmissiveInputs {
  ID3D12Resource* emissive = nullptr;  // Composite t8 (may be nullptr -> marks invalid/unknown for this frame)
  uint32_t active_width = 0;
  uint32_t active_height = 0;
  uint64_t frame = 0;
};

class RtSurfaceCache {
 public:
  static constexpr uint32_t kRecordStride = 32u;
  static constexpr uint32_t kSurfSampleStride = 32u;
  static constexpr uint32_t kEmisSampleStride = 16u;
  static constexpr uint32_t kRingSlots = 64u;
  static constexpr uint32_t kSrvCount = 7u;  // t0..t6
  static constexpr uint32_t kUavCount = 4u;  // u0..u3
  static constexpr uint32_t kDescriptorsPerSlot = kSrvCount + kUavCount;
  static constexpr uint32_t kRetireFrames = 6u;

  RtSurfaceCache() = default;
  ~RtSurfaceCache();
  RtSurfaceCache(const RtSurfaceCache&) = delete;
  RtSurfaceCache& operator=(const RtSurfaceCache&) = delete;

  bool Init(ID3D12Device* device, const SurfaceCacheConfig& cfg = {});
  void Shutdown();

  // Zeroes table, winner ranks, and staging slots (on init, discontinuity, reload, or manual clear).
  bool Clear(ID3D12GraphicsCommandList* cmd);

  // Records 1/64th-res (8x8 tile) visible surface observation for `in.frame` into parity staging slot.
  bool ObserveDeferred(ID3D12GraphicsCommandList* cmd, const SurfaceObserveDeferredInputs& in,
                       std::vector<IUnknown*>* out_release = nullptr);

  // Records 1/64th-res (8x8 tile) raw t8 emission for `in.frame` into parity staging slot.
  bool ObserveEmissive(ID3D12GraphicsCommandList* cmd, const SurfaceObserveEmissiveInputs& in,
                       std::vector<IUnknown*>* out_release = nullptr);

  // Joins the previous producer frame's deferred & emission staging slots, runs deterministic Vote -> Publish,
  // and transitions the published surface table to NON_PIXEL_SHADER_RESOURCE (strictly read-only during tracing).
  bool PublishPrevious(ID3D12GraphicsCommandList* cmd, uint64_t cur_frame);

  // Transitions the published surface table to NON_PIXEL_SHADER_RESOURCE (for read-only binding without publish).
  void BeginQuery(ID3D12GraphicsCommandList* cmd);

  void WriteQueryDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE srv_table) const;

  SurfaceCacheView View() const;
  bool IsReady() const { return ready_; }
  uint32_t Capacity() const { return capacity_; }
  uint64_t Publishes() const { return publishes_; }

 private:
  struct ProducerSlot {
    uint64_t frame = 0;
    uint32_t active_w = 0;
    uint32_t active_h = 0;
    uint32_t tiles_w = 0;
    uint32_t tiles_h = 0;
    float inv_pre_exposure = 1.0f;
  };

  bool EnsureStagingCapacity(uint32_t tiles_w, uint32_t tiles_h, uint64_t frame,
                             std::vector<IUnknown*>* out_release = nullptr);
  uint32_t AllocRingSlot();
  void EnsureTableState(ID3D12GraphicsCommandList* cmd, D3D12_RESOURCE_STATES want);
  void EnsureSurfStagingState(ID3D12GraphicsCommandList* cmd, uint32_t idx, D3D12_RESOURCE_STATES want);
  void EnsureEmisStagingState(ID3D12GraphicsCommandList* cmd, uint32_t idx, D3D12_RESOURCE_STATES want);

  ID3D12Device* device_ = nullptr;
  ID3D12RootSignature* rs_ = nullptr;
  ID3D12PipelineState* clear_pso_ = nullptr;
  ID3D12PipelineState* observe_def_pso_ = nullptr;
  ID3D12PipelineState* observe_emis_pso_ = nullptr;
  ID3D12PipelineState* vote_pso_ = nullptr;
  ID3D12PipelineState* publish_pso_ = nullptr;
  ID3D12DescriptorHeap* heap_ = nullptr;
  ID3D12Resource* cb_ring_ = nullptr;
  uint8_t* cb_mapped_ = nullptr;
  uint32_t srv_inc_ = 0;
  uint32_t ring_next_ = 0;

  ID3D12Resource* table_ = nullptr;
  ID3D12Resource* winner_rank_ = nullptr;
  ID3D12Resource* staging_surf_[2] = {};
  ID3D12Resource* staging_emis_[2] = {};
  D3D12_RESOURCE_STATES table_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  D3D12_RESOURCE_STATES staging_surf_state_[2] = {D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
  D3D12_RESOURCE_STATES staging_emis_state_[2] = {D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS};

  uint32_t capacity_ = 0;
  uint32_t staging_tile_cap_ = 0;
  ProducerSlot deferred_slot_[2] = {};
  uint64_t last_published_producer_ = 0;
  uint64_t publishes_ = 0;
  DeferredRetireQueue retired_;
  bool ready_ = false;
};

}  // namespace erdlss
