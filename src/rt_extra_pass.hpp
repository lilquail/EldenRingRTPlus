// Dispatches diagnostic ray queries inside the native RT pipeline.
//
// Runs right after ER's sun shadow DispatchRays on the same command list, reusing ER's bound RT state object,
// global root signature (g_sceneCB b0, TLAS t64), and descriptor heap. Writes to a private RWByteAddressBuffer
// bound via our extended local root signature (u0, space1) and copies it into a Texture2D for display,
// leaving ER's u0 shadow output and descriptor bindings completely untouched.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_pipeline.hpp"

namespace erdlss {

struct ExtraPassDesc {
  RtExport shader = RtExport::kDebugInstances;
  uint32_t width = 0;
  uint32_t height = 0;
  DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;
  uint32_t param2 = 0;  // passed in ExtraPassCB.g_param2 (b0, space1); overridden with stats offset if enable_stats
  uint32_t param3 = 0;  // passed in ExtraPassCB.g_param3 (b0, space1); overridden with category offset if category_tex
  bool enable_stats = false;  // zeroes 16-uint tail of uav_buf_, passes its offset in g_param2, reads back asynchronously

  // Optional R8_UNORM per-pixel category texture (in RENDER_TARGET state): copied into uav_buf_ at g_param3 before
  // DispatchRays, transitioned back to RENDER_TARGET, and cleared to 0 via category_rtv for the next frame.
  ID3D12Resource* category_tex = nullptr;
  D3D12_CPU_DESCRIPTOR_HANDLE category_rtv = {};

  // TLAS GPU VA bound to local t0, space1 (either ER's TLAS or our extended second TLAS).
  D3D12_GPU_VIRTUAL_ADDRESS tlas_va = 0;

  // ER's sun raygen shader record (32-byte ID + ER local root arguments) and original SBT tables.
  const void* er_raygen_record = nullptr;
  uint64_t er_raygen_size = 0;
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE miss_table = {};
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE hit_table = {};
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE callable_table = {};
};

class RtExtraPass {
 public:
  void Shutdown();

  // Dispatches `desc.shader` on `cmd` and copies its output buffer into the owned Texture2D.
  // Lazily allocates GPU resources on first active call; zero cost when not called.
  bool Dispatch(ID3D12Device* device, ID3D12GraphicsCommandList4* cmd, uint64_t frame, const ExtraPassDesc& desc);

  // Retrieves the Texture2D produced on `frame` (already in PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE state).
  bool TryGetOutput(uint64_t frame, ID3D12Resource** out_tex, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                    uint32_t* out_h) const;

  static constexpr uint32_t kStatsCount = 16;

  // Returns the latest completed 16-uint GPU stats counter block (e.g. missing-TLAS pixel counts); false if none yet.
  bool TryGetStats(uint32_t out[kStatsCount]) const;

  // Clears cached missing-TLAS stats (call when leaving kMissing or when RT is inactive).
  void ClearStats();

  // Reads the most recently written stats slot immediately (for synchronous GPU tests after WaitQueue).
  bool TryReadLatestStatsNow(uint32_t out[kStatsCount]) const;

  std::string Status() const;

  std::atomic<uint64_t> dispatches{0};
  std::atomic<uint64_t> failures{0};

 private:
  static constexpr uint32_t kRingSlots = 16;
  static constexpr uint32_t kRingSlotBytes = 256;
  static constexpr uint32_t kRingZeroOffset = kRingSlots * kRingSlotBytes;
  static constexpr uint32_t kStatsSlots = 4;
  static constexpr uint32_t kStatsBytes = kStatsCount * sizeof(uint32_t);
  static constexpr uint64_t kRetireFrames = 6;

  static uint32_t BytesPerPixel(DXGI_FORMAT fmt);
  bool EnsureRingLocked(ID3D12Device* device);
  bool EnsureOutputLocked(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, bool need_cat,
                          uint64_t frame);
  bool EnsureStatsRbLocked(ID3D12Device* device);

  mutable std::mutex mutex_;
  ID3D12Resource* ring_ = nullptr;
  uint8_t* ring_mapped_ = nullptr;
  uint32_t ring_next_ = 0;

  ID3D12Resource* uav_buf_ = nullptr;
  ID3D12Resource* output_tex_ = nullptr;
  uint32_t out_w_ = 0;
  uint32_t out_h_ = 0;
  uint32_t out_row_pitch_ = 0;
  uint32_t stats_offset_ = 0;
  uint32_t cat_offset_ = 0;
  uint32_t cat_row_pitch_ = 0;
  DXGI_FORMAT out_fmt_ = DXGI_FORMAT_UNKNOWN;
  uint64_t out_frame_ = 0;  // last written frame + 1 (0 = none)

  ID3D12Resource* stats_rb_ = nullptr;
  uint32_t stats_next_ = 0;
  uint32_t stats_latest_slot_ = 0;
  uint64_t stats_slot_frame_[kStatsSlots] = {};
  uint32_t last_stats_[kStatsCount] = {};
  bool has_stats_ = false;

  DeferredRetireQueue retired_;
  std::string status_ = "idle";
};

}  // namespace erdlss
