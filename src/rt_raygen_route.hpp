// Native ray dispatch telemetry and optional scene diagnostics.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>
#include <reshade.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include "rt_settings.hpp"
#include "rt_debug_display.hpp"

namespace erdlss {

struct RtRayGenHost {
  std::function<bool(reshade::api::resource*, uint64_t*, uint64_t)> resolve_upload;
  std::function<void(reshade::api::resource, uint64_t frame)> retire_resource;
  std::function<void(reshade::log::level, const std::string&)> log;
  std::function<std::string(reshade::api::device*, reshade::api::resource)> describe_resource;
  std::function<void(reshade::api::command_list*, bool is_ao)> on_dispatch_rays_stage;
  // Optional hook invoked right after ER's sun shadow DispatchRays completes on `cmd_list`, while ER's RT pipeline,
  // global root signature (g_sceneCB b0, TLAS t64), and descriptor heap are still bound.
  std::function<void(reshade::api::command_list*, const void* er_raygen_record, uint64_t er_raygen_size,
                     const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& miss_table,
                     const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& hit_table,
                     const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& callable_table, uint32_t width,
                     uint32_t height)>
      on_after_sun_dispatch;
};

class RtRayGenRoute {
 public:
  void Shutdown(reshade::api::device* dev);

  // Raw native output for the debug display.
  bool TryGetAoCopy(reshade::api::device* dev, uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt,
                    uint32_t* out_width = nullptr, uint32_t* out_height = nullptr, bool* out_is_game_ao = nullptr);

  // Body of OnDispatchRays. Returns true if the game's original DispatchRays should be skipped.
  bool OnDispatchRays(reshade::api::command_list* cmd_list, ID3D12GraphicsCommandList4* native,
                      const D3D12_DISPATCH_RAYS_DESC& rays, uint64_t frame, const RtSettings& cfg, RtDebugView view,
                      const RtRayGenHost& host, bool skip_er_rtao = false, bool skip_er_sun = false);

  std::atomic<uint64_t> rays_dispatched{0};
  std::atomic<uint64_t> ao_copies{0};
  std::atomic<uint64_t> ao_copy_failed{0};
  // Live raygen telemetry for the overlay (updated on each DispatchRays).
  std::atomic<uint32_t> last_ao_width{0};
  std::atomic<uint32_t> last_ao_height{0};
  std::atomic<uint32_t> last_sun_width{0};
  std::atomic<uint32_t> last_sun_height{0};
  // Frame on which ER's native Sun Shadow RayGen was skipped (0 if it ran on the latest dispatch).
  std::atomic<uint64_t> last_sun_skipped_frame{0};
  // Live ER native l_rayGenCB ray bias & AO radius (meters; 0 if not yet read from ER).
  std::atomic<float> er_sun_ray_bias{0.0f};
  std::atomic<float> er_ao_ray_bias{0.0f};
  std::atomic<float> er_ao_ray_radius{0.0f};
  bool ErSunSkippedForFrame(uint64_t frame) const {
    const uint64_t sf = last_sun_skipped_frame.load(std::memory_order_relaxed);
    return sf != 0 && frame <= sf + 1ull;
  }
 private:
  static constexpr uint32_t kRayGenSlotBytes = 256;  // multiple of the 64-byte shader table alignment

  static reshade::api::resource BoundComputeUav(reshade::api::command_list* cmd_list, uint32_t reg);
  void ReadErRayGenCb(reshade::api::device* dev, const uint8_t* record, uint64_t record_size,
                      const RtRayGenHost& host);
  void CopyShadowOutput(reshade::api::command_list* cmd_list, uint32_t width, uint32_t height, uint64_t frame,
                        bool is_game_ao, const RtRayGenHost& host);
  std::atomic<bool> er_raygen_cb_logged_{false};
  std::mutex ao_mutex_;
  reshade::api::resource ao_copy_ = {0};
  uint32_t ao_copy_width_ = 0;
  uint32_t ao_copy_height_ = 0;
  bool ao_copy_is_game_ao_ = false;
  std::atomic<uint64_t> ao_copy_frame_{0};  // frame of the last copy + 1 (0: none)
};

}  // namespace erdlss
