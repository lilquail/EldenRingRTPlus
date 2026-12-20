// Diagnostic 1-frame dumper (`rtprop` / Developer button) for depth-writing static prop/terrain draws near the camera,
// logging VB/IB layout, b4/b5 world transforms, and distance to camera / nearest ER TLAS instance. Zero cost when idle.
// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>
#include <reshade.hpp>
#include <span>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace erdlss {

class RtPropBlas;

struct RtPropDumpDrawInput {
  std::string material;
  bool el_base = false;
  bool el_terr = false;
  bool reads_time = false;
  bool reads_forces = false;
  bool has_dither_fade = false;
  uint8_t pos_slot = 0xFF;
  uint16_t pos_offset = 0;
  uint32_t pos_format = 0;
  uint64_t vb_va = 0;
  uint64_t vb_avail = 0;
  uint32_t vb_stride = 0;
  uint32_t vb_heap = 0;
  uint64_t ib_va = 0;
  uint64_t ib_avail = 0;
  uint32_t ib_size = 0;
  uint32_t index_count = 0;
  uint32_t instance_count = 0;
  uint32_t first_index = 0;
  int32_t vertex_offset = 0;
  uint32_t first_instance = 0;
  uint64_t main_depth = 0;
  float cam[3] = {};
  bool cam_ok = false;
};

class RtPropDump {
 public:
  using ReadCbFn = std::function<bool(reshade::api::command_list*, reshade::api::shader_stage, uint32_t, uint32_t,
                                      void*, size_t, uint64_t*)>;
  using LogFn = std::function<void(const std::string&)>;

  bool Armed() const { return dump_frame_.load(std::memory_order_relaxed) != 0; }
  bool CapturingFrame(uint64_t frame) const { return dump_frame_.load(std::memory_order_relaxed) == frame; }

  void Arm(uint64_t next_frame, const char* status_text = nullptr);
  std::string StatusText() const;

  void CaptureDraw(reshade::api::command_list* cmd_list, const RtPropDumpDrawInput& in, const RtPropBlas& prop_blas,
                   const ReadCbFn& read_cb);
  void CaptureTlasInstances(std::span<const D3D12_RAYTRACING_INSTANCE_DESC> instances);
  void FlushIfReady(uint64_t frame, const std::filesystem::path& addon_dir, const float cam[3], bool cam_ok,
                    const RtPropBlas& prop_blas, const LogFn& log_info);

 private:
  struct DrawSample : RtPropDumpDrawInput {
    const char* cat = "Other";
    uint32_t rt_count = 0;
    bool has_b4 = false, has_b5 = false, has_t25 = false, is_dyn_ib = false;
    float dither_alpha = -1.0f;
    uint64_t b4_size = 0, b5_size = 0;
    uint32_t t25_heap = 0;
    int32_t idx_offset = 0;
    uint32_t indirect_idx = 0;
    int32_t obj_base = -1;
    float b4_pos[3] = {};
    float b4_scale[3] = {};
    float b5_pos[3] = {};
    float b5_scale[3] = {};
    float b4_b5_d3x3 = -1.0f;
    float b4_det = 0.0f;
    float b5_det = 0.0f;
    std::string b5_extra;
    std::string b4_extra;
    float cam_dist = 1e9f;
  };
  struct TlasSample {
    float pos[3] = {};
    uint64_t blas_va = 0;
    uint32_t mask = 0;
  };

  std::atomic<uint64_t> dump_frame_{0};
  mutable std::mutex mutex_;
  std::vector<DrawSample> samples_;
  std::vector<TlasSample> tlas_pos_;
  std::string status_;
};

}  // namespace erdlss
