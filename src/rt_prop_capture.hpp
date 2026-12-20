// Hot-path G-buffer rigid static prop capture for RtPropBlas, with per-command-list upload-heap map caching,
// SSE4.1 MOVNTDQA write-combined reads, and batched RecordDraws submission. Zero overhead when disabled.
// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>
#include <reshade.hpp>

#include <cstdint>
#include <vector>

#include "rt_prop_blas.hpp"

namespace erdlss {

// Exact PS texture registers for opaque G-buffer variants. color[0] may be a
// packed linear map, all other colors are sRGB. Negative indices mean absent.
struct RtPropMaps {
  uint32_t registers = 0, count = 0;
  int colors[4] = {}, surfaces[4] = {};
  int mask = -1, detail = -1, overlay = -1;
};

constexpr RtPropMaps PropMaps(RtPropShader shader) {
  using S = RtPropShader;
  switch (shader) {
    case S::kCheapA:
    case S::kCheapC: return {1, 1, {0}, {-1}};
    case S::kAmsn: return {2, 1, {1}, {0}};
    case S::kOverlayN: return {3, 1, {2}, {1}};
    case S::kOverlayAN: return {4, 1, {3}, {2}, -1, -1, 1};
    case S::kMb2N: return {5, 2, {2, 3}, {0, 1}, -1, 4};
    case S::kMb2AN: return {7, 2, {2, 3}, {0, 1}, -1, 4, 6};
    case S::kMb3: return {7, 3, {6, 4, 0}, {2, 1, 5}, -1, 3};
    case S::kMb3MaskN2: return {10, 3, {1, 3, 9}, {6, 7, 2}, 0, 4};
    case S::kMb4MaskN2: return {12, 4, {1, 5, 11, 2}, {8, 9, 3, 4}, 0, 6};
    case S::kMb4FarAN: return {3, 1, {1}, {2}, 0};
    case S::kMb4MaskAN:
    case S::kMb4Ch2MaskAN: return {12, 4, {1, 6, 11, 2}, {8, 9, 4, 5}, 0, 7, 3};
    default: return {};
  }
}

struct RtPropMaterialInfo {
  bool eligible_base = false;
  bool eligible_terrain = false;
  bool has_dither_fade = false;
  RtPropShader shader = RtPropShader::kUnknown;
  uint16_t uv_offset = 0;
  uint8_t pos_slot = 0xFF;
  uint16_t pos_offset = 0;
};

struct RtPropBoundVb {
  uint64_t va = 0;
  uint64_t avail = 0;
  uint32_t stride = 0;
};

struct RtPropCaptureDraw {
  uint64_t pipeline = 0;
  uint64_t index_va = 0;
  uint64_t index_avail = 0;
  uint32_t index_size = 0;
  RtPropBoundVb vbs[4] = {};
  uint32_t bound_rt_count = 0;
  uint64_t bound_dsv_res = 0;
  uint64_t main_depth = 0;
  uint32_t index_count = 0;
  uint32_t instance_count = 0;
  uint32_t first_index = 0;
  int32_t vertex_offset = 0;
  uint32_t first_instance = 0;

  // Returns null for invalid position streams and meshes excluded from the expanded TLAS.
  const RtPropBoundVb* StaticPropVertices(const RtPropMaterialInfo& mat) const;
};

struct RtPropCaptureHost {
  RtPropBlas* prop_blas = nullptr;
  RtHitScene* hit_scene = nullptr;
  uint64_t frame = 0;
  bool include_terrain = false;
  bool profile_cpu = false;
  bool (*lookup_material)(uint64_t pipeline, RtPropMaterialInfo* out) = nullptr;
  bool (*read_camera_pos)(float out[3]) = nullptr;
};

struct RtPropCmdCache {
  struct MappedUpload {
    ID3D12Resource* res = nullptr;
    const uint8_t* ptr = nullptr;
    uint64_t size = 0;
  };

  uint64_t mat_pipe = 0;
  RtPropMaterialInfo mat = {};
  uint64_t last_dyn_ib_va = 0;
  bool last_dyn_ib = false;
  std::vector<MappedUpload> maps;
  std::vector<uint8_t> b4_buf;
  std::vector<uint8_t> b5_buf;
  std::vector<PropDrawRecord> draws;
  uint64_t draws_frame = 0;

  void FlushDraws(RtPropBlas& prop_blas, bool profile_cpu);
  void Cleanup(RtPropBlas& prop_blas, bool flush_draws, bool profile_cpu);
  void ResetPreserveCapacity();
  const uint8_t* MapUploadCached(reshade::api::resource buf, uint64_t offset, uint64_t size);
};

// Captures eligible G-buffer rigid static prop draws (VB/IB + b4/b5-verified world 3x4 transform) into `cache`.
void CapturePropForBlas(reshade::api::command_list* cmd_list, RtPropCmdCache& cache, const RtPropCaptureDraw& draw,
                        const RtPropCaptureHost& host);

}  // namespace erdlss
