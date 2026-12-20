// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_extra_pass.hpp"

#include <cstring>

#include "d3d12_util.hpp"

namespace erdlss {

uint32_t RtExtraPass::BytesPerPixel(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
      return 4;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
      return 8;
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
      return 16;
    default:
      return 0;
  }
}

void RtExtraPass::Shutdown() {
  DeferredReleaseList to_release;
  std::lock_guard lock(mutex_);
  if (ring_ != nullptr) {
    ring_->Unmap(0, nullptr);
    to_release.Take(ring_);
    ring_mapped_ = nullptr;
  }
  to_release.Take(uav_buf_);
  to_release.Take(output_tex_);
  to_release.Take(stats_rb_);
  retired_.DrainInto(&to_release.items);
  out_w_ = out_h_ = out_row_pitch_ = stats_offset_ = cat_offset_ = cat_row_pitch_ = 0;
  out_fmt_ = DXGI_FORMAT_UNKNOWN;
  out_frame_ = 0;
  stats_next_ = 0;
  stats_latest_slot_ = 0;
  std::memset(stats_slot_frame_, 0, sizeof(stats_slot_frame_));
  std::memset(last_stats_, 0, sizeof(last_stats_));
  has_stats_ = false;
  status_ = "shut down";
}

bool RtExtraPass::EnsureRingLocked(ID3D12Device* device) {
  if (ring_ != nullptr && ring_mapped_ != nullptr) return true;
  ring_ = CreateBuffer(device, static_cast<UINT64>(kRingZeroOffset) + kStatsBytes, D3D12_HEAP_TYPE_UPLOAD,
                       D3D12_RESOURCE_STATE_GENERIC_READ);
  if (ring_ == nullptr) {
    status_ = "upload ring creation failed";
    return false;
  }
  void* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  if (FAILED(ring_->Map(0, &none, &mapped)) || mapped == nullptr) {
    retired_.Push(0, ring_);
    ring_ = nullptr;
    status_ = "upload ring map failed";
    return false;
  }
  ring_mapped_ = static_cast<uint8_t*>(mapped);
  std::memset(ring_mapped_ + kRingZeroOffset, 0, kStatsBytes);
  return true;
}

bool RtExtraPass::EnsureStatsRbLocked(ID3D12Device* device) {
  if (stats_rb_ != nullptr) return true;
  stats_rb_ = CreateBuffer(device, static_cast<UINT64>(kStatsSlots) * kStatsBytes, D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  if (stats_rb_ == nullptr) {
    status_ = "stats readback creation failed";
    return false;
  }
  return true;
}

bool RtExtraPass::EnsureOutputLocked(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format,
                                     bool need_cat, uint64_t frame) {
  const uint32_t bpp = BytesPerPixel(format);
  if (width == 0 || height == 0 || bpp == 0) return false;
  if (uav_buf_ != nullptr && output_tex_ != nullptr && out_w_ == width && out_h_ == height && out_fmt_ == format &&
      (!need_cat || cat_offset_ != 0)) {
    return true;
  }
  if (uav_buf_ != nullptr) {
    retired_.Push(frame, uav_buf_);
    uav_buf_ = nullptr;
  }
  if (output_tex_ != nullptr) {
    retired_.Push(frame, output_tex_);
    output_tex_ = nullptr;
  }
  out_w_ = out_h_ = out_row_pitch_ = stats_offset_ = cat_offset_ = cat_row_pitch_ = 0;
  out_fmt_ = DXGI_FORMAT_UNKNOWN;
  out_frame_ = 0;

  const uint32_t row_pitch = AlignUp32(width * bpp, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
  const uint32_t stats_offset = AlignUp32(row_pitch * height, 256u);
  const uint32_t cat_pitch = need_cat ? AlignUp32(width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) : 0u;
  const uint32_t cat_offset = need_cat ? (stats_offset + 256u) : 0u;
  const UINT64 buf_bytes =
      need_cat ? (static_cast<UINT64>(cat_offset) + static_cast<UINT64>(cat_pitch) * height)
               : (static_cast<UINT64>(stats_offset) + 256u);
  ID3D12Resource* buf = CreateBuffer(device, buf_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  if (buf == nullptr) {
    status_ = "output UAV buffer creation failed";
    return false;
  }

  D3D12_HEAP_PROPERTIES hp = {};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC td = {};
  td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  td.Width = width;
  td.Height = height;
  td.DepthOrArraySize = 1;
  td.MipLevels = 1;
  td.Format = format;
  td.SampleDesc.Count = 1;
  td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  td.Flags = D3D12_RESOURCE_FLAG_NONE;
  ID3D12Resource* tex = nullptr;
  if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                             nullptr, IID_PPV_ARGS(&tex))) ||
      tex == nullptr) {
    retired_.Push(0, buf);
    status_ = "output texture creation failed";
    return false;
  }

  uav_buf_ = buf;
  output_tex_ = tex;
  out_w_ = width;
  out_h_ = height;
  out_row_pitch_ = row_pitch;
  stats_offset_ = stats_offset;
  cat_offset_ = cat_offset;
  cat_row_pitch_ = cat_pitch;
  out_fmt_ = format;
  status_ = "ready";
  return true;
}

bool RtExtraPass::Dispatch(ID3D12Device* device, ID3D12GraphicsCommandList4* cmd, uint64_t frame,
                           const ExtraPassDesc& desc) {
  if (device == nullptr || cmd == nullptr || desc.er_raygen_record == nullptr ||
      desc.er_raygen_size < D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES || desc.tlas_va == 0) {
    ++failures;
    return false;
  }

  uint8_t shader_id[D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES] = {};
  rt_pipeline::ExtraRecordLayout layout{};
  if (!rt_pipeline::ResolveExtraPass(desc.er_raygen_record, desc.shader, shader_id, &layout)) {
    ++failures;
    return false;
  }
  if (layout.record_size > kRingSlotBytes ||
      static_cast<uint64_t>(D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) + layout.er_args_bytes > desc.er_raygen_size) {
    ++failures;
    return false;
  }

  DeferredReleaseList to_release;
  std::lock_guard lock(mutex_);
  retired_.CollectInto(frame, kRetireFrames, &to_release.items);
  const bool use_cat = desc.category_tex != nullptr;
  if (!EnsureRingLocked(device) ||
      !EnsureOutputLocked(device, desc.width, desc.height, desc.format, use_cat, frame)) {
    ++failures;
    return false;
  }
  const bool use_stats = desc.enable_stats && EnsureStatsRbLocked(device);
  uint32_t stats_slot = 0;
  if (use_stats) {
    stats_slot = stats_next_++ % kStatsSlots;
    // Slot was written kStatsSlots dispatches ago, so the GPU is done with it; harvest before reusing.
    if (stats_slot_frame_[stats_slot] != 0) {
      const D3D12_RANGE read_range = {static_cast<SIZE_T>(stats_slot) * kStatsBytes,
                                      static_cast<SIZE_T>(stats_slot + 1u) * kStatsBytes};
      void* ptr = nullptr;
      if (SUCCEEDED(stats_rb_->Map(0, &read_range, &ptr)) && ptr != nullptr) {
        std::memcpy(last_stats_, static_cast<const uint8_t*>(ptr) + read_range.Begin, kStatsBytes);
        has_stats_ = true;
        const D3D12_RANGE write_none = {0, 0};
        stats_rb_->Unmap(0, &write_none);
      }
    }
  }
  if (use_stats || use_cat) {
    D3D12_RESOURCE_BARRIER pre[2] = {};
    UINT pre_n = 0;
    pre[pre_n++] = Transition(uav_buf_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    if (use_cat) {
      pre[pre_n++] = Transition(desc.category_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    cmd->ResourceBarrier(pre_n, pre);

    if (use_stats) {
      cmd->CopyBufferRegion(uav_buf_, stats_offset_, ring_, kRingZeroOffset, kStatsBytes);
    }
    if (use_cat) {
      D3D12_TEXTURE_COPY_LOCATION src_cat = {};
      src_cat.pResource = desc.category_tex;
      src_cat.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      src_cat.SubresourceIndex = 0;
      D3D12_TEXTURE_COPY_LOCATION dst_cat = {};
      dst_cat.pResource = uav_buf_;
      dst_cat.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst_cat.PlacedFootprint.Offset = cat_offset_;
      dst_cat.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8_UNORM;
      dst_cat.PlacedFootprint.Footprint.Width = out_w_;
      dst_cat.PlacedFootprint.Footprint.Height = out_h_;
      dst_cat.PlacedFootprint.Footprint.Depth = 1;
      dst_cat.PlacedFootprint.Footprint.RowPitch = cat_row_pitch_;
      // Copy the top-left [out_w_, out_h_] subrect so DLSS render_scale < 1.0 (full-size DSV vs render-size RT) works.
      const D3D12_BOX src_box = {0, 0, 0, out_w_, out_h_, 1};
      cmd->CopyTextureRegion(&dst_cat, 0, 0, 0, &src_cat, &src_box);
    }

    D3D12_RESOURCE_BARRIER post[2] = {};
    UINT post_n = 0;
    post[post_n++] = Transition(uav_buf_, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_cat) {
      post[post_n++] =
          Transition(desc.category_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    cmd->ResourceBarrier(post_n, post);
    if (use_cat && desc.category_rtv.ptr != 0) {
      const float zero[4] = {};
      cmd->ClearRenderTargetView(desc.category_rtv, zero, 0, nullptr);
    }
  }

  // Assemble the raygen record: [our 32B ID][cloned ER local args][u0 space1 GPU VA][t0 space1 TLAS VA][b0 space1 4 dwords].
  const uint32_t slot = ring_next_++ % kRingSlots;
  const uint64_t slot_offset = static_cast<uint64_t>(slot) * kRingSlotBytes;
  uint8_t* const dst = ring_mapped_ + slot_offset;
  std::memset(dst, 0, layout.record_size);
  std::memcpy(dst, shader_id, sizeof(shader_id));
  if (layout.er_args_bytes > 0) {
    std::memcpy(dst + D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES,
                static_cast<const uint8_t*>(desc.er_raygen_record) + D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES,
                layout.er_args_bytes);
  }
  const D3D12_GPU_VIRTUAL_ADDRESS uav_va = uav_buf_->GetGPUVirtualAddress();
  std::memcpy(dst + layout.uav_offset, &uav_va, sizeof(uav_va));
  std::memcpy(dst + layout.tlas_offset, &desc.tlas_va, sizeof(desc.tlas_va));
  const uint32_t params[4] = {out_w_, out_row_pitch_, use_stats ? stats_offset_ : desc.param2,
                              use_cat ? cat_offset_ : desc.param3};
  std::memcpy(dst + layout.const_offset, params, sizeof(params));

  D3D12_DISPATCH_RAYS_DESC rays = {};
  rays.RayGenerationShaderRecord.StartAddress = ring_->GetGPUVirtualAddress() + slot_offset;
  rays.RayGenerationShaderRecord.SizeInBytes = layout.record_size;
  rays.MissShaderTable = desc.miss_table;
  rays.HitGroupTable = desc.hit_table;
  rays.CallableShaderTable = desc.callable_table;
  rays.Width = out_w_;
  rays.Height = out_h_;
  rays.Depth = 1;
  cmd->DispatchRays(&rays);

  // Copy placed-footprint UAV buffer -> Texture2D for RtDebugDisplay and downstream consumers.
  const D3D12_RESOURCE_STATES srv_state =
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  const D3D12_RESOURCE_BARRIER to_copy[2] = {
      Transition(uav_buf_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
      Transition(output_tex_, srv_state, D3D12_RESOURCE_STATE_COPY_DEST),
  };
  cmd->ResourceBarrier(2, to_copy);

  D3D12_TEXTURE_COPY_LOCATION src_loc = {};
  src_loc.pResource = uav_buf_;
  src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  src_loc.PlacedFootprint.Offset = 0;
  src_loc.PlacedFootprint.Footprint.Format = out_fmt_;
  src_loc.PlacedFootprint.Footprint.Width = out_w_;
  src_loc.PlacedFootprint.Footprint.Height = out_h_;
  src_loc.PlacedFootprint.Footprint.Depth = 1;
  src_loc.PlacedFootprint.Footprint.RowPitch = out_row_pitch_;

  D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
  dst_loc.pResource = output_tex_;
  dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  dst_loc.SubresourceIndex = 0;

  cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
  if (use_stats) {
    cmd->CopyBufferRegion(stats_rb_, static_cast<UINT64>(stats_slot) * kStatsBytes, uav_buf_, stats_offset_,
                          kStatsBytes);
    stats_slot_frame_[stats_slot] = frame + 1;
    stats_latest_slot_ = stats_slot;
  }

  const D3D12_RESOURCE_BARRIER from_copy[2] = {
      Transition(uav_buf_, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
      Transition(output_tex_, D3D12_RESOURCE_STATE_COPY_DEST, srv_state),
  };
  cmd->ResourceBarrier(2, from_copy);

  out_frame_ = frame + 1;
  ++dispatches;
  return true;
}

bool RtExtraPass::TryGetOutput(uint64_t frame, ID3D12Resource** out_tex, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                               uint32_t* out_h) const {
  std::lock_guard lock(mutex_);
  if (output_tex_ == nullptr || out_frame_ != frame + 1) return false;
  if (out_tex != nullptr) *out_tex = output_tex_;
  if (out_fmt != nullptr) *out_fmt = out_fmt_;
  if (out_w != nullptr) *out_w = out_w_;
  if (out_h != nullptr) *out_h = out_h_;
  return true;
}

void RtExtraPass::ClearStats() {
  std::lock_guard lock(mutex_);
  has_stats_ = false;
  std::memset(last_stats_, 0, sizeof(last_stats_));
}

bool RtExtraPass::TryGetStats(uint32_t out[kStatsCount]) const {
  if (out == nullptr) return false;
  std::lock_guard lock(mutex_);
  if (!has_stats_) return false;
  std::memcpy(out, last_stats_, kStatsBytes);
  return true;
}

bool RtExtraPass::TryReadLatestStatsNow(uint32_t out[kStatsCount]) const {
  if (out == nullptr) return false;
  std::lock_guard lock(mutex_);
  if (stats_rb_ == nullptr || stats_slot_frame_[stats_latest_slot_] == 0) return false;
  const D3D12_RANGE read_range = {static_cast<SIZE_T>(stats_latest_slot_) * kStatsBytes,
                                  static_cast<SIZE_T>(stats_latest_slot_ + 1u) * kStatsBytes};
  void* ptr = nullptr;
  if (FAILED(stats_rb_->Map(0, &read_range, &ptr)) || ptr == nullptr) return false;
  std::memcpy(out, static_cast<const uint8_t*>(ptr) + read_range.Begin, kStatsBytes);
  const D3D12_RANGE write_none = {0, 0};
  stats_rb_->Unmap(0, &write_none);
  return true;
}

std::string RtExtraPass::Status() const {
  std::lock_guard lock(mutex_);
  return status_;
}

}  // namespace erdlss
