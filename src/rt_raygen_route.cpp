// Native ray dispatch telemetry and optional scene diagnostics.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_raygen_route.hpp"

#include "cmd_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "descriptors.hpp"
#include "rt_pipeline.hpp"

namespace erdlss {

using namespace reshade::api;

void RtRayGenRoute::Shutdown(device* dev) {
  resource old = {0};
  {
    std::lock_guard lock(ao_mutex_);
    old = ao_copy_;
    ao_copy_ = {0};
    ao_copy_frame_ = 0;
  }
  if (old != 0) dev->destroy_resource(old);
}

bool RtRayGenRoute::TryGetAoCopy(device* dev, uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt,
                                 uint32_t* out_width, uint32_t* out_height, bool* out_is_game_ao) {
  std::lock_guard lock(ao_mutex_);
  if (ao_copy_ == 0 || ao_copy_frame_.load() != frame + 1) return false;
  *out_res = reinterpret_cast<ID3D12Resource*>(ao_copy_.handle);
  *out_fmt = static_cast<DXGI_FORMAT>(format_to_default_typed(dev->get_resource_desc(ao_copy_).texture.format));
  if (out_width != nullptr) *out_width = ao_copy_width_;
  if (out_height != nullptr) *out_height = ao_copy_height_;
  if (out_is_game_ao != nullptr) *out_is_game_ao = ao_copy_is_game_ao_;
  return true;
}

resource RtRayGenRoute::BoundComputeUav(command_list* cmd_list, uint32_t reg) {
  device* const dev = cmd_list->get_device();
  CmdState* const state = GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->cmp_layout == 0 || state->cmp_table_count == 0) return {0};
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  if (!descriptors->Find(dev, state->cmp_layout, state->cmp_tables, state->cmp_table_count, shader_stage::compute,
                         RegisterKind::kUnorderedAccess, reg, 0, &heap, &slot))
    return {0};
  const resource_view view = descriptors->View(heap, slot);
  return view == 0 ? resource{0} : dev->get_resource_from_view(view);
}

void RtRayGenRoute::ReadErRayGenCb(device* dev, const uint8_t* record, uint64_t record_size,
                                   const RtRayGenHost& host) {
  if (dev == nullptr || record == nullptr || record_size <= D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) return;
  const size_t arg_bytes = static_cast<size_t>(record_size - D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
  const size_t count = arg_bytes / sizeof(uint64_t);
  if (count == 0) return;

  auto* const descriptors = dev->get_private_data<Descriptors>();
  for (size_t i = 0; i < count; ++i) {
    uint64_t arg = 0;
    std::memcpy(&arg, record + D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES + i * sizeof(uint64_t), sizeof(arg));
    if (arg == 0) continue;

    resource buffer = {0};
    uint64_t offset = arg;
    bool resolved = host.resolve_upload && host.resolve_upload(&buffer, &offset, 96);
    if (!resolved && descriptors != nullptr) {
      // Local descriptor table: slot 0 is l_rayGenCB (b16).
      descriptor_heap heap = {0};
      uint32_t slot = 0;
      dev->get_descriptor_heap_offset(descriptor_table{arg}, 0, 0, &heap, &slot);
      const buffer_range range = heap != 0 ? descriptors->Buffer(heap, slot) : buffer_range{};
      if (range.buffer != 0) {
        buffer = range.buffer;
        offset = range.offset;
        resolved = true;
      }
    }
    if (!resolved || buffer == 0) continue;

    void* cb = nullptr;
    if (!dev->map_buffer_region(buffer, offset, 96, map_access::read_only, &cb)) continue;
    uint32_t counts[2] = {};
    float cone_radius = 0.0f;
    uint32_t adjust_ray_start = 0u;
    float ao_range[2] = {};
    float dir_shadow_range[2] = {};
    std::memcpy(counts, cb, sizeof(counts));
    std::memcpy(&cone_radius, static_cast<const uint8_t*>(cb) + 8, sizeof(cone_radius));
    std::memcpy(&adjust_ray_start, static_cast<const uint8_t*>(cb) + 12, sizeof(adjust_ray_start));
    std::memcpy(ao_range, static_cast<const uint8_t*>(cb) + 48, sizeof(ao_range));
    std::memcpy(dir_shadow_range, static_cast<const uint8_t*>(cb) + 64, sizeof(dir_shadow_range));
    dev->unmap_buffer_region(buffer);

    if (counts[0] <= 64u && counts[1] <= 64u && (counts[0] | counts[1]) != 0u &&
        std::isfinite(dir_shadow_range[0]) && dir_shadow_range[0] > 0.0f && dir_shadow_range[0] <= 0.25f) {
      er_sun_ray_bias.store(dir_shadow_range[0], std::memory_order_relaxed);
      if (std::isfinite(ao_range[0]) && ao_range[0] > 0.0f && ao_range[0] <= 0.25f) {
        er_ao_ray_bias.store(ao_range[0], std::memory_order_relaxed);
      }
      if (std::isfinite(ao_range[1]) && ao_range[1] >= 0.25f && ao_range[1] <= 50.0f) {
        er_ao_ray_radius.store(ao_range[1], std::memory_order_relaxed);
      }
      if (!er_raygen_cb_logged_.exchange(true, std::memory_order_relaxed) && host.log) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "ER native l_rayGenCB: aoRayLengthRange=[%.4f, %.2f] m, dirShadowRayLengthRange=[%.5f, %.1f] m, "
                      "coneRadius=%.5f, adjustRayStart=%u, samples=(ao=%u, sun=%u).",
                      ao_range[0], ao_range[1], dir_shadow_range[0], dir_shadow_range[1], cone_radius, adjust_ray_start,
                      counts[0], counts[1]);
        host.log(reshade::log::level::info, msg);
      }
      return;
    }
  }
}

void RtRayGenRoute::CopyShadowOutput(command_list* cmd_list, uint32_t width, uint32_t height, uint64_t frame,
                                     bool is_game_ao, const RtRayGenHost& host) {
  device* const dev = cmd_list->get_device();
  const resource output = BoundComputeUav(cmd_list, 0);
  if (output == 0) {
    ++ao_copy_failed;
    return;
  }
  const resource_desc desc = dev->get_resource_desc(output);
  if (desc.type != resource_type::texture_2d || width == 0 || height == 0 || width > desc.texture.width ||
      height > desc.texture.height) {
    ++ao_copy_failed;
    return;
  }
  std::lock_guard lock(ao_mutex_);
  if (ao_copy_ != 0) {
    const resource_desc have = dev->get_resource_desc(ao_copy_);
    if (have.texture.width != desc.texture.width || have.texture.height != desc.texture.height ||
        have.texture.format != desc.texture.format) {
      host.retire_resource(ao_copy_, frame);
      ao_copy_ = {0};
    }
  }
  if (ao_copy_ == 0) {
    const resource_desc copy(desc.texture.width, desc.texture.height, 1, 1, desc.texture.format, 1,
                             memory_heap::default_, resource_usage::copy_dest | resource_usage::shader_resource);
    if (!dev->create_resource(copy, nullptr, resource_usage::shader_resource, &ao_copy_)) {
      ao_copy_ = {0};
      ++ao_copy_failed;
      return;
    }
    dev->set_resource_name(ao_copy_, "EldenRingDLSS raw ray debug capture");
    host.log(reshade::log::level::info,
             "Native ray debug output: " + host.describe_resource(dev, output) + ".");
  }
  const resource resources[2] = {output, ao_copy_};
  const resource_usage before[2] = {resource_usage::unordered_access, resource_usage::shader_resource};
  const resource_usage during[2] = {resource_usage::copy_source, resource_usage::copy_dest};
  cmd_list->barrier(2, resources, before, during);
  const subresource_box box = {0, 0, 0, width, height, 1};
  cmd_list->copy_texture_region(output, 0, &box, ao_copy_, 0, &box);
  cmd_list->barrier(2, resources, during, before);
  ao_copy_width_ = width;
  ao_copy_height_ = height;
  ao_copy_is_game_ao_ = is_game_ao;
  ao_copy_frame_ = frame + 1;
  ++ao_copies;
}

bool RtRayGenRoute::OnDispatchRays(command_list* cmd_list, ID3D12GraphicsCommandList4* native,
                                   const D3D12_DISPATCH_RAYS_DESC& rays, uint64_t frame, const RtSettings& cfg,
                                   RtDebugView view, const RtRayGenHost& host, bool skip_er_rtao, bool skip_er_sun) {
  const auto width = rays.Width;
  const auto height = rays.Height;
  const auto raygen_size = rays.RayGenerationShaderRecord.SizeInBytes;
  ++rays_dispatched;
  if ((cfg.skip_mask.load() & 4) != 0) return true;
  const bool capture_sun_raw = view == RtDebugView::kSunRaw;
  const bool capture_ao_raw = view == RtDebugView::kAoRaw;
  bool have_record = false;
  uint8_t record[kRayGenSlotBytes];
  if (raygen_size >= D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES && raygen_size <= kRayGenSlotBytes) {
    device* const dev = cmd_list->get_device();
    resource buffer = {};
    uint64_t offset = rays.RayGenerationShaderRecord.StartAddress;
    void* mapped = nullptr;
    if (host.resolve_upload(&buffer, &offset, raygen_size) &&
        dev->map_buffer_region(buffer, offset, raygen_size, map_access::read_only, &mapped)) {
      std::memcpy(record, mapped, static_cast<size_t>(raygen_size));
      dev->unmap_buffer_region(buffer);
      have_record = true;
    }
  }
  const bool is_game_ao = have_record && rt_pipeline::IsGameAo(record);
  if (is_game_ao) {
    last_ao_width.store(width, std::memory_order_relaxed);
    last_ao_height.store(height, std::memory_order_relaxed);
    if (skip_er_rtao && !capture_ao_raw) return true;
    if (host.on_dispatch_rays_stage) host.on_dispatch_rays_stage(cmd_list, true);
    if (capture_ao_raw) {
      native->DispatchRays(&rays);
      CopyShadowOutput(cmd_list, width, height, frame, true, host);
      return true;
    }
    return false;
  }
  const bool is_game_sun = have_record && rt_pipeline::IsGameSun(record);
  if (!is_game_sun) return false;

  ReadErRayGenCb(cmd_list->get_device(), record, raygen_size, host);
  last_sun_width.store(width, std::memory_order_relaxed);
  last_sun_height.store(height, std::memory_order_relaxed);

  const bool want_after_sun = have_record && static_cast<bool>(host.on_after_sun_dispatch);
  auto run_after_sun = [&]() {
    if (!want_after_sun) return;
    host.on_after_sun_dispatch(cmd_list, record, raygen_size, rays.MissShaderTable, rays.HitGroupTable,
                               rays.CallableShaderTable, width, height);
  };

  if (skip_er_sun && !capture_sun_raw) {
    last_sun_skipped_frame.store(frame, std::memory_order_relaxed);
    run_after_sun();
    return true;
  }

  last_sun_skipped_frame.store(0, std::memory_order_relaxed);
  if (host.on_dispatch_rays_stage) host.on_dispatch_rays_stage(cmd_list, false);

  if (!capture_sun_raw && !want_after_sun) return false;
  native->DispatchRays(&rays);
  if (capture_sun_raw) CopyShadowOutput(cmd_list, width, height, frame, false, host);
  run_after_sun();
  return true;
}

}  // namespace erdlss
