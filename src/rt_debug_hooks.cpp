// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_debug_hooks.hpp"

#include <d3d12.h>

#include <algorithm>

#include "rt_category_map.hpp"
#include "rt_extra_pass.hpp"
#include "rt_indirect.hpp"
#include "rt_local.hpp"
#include "rt_raygen_route.hpp"
#include "rt_sun.hpp"
#include "cmd_state.hpp"

namespace erdlss {

using namespace reshade::api;

void RtDebugHooks::Shutdown(device* dev) {
  display_failed_ = false;
  resource old = {0};
  {
    std::lock_guard lock(mask_mutex_);
    old = mask_copy_;
    mask_copy_ = {0};
    mask_w_ = mask_h_ = 0;
    mask_frame_.store(0, std::memory_order_relaxed);
  }
  if (old != 0 && dev != nullptr) dev->destroy_resource(old);
}

void RtDebugHooks::RememberCategoryPipeline(RtCategoryMap& cat_map, pipeline_layout layout, uint32_t count,
                                            const pipeline_subobject* subobjects, pipeline p, const shader_desc* vs,
                                            const std::string& name) {
  if (layout == 0 || p == 0 || vs == nullptr || vs->code == nullptr || vs->code_size == 0) return;
  depth_stencil_desc ds{};
  rasterizer_desc rast{};
  format dsv_fmt = format::unknown;
  primitive_topology topo = primitive_topology::triangle_list;
  uint32_t sample_mask = 0xFFFFFFFFu;
  uint32_t sample_count = 1u;
  RtCategoryPipelineDesc desc;
  desc.category = RtCategoryMap::ClassifyMaterial(name);
  desc.root_signature = reinterpret_cast<ID3D12RootSignature*>(layout.handle);
  desc.vs.assign(static_cast<const uint8_t*>(vs->code), static_cast<const uint8_t*>(vs->code) + vs->code_size);

  for (uint32_t i = 0; i < count; ++i) {
    const pipeline_subobject& sub = subobjects[i];
    if (sub.count == 0 || sub.data == nullptr) continue;
    switch (sub.type) {
      case pipeline_subobject_type::hull_shader: {
        const auto* s = static_cast<const shader_desc*>(sub.data);
        if (s->code != nullptr && s->code_size != 0)
          desc.hs.assign(static_cast<const uint8_t*>(s->code), static_cast<const uint8_t*>(s->code) + s->code_size);
        break;
      }
      case pipeline_subobject_type::domain_shader: {
        const auto* s = static_cast<const shader_desc*>(sub.data);
        if (s->code != nullptr && s->code_size != 0)
          desc.ds.assign(static_cast<const uint8_t*>(s->code), static_cast<const uint8_t*>(s->code) + s->code_size);
        break;
      }
      case pipeline_subobject_type::geometry_shader: {
        const auto* s = static_cast<const shader_desc*>(sub.data);
        if (s->code != nullptr && s->code_size != 0)
          desc.gs.assign(static_cast<const uint8_t*>(s->code), static_cast<const uint8_t*>(s->code) + s->code_size);
        break;
      }
      case pipeline_subobject_type::input_layout: {
        const auto* elems = static_cast<const input_element*>(sub.data);
        desc.semantics.reserve(sub.count);
        desc.elements.reserve(sub.count);
        for (uint32_t k = 0; k < sub.count; ++k) {
          desc.semantics.emplace_back(elems[k].semantic != nullptr ? elems[k].semantic : "");
          desc.elements.push_back({nullptr, elems[k].semantic_index, static_cast<DXGI_FORMAT>(elems[k].format),
                                   elems[k].buffer_binding, elems[k].offset,
                                   elems[k].instance_step_rate != 0 ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                                                    : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                                   elems[k].instance_step_rate});
        }
        break;
      }
      case pipeline_subobject_type::rasterizer_state: rast = *static_cast<const rasterizer_desc*>(sub.data); break;
      case pipeline_subobject_type::depth_stencil_state: ds = *static_cast<const depth_stencil_desc*>(sub.data); break;
      case pipeline_subobject_type::primitive_topology: topo = *static_cast<const primitive_topology*>(sub.data); break;
      case pipeline_subobject_type::depth_stencil_format: dsv_fmt = *static_cast<const format*>(sub.data); break;
      case pipeline_subobject_type::sample_mask: sample_mask = *static_cast<const uint32_t*>(sub.data); break;
      case pipeline_subobject_type::sample_count: sample_count = *static_cast<const uint32_t*>(sub.data); break;
      default: break;
    }
  }

  // Only register main-scene depth-writing pipelines (D32_FLOAT_S8X24_UINT / R32G8X24_TYPELESS); skips shadow maps,
  // decals, and post-processing passes cleanly.
  if (!ds.depth_enable || !ds.depth_write_mask) return;
  if (dsv_fmt != format::d32_float_s8_uint && dsv_fmt != format::r32_g8_typeless) return;

  desc.rasterizer.FillMode = rast.fill_mode == fill_mode::wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
  desc.rasterizer.CullMode = rast.cull_mode == cull_mode::front ? D3D12_CULL_MODE_FRONT
                             : rast.cull_mode == cull_mode::back ? D3D12_CULL_MODE_BACK
                                                                 : D3D12_CULL_MODE_NONE;
  desc.rasterizer.FrontCounterClockwise = rast.front_counter_clockwise;
  desc.rasterizer.DepthBias = static_cast<INT>(rast.depth_bias);
  desc.rasterizer.DepthBiasClamp = rast.depth_bias_clamp;
  desc.rasterizer.SlopeScaledDepthBias = rast.slope_scaled_depth_bias;
  desc.rasterizer.DepthClipEnable = rast.depth_clip_enable;
  desc.rasterizer.MultisampleEnable = rast.multisample_enable;
  desc.rasterizer.AntialiasedLineEnable = rast.antialiased_line_enable;
  desc.rasterizer.ConservativeRaster = rast.conservative_rasterization != 0
                                           ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
                                           : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
  desc.topology = topo == primitive_topology::point_list ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                  : (topo == primitive_topology::line_list || topo == primitive_topology::line_strip)
                      ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                      : (topo == primitive_topology::patch_list_01_cp || topo == primitive_topology::patch_list_03_cp ||
                         topo == primitive_topology::patch_list_04_cp)
                            ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH
                            : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  desc.sample_mask = sample_mask;
  desc.sample_count = std::max<uint32_t>(1u, sample_count);
  cat_map.RegisterPipeline(p.handle, std::move(desc));
}

bool RtDebugHooks::MaybeTagCategoryDraw(command_list* cmd_list, RtCategoryMap& cat_map, RtDebugView view,
                                        bool rt_active, uint64_t main_depth, uint64_t pipeline, uint64_t frame,
                                        uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                        int32_t vertex_offset, uint32_t first_instance, bool emit_game_draw_first,
                                        void (*restore_targets)(command_list*)) {
  if (view != RtDebugView::kMissing || !rt_active || cmd_list == nullptr || main_depth == 0 || pipeline == 0)
    return false;
  CmdState* const state = GetCmdState(cmd_list);
  if (state == nullptr || state->depth_stencil == 0) return false;
  device* const dev = cmd_list->get_device();
  const resource dsv_res = dev->get_resource_from_view(state->depth_stencil);
  if (dsv_res.handle != main_depth) return false;
  const resource_desc dd = dev->get_resource_desc(dsv_res);
  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  auto* const native_cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  if (!cat_map.TagDraw(native_dev, native_cmd, pipeline, dsv, dd.texture.width, dd.texture.height, frame, index_count,
                       instance_count, first_index, vertex_offset, first_instance, emit_game_draw_first))
    return false;
  native_cmd->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(pipeline));
  if (restore_targets != nullptr) restore_targets(cmd_list);
  return true;
}

void RtDebugHooks::CaptureShadowMask(command_list* cmd_list, resource src, uint64_t frame,
                                     void (*retire_resource)(resource, uint64_t)) {
  if (cmd_list == nullptr || src == 0) return;
  CmdState* const state = GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->viewport_count == 0) return;
  const resource_desc desc = dev->get_resource_desc(src);
  const uint32_t w = static_cast<uint32_t>(state->viewports[0].width);
  const uint32_t h = static_cast<uint32_t>(state->viewports[0].height);
  if (desc.type != resource_type::texture_2d || w == 0 || h == 0 || w > desc.texture.width || h > desc.texture.height)
    return;
  std::lock_guard lock(mask_mutex_);
  if (mask_copy_ != 0) {
    const resource_desc have = dev->get_resource_desc(mask_copy_);
    if (have.texture.width != desc.texture.width || have.texture.height != desc.texture.height ||
        have.texture.format != desc.texture.format) {
      if (retire_resource != nullptr) retire_resource(mask_copy_, frame);
      mask_copy_ = {0};
    }
  }
  if (mask_copy_ == 0) {
    const resource_desc copy(desc.texture.width, desc.texture.height, 1, 1, desc.texture.format, 1,
                             memory_heap::default_, resource_usage::copy_dest | resource_usage::shader_resource);
    if (!dev->create_resource(copy, nullptr, resource_usage::shader_resource, &mask_copy_)) {
      mask_copy_ = {0};
      return;
    }
    dev->set_resource_name(mask_copy_, "EldenRingDLSS shadow mask debug copy");
  }
  const resource resources[2] = {src, mask_copy_};
  const resource_usage before[2] = {resource_usage::shader_resource, resource_usage::shader_resource};
  const resource_usage during[2] = {resource_usage::copy_source, resource_usage::copy_dest};
  cmd_list->barrier(2, resources, before, during);
  const subresource_box box = {0, 0, 0, w, h, 1};
  cmd_list->copy_texture_region(src, 0, &box, mask_copy_, 0, &box);
  cmd_list->barrier(2, resources, during, before);
  mask_w_ = w;
  mask_h_ = h;
  mask_frame_.store(frame + 1, std::memory_order_relaxed);
}

void RtDebugHooks::DrawDebugView(command_queue* queue, swapchain* sc, uint64_t frame, RtDebugView view,
                                 RtDebugDisplay& display, RtRayGenRoute& raygen_route, RtExtraPass& extra_pass,
                                 const RtIndirect& rt_indirect, int ao_debug_mode, int refl_debug_mode,
                                 const RtSun& rt_sun, int sun_debug_mode, const RtLocal& rt_local, int local_debug_mode,
                                 float scene_exposure, void (*log_error)(const std::string&)) {
  const bool want_ao_debug = ao_debug_mode == 1;
  const bool want_refl_debug = refl_debug_mode >= 1 && refl_debug_mode <= 3;
  const bool want_sun_debug = sun_debug_mode >= 1 && sun_debug_mode <= 2;
  const bool want_local_debug = local_debug_mode >= 1 && local_debug_mode <= 3;
  if ((view == RtDebugView::kOff && !want_ao_debug && !want_refl_debug && !want_sun_debug && !want_local_debug) ||
      queue == nullptr || sc == nullptr || frame == 0)
    return;
  device* const dev = queue->get_device();
  const resource target = sc->get_current_back_buffer();
  command_list* const immediate = queue->get_immediate_command_list();
  if (target == 0 || immediate == nullptr) return;

  if (!display.Ready() && !display_failed_ &&
      !display.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
    display_failed_ = true;
    if (log_error != nullptr) log_error("RT debug display unavailable: " + display.Status());
  }
  if (display_failed_) return;

  ID3D12Resource* src = nullptr;
  DXGI_FORMAT src_fmt = DXGI_FORMAT_UNKNOWN;
  uint32_t src_w = 0, src_h = 0;
  RtDebugChannelMode mode = RtDebugChannelMode::kRgb;
  const uint64_t render_frame = frame - 1;
  if (want_local_debug) {
    if (!rt_local.TryGetDebugOutput(render_frame, &src, &src_fmt, &src_w, &src_h)) return;
    mode = RtDebugChannelMode::kRgb;
  } else if (want_sun_debug) {
    if (!rt_sun.TryGetDebugOutput(render_frame, &src, &src_fmt, &src_w, &src_h)) return;
    mode = RtDebugChannelMode::kRgb;
  } else if (want_ao_debug) {
    if (!rt_indirect.TryGetAoOutput(render_frame, &src, &src_fmt, &src_w, &src_h)) return;
    mode = RtDebugChannelMode::kAlphaGray;
  } else if (want_refl_debug) {
    if (!rt_indirect.TryGetReflOutput(render_frame, &src, &src_fmt, &src_w, &src_h)) return;
    mode = (refl_debug_mode == 2) ? RtDebugChannelMode::kGiHitSource : RtDebugChannelMode::kHdrReinhard;
  } else if (view == RtDebugView::kSunRaw || view == RtDebugView::kAoRaw) {
    bool is_game_ao = false;
    if (!raygen_route.TryGetAoCopy(dev, render_frame, &src, &src_fmt, &src_w, &src_h, &is_game_ao)) return;
    if ((view == RtDebugView::kAoRaw) != is_game_ao) return;
    mode = RtDebugChannelMode::kRedGray;
  } else if (view == RtDebugView::kMask) {
    std::lock_guard lock(mask_mutex_);
    if (mask_copy_ == 0 || mask_frame_.load(std::memory_order_relaxed) != render_frame + 1) return;
    src = reinterpret_cast<ID3D12Resource*>(mask_copy_.handle);
    src_fmt = static_cast<DXGI_FORMAT>(format_to_default_typed(dev->get_resource_desc(mask_copy_).texture.format));
    src_w = mask_w_;
    src_h = mask_h_;
    mode = RtDebugChannelMode::kMask;
  } else if (view == RtDebugView::kInstances || view == RtDebugView::kHitDist || view == RtDebugView::kAlpha ||
             view == RtDebugView::kMissing) {
    if (!extra_pass.TryGetOutput(render_frame, &src, &src_fmt, &src_w, &src_h)) return;
    mode = view == RtDebugView::kMissing ? RtDebugChannelMode::kAlphaOverlay : RtDebugChannelMode::kRgb;
  } else {
    return;
  }

  if (display.Draw(reinterpret_cast<ID3D12GraphicsCommandList*>(immediate->get_native()),
                   reinterpret_cast<ID3D12Resource*>(target.handle), src, src_fmt, src_w, src_h,
                   static_cast<uint32_t>(sc->get_color_space()), mode, scene_exposure)) {
    // Issue the closing barrier through ReShade so flush_immediate_command_list submits our native draw before the UI.
    immediate->barrier(target, resource_usage::render_target, resource_usage::present);
    queue->flush_immediate_command_list();
  }
}

}  // namespace erdlss
