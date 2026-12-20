// Native-resolution water screen-space reflection hooks (WaterSsr).
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <cmath>

namespace erdlss::addon {

bool SsrWanted() { return g_config.water_reflections && g_config.enabled && g_config.render_scale < 0.99f; }

// The water's reflection passes and lit draws come before the TAA: they run in lists before it and in lists decided
// at submission (`dual`), which nearly always land before it. The water's lit draws sometimes record in a list whose
// kind (its first draw, often a particle effect) also comes after the TAA; skipped there, that frame's water showed
// the engine's coarse reflection, and the water flickered between the two (most while running through it).
bool BeforeTaaList(const CmdData& data) { return !data.post_fix || data.dual; }

void SsrMiss(const std::string& what) {
  if (g_ssr_misses++ < 4) Log(reshade::log::level::warning, "Water reflections: " + what);
}

bool IsReflectionTexture(device* dev, resource res) {
  if (res == 0) return false;
  const resource_desc d = dev->get_resource_desc(res);
  return d.texture.format == format::r16g16b16a16_float && d.texture.levels == erdlss::WaterSsr::kMips;
}

// Points shader register `reg` of `stage` at `srv` (a descriptor in a non-shader-visible heap) for the coming draw.
// The game gives every draw its own copies of the descriptor tables it sets, from a ring that wraps within a frame
// (tools/rdc_descslots.py on er117_scale67_f2898.rdc: no other event reads the SSR draws' slots), so the write
// reaches this draw only, and the game writes the slot anew when the ring comes round.
bool RedirectShaderResource(command_list* cmd_list, shader_stage stage, uint32_t reg,
                            D3D12_CPU_DESCRIPTOR_HANDLE srv) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0) return false;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, stage,
                         RegisterKind::kShaderResource, reg, 0, &heap, &offset))
    return false;
  // ReShade reports the game's own heap object, whose CPU handles are the real ones.
  auto* const h = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
  if (h == nullptr) return false;
  const D3D12_DESCRIPTOR_HEAP_DESC hd = h->GetDesc();
  if (hd.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || offset >= hd.NumDescriptors) return false;
  auto* const native = reinterpret_cast<ID3D12Device*>(dev->get_native());
  D3D12_CPU_DESCRIPTOR_HANDLE dst = h->GetCPUDescriptorHandleForHeapStart();
  dst.ptr += static_cast<SIZE_T>(offset) *
             native->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  native->CopyDescriptorsSimple(1, dst, srv, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  return true;
}

// Puts the game's render targets, viewports and scissors back after the add-on drew into its own targets natively.
void RestoreTargets(command_list* cmd_list) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  D3D12_CPU_DESCRIPTOR_HANDLE rtvs[erdlss::CmdState::kMaxRtvs];
  for (uint32_t i = 0; i < state->rt_count; ++i) rtvs[i] = {static_cast<SIZE_T>(state->render_targets[i].handle)};
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  native->OMSetRenderTargets(state->rt_count, state->rt_count > 0 ? rtvs : nullptr, FALSE,
                             state->depth_stencil != 0 ? &dsv : nullptr);
  if (state->viewport_count > 0) {
    D3D12_VIEWPORT vps[erdlss::CmdState::kMaxViewports];
    for (uint32_t i = 0; i < state->viewport_count; ++i) {
      const viewport& v = state->viewports[i];
      vps[i] = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
    }
    native->RSSetViewports(state->viewport_count, vps);
  }
  if (state->scissor_count > 0) {
    D3D12_RECT scs[erdlss::CmdState::kMaxViewports];
    for (uint32_t i = 0; i < state->scissor_count; ++i) {
      const rect& r = state->scissor_rects[i];
      scs[i] = {r.left, r.top, r.right, r.bottom};
    }
    native->RSSetScissorRects(state->scissor_count, scs);
  }
}

// DepthScale2x2OutputDepth: remembers which full-size depth each half-size depth is made from. The SSR's comes from a
// copy of the main depth, which the add-on's depth pass reads instead.
void NoteHalfDepth(command_list* cmd_list) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || state->depth_stencil == 0) return;
  device* const dev = cmd_list->get_device();
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 1);  // g_DepthTex
  const resource half = dev->get_resource_from_view(state->depth_stencil);
  if (source == 0 || half == 0) return;
  std::lock_guard lock(g_ssr_sources_mutex);
  g_ssr_depth_sources[half.handle] = source.handle;
}

// GXSsrConvertDepth, the chain's first draw: decides whether the chain runs in the add-on's textures and if so writes
// their depth inputs. The engine's own draw runs as well (nothing reads its result then).
void StartSsrChain(command_list* cmd_list, CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (!SsrWanted() || state == nullptr || state->rt_count == 0 || state->render_targets[0] == 0 ||
      state->viewport_count == 0) {
    g_ssr_chain = false;
    return;
  }
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  erdlss::DeferredReleaseList pending_release;
  std::lock_guard resource_lock(g_resource_cache_mutex);
  bool chain = false;
  const resource linear = dev->get_resource_from_view(state->render_targets[0]);
  const resource half = BoundResource(cmd_list, shader_stage::pixel, 1);  // g_DepthTexture, the half-size depth
  uint64_t full = 0;
  {
    std::lock_guard lock(g_ssr_sources_mutex);
    const auto it = g_ssr_depth_sources.find(half.handle);
    if (it != g_ssr_depth_sources.end()) full = it->second;
  }
  // The screen percentage the water draws use (SC_DynamicResolution_ScreenPercentage), if this draw's viewport (the
  // share of the half-size target) agrees.
  const resource_desc ld = dev->get_resource_desc(linear);
  const auto ew = static_cast<float>(ld.texture.width), eh = static_cast<float>(ld.texture.height);
  // The engine's depth conversion uses cbPerScene.g_vDepthComputeParam (pixel b0, byte 272), the projection's depth
  // terms (scale, bias, 1 / bias, 0): -5.00679e-06, 0.0500673, 19.9731, 0 in er117_scale67_f2898.rdc, where
  // FC_MatrixProj holds the same. That buffer lives in GPU-only memory (a placed resource in a default heap), so the
  // terms come from the cbSceneParam the scene draws gave this frame (or the last).
  float px, py, depth_scale, depth_bias;
  {
    std::lock_guard lock(g_scene_mutex);
    px = g_scene.percentages[0];
    py = g_scene.percentages[1];
    depth_scale = g_scene.depth_scale;
    depth_bias = g_scene.depth_bias;
  }
  const viewport vp = state->viewports[0];
  if (!(std::fabs(ew * px - vp.width) <= 1.5f && std::fabs(eh * py - vp.height) <= 1.5f)) {
    px = vp.width / ew;
    py = vp.height / eh;
  }
  if (linear == 0 || full == 0) {
    SsrMiss("the depth inputs were not found");
  } else if (!(depth_bias > 0.0f) || !std::isfinite(depth_scale)) {
    SsrMiss("the scene's projection is not known yet");
  } else {
    const float depth_param[2] = {depth_scale, 1.0f / depth_bias};
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.ready() && !g_ssr_failed &&
        !g_water_ssr.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
      g_ssr_failed = true;
      Log(reshade::log::level::error, "Water reflections unavailable: " + g_water_ssr.status());
    }
    const uint32_t old_width = g_water_ssr.width(), old_height = g_water_ssr.height();
    if (g_water_ssr.ready() &&
        g_water_ssr.Prepare(ld.texture.width, ld.texture.height, px, py, g_frame.load(), &pending_release.items)) {
      if (g_water_ssr.width() != old_width || g_water_ssr.height() != old_height) {
        char text[200];
        std::snprintf(text, sizeof(text),
                      "Water reflections: %ux%u in %ux%u textures (%.0f MB) instead of the engine's %ux%u at %.0f%%",
                      static_cast<unsigned>(std::lround(g_water_ssr.share_width())),
                      static_cast<unsigned>(std::lround(g_water_ssr.share_height())), g_water_ssr.width(),
                      g_water_ssr.height(), static_cast<double>(g_water_ssr.bytes()) / 1048576.0,
                      static_cast<unsigned>(vp.width), static_cast<unsigned>(vp.height), px * 100.0f);
        Log(reshade::log::level::info, text);
      }
      erdlss::Marker(native, L"ERDLSS water reflections");
      {
        erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kWaterSsr);
        chain = g_water_ssr.ConvertDepth(native, reinterpret_cast<ID3D12Resource*>(full), depth_param);
      }
      if (!chain) SsrMiss("the depth pass could not run");
    } else if (g_water_ssr.ready() && !g_water_ssr.sized()) {
      SsrMiss(g_water_ssr.status());
    }
  }
  if (chain) {
    RestoreTaaState(cmd_list, data);
    g_ssr_linear = linear.handle;
    g_ssr_chain_frame = g_frame.load();
    ++g_ssr_chains;
  }
  g_ssr_chain = chain;
}

// The forward pass: the water's lighting reads the reflection (g_RLRTexture, t44) at the scene's share; from the
// add-on's textures while their chain runs.
void SsrLitDraw(command_list* cmd_list, const CmdData& data) {
  const uint64_t reflection = g_ssr_reflection.load(), frame = g_frame.load(), chain = g_ssr_chain_frame.load();
  if (reflection == 0 || !g_ssr_chain.load() || chain == 0 || chain + 2 < frame) return;
  std::lock_guard resource_lock(g_resource_cache_mutex);
  if (BoundResource(cmd_list, shader_stage::pixel, 44).handle != reflection) return;
  std::lock_guard lock(g_ssr_mutex);
  if (g_water_ssr.sized() && RedirectShaderResource(cmd_list, shader_stage::pixel, 44,
                                                    g_water_ssr.Srv(erdlss::WaterSsr::Target::kReflection))) {
    ++g_ssr_lit;
    if (data.dual) ++g_ssr_lit_dual;
  }
}

}  // namespace erdlss::addon
