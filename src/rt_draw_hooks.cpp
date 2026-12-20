// Deferred LightAcc pass hooks for RT Sun, Local Light Shadows, Full-Res RTAO, Reflections, and EnvMap.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_draw_hooks.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "cmd_state.hpp"
#include "diag_capture.hpp"
#include "rt_envmap.hpp"
#include "rt_hit_scene.hpp"
#include "rt_indirect.hpp"
#include "rt_local.hpp"
#include "rt_prop_blas.hpp"
#include "rt_settings.hpp"
#include "rt_sun.hpp"
#include "rt_timer.hpp"

namespace erdlss {
namespace {

using reshade::api::buffer_range;
using reshade::api::command_list;
using reshade::api::device;
using reshade::api::resource;
using reshade::api::resource_desc;
using reshade::api::shader_stage;

struct DecodedHeroLight {
  float pos_w[3] = {};
  float inv_r2 = 0.0f;
  float diff_col[3] = {};
  float spec_col[3] = {};
  float inv_a = 1.0f;
  float energy = 0.0f;
};

// Decodes ER's GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1 b1 constant buffer and transforms
// view-space position (b1[0..2]) into world space via cbLightAccParam.g_CameraMatrix (`cam`).
bool DecodeHeroLightCb(const float* b1, const float* cam, bool is_spot, DecodedHeroLight* out) {
  const float vx = b1[0], vy = b1[1], vz = b1[2];
  if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) return false;

  float inv_r2 = 0.0f;
  if (is_spot) {
    const float rng = b1[3];
    if (!std::isfinite(rng) || rng <= 1e-3f || rng > 1000.0f) return false;
    inv_r2 = 1.0f / (rng * rng);
  } else {
    inv_r2 = b1[3];
    if (!std::isfinite(inv_r2) || inv_r2 < 1e-6f || inv_r2 >= 1e4f) return false;
  }

  out->pos_w[0] = cam[0] * vx + cam[1] * vy + cam[2] * vz + cam[3];
  out->pos_w[1] = cam[4] * vx + cam[5] * vy + cam[6] * vz + cam[7];
  out->pos_w[2] = cam[8] * vx + cam[9] * vy + cam[10] * vz + cam[11];
  out->inv_r2 = inv_r2;
  out->inv_a = std::isfinite(b1[7]) ? std::clamp(b1[7], 1e-4f, 100.0f) : 1.0f;
  out->energy = 0.0f;
  for (int i = 0; i < 3; ++i) {
    out->diff_col[i] = std::isfinite(b1[4 + i]) ? (std::max)(b1[4 + i], 0.0f) : 0.0f;
    out->spec_col[i] = std::isfinite(b1[8 + i]) ? (std::max)(b1[8 + i], 0.0f) : 0.0f;
    out->energy += out->diff_col[i] + out->spec_col[i];
  }
  return true;
}

}  // namespace

void CaptureDirLightSunForHitScene(const RtDrawHost& host, command_list* cmd_list) {
  if (!host.rt_hit_scene.ready()) return;
  float dir_cb[28] = {};  // cbLight (cb5) FC_DirLight[0]: Vec0(0..3), Vec1(4..7), Col0(16..19), Col1(20..23)
  float shadow_col[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float pre_exp = 1.0f;
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 544, shadow_col, sizeof(shadow_col));
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1160, &pre_exp, sizeof(pre_exp));
  if (!std::isfinite(pre_exp) || pre_exp <= 0.0f) pre_exp = 1.0f;
  if (host.read_bound_constants(cmd_list, shader_stage::pixel, 5, 0, dir_cb, sizeof(dir_cb))) {
    host.rt_hit_scene.RecordDirLightSun(&dir_cb[0], &dir_cb[16], &dir_cb[4], &dir_cb[20], shadow_col, pre_exp);
    return;
  }
  // ER binds cbLight (b5) from a GPU DEFAULT-heap constant buffer (not CPU-mappable): harvest via zero-transition 1x1 PS.
  if (!host.is_tracked_device(cmd_list->get_device())) return;
  buffer_range range = {};
  int at = 0;
  if (!host.bound_constant_range(cmd_list, shader_stage::pixel, 5, &range, at) || range.buffer == 0 || range.size < 112)
    return;
  auto* const cb_res = reinterpret_cast<ID3D12Resource*>(range.buffer.handle);
  if (cb_res == nullptr) return;
  const D3D12_GPU_VIRTUAL_ADDRESS cb_va = cb_res->GetGPUVirtualAddress() + range.offset;
  if (cb_va == 0) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool captured = false;
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtHitScene);
    captured = host.rt_hit_scene.CaptureDirLightGpu(native, cb_va, shadow_col, pre_exp, host.frame.load());
  }
  if (captured) {
    host.restore_taa_state(cmd_list);
  }
}

void CaptureHeroLightForHitScene(const RtDrawHost& host, command_list* cmd_list, bool is_spot) {
  if (!host.rt_hit_scene.ready()) return;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return;
  CmdState* const st = GetCmdState(cmd_list);
  if (st == nullptr || st->rt_count == 0 || st->render_targets[0] == 0) return;
  const resource rt0 = dev->get_resource_from_view(st->render_targets[0]);
  if (rt0 == 0) return;
  const uint32_t rw = host.render_width.load(std::memory_order_relaxed);
  const uint32_t rh = host.render_height.load(std::memory_order_relaxed);
  if (rw > 0 && rh > 0) {
    const resource_desc rd = dev->get_resource_desc(rt0);
    if (rd.texture.width != rw || rd.texture.height != rh) return;
  }
  float b0[48] = {};
  float b1[44] = {};
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 0, 0, b0, sizeof(b0))) return;
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 1, 0, b1, is_spot ? 176u : 112u)) return;

  const float* cam = b0 + 32;
  DecodedHeroLight dec;
  if (!DecodeHeroLightCb(b1, cam, is_spot, &dec) || dec.energy <= 1e-6f) return;

  RtHitLight hl;
  std::memcpy(hl.pos_w, dec.pos_w, sizeof(hl.pos_w));
  hl.inv_r2 = dec.inv_r2;
  if (is_spot) hl.SetSpotProjection(b1 + 16, cam, b1);
  std::memcpy(hl.color, dec.diff_col, sizeof(hl.color));
  std::memcpy(hl.spec_color, dec.spec_col, sizeof(hl.spec_color));
  hl.inv_a = dec.inv_a;
  host.rt_hit_scene.RecordHeroLight(host.frame.load(std::memory_order_relaxed), hl);
}

void CaptureTileLightsForHitScene(const RtDrawHost& host, command_list* cmd_list) {
  if (!host.rt_hit_scene.ready()) return;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return;
  CmdState* const state = GetCmdState(cmd_list);
  if (state == nullptr || state->rt_count == 0 || state->render_targets[0] == 0) return;
  const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
  if (rt0 == 0) return;
  const uint32_t rw = host.render_width.load(std::memory_order_relaxed);
  const uint32_t rh = host.render_height.load(std::memory_order_relaxed);
  if (rw > 0 && rh > 0) {
    const resource_desc rd = dev->get_resource_desc(rt0);
    if (rd.texture.width != rw || rd.texture.height != rh) return;
  }
  resource point_lights = {0}, spot_lights = {0}, light_indices = {0}, light_lookup = {0};
  {
    std::lock_guard resource_lock(host.resource_cache_mutex);
    light_indices = host.bound_resource(cmd_list, shader_stage::pixel, 59);
    light_lookup = host.bound_resource(cmd_list, shader_stage::pixel, 60);
    point_lights = host.bound_resource(cmd_list, shader_stage::pixel, 61);
    spot_lights = host.bound_resource(cmd_list, shader_stage::pixel, 62);
  }
  if (point_lights == 0 || spot_lights == 0) return;

  float cam_mat[16] = {};
  uint32_t counts[3] = {};  // b0+272: ER leaves g_lightCount/g_spotLightCount as 0 in TileBasedLighting; t61/t62 pack from 0.
  uint32_t tile_info[2] = {32u, 0u};
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 0, 128, cam_mat, sizeof(cam_mat))) return;
  host.read_bound_constants(cmd_list, shader_stage::pixel, 0, 272, counts, sizeof(counts));
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1056, tile_info, sizeof(tile_info));
  const uint32_t point_count = counts[0] > 0u ? counts[0] : 40u;
  const uint32_t spot_count = counts[2] > 0u ? counts[2] : 8u;

  uint32_t tile_count = 0u;
  if (state->viewport_count > 0 && tile_info[0] > 0u && tile_info[1] > 0u) {
    const uint32_t vh = static_cast<uint32_t>(std::lround(state->viewports[0].height));
    const uint32_t tiles_y = (vh + tile_info[0] - 1u) / tile_info[0];
    tile_count = tile_info[1] * tiles_y;
  }

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtHitScene);
    host.rt_hit_scene.ExtractTileLights(
        native, reinterpret_cast<ID3D12Resource*>(point_lights.handle),
        reinterpret_cast<ID3D12Resource*>(spot_lights.handle), point_count, spot_count, cam_mat, 1.0f,
        host.frame.load(std::memory_order_relaxed), reinterpret_cast<ID3D12Resource*>(light_indices.handle),
        reinterpret_cast<ID3D12Resource*>(light_lookup.handle), tile_count);
  }
  host.restore_taa_state(cmd_list);
}

bool RunRtEnvMapRegion(const RtDrawHost& host, command_list* cmd_list, bool is_lerp, uint32_t index_count,
                       uint32_t instance_count, uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  float b3[144] = {};  // CB_ENVMAP_REGION (576 B)
  float cam[4] = {};   // cbSceneParam +48: SC_CameraPos
  float env_conv[12] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 3, 0, b3, sizeof(b3))) return false;
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 48, cam, sizeof(cam))) return false;
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1424, env_conv, sizeof(env_conv));

  // Test if SC_CameraPos lies inside this region box using exact GXEnvMapRegion invWorld & extents.
  const float lx = b3[16] * cam[0] + b3[17] * cam[1] + b3[18] * cam[2] + b3[19];
  const float ly = b3[20] * cam[0] + b3[21] * cam[1] + b3[22] * cam[2] + b3[23];
  const float lz = b3[24] * cam[0] + b3[25] * cam[1] + b3[26] * cam[2] + b3[27];
  const float min_dist = (std::min)({b3[32] * (1.0f - std::fabs(lx)), b3[33] * (1.0f - std::fabs(ly)),
                                     b3[34] * (1.0f - std::fabs(lz))});
  if (!(min_dist >= 0.0f) || !std::isfinite(min_dist)) return false;

  const float t = std::clamp(min_dist * b3[38], 0.0f, 1.0f);
  const float smooth_t = t * t * (3.0f - 2.0f * t);
  const float blend_alpha = std::clamp(b3[80] * smooth_t, 0.0f, 1.0f);
  if (blend_alpha <= 0.001f) return false;

  resource cube0 = {0}, cube1 = {0};
  {
    std::lock_guard resource_lock(host.resource_cache_mutex);
    cube0 = host.bound_resource(cmd_list, shader_stage::pixel, 25);  // t25 g_IBLTexture
    if (is_lerp) cube1 = host.bound_resource(cmd_list, shader_stage::pixel, 26);  // t26 g_IBLTexture2 ([Lerp] only)
  }
  if (cube0 == 0) return false;

  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (!host.ensure_rt_envmap(native_dev)) return false;

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  // Emit ER's own GXEnvMapRegion draw first with 100% untouched graphics state.
  native->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);

  RtEnvRegionInputs ein;
  ein.cube0 = reinterpret_cast<ID3D12Resource*>(cube0.handle);
  ein.cube1 = (cube1 != 0 && cube1 != cube0) ? reinterpret_cast<ID3D12Resource*>(cube1.handle) : nullptr;
  std::memcpy(ein.env_conv, env_conv, sizeof(ein.env_conv));
  ein.interp_ratio = std::clamp(b3[104], 0.0f, 1.0f);
  ein.color_scale = std::max(b3[36], 0.0f);
  ein.blend_alpha = blend_alpha;
  const bool has_sh1 = b3[143] > 1e-6f;
  const float sh_t = has_sh1 ? ein.interp_ratio : 0.0f;
  for (int i = 0; i < 4; ++i) ein.sh_lum[i] = b3[136 + i] * (1.0f - sh_t) + b3[140 + i] * sh_t;
  ein.frame = host.frame.load();

  bool recorded_env = false;
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtEnvMap);
    recorded_env = host.rt_envmap.RecordRegion(native, ein);
  }
  if (recorded_env) host.restore_taa_state(cmd_list);
  return true;
}

bool ReadLightAccCamera(const RtDrawHost& host, command_list* cmd_list, LightAccCamera* out) {
  float buf[48];
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 0, 0, buf, sizeof(buf))) return false;
  const float* ip = buf;       // +0:   g_InvProjMatrix (4 rows)
  const float* v = buf + 16;   // +64:  g_ViewMatrix (3 rows)
  const float* c = buf + 32;   // +128: g_CameraMatrix (4 rows)
  if (!(ip[0] > 0.0f && ip[5] > 0.0f && std::fabs(ip[11] - 1.0f) < 1e-3f && ip[14] > 0.0f &&
        std::fabs(c[12]) < 1e-3f && std::fabs(c[13]) < 1e-3f && std::fabs(c[14]) < 1e-3f &&
        std::fabs(c[15] - 1.0f) < 1e-3f))
    return false;
  if (!std::isfinite(c[3]) || !std::isfinite(c[7]) || !std::isfinite(c[11])) return false;

  // Invert g_InvProjMatrix -> exact g_ProjMatrix (with jitter, depth_scale, depth_bias); cbLightAccParam.g_ProjMatrix
  // (+208) is zeroed at GXLightDeferredAO, whereas g_InvProjMatrix/g_ViewMatrix/g_CameraMatrix are exact for frame N.
  double p[4][4];
  if (!InvertProj4x4(ip, p)) return false;
  if (!(p[0][0] > 0.0 && p[1][1] > 0.0 && std::fabs(p[3][2] - 1.0) < 1e-3 && p[2][3] > 0.0)) return false;
  MulProjViewRel(p, v, out->view_proj);
  out->camera[0] = c[3];
  out->camera[1] = c[7];
  out->camera[2] = c[11];
  return true;
}

bool CaptureDeferredFrame(const RtDrawHost& host, command_list* cmd_list, RtDeferredFrame* out) {
  if (out == nullptr || cmd_list == nullptr) return false;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  CmdState* const st = GetCmdState(cmd_list);
  if (st == nullptr || st->viewport_count == 0 || st->rt_count < 2 || st->render_targets[0] == 0 ||
      st->render_targets[1] == 0)
    return false;

  const resource rt0 = dev->get_resource_from_view(st->render_targets[0]);
  const resource rt1 = dev->get_resource_from_view(st->render_targets[1]);
  if (rt0 == 0 || rt1 == 0) return false;

  const resource_desc rd0 = dev->get_resource_desc(rt0);
  const resource_desc rd1 = dev->get_resource_desc(rt1);
  const uint32_t rw = host.render_width.load(std::memory_order_relaxed);
  const uint32_t rh = host.render_height.load(std::memory_order_relaxed);
  if (rw > 0 && rh > 0 && (rd0.texture.width != rw || rd0.texture.height != rh)) return false;

  resource gbuf0 = {0}, depth = {0}, gbuf1 = {0}, gbuf2 = {0}, shadow_ao = {0}, er_diff_ibl = {0};
  {
    std::lock_guard resource_lock(host.resource_cache_mutex);
    gbuf0 = host.bound_resource(cmd_list, shader_stage::pixel, 0);
    depth = host.bound_resource(cmd_list, shader_stage::pixel, 1);
    gbuf1 = host.bound_resource(cmd_list, shader_stage::pixel, 3);
    gbuf2 = host.bound_resource(cmd_list, shader_stage::pixel, 4);
    er_diff_ibl = host.bound_resource(cmd_list, shader_stage::pixel, 6);
    shadow_ao = host.bound_resource(cmd_list, shader_stage::pixel, 32);
  }
  if (gbuf0 == 0 || depth == 0 || gbuf1 == 0 || gbuf2 == 0) return false;

  float b0[48] = {};
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 0, 0, b0, sizeof(b0))) return false;
  if (!(b0[0] > 0.0f && b0[5] > 0.0f && std::isfinite(b0[35]) && std::isfinite(b0[39]) && std::isfinite(b0[43])))
    return false;

  float shadow_col[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float pre_exp = 1.0f;
  float dyn_scale[2] = {0.0f, 0.0f};
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 544, shadow_col, sizeof(shadow_col));
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1160, &pre_exp, sizeof(pre_exp));
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1376, dyn_scale, sizeof(dyn_scale));
  if (!std::isfinite(pre_exp) || pre_exp <= 1e-4f) pre_exp = 1.0f;

  out->gbuf0 = reinterpret_cast<ID3D12Resource*>(gbuf0.handle);
  out->depth = reinterpret_cast<ID3D12Resource*>(depth.handle);
  out->gbuf1 = reinterpret_cast<ID3D12Resource*>(gbuf1.handle);
  out->gbuf2 = reinterpret_cast<ID3D12Resource*>(gbuf2.handle);
  out->shadow_ao = reinterpret_cast<ID3D12Resource*>(shadow_ao.handle);
  out->er_diffuse_ibl = reinterpret_cast<ID3D12Resource*>(er_diff_ibl.handle);
  out->diff_rtv.ptr = static_cast<SIZE_T>(st->render_targets[0].handle);
  out->spec_rtv.ptr = static_cast<SIZE_T>(st->render_targets[1].handle);
  out->rt0_format = static_cast<DXGI_FORMAT>(rd0.texture.format);
  out->rt1_format = static_cast<DXGI_FORMAT>(rd1.texture.format);
  out->viewport = {st->viewports[0].x, st->viewports[0].y, st->viewports[0].width, st->viewports[0].height,
                   st->viewports[0].min_depth, st->viewports[0].max_depth};
  out->active_width = static_cast<uint32_t>(std::lround(st->viewports[0].width));
  out->active_height = static_cast<uint32_t>(std::lround(st->viewports[0].height));
  std::memcpy(out->inv_proj, b0 + 0, sizeof(out->inv_proj));
  std::memcpy(out->view_mat, b0 + 16, sizeof(out->view_mat));
  std::memcpy(out->cam_mat, b0 + 32, sizeof(out->cam_mat));
  out->shadow_color[0] = std::clamp(shadow_col[0], 0.0f, 1.0f);
  out->shadow_color[1] = std::clamp(shadow_col[1], 0.0f, 1.0f);
  out->shadow_color[2] = std::clamp(shadow_col[2], 0.0f, 1.0f);
  const float fb_sx =
      (rd0.texture.width > 0) ? static_cast<float>(out->active_width) / static_cast<float>(rd0.texture.width) : 1.0f;
  const float fb_sy =
      (rd0.texture.height > 0) ? static_cast<float>(out->active_height) / static_cast<float>(rd0.texture.height) : 1.0f;
  out->dyn_scale[0] =
      (std::isfinite(dyn_scale[0]) && dyn_scale[0] > 0.01f && dyn_scale[0] <= 1.01f) ? dyn_scale[0] : std::clamp(fb_sx, 0.01f, 1.0f);
  out->dyn_scale[1] =
      (std::isfinite(dyn_scale[1]) && dyn_scale[1] > 0.01f && dyn_scale[1] <= 1.01f) ? dyn_scale[1] : std::clamp(fb_sy, 0.01f, 1.0f);
  out->pre_exposure = pre_exp;
  return out->active_width > 0 && out->active_height > 0;
}

void CaptureRtIndirectComposite(const RtDrawHost& host, command_list* cmd_list) {
  if (!host.settings.rt_refl.load(std::memory_order_relaxed)) return;
  if (!host.ray_tracing_active || !host.ray_tracing_active()) return;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return;

  CmdState* const st = GetCmdState(cmd_list);
  if (st == nullptr || st->viewport_count == 0 || st->rt_count == 0 || st->render_targets[0] == 0) return;
  const resource rt0 = dev->get_resource_from_view(st->render_targets[0]);
  if (rt0 == 0) return;
  const resource_desc rd = dev->get_resource_desc(rt0);
  const uint32_t rw = host.render_width.load(std::memory_order_relaxed);
  const uint32_t rh = host.render_height.load(std::memory_order_relaxed);
  if (rw > 0 && rh > 0 && (rd.texture.width != rw || rd.texture.height != rh)) return;

  resource diff_tex = {0}, emis_tex = {0};
  {
    std::lock_guard resource_lock(host.resource_cache_mutex);
    diff_tex = host.bound_resource(cmd_list, shader_stage::pixel, 6);  // g_DiffuseAccTexture (post-albedo)
    emis_tex = host.bound_resource(cmd_list, shader_stage::pixel, 8);  // g_EmissiveAccTexture
  }
  if (diff_tex == 0) return;

  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (!host.ensure_rt_indirect || !host.ensure_rt_indirect(native_dev)) return;

  float pre_exp = 1.0f;
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1160, &pre_exp, sizeof(pre_exp));
  if (!std::isfinite(pre_exp) || pre_exp <= 1e-4f) pre_exp = 1.0f;

  RtIndirectCompositeInputs cin;
  cin.diff_post_albedo = reinterpret_cast<ID3D12Resource*>(diff_tex.handle);
  cin.emissive = emis_tex != 0 ? reinterpret_cast<ID3D12Resource*>(emis_tex.handle) : nullptr;
  cin.active_width = static_cast<uint32_t>(std::lround(st->viewports[0].width));
  cin.active_height = static_cast<uint32_t>(std::lround(st->viewports[0].height));
  cin.pre_exposure = pre_exp;
  cin.use_surface_cache = host.settings.rt_refl_surface_cache.load(std::memory_order_relaxed);
  cin.frame = host.frame.load(std::memory_order_relaxed);

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (host.rt_indirect.CaptureComposite(native, cin, &host.rt_timer)) {
    host.restore_taa_state(cmd_list);
  }
}

bool RunRtDeferred(const RtDrawHost& host, command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count,
                   uint32_t first_vertex, uint32_t first_instance) {
  const bool ao_on = host.settings.rt_ao.load(std::memory_order_relaxed);
  const bool refl_on = host.settings.rt_refl.load(std::memory_order_relaxed);
  if (!ao_on && !refl_on) return false;
  if (!host.ray_tracing_active || !host.ray_tracing_active()) return false;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  const uint64_t frame = host.frame.load(std::memory_order_relaxed);
  uint64_t tlas_frame = frame;
  const D3D12_GPU_VIRTUAL_ADDRESS tlas_va = host.peek_tlas ? host.peek_tlas(frame, &tlas_frame) : 0;
  RtDeferredFrame df;
  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (tlas_va == 0 || !CaptureDeferredFrame(host, cmd_list, &df) || !host.ensure_rt_indirect ||
      !host.ensure_rt_indirect(native_dev)) {
    return false;
  }

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  // Emit ER's native GXLightDeferredAO draw first so diffuse/specular fallbacks & sky stay intact.
  native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);

  float origin_accum[3] = {0.0f, 0.0f, 0.0f};
  uint64_t origin_epoch = 0;
  host.rt_prop_blas.GetOriginAccum(tlas_frame, origin_accum, &origin_epoch);

  RtDeferredInputs in;
  in.tlas_va = tlas_va;
  in.tlas_frame = tlas_frame;
  in.frame = frame;
  in.gbuf0 = df.gbuf0;
  in.depth = df.depth;
  in.gbuf1 = df.gbuf1;
  in.gbuf2 = df.gbuf2;
  in.er_diffuse_ibl = df.er_diffuse_ibl;
  in.diff_rtv = df.diff_rtv;
  in.spec_rtv = df.spec_rtv;
  in.rt0_format = df.rt0_format;
  in.rt1_format = df.rt1_format;
  in.viewport = df.viewport;
  in.active_width = df.active_width;
  in.active_height = df.active_height;
  std::memcpy(in.inv_proj, df.inv_proj, sizeof(in.inv_proj));
  std::memcpy(in.view_mat, df.view_mat, sizeof(in.view_mat));
  std::memcpy(in.cam_mat, df.cam_mat, sizeof(in.cam_mat));
  std::memcpy(in.origin_accum, origin_accum, sizeof(in.origin_accum));
  in.pre_exposure = df.pre_exposure;

  in.ao_enabled = ao_on;
  in.ao_radius = host.settings.rt_ao_radius.load(std::memory_order_relaxed);
  in.ao_strength = host.settings.rt_ao_strength.load(std::memory_order_relaxed);
  in.er_ao_ray_bias = host.er_ao_ray_bias ? host.er_ao_ray_bias() : 0.0f;

  in.refl_enabled = refl_on;
  in.refl_blend = host.settings.rt_refl_blend.load(std::memory_order_relaxed);
  in.refl_max_roughness = host.settings.rt_refl_max_roughness.load(std::memory_order_relaxed);
  in.refl_max_ray_dist = host.settings.rt_refl_max_dist.load(std::memory_order_relaxed);
  in.refl_debug_mode = host.settings.rt_refl_debug_mode.load(std::memory_order_relaxed);

  in.use_alpha_test = true;
  in.use_screen_history = host.settings.rt_refl_screen_history.load(std::memory_order_relaxed);
  in.use_surface_cache = host.settings.rt_refl_surface_cache.load(std::memory_order_relaxed);
  in.drop_fake_fill =
      host.settings.rt_sun.load(std::memory_order_relaxed) &&
      host.settings.rt_sun_drop_fake_fill.load(std::memory_order_relaxed);
  in.hit_scene = host.rt_hit_scene.ready() ? &host.rt_hit_scene : nullptr;
  in.env_map = host.rt_envmap.ready() ? &host.rt_envmap : nullptr;
  in.timer = &host.rt_timer;

  if (host.rt_indirect.RunDeferred(native, in)) {
    if (host.diag_capture != nullptr && host.diag_capture->WantFirstFrameChannel(kChanAlbedo, frame)) {
      constexpr D3D12_RESOURCE_STATES kGbufReadState =
          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      host.diag_capture->CaptureGpuTexture(native_dev, native, kChanAlbedo, "albedo", frame, df.gbuf2, kGbufReadState,
                                           DiagDecodeMode::kUnormDirect, 1.0f, df.active_width, df.active_height);
      if (df.gbuf1 != nullptr) {
        host.diag_capture->CaptureGpuTexture(native_dev, native, kChanMaterial, "material", frame, df.gbuf1,
                                             kGbufReadState, DiagDecodeMode::kUnormDirect, 1.0f, df.active_width,
                                             df.active_height);
      }
    }
    host.restore_taa_state(cmd_list);
  }
  return true;
}

bool RunRtSun(const RtDrawHost& host, command_list* cmd_list) {
  if (!host.settings.rt_sun.load(std::memory_order_relaxed)) return false;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  buffer_range cb_light = {};
  int at = 0;
  if (!host.bound_constant_range(cmd_list, shader_stage::pixel, 5, &cb_light, at) || cb_light.buffer == 0)
    return false;
  auto* const cb_res = reinterpret_cast<ID3D12Resource*>(cb_light.buffer.handle);
  if (cb_res == nullptr) return false;
  const uint64_t res_width = cb_res->GetDesc().Width;
  if (cb_light.offset >= res_width) return false;
  const uint64_t rem_bytes = (res_width - cb_light.offset) & ~uint64_t{255};
  const uint64_t cbv_bytes = (cb_light.size != UINT64_MAX) ? (cb_light.size & ~uint64_t{255}) : rem_bytes;
  const uint64_t avail_bytes = (std::min<uint64_t>)((std::min<uint64_t>)(cbv_bytes, rem_bytes), 65536u);
  if (avail_bytes < RtSun::kErDirLightSetStride) return false;
  const D3D12_GPU_VIRTUAL_ADDRESS cb_light_va = cb_res->GetGPUVirtualAddress() + cb_light.offset;
  if (cb_light_va == 0) return false;

  RtDeferredFrame df;
  if (!CaptureDeferredFrame(host, cmd_list, &df) || df.shadow_ao == nullptr) return false;

  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (!host.ensure_rt_sun || !host.ensure_rt_sun(native_dev)) return false;

  const uint64_t frame = host.frame.load(std::memory_order_relaxed);
  const int vis_mode = host.settings.rt_sun_vis_mode.load(std::memory_order_relaxed);

  RtSunInputs in;
  in.cb_light_va = cb_light_va;
  in.cb_light_size = static_cast<uint32_t>(avail_bytes);
  in.frame = frame;
  in.gbuf0 = df.gbuf0;
  in.depth = df.depth;
  in.gbuf1 = df.gbuf1;
  in.gbuf2 = df.gbuf2;
  in.shadow_ao = df.shadow_ao;
  in.diff_rtv = df.diff_rtv;
  in.spec_rtv = df.spec_rtv;
  in.rt0_format = df.rt0_format;
  in.rt1_format = df.rt1_format;
  in.viewport = df.viewport;
  in.active_width = df.active_width;
  in.active_height = df.active_height;
  std::memcpy(in.inv_proj, df.inv_proj, sizeof(in.inv_proj));
  std::memcpy(in.cam_mat, df.cam_mat, sizeof(in.cam_mat));
  std::memcpy(in.shadow_color, df.shadow_color, sizeof(in.shadow_color));
  std::memcpy(in.dyn_scale, df.dyn_scale, sizeof(in.dyn_scale));
  in.pre_exposure = df.pre_exposure;
  in.angular_diameter_deg = host.settings.rt_sun_angular_deg.load(std::memory_order_relaxed);
  in.drop_fake_fill = host.settings.rt_sun_drop_fake_fill.load(std::memory_order_relaxed);
  in.enable_transmittance = host.settings.rt_transmittance.load(std::memory_order_relaxed);
  in.er_sun_skipped = host.skip_er_sun_active ? host.skip_er_sun_active() : false;
  in.er_sun_ray_bias = host.er_sun_ray_bias ? host.er_sun_ray_bias() : 0.0f;
  if (vis_mode > 0 && host.ray_tracing_active && host.ray_tracing_active()) {
    uint64_t tlas_frame = frame;
    const auto tlas_va = host.peek_tlas ? host.peek_tlas(frame, &tlas_frame) : 0;
    if (tlas_va != 0 && host.rt_hit_scene.ready()) {
      in.trace_visibility = true;
      in.native_instances_only = vis_mode == 1;
      in.max_ray_dist = host.settings.rt_sun_max_dist.load(std::memory_order_relaxed);
      in.debug_mode = host.settings.rt_sun_debug_mode.load(std::memory_order_relaxed);
      in.tlas_va = tlas_va;
      in.tlas_frame = tlas_frame;
      in.hit_scene = &host.rt_hit_scene;
    }
  }

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool ran = false;
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtSun);
    ran = host.rt_sun.Run(native, in);
  }
  if (ran) {
    host.restore_taa_state(cmd_list);
  }
  return ran;
}

bool RunRtLocal(const RtDrawHost& host, command_list* cmd_list) {
  if (!host.settings.rt_local.load(std::memory_order_relaxed)) return false;
  if (!host.ray_tracing_active || !host.ray_tracing_active()) return false;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  const uint64_t frame = host.frame.load(std::memory_order_relaxed);
  uint64_t tlas_frame = frame;
  const D3D12_GPU_VIRTUAL_ADDRESS tlas_va = host.peek_tlas ? host.peek_tlas(frame, &tlas_frame) : 0;
  if (tlas_va == 0 || !host.rt_hit_scene.ready()) return false;

  resource light_indices = {0}, light_lookup = {0}, point_lights = {0}, spot_lights = {0};
  {
    std::lock_guard resource_lock(host.resource_cache_mutex);
    light_indices = host.bound_resource(cmd_list, shader_stage::pixel, 59);
    light_lookup = host.bound_resource(cmd_list, shader_stage::pixel, 60);
    point_lights = host.bound_resource(cmd_list, shader_stage::pixel, 61);
    spot_lights = host.bound_resource(cmd_list, shader_stage::pixel, 62);
  }
  if (light_indices == 0 || light_lookup == 0 || point_lights == 0 || spot_lights == 0) return false;

  RtDeferredFrame df;
  if (!CaptureDeferredFrame(host, cmd_list, &df)) return false;

  uint32_t tile_info[2] = {32u, 0u};
  host.read_bound_constants(cmd_list, shader_stage::pixel, 8, 1056, tile_info, sizeof(tile_info));
  const uint32_t tile_size = tile_info[0] > 0u ? tile_info[0] : 32u;
  const uint32_t tiles_x = tile_info[1] > 0u ? tile_info[1] : ((df.active_width + tile_size - 1u) / tile_size);
  const uint32_t tiles_y = (df.active_height + tile_size - 1u) / tile_size;

  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (!host.ensure_rt_local || !host.ensure_rt_local(native_dev)) return false;

  RtLocalInputs in;
  in.frame = frame;
  in.gbuf0 = df.gbuf0;
  in.depth = df.depth;
  in.gbuf1 = df.gbuf1;
  in.gbuf2 = df.gbuf2;
  in.light_indices = reinterpret_cast<ID3D12Resource*>(light_indices.handle);
  in.light_lookup = reinterpret_cast<ID3D12Resource*>(light_lookup.handle);
  in.er_points = reinterpret_cast<ID3D12Resource*>(point_lights.handle);
  in.er_spots = reinterpret_cast<ID3D12Resource*>(spot_lights.handle);
  in.tile_size = tile_size;
  in.tiles_x = tiles_x;
  in.tile_count = tiles_x * tiles_y;
  in.diff_rtv = df.diff_rtv;
  in.spec_rtv = df.spec_rtv;
  in.rt0_format = df.rt0_format;
  in.rt1_format = df.rt1_format;
  in.viewport = df.viewport;
  in.active_width = df.active_width;
  in.active_height = df.active_height;
  std::memcpy(in.inv_proj, df.inv_proj, sizeof(in.inv_proj));
  std::memcpy(in.cam_mat, df.cam_mat, sizeof(in.cam_mat));
  in.pre_exposure = df.pre_exposure;
  in.trace_shadows = host.settings.rt_local_trace_shadows.load(std::memory_order_relaxed);
  in.shadow_rays_per_px =
      static_cast<uint32_t>(std::clamp(host.settings.rt_local_rays.load(std::memory_order_relaxed), 1, 2));
  in.enable_transmittance = host.settings.rt_transmittance.load(std::memory_order_relaxed);
  in.er_sun_ray_bias = host.er_sun_ray_bias ? host.er_sun_ray_bias() : 0.0f;
  in.debug_mode = host.settings.rt_local_debug_mode.load(std::memory_order_relaxed);
  in.tlas_va = tlas_va;
  in.tlas_frame = tlas_frame;
  in.hit_scene = &host.rt_hit_scene;

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool ran = false;
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtLocal);
    ran = host.rt_local.Run(native, in);
  }
  if (ran) {
    host.restore_taa_state(cmd_list);
  }
  return ran;
}

bool RunRtLocalHero(const RtDrawHost& host, command_list* cmd_list, bool is_spot) {
  if (!host.settings.rt_local.load(std::memory_order_relaxed)) return false;
  if (!host.ray_tracing_active || !host.ray_tracing_active()) return false;
  device* const dev = cmd_list->get_device();
  if (!host.is_tracked_device(dev)) return false;

  const uint64_t frame = host.frame.load(std::memory_order_relaxed);
  uint64_t tlas_frame = frame;
  const D3D12_GPU_VIRTUAL_ADDRESS tlas_va = host.peek_tlas ? host.peek_tlas(frame, &tlas_frame) : 0;
  if (tlas_va == 0 || !host.rt_hit_scene.ready()) return false;

  float b1[44] = {};
  if (!host.read_bound_constants(cmd_list, shader_stage::pixel, 1, 0, b1, is_spot ? 176u : 112u)) return false;

  RtDeferredFrame df;
  if (!CaptureDeferredFrame(host, cmd_list, &df)) return false;

  DecodedHeroLight dec;
  if (!DecodeHeroLightCb(b1, df.cam_mat, is_spot, &dec)) return false;
  if (dec.energy <= 1e-6f) return true;  // muted/zero hero light -> suppress ER's empty draw cleanly

  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  if (!host.ensure_rt_local || !host.ensure_rt_local(native_dev)) return false;

  RtLocalHeroInputs in;
  in.frame = frame;
  in.gbuf0 = df.gbuf0;
  in.depth = df.depth;
  in.gbuf1 = df.gbuf1;
  in.gbuf2 = df.gbuf2;
  std::memcpy(in.pos_world, dec.pos_w, sizeof(in.pos_world));
  in.inv_r2 = dec.inv_r2;
  std::memcpy(in.diff_color, dec.diff_col, sizeof(in.diff_color));
  in.inv_a = dec.inv_a;
  std::memcpy(in.spec_color, dec.spec_col, sizeof(in.spec_color));
  in.is_spot = is_spot;
  if (is_spot) {
    std::memcpy(in.view_to_light, b1 + 16, sizeof(in.view_to_light));
  }
  in.diff_rtv = df.diff_rtv;
  in.spec_rtv = df.spec_rtv;
  in.rt0_format = df.rt0_format;
  in.rt1_format = df.rt1_format;
  in.viewport = df.viewport;
  in.active_width = df.active_width;
  in.active_height = df.active_height;
  std::memcpy(in.inv_proj, df.inv_proj, sizeof(in.inv_proj));
  std::memcpy(in.cam_mat, df.cam_mat, sizeof(in.cam_mat));
  in.pre_exposure = df.pre_exposure;
  in.trace_shadows = host.settings.rt_local_trace_shadows.load(std::memory_order_relaxed);
  in.enable_transmittance = host.settings.rt_transmittance.load(std::memory_order_relaxed);
  in.er_sun_ray_bias = host.er_sun_ray_bias ? host.er_sun_ray_bias() : 0.0f;
  in.debug_mode = host.settings.rt_local_debug_mode.load(std::memory_order_relaxed);
  in.tlas_va = tlas_va;
  in.tlas_frame = tlas_frame;
  in.hit_scene = &host.rt_hit_scene;

  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool ran = false;
  {
    ScopedRtSpan span(&host.rt_timer, native, RtStage::kRtLocal);
    ran = host.rt_local.RunHero(native, in);
  }
  if (ran) {
    host.restore_taa_state(cmd_list);
  }
  return ran;
}

}  // namespace erdlss
