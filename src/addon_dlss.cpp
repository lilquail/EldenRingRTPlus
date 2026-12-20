// DLSS/TAA replacement, Ray Reconstruction guides, AO upscale, vegetation mask, sharpening, CA, and UI capture.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "kVegetationMaskCs.h"

namespace erdlss::addon {

namespace {

// Synchronized camera + viewport snapshot recorded alongside MakeRrGuides (cbLightAccParam b0)
// so DLSS-RR receives matching guides, unjittered camera matrices, and specular hit distance.
struct RrCameraSnapshot {
  bool valid = false;
  uint64_t frame = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float world_to_view[16] = {};
  float view_to_clip[16] = {};
};

std::mutex g_rr_camera_mutex;
RrCameraSnapshot g_rr_camera;

}  // namespace

// --- DLSS --------------------------------------------------------------------------------------------------

void RetireOutput() {
  if (g_output != 0) g_retired.push_back({g_output, g_frame.load()});
  g_output = {0};
  g_output_width = g_output_height = 0;
}

bool EnsureOutput(device* dev, uint32_t width, uint32_t height, format fmt) {
  if (g_output != 0 && g_output_width == width && g_output_height == height && g_output_format == fmt) return true;
  RetireOutput();
  const resource_desc desc(width, height, 1, 1, fmt, 1, memory_heap::default_,
                           resource_usage::unordered_access | resource_usage::copy_source |
                               resource_usage::shader_resource);
  if (!dev->create_resource(desc, nullptr, resource_usage::unordered_access, &g_output)) {
    g_output = {0};
    Log(reshade::log::level::error, "Could not create the DLSS output texture.");
    return false;
  }
  dev->set_resource_name(g_output, "EldenRingDLSS output");
  g_output_width = width;
  g_output_height = height;
  g_output_format = fmt;
  return true;
}

bool EnsureExposure(device* dev) {
  if (g_exposure != 0) return true;
  const resource_desc tex(1, 1, 1, 1, format::r32_float, 1, memory_heap::default_,
                          resource_usage::shader_resource | resource_usage::copy_dest);
  const resource_desc upload(kExposureSlots * kExposureSlotBytes, memory_heap::upload, resource_usage::copy_source);
  void* mapped = nullptr;
  if (!dev->create_resource(tex, nullptr, resource_usage::shader_resource, &g_exposure) ||
      !dev->create_resource(upload, nullptr, resource_usage::cpu_access, &g_exposure_upload) ||
      !dev->map_buffer_region(g_exposure_upload, 0, UINT64_MAX, map_access::write_only, &mapped)) {
    Log(reshade::log::level::error, "Could not create the DLSS exposure texture; using auto-exposure.");
    if (g_exposure_upload != 0) dev->destroy_resource(g_exposure_upload);
    if (g_exposure != 0) dev->destroy_resource(g_exposure);
    g_exposure = g_exposure_upload = {0};
    g_config.game_exposure = false;
    return false;
  }
  dev->set_resource_name(g_exposure, "EldenRingDLSS exposure");
  g_exposure_mapped = static_cast<uint8_t*>(mapped);
  return true;
}

// Records the copy of this frame's exposure into the 1x1 texture DLSS reads.
void UploadExposure(command_list* cmd_list, float exposure) {
  const uint64_t offset = (g_frame.load() % kExposureSlots) * kExposureSlotBytes;
  std::memcpy(g_exposure_mapped + offset, &exposure, sizeof(exposure));
  cmd_list->barrier(g_exposure, resource_usage::shader_resource, resource_usage::copy_dest);
  cmd_list->copy_buffer_to_texture(g_exposure_upload, offset, 1, 1, g_exposure, 0);
  cmd_list->barrier(g_exposure, resource_usage::copy_dest, resource_usage::shader_resource);
}

void SetInfo(const std::string& info) {
  std::lock_guard lock(g_info_mutex);
  g_taa_info = info;
  if (info != g_logged_info) {
    g_logged_info = info;
    Log(reshade::log::level::info, info);
  }
}

void DestroyMask(device* dev) {
  for (const auto& [res, view] : g_stencil_views) dev->destroy_resource_view(view);
  g_stencil_views.clear();
  if (g_mask_uav != 0) dev->destroy_resource_view(g_mask_uav);
  if (g_mask != 0) dev->destroy_resource(g_mask);
  g_mask_uav = {0};
  g_mask = {0};
}

bool EnsureMask(device* dev, uint32_t width, uint32_t height) {
  if (g_mask_failed) return false;
  if (g_mask_pipeline == 0) {
    const pipeline_layout_param params[] = {
        constant_range{0, 0, 0, 4, shader_stage::compute},
        descriptor_range{0, 0, 0, 1, shader_stage::compute, 1, descriptor_type::texture_shader_resource_view},
        descriptor_range{0, 0, 0, 1, shader_stage::compute, 1, descriptor_type::texture_unordered_access_view},
    };
    shader_desc cs = {};
    cs.code = kVegetationMaskCs;
    cs.code_size = sizeof(kVegetationMaskCs);
    const pipeline_subobject subobject = {pipeline_subobject_type::compute_shader, 1, &cs};
    if (!dev->create_pipeline_layout(3, params, &g_mask_layout) ||
        !dev->create_pipeline(g_mask_layout, 1, &subobject, &g_mask_pipeline)) {
      Log(reshade::log::level::error, "Could not create the vegetation mask shader; mask disabled.");
      g_mask_failed = true;
      return false;
    }
  }
  if (g_mask != 0) {
    const resource_desc d = dev->get_resource_desc(g_mask);
    if (d.texture.width == width && d.texture.height == height) return true;
    DestroyMask(dev);  // new size: the game recreated its render targets, so cached stencil views are stale too
  }
  const resource_desc desc(width, height, 1, 1, format::r8_unorm, 1, memory_heap::default_,
                           resource_usage::unordered_access | resource_usage::shader_resource);
  if (!dev->create_resource(desc, nullptr, resource_usage::unordered_access, &g_mask) ||
      !dev->create_resource_view(g_mask, resource_usage::unordered_access, resource_view_desc(format::r8_unorm),
                                 &g_mask_uav)) {
    Log(reshade::log::level::error, "Could not create the vegetation mask texture; mask disabled.");
    DestroyMask(dev);
    g_mask_failed = true;
    return false;
  }
  dev->set_resource_name(g_mask, "EldenRingDLSS vegetation mask");
  return true;
}

// Records the mask computation and leaves the mask readable for DLSS. Returns false without a usable stencil.
bool BuildMask(command_list* cmd_list, resource stencil, uint32_t width, uint32_t height) {
  device* const dev = cmd_list->get_device();
  if (stencil == 0) return false;
  const resource_desc sd = dev->get_resource_desc(stencil);
  if (format_to_typeless(sd.texture.format) != format::r8_typeless || sd.texture.width != width ||
      sd.texture.height != height || !EnsureMask(dev, width, height))
    return false;
  resource_view& view = g_stencil_views[stencil.handle];
  if (view == 0 && !dev->create_resource_view(stencil, resource_usage::shader_resource,
                                              resource_view_desc(format::r8_uint), &view)) {
    g_stencil_views.erase(stencil.handle);
    return false;
  }
  const struct {
    float strength;
    uint32_t object_class, everything, unused;
  } constants = {g_config.vegetation_mask, kVegetationClass, g_config.mask_everything ? 1u : 0u, 0u};
  cmd_list->bind_pipeline(pipeline_stage::all_compute, g_mask_pipeline);
  cmd_list->push_constants(shader_stage::compute, g_mask_layout, 0, 0, 4, &constants);
  cmd_list->push_descriptors(shader_stage::compute, g_mask_layout, 1,
                             descriptor_table_update{{}, 0, 0, 1, descriptor_type::texture_shader_resource_view,
                                                     &view});
  cmd_list->push_descriptors(shader_stage::compute, g_mask_layout, 2,
                             descriptor_table_update{{}, 0, 0, 1, descriptor_type::texture_unordered_access_view,
                                                     &g_mask_uav});
  cmd_list->dispatch((width + 7) / 8, (height + 7) / 8, 1);
  cmd_list->barrier(g_mask, resource_usage::unordered_access, resource_usage::shader_resource);
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true))
    Log(reshade::log::level::info, "Vegetation mask active (strength " + std::to_string(g_config.vegetation_mask) +
                                       (g_config.mask_everything ? ", whole screen)." : ")."));
  return true;
}

// DLSS Frame Generation's inputs at the TAA: the frame's camera, depth and motion vectors (the same as DLSS's), in
// the states the game left them in; skipped until those are known.
void TagFrameGeneration(command_list* cmd_list, resource depth, resource motion, const SceneParams& scene,
                        uint32_t height, uint32_t in_width, uint32_t in_height) {
  Watch(depth.handle);
  Watch(motion.handle);
  const resource_usage depth_usage = WatchedUsage(depth.handle), motion_usage = WatchedUsage(motion.handle);
  if (depth_usage == resource_usage::undefined || motion_usage == resource_usage::undefined) return;
  erdlss::FgSceneInputs in;
  in.cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  in.depth = reinterpret_cast<ID3D12Resource*>(depth.handle);
  in.motion = reinterpret_cast<ID3D12Resource*>(motion.handle);
  in.depth_state = ToD3D12(depth_usage);
  in.motion_state = ToD3D12(motion_usage);
  in.width = in_width;
  in.height = in_height;
  // As for DLSS (ReplaceTaa), in UV units instead of render pixels.
  const float mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  in.mv_scale[0] = mv_scale / static_cast<float>(in_width);
  in.mv_scale[1] = mv_scale / static_cast<float>(in_height);
  in.jitter[0] = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  in.jitter[1] = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  in.camera = scene.fg;
  g_fg.TagScene(in);
}

// Returns true when DLSS replaced the draw. `screen` is CB_AA's g_vScreenPercentage: the share of the targets the
// scene was rendered into (top-left), below 1 with the engine's dynamic resolution.
bool ReplaceTaa(command_list* cmd_list, CmdData& data, const float screen[2]) {
  RrEvaluation rr_evaluation;
  const uint64_t draw = ++g_taa_draws;
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || state->rt_count == 0) return false;

  std::unique_lock resource_lock(g_resource_cache_mutex);
  const resource color = BoundResource(cmd_list, shader_stage::pixel, 0);   // SourceTex
  if (color != 0) g_taa_source = color.handle;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  resource depth = g_config.use_depth_copy ? data.depth_copy : data.depth;
  if (depth == 0) depth = {g_config.use_depth_copy ? g_depth_copy.load() : g_depth.load()};

  SceneParams scene;
  bool have_scene = data.scene_valid;
  if (have_scene) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
    have_scene = scene.width > 0;
  }

  const resource_desc td = target != 0 ? dev->get_resource_desc(target) : resource_desc();
  const uint32_t width = td.texture.width, height = td.texture.height;
  const auto share = [](uint32_t size, float percentage) {
    if (!(percentage > 0.2f && percentage < 1.0f)) return size;
    return std::min(size, std::max(1u, static_cast<uint32_t>(std::lround(size * percentage))));
  };
  const uint32_t in_width = share(width, screen[0]), in_height = share(height, screen[1]);
  g_render_width = width;
  g_render_height = height;
  g_input_width = in_width;
  g_input_height = in_height;
  bool valid = color != 0 && motion != 0 && target != 0 && depth != 0;
  if (valid) {
    const resource_desc cd = dev->get_resource_desc(color);
    const resource_desc md = dev->get_resource_desc(motion);
    const resource_desc dd = dev->get_resource_desc(depth);
    valid = cd.texture.width == width && cd.texture.height == height && cd.texture.format == td.texture.format &&
            md.texture.width == width && md.texture.height == height && md.texture.format == format::r16g16_float &&
            dd.texture.width == width && dd.texture.height == height;
  }
  resource_lock.unlock();
  // The scene constants' screen size is the full one or, with dynamic resolution, possibly the render size.
  const bool scene_ok =
      have_scene && ((scene.width == static_cast<float>(width) && scene.height == static_cast<float>(height)) ||
                     (scene.width == static_cast<float>(in_width) && scene.height == static_cast<float>(in_height)));

  static uint32_t last_in_width = 0, last_in_height = 0;
  if (draw == 1 || !valid || !scene_ok || in_width != last_in_width || in_height != last_in_height) {
    last_in_width = in_width;
    last_in_height = in_height;
    char text[512];
    std::snprintf(text, sizeof(text),
                  "TAA pass: color %s, motion %s, depth %s, target %s, scene rendered at %ux%u; scene constants %s "
                  "(%.0fx%.0f, exposure %.3g, pre-exposure %.3g, screen %% %.3g)%s",
                  Describe(dev, color).c_str(), Describe(dev, motion).c_str(), Describe(dev, depth).c_str(),
                  Describe(dev, target).c_str(), in_width, in_height,
                  have_scene ? (scene_ok ? "ok" : "size mismatch") : "missing", scene.width, scene.height,
                  scene.exposure, scene.pre_exposure, scene.screen_percentage,
                  valid ? "" : " - inputs incomplete, keeping the game's TAA");
    SetInfo(text);
  }
  if (valid && scene_ok && g_fg.attached())
    TagFrameGeneration(cmd_list, depth, motion, scene, height, in_width, in_height);
  if (!g_config.enabled || !valid || !scene_ok || !g_nvidia_ready) return false;

  std::lock_guard lock(g_dlss_mutex);
  if (!g_dlss.available()) return false;
  if (g_config.render_scale < 1.0f && g_upscale_at_composite)
    return PassThroughTaa(cmd_list, data, color, target, motion, scene, width, height, in_width, in_height);
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!EnsureOutput(dev, width, height, td.texture.format)) return false;
  const bool game_exposure = g_config.game_exposure && EnsureExposure(dev);
  const uint32_t create_w = FeatureRenderSize(width, in_width, g_config.render_scale);
  const uint32_t create_h = FeatureRenderSize(height, in_height, g_config.render_scale);
  const bool render_settled = AtRequestedRenderSize(width, in_width, g_config.render_scale) &&
                              AtRequestedRenderSize(height, in_height, g_config.render_scale);
  // Ray Reconstruction once its guides exist (drawn at the light pass earlier in the frame).
  // and the game's ray tracing is on.
  const bool want_rr = g_config.ray_reconstruction && g_dlss.rr_available() && g_guides_frame.load() != 0 &&
                       g_guides_frame.load() + 1 >= g_frame.load() && !g_rr_guides_failed &&
                       g_rr_guides.normal_roughness() != nullptr && g_rr_guides.diffuse_albedo() != nullptr &&
                       g_rr_guides.specular_albedo() != nullptr && RayTracingActive();
  if (g_dlss.has_feature() && (g_dlss.feature_rr() != want_rr || g_dlss.feature_width() != width ||
                               g_dlss.feature_height() != height ||
                               g_dlss.feature_scale() != g_config.render_scale || !g_dlss.feature_hdr() ||
                               g_dlss.feature_auto_exposure() == game_exposure ||
                               (render_settled && (in_width < width || in_height < height) &&
                                (!g_dlss.accepts(in_width, in_height) ||
                                 g_dlss.feature_render_width() > in_width + kRenderSizeSlack ||
                                 g_dlss.feature_render_height() > in_height + kRenderSizeSlack)))) {
    g_recreate = true;  // the old feature may still be in flight; it is released at present once the GPU is idle
    return false;
  }
  if (!g_dlss.has_feature()) {
    const bool created =
        g_dlss.Create(native, width, height, create_w, create_h, g_config.render_scale,
                      want_rr ? g_rr_preset.load() : g_config.preset, true, !game_exposure, want_rr);
    RestoreState(cmd_list, data);
    if (!created) {
      g_dlss_auto_disabled = true;
      g_config.enabled = false;
      Log(reshade::log::level::error, g_dlss.status() + "; DLSS disabled.");
    } else {
      g_dlss_auto_disabled = false;
      g_scale_requested = g_frame.load();
      Log(reshade::log::level::info, "Created DLSS feature for render scale " +
                                         std::to_string(g_config.render_scale) + ", preset " +
                                         std::to_string(g_config.preset) + ": " + g_dlss.status());
    }
    g_reset = true;
    return false;  // DLSS takes over from the next frame
  }
  // E.g. the frame after the feature was created, before the engine follows the render scale, or the first frames
  // after a loading screen.
  if (!g_dlss.accepts(in_width, in_height)) {
    g_scale_requested = g_frame.load();
    return false;
  }
  erdlss::ScopedRtSpan dlss_span(&g_rt_timer, native, erdlss::RtStage::kDlss);
  if (game_exposure) UploadExposure(cmd_list, scene.exposure);
  const bool masked = g_config.vegetation_mask > 0.0f &&
                      BuildMask(cmd_list, BoundResource(cmd_list, shader_stage::pixel, 5) /* g_StencilTex */, width,
                                height);

  erdlss::DlssInputs in;
  in.color = reinterpret_cast<ID3D12Resource*>(color.handle);
  in.depth = reinterpret_cast<ID3D12Resource*>(depth.handle);
  in.motion = reinterpret_cast<ID3D12Resource*>(motion.handle);
  in.output = reinterpret_cast<ID3D12Resource*>(g_output.handle);
  in.exposure = game_exposure && !g_dlss.feature_rr() ? reinterpret_cast<ID3D12Resource*>(g_exposure.handle) : nullptr;
  if (g_dlss.feature_rr()) {
    g_rr_guides.PatchSkyAlbedo(native, in.color, in.depth, in_width, in_height, scene.exposure);
    in.normal_roughness = g_rr_guides.normal_roughness();
    in.diffuse_albedo = g_rr_guides.diffuse_albedo();
    in.specular_albedo = g_rr_guides.specular_albedo();
    const uint64_t curr_frame = g_frame.load(std::memory_order_relaxed);
    const uint64_t guides_frame = g_guides_frame.load(std::memory_order_acquire);
    RrCameraSnapshot rr_cam;
    {
      std::lock_guard cam_lock(g_rr_camera_mutex);
      rr_cam = g_rr_camera;
    }
    if (rr_cam.valid && guides_frame != 0 && rr_cam.frame == guides_frame && curr_frame <= guides_frame + 1 &&
        rr_cam.width == in_width && rr_cam.height == in_height) {
      std::memcpy(in.world_to_view, rr_cam.world_to_view, sizeof(in.world_to_view));
      std::memcpy(in.view_to_clip, rr_cam.view_to_clip, sizeof(in.view_to_clip));
      in.has_camera_matrices = true;
    }
    ID3D12Resource* spec_hd = nullptr;
    uint64_t spec_hd_frame = 0;
    if (in.has_camera_matrices && g_rt_settings.ForRendering().rt_refl.load(std::memory_order_relaxed) &&
        g_rt_indirect.TryGetSpecularHitDistance(curr_frame, &spec_hd, in_width, in_height, &spec_hd_frame) &&
        spec_hd_frame == guides_frame) {
      in.specular_hit_distance = spec_hd;
    }
  }
  in.bias_mask = masked ? reinterpret_cast<ID3D12Resource*>(g_mask.handle) : nullptr;
  in.width = in_width;
  in.height = in_height;
  // Projection offset in render pixels with x right and y down (the viewport maps NDC onto the render size).
  in.jitter_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  in.jitter_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  CheckJitter(scene.jitter_ndc_x * 0.5f * in_width, -scene.jitter_ndc_y * 0.5f * in_height, &in.jitter_x,
              &in.jitter_y);
  // The game stores (current - previous) UV with x scaled by the aspect ratio, i.e. both axes in screen
  // heights; DLSS wants previous - current in render pixels.
  const float mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  in.mv_scale_x = mv_scale;
  in.mv_scale_y = mv_scale;
  in.reset = g_reset.exchange(false);
  in.frame_time_ms = g_frame_time_ms.load();
  erdlss::Marker(native, L"ERDLSS DLSS");
  const bool ok = g_dlss.Evaluate(native, in);
  if (masked) cmd_list->barrier(g_mask, resource_usage::shader_resource, resource_usage::unordered_access);
  RestoreState(cmd_list, data);
  if (!ok) {
    g_reset = true;
    g_recreate = true;
    if (++g_failures == 1) Log(reshade::log::level::error, g_dlss.status());
    return false;
  }
  rr_evaluation.Complete(g_dlss.feature_rr());

  cmd_list->barrier(g_output, resource_usage::unordered_access, resource_usage::copy_source);
  cmd_list->barrier(target, resource_usage::render_target, resource_usage::copy_dest);
  cmd_list->copy_resource(g_output, target);
  cmd_list->barrier(target, resource_usage::copy_dest, resource_usage::render_target);
  cmd_list->barrier(g_output, resource_usage::copy_source, resource_usage::unordered_access);
  dlss_span.End();
  data.dlss_applied = true;
  g_diag_capture.RecordEvent(erdlss::DiagCategory::kDlss, g_dlss.feature_rr() ? "DLSS_RR_Ok" : "DLSS_SR_Ok",
                             g_frame.load(), g_dlss_frames.load(), width, scene.exposure);
  // Upscaled: the passes after the TAA have to follow to full size (before the engine applies the scale, the frame is
  // already full size). The render scale is only held while DLSS keeps upscaling.
  if (g_config.render_scale < 1.0f) {
    g_last_upscale = g_frame.load();
    if (in_width < width || in_height < height) {
      if (g_stretch_inputs) StretchPostInputs(cmd_list, data, width, height, in_width, in_height);
      data.post_fix = g_post_fix;
      data.post_scale[0] = static_cast<float>(in_width) / static_cast<float>(width);
      data.post_scale[1] = static_cast<float>(in_height) / static_cast<float>(height);
      data.out_width = width;
      data.out_height = height;
      g_last_post_scale_x = data.post_scale[0];
      g_last_post_scale_y = data.post_scale[1];
      g_last_out_width = width;
      g_last_out_height = height;
    }
  }
  g_last_dlss_frame.store(g_frame.load(std::memory_order_relaxed), std::memory_order_relaxed);
  const uint64_t frames = ++g_dlss_frames;
  if (frames == 1 || frames % 3000 == 0) {
    char text[384];
    std::snprintf(text, sizeof(text),
                  "DLSS frame %llu: render %ux%u of %ux%u, jitter %+.3f %+.3f px, exposure %.3g (%s), failures %llu, "
                  "game sharpening %s, mip bias %+.2f on %llu samplers",
                  static_cast<unsigned long long>(frames), in_width, in_height, width, height, in.jitter_x,
                  in.jitter_y, scene.exposure,
                  game_exposure ? "game" : "auto", static_cast<unsigned long long>(g_failures.load()),
                  g_config.game_sharpening ? "on" : "off", g_applied_mip_bias,
                  static_cast<unsigned long long>(g_biased_samplers.load()));
    Log(reshade::log::level::info, std::string(text) + "; " + g_taa_jitter.status());
  }
  return true;
}

// Upscaling, at the final composite: DLSS turns HDRScene's top-left share into the full image (written back into
// HDRScene), with the inputs PassThroughTaa recorded in this frame. The composite then adds the UI as usual.
void FinishUpscale(command_list* cmd_list, CmdData& data) {
  device* const dev = cmd_list->get_device();
  const resource scene = BoundResource(cmd_list, shader_stage::pixel, 0);  // HDRScene
  if (scene == 0) return;
  Watch(scene.handle);  // a new texture's state is known once the game transitions it again
  const resource_usage scene_usage = WatchedUsage(scene.handle);
  if (!g_nvidia_ready) return;
  std::lock_guard lock(g_dlss_mutex);
  if (g_upscale.frame != g_frame.load() || scene_usage == resource_usage::undefined || !g_dlss.available()) return;
  const UpscaleInputs in = g_upscale;
  g_upscale.frame = 0;
  const resource_desc sd = dev->get_resource_desc(scene);
  const uint32_t width = sd.texture.width, height = sd.texture.height;
  if (width != g_render_width.load() || height != g_render_height.load()) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!EnsureOutput(dev, width, height, sd.texture.format)) return;
  if (g_dlss.has_feature() && (g_dlss.feature_width() != width || g_dlss.feature_height() != height ||
                               g_dlss.feature_scale() != g_config.render_scale || g_dlss.feature_hdr())) {
    g_recreate = true;
    return;
  }
  if (!g_dlss.has_feature()) {
    const bool created =
        g_dlss.Create(native, width, height,
                      FeatureRenderSize(width, in.width, g_config.render_scale),
                      FeatureRenderSize(height, in.height, g_config.render_scale),
                      g_config.render_scale, g_config.preset, false, false);
    RestoreState(cmd_list, data);
    if (!created) {
      g_dlss_auto_disabled = true;
      g_config.enabled = false;
      Log(reshade::log::level::error, g_dlss.status() + "; DLSS disabled.");
    } else {
      g_dlss_auto_disabled = false;
      g_scale_requested = g_frame.load();
      Log(reshade::log::level::info, "Created DLSS feature for render scale " +
                                         std::to_string(g_config.render_scale) + ", preset " +
                                         std::to_string(g_config.preset) + ": " + g_dlss.status());
    }
    g_reset = true;
    return;
  }
  if (!g_dlss.accepts(in.width, in.height)) {
    g_scale_requested = g_frame.load();
    return;
  }

  erdlss::DlssInputs dl;
  dl.color = reinterpret_cast<ID3D12Resource*>(scene.handle);
  dl.depth = reinterpret_cast<ID3D12Resource*>(in.depth.handle);
  dl.motion = reinterpret_cast<ID3D12Resource*>(in.motion.handle);
  dl.output = reinterpret_cast<ID3D12Resource*>(g_output.handle);
  dl.width = in.width;
  dl.height = in.height;
  dl.jitter_x = in.jitter_x;
  dl.jitter_y = in.jitter_y;
  dl.mv_scale_x = in.mv_scale;
  dl.mv_scale_y = in.mv_scale;
  dl.reset = in.reset;
  dl.frame_time_ms = g_frame_time_ms.load();
  erdlss::ScopedRtSpan dlss_span(&g_rt_timer, native, erdlss::RtStage::kDlss);
  erdlss::Marker(native, L"ERDLSS DLSS");
  const bool ok = g_dlss.Evaluate(native, dl);
  RestoreState(cmd_list, data);
  if (!ok) {
    if (++g_failures == 1) Log(reshade::log::level::error, g_dlss.status());
    return;
  }
  cmd_list->barrier(g_output, resource_usage::unordered_access, resource_usage::copy_source);
  cmd_list->barrier(scene, scene_usage, resource_usage::copy_dest);
  cmd_list->copy_resource(g_output, scene);
  cmd_list->barrier(scene, resource_usage::copy_dest, scene_usage);
  cmd_list->barrier(g_output, resource_usage::copy_source, resource_usage::unordered_access);
  dlss_span.End();
  g_last_upscale = g_frame.load();
  g_last_dlss_frame.store(g_frame.load(std::memory_order_relaxed), std::memory_order_relaxed);
  const uint64_t frames = ++g_dlss_frames;
  if (frames == 1 || frames % 3000 == 0) {
    char text[256];
    std::snprintf(text, sizeof(text),
                  "DLSS frame %llu (upscaling at the composite): render %ux%u of %ux%u %s, jitter %+.3f %+.3f px, "
                  "failures %llu, mip bias %+.2f",
                  static_cast<unsigned long long>(frames), in.width, in.height, width, height,
                  FormatName(sd.texture.format), in.jitter_x, in.jitter_y,
                  static_cast<unsigned long long>(g_failures.load()), g_applied_mip_bias);
    Log(reshade::log::level::info, text);
  }
}

// The sharpen pass reads g_SharpenIntensity from CB_AA (pixel shader b0, byte 152; the game uses 0.25). The
// constants for this frame are already in the upload heap but not yet read by the GPU, so they can be edited.
void SetSharpenStrength(command_list* cmd_list, float strength) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0) return;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, shader_stage::pixel,
                         RegisterKind::kConstantBuffer, 0, 0, &heap, &offset))
    return;
  const buffer_range range = descriptors->Buffer(heap, offset);
  constexpr uint64_t kSharpenIntensity = 152;
  if (range.buffer == 0 || range.size < kSharpenIntensity + 4) return;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset + kSharpenIntensity, 4, map_access::write_only, &mapped))
    return;
  std::memcpy(mapped, &strength, sizeof(strength));
  dev->unmap_buffer_region(range.buffer);
}

// Without the game's sharpening, the sharpen pass becomes a plain copy of the DLSS result into the scene color.
bool SkipSharpen(command_list* cmd_list) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || state->rt_count != 1) return false;
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 0);  // SourceTex: the TAA/DLSS result
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (source == 0 || target == 0 || source == target) return false;
  const resource_desc sd = dev->get_resource_desc(source);
  const resource_desc td = dev->get_resource_desc(target);
  if (sd.texture.width != td.texture.width || sd.texture.height != td.texture.height ||
      sd.texture.format != td.texture.format)
    return false;
  cmd_list->barrier(source, resource_usage::shader_resource, resource_usage::copy_source);
  cmd_list->barrier(target, resource_usage::render_target, resource_usage::copy_dest);
  cmd_list->copy_resource(source, target);
  cmd_list->barrier(target, resource_usage::copy_dest, resource_usage::render_target);
  cmd_list->barrier(source, resource_usage::copy_source, resource_usage::shader_resource);
  return true;
}

// The chromatic aberration offsets live in cbToneMap (g_vChromaticAberrationRG at byte 224, g_vChromaticAberrationB
// at byte 240). The tonemapping passes bind that buffer at different registers, so it is recognized by
// g_vScreenSize (byte 336: width, height, 1/width, 1/height). Zero offsets sample all three channels at the same
// spot. Like the sharpen strength, this frame's constants can still be edited before the GPU reads them.
void RemoveChromaticAberration(command_list* cmd_list) {
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0) return;
  constexpr uint64_t kAberration = 224, kToneMapScreenSize = 336, kBytes = kToneMapScreenSize + 16 - kAberration;
  for (uint32_t reg = 0; reg < 8; ++reg) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, shader_stage::pixel,
                           RegisterKind::kConstantBuffer, reg, 0, &heap, &offset))
      continue;
    const buffer_range range = descriptors->Buffer(heap, offset);
    if (range.buffer == 0 || range.size < kToneMapScreenSize + 16) continue;
    void* mapped = nullptr;
    if (!dev->map_buffer_region(range.buffer, range.offset + kAberration, kBytes, map_access::read_write, &mapped))
      continue;
    float* const f = static_cast<float*>(mapped);
    const float* const size = f + (kToneMapScreenSize - kAberration) / 4;
    const bool tonemap = size[0] >= 16 && size[1] >= 16 && std::fabs(size[0] * size[2] - 1) < 1e-3f &&
                         std::fabs(size[1] * size[3] - 1) < 1e-3f;
    static std::atomic<bool> logged{false};
    if (tonemap && !logged.exchange(true)) {
      char text[200];
      std::snprintf(text, sizeof(text),
                    "Removing chromatic aberration (cbToneMap at b%u; game offsets RG %+.5f %+.5f %+.5f %+.5f, "
                    "B %+.5f %+.5f).", reg, f[0], f[1], f[2], f[3], f[4], f[5]);
      Log(reshade::log::level::info, text);
    }
    if (tonemap) std::memset(f, 0, 32);
    dev->unmap_buffer_region(range.buffer);
    if (tonemap) return;
  }
}

// The thread that starts NGX and NVAPI (see g_nvidia_ready). It touches g_dlss and g_reflex without their locks:
// nothing else does until it has finished.
void StartNvidia(ID3D12Device* device) {
  const fs::path log_dir = g_addon_dir / L"ngx";
  std::error_code ec;
  fs::create_directories(log_dir, ec);
  Log(reshade::log::level::info, "Starting NGX ...");
  if (g_dlss.Init(device, g_addon_dir.wstring(), log_dir.wstring()))
    Log(reshade::log::level::info, "DLSS is available.");
  else
    Log(reshade::log::level::warning, "DLSS unavailable: " + g_dlss.status());
  if (g_fg.loaded()) {
    Log(reshade::log::level::info, "Reflex runs through Streamline (frame generation).");
  } else if (g_reflex.Init(device)) {
    if (g_config.reflex) g_reflex.SetEnabled(true);
    Log(reshade::log::level::info, "Reflex available; low-latency mode " + g_reflex.status() + ".");
  } else {
    Log(reshade::log::level::warning, "Reflex unavailable: " + g_reflex.status());
  }
  g_nvidia_ready = true;
}

// Streamline has to wrap the command queues and the swap chain the game creates right after its device, so it starts
// here rather than on the NVIDIA thread; its NGX for DLSS-G starts before the add-on's. NGX keeps the DLL folder of
// the first start for both (tools/fg_smoke: with separate folders the second one's feature is "not available"), so
// nvngx_dlssg.dll lies next to nvngx_dlss.dll in the add-on's folder.
void StartFrameGeneration(ID3D12Device* device) {
  if (g_config.frame_generation == 0) return;
  if (GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr) {
    Log(reshade::log::level::warning, "Frame generation is not available under Wine or Proton.");
    return;
  }
  const fs::path log_dir = g_addon_dir / L"streamline";
  std::error_code ec;
  fs::create_directories(log_dir, ec);
  const auto log = [](int level, const char* text) {
    Log(level == 1   ? reshade::log::level::error
        : level == 2 ? reshade::log::level::warning
                     : reshade::log::level::info,
        text);
  };
  if (!g_fg.Init(device, g_addon_dir.wstring(), log_dir.wstring(), reshade::internal::get_reshade_module_handle(),
                 log)) {
    Log(reshade::log::level::warning, "Frame generation unavailable: " + g_fg.status());
    return;
  }
  g_fg.SetMode(g_config.frame_generation);
  g_fg.SetReflex(g_config.reflex);
}

// DLSS's state for the overlay and the remote control.
std::string DlssStatus() {
  if (!g_nvidia_ready) return "starting NVIDIA's libraries";
  std::lock_guard lock(g_dlss_mutex);
  return g_dlss.status();
}

// Ray Reconstruction's guides, drawn at the sun light pass from the G-buffer it reads: GBuffer0 at t0, the depth at
// t1, GBuffer1 at t3, GBuffer2 at t4, and cbLightAccParam at b0 (g_InvProjMatrix at byte 0, g_CameraMatrix at 128).
// Only the main camera's pass: its target is the output size.
void MakeRrGuides(command_list* cmd_list, CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->viewport_count == 0 || state->rt_count == 0 || state->render_targets[0] == 0) return;
  const resource_desc td = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
  if (td.texture.width != g_render_width.load() || td.texture.height != g_render_height.load()) return;
  if (!g_rr_guides.ready() && !g_rr_guides_failed &&
      !g_rr_guides.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
    g_rr_guides_failed = true;
    Log(reshade::log::level::error, "Ray Reconstruction guides unavailable: " + g_rr_guides.status());
  }
  if (g_rr_guides_failed) return;
  erdlss::GuideInputs in;
  in.gbuffer0 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 0).handle);
  in.depth = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 1).handle);
  in.gbuffer1 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 3).handle);
  in.gbuffer2 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 4).handle);
  float b0[48] = {};  // cbLightAccParam: inv_proj[0..15], view_mat[16..31], cam_mat[32..47]
  if (!ReadBoundConstants(cmd_list, shader_stage::pixel, 0, 0, b0, sizeof(b0))) return;
  std::memcpy(in.inv_proj, b0 + 0, sizeof(in.inv_proj));
  std::memcpy(in.camera, b0 + 32, sizeof(in.camera));
  in.width = static_cast<uint32_t>(std::lround(state->viewports[0].width));
  in.height = static_cast<uint32_t>(std::lround(state->viewports[0].height));
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kRrGuides);
    if (!g_rr_guides.Run(native, in, td.texture.width, td.texture.height)) return;
  }
  const uint64_t frame = g_frame.load(std::memory_order_relaxed);
  float origin_accum[3] = {0.0f, 0.0f, 0.0f};
  g_rt_prop_blas.GetOriginAccum(frame, origin_accum, nullptr);
  RrCameraSnapshot cam_snap;
  cam_snap.frame = frame;
  cam_snap.width = in.width;
  cam_snap.height = in.height;
  cam_snap.valid = erdlss::BuildDlssRrCameraMatrices(b0 + 0, b0 + 16, b0 + 32, origin_accum, cam_snap.world_to_view,
                                                     cam_snap.view_to_clip);
  {
    std::lock_guard cam_lock(g_rr_camera_mutex);
    g_rr_camera = cam_snap;
  }
  g_guides_frame.store(frame, std::memory_order_release);
  ++g_guides_runs;
  RestoreTaaState(cmd_list, data);
}

void RetireShadowMaskCopy(resource r, uint64_t frame) {
  std::lock_guard retire(g_dlss_mutex);
  g_retired.push_back({r, frame});
}

void CaptureShadowMask(command_list* cmd_list) {
  g_rt_debug_hooks.CaptureShadowMask(cmd_list, BoundResource(cmd_list, shader_stage::pixel, 32), g_frame.load(),
                                     &RetireShadowMaskCopy);
}

// The AO chain's upscale, replaced while RR gets raw AO: the game binds the full-size depth at t0 and the half-size AO
// at t1 (x = AO, yzw = packed depth), cbSSAOParam at b0, cbSSAOParam2 at b2 and cbPostProcessCommon at b4.

bool StochasticAoUpscale(command_list* cmd_list, CmdData& data) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->viewport_count == 0 || state->rt_count == 0 || state->render_targets[0] == 0)
    return false;
  if (!g_ao_upscale.ready() && !g_ao_upscale_failed &&
      !g_ao_upscale.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
    g_ao_upscale_failed = true;
    Log(reshade::log::level::error, "Stochastic AO upscale unavailable: " + g_ao_upscale.status());
  }
  if (g_ao_upscale_failed) return false;
  erdlss::AoUpscaleInputs in;
  in.depth = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 0).handle);
  in.src = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 1).handle);
  in.target.ptr = static_cast<SIZE_T>(state->render_targets[0].handle);
  const viewport& vp = state->viewports[0];
  in.viewport = {vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth};
  bool ok = true;
  ok &= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 0, 4, [&](float* v) {
    std::memcpy(in.depth_param, v, sizeof(in.depth_param));
    return false;
  }, nullptr) || in.depth_param[1] != 0.0f;
  EditBoundConstants(cmd_list, shader_stage::pixel, 2, 64, 4, [&](float* v) {
    std::memcpy(in.screen, v, sizeof(in.screen));
    return false;
  });
  EditBoundConstants(cmd_list, shader_stage::pixel, 4, 0, 2, [&](float* v) {
    std::memcpy(in.percentage, v, sizeof(in.percentage));
    return false;
  });
  in.frame = static_cast<uint32_t>(g_frame.load());
  if (!ok || in.screen[2] == 0.0f || dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]))
                                          .texture.format != format::r8_unorm)
    return false;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kAoUpscale);
    if (!g_ao_upscale.Run(native, in)) return false;
  }
  ++g_ao_upscales;
  RestoreTaaState(cmd_list, data);
  return true;
}

// The game's motion blur ran in the last second (the first frame after it is turned on keeps the camera's motion).
bool BlurRunning() {
  const uint64_t last = g_blur_frame.load();
  return last != 0 && g_frame.load() - last < 60;
}

// Object-only motion blur: the camera pass's output, copied right after it draws (it draws here, then the copy).
bool CameraMotionDraw(command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                      uint32_t first_instance) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->rt_count == 0) return false;
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (target == 0 || dev->get_resource_desc(target).texture.format != format::r16g16_float) return false;
  if (!g_object_blur.ready()) {
    if (g_object_blur_failed.load()) return false;
    if (!g_object_blur.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
      g_object_blur_failed = true;
      Log(reshade::log::level::error, "Object motion blur unavailable: " + g_object_blur.status());
      return false;
    }
    Log(reshade::log::level::info, "Object motion blur on.");
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
  g_object_blur.RecordCameraCopy(native, reinterpret_cast<ID3D12Resource*>(target.handle));
  return true;
}

// Object-only motion blur: at the TAA, the blur's motion texture (the motion prep's source) without the camera.
void ObjectBlurTransform(command_list* cmd_list, const CmdData& data) {
  std::lock_guard resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  const resource full = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const uint64_t blur_motion = g_motion_src.load();
  if (!g_object_blur.ready() || full == 0 || blur_motion == 0 || blur_motion == full.handle) return;
  const resource_usage usage = WatchedUsage(blur_motion);
  if (usage == resource_usage::undefined) return;
  SceneParams scene;
  if (data.scene_valid) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
  }
  const resource_desc fd = dev->get_resource_desc(full);
  uint32_t width = fd.texture.width, height = fd.texture.height;
  if (scene.width >= 1.0f && scene.height >= 1.0f) {
    width = std::min(width, static_cast<uint32_t>(scene.width));
    height = std::min(height, static_cast<uint32_t>(scene.height));
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool transformed = false;
  {
    erdlss::ScopedRtSpan span(&g_rt_timer, native, erdlss::RtStage::kPostStretch);
    transformed = g_object_blur.RecordTransform(native, reinterpret_cast<ID3D12Resource*>(full.handle),
                                                reinterpret_cast<ID3D12Resource*>(blur_motion), ToD3D12(usage), width,
                                                height);
  }
  if (transformed) RestoreTaaState(cmd_list, data);
}

// DLSS Frame Generation's UI inputs at the game's final composite (GXSimple_BlendUI: the UI layer UIScene over the
// finished scene, into the back buffer): the composite drawn once more without the UI into frame generation's own
// target, and the UI's alpha. The game's draw then follows as usual.
void CaptureUi(command_list* cmd_list, const CmdData& data, uint32_t vertex_count, uint32_t instance_count,
               uint32_t first_vertex, uint32_t first_instance) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr || state->rt_count != 1 || state->render_targets[0] == 0) return;
  device* const dev = cmd_list->get_device();
  resource ui = {0};
  resource_usage usage = resource_usage::undefined;
  {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    ui = BoundResource(cmd_list, shader_stage::pixel, 1);  // UIScene
    if (ui == 0) return;
    Watch(ui.handle);  // its state is known from the game's next barrier on
    usage = WatchedUsage(ui.handle);
  }
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (usage == resource_usage::undefined || target == 0) return;
  const resource_desc td = dev->get_resource_desc(target);
  const format view_format = dev->get_resource_view_desc(state->render_targets[0]).format;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  auto* const ui_texture = reinterpret_cast<ID3D12Resource*>(ui.handle);
  const D3D12_RESOURCE_STATES ui_state = ToD3D12(usage);
  D3D12_CPU_DESCRIPTOR_HANDLE hudless = {};
  if (!g_fg.BeginUi(native, ui_texture, ui_state, static_cast<DXGI_FORMAT>(view_format), td.texture.width,
                    td.texture.height, &hudless))
    return;
  RestoreState(cmd_list, data);
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  native->OMSetRenderTargets(1, &hudless, FALSE, state->depth_stencil != 0 ? &dsv : nullptr);
  native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
  g_fg.EndUi(native, ui_texture, ui_state);
  RestoreTargets(cmd_list);
}

}  // namespace erdlss::addon
