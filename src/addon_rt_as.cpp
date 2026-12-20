// RT TLAS tracking, prop BLAS capture, module initializers, and acceleration-structure / DispatchRays hooks.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "rt_pipeline.hpp"

namespace erdlss::addon {

void SetLastErTlas(uint64_t va, uint64_t frame) {
  uint64_t prev_va = 0;
  {
    std::lock_guard lock(g_rt_er_tlas_mutex);
    prev_va = g_rt_last_er_tlas_va;
    g_rt_last_er_tlas_va = va;
    g_rt_last_er_tlas_frame = va != 0 ? frame : 0;
    if (va != 0)
      ++g_rt_last_er_tlas_seq;
    g_rt_has_er_tlas.store(va != 0, std::memory_order_release);
  }
  if (va != 0 && prev_va != 0 && va != prev_va) {
    g_diag_capture.RecordEvent(erdlss::DiagCategory::kTlas, "TlasVaChanged", frame, va,
                               static_cast<uint32_t>(prev_va & 0xFFFFFFFFull));
  } else if (va == 0 && prev_va != 0) {
    g_diag_capture.RecordEvent(erdlss::DiagCategory::kTlas, "TlasCleared", frame, prev_va);
  }
}

D3D12_GPU_VIRTUAL_ADDRESS PeekActiveTlas(uint64_t frame, uint64_t* out_tlas_frame) {
  std::lock_guard lock(g_rt_er_tlas_mutex);
  if (g_rt_last_er_tlas_va == 0 || frame > g_rt_last_er_tlas_frame + 2) return 0;
  if (out_tlas_frame != nullptr) *out_tlas_frame = g_rt_last_er_tlas_frame;
  return g_rt_last_er_tlas_va;
}

void GetLastErTlasSnapshot(uint64_t* out_va, uint64_t* out_frame, uint64_t* out_seq) {
  std::lock_guard lock(g_rt_er_tlas_mutex);
  if (out_va != nullptr) *out_va = g_rt_last_er_tlas_va;
  if (out_frame != nullptr) *out_frame = g_rt_last_er_tlas_frame;
  if (out_seq != nullptr) *out_seq = g_rt_last_er_tlas_seq;
}

void InvalidateLastErTlasInRange(uint64_t va_start, uint64_t va_end) {
  bool hit = false;
  uint64_t old_va = 0;
  {
    std::lock_guard lock(g_rt_er_tlas_mutex);
    if (g_rt_last_er_tlas_va >= va_start && g_rt_last_er_tlas_va < va_end) {
      old_va = g_rt_last_er_tlas_va;
      g_rt_last_er_tlas_va = 0;
      g_rt_last_er_tlas_frame = 0;
      g_rt_has_er_tlas.store(false, std::memory_order_release);
      hit = true;
    }
  }
  if (hit) g_diag_capture.RecordEvent(erdlss::DiagCategory::kResource, "DestroyTlasBuf", g_frame.load(), old_va);
}

void CapturePropDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  if (!g_rt_prop_dump.CapturingFrame(g_frame.load(std::memory_order_relaxed))) return;
  const uint64_t main_depth = g_depth.load();
  if (main_depth == 0 || data.current == 0 || !IsTrackedD3D12Device(cmd_list->get_device())) return;
  MaterialVs mv;
  {
    std::shared_lock lock(g_material_mutex);
    const auto it = g_material_vs.find(data.current.handle);
    if (it == g_material_vs.end() || !it->second.writes_depth) return;
    mv = it->second;
  }
  erdlss::RtPropDumpDrawInput in;
  in.material = std::move(mv.name);
  in.el_base = mv.prop_eligible_base;
  in.el_terr = mv.prop_eligible_terrain;
  in.reads_time = mv.reads_time;
  in.reads_forces = mv.reads_forces;
  in.has_dither_fade = mv.has_dither_fade;
  in.pos_slot = mv.pos_slot;
  in.pos_offset = mv.pos_offset;
  in.pos_format = mv.pos_format;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state != nullptr) {
    if (mv.pos_slot < 4) {
      in.vb_va = state->vbs[mv.pos_slot].va;
      in.vb_avail = state->vbs[mv.pos_slot].size;
      in.vb_stride = state->vbs[mv.pos_slot].stride;
      if (in.vb_va != 0) {
        device* const dev = cmd_list->get_device();
        if (auto* const descriptors = dev->get_private_data<erdlss::Descriptors>()) {
          const resource vb_res = descriptors->ResolveBufferVa(in.vb_va, 1).buffer;
          if (vb_res != 0) in.vb_heap = static_cast<uint32_t>(dev->get_resource_desc(vb_res).heap);
        }
      }
    }
    in.ib_va = state->index_va;
    in.ib_avail = state->index_size_bytes;
    in.ib_size = state->index_stride;
  }
  in.index_count = index_count;
  in.instance_count = instance_count;
  in.first_index = first_index;
  in.vertex_offset = vertex_offset;
  in.first_instance = first_instance;
  in.main_depth = main_depth;
  {
    std::lock_guard lock(g_camera_mutex);
    in.cam_ok = g_camera_valid;
    if (in.cam_ok) std::memcpy(in.cam, g_camera_pos, sizeof(in.cam));
  }
  g_rt_prop_dump.CaptureDraw(cmd_list, in, g_rt_prop_blas,
                             [](command_list* cl, shader_stage st, uint32_t reg, uint32_t off, void* dst, size_t sz,
                                uint64_t* out_sz) {
                               return ReadBoundConstants(cl, st, reg, off, dst, static_cast<uint32_t>(sz), out_sz);
                             });
}

bool LookupPropMaterial(uint64_t pipeline, erdlss::RtPropMaterialInfo* out) {
  std::shared_lock lock(g_material_mutex);
  const auto it = g_material_vs.find(pipeline);
  if (it == g_material_vs.end()) return false;
  const MaterialVs& mv = it->second;
  out->eligible_base = mv.prop_eligible_base;
  out->eligible_terrain = mv.prop_eligible_terrain;
  out->has_dither_fade = mv.has_dither_fade;
  out->shader = mv.prop_shader;
  out->uv_offset = mv.prop_uv_offset;
  out->pos_slot = mv.pos_slot;
  out->pos_offset = mv.pos_offset;
  return true;
}

void CapturePropForBlas(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                        uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  if (!RayTracingActive() || !IsTrackedD3D12Device(cmd_list->get_device())) return;
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr) return;
  erdlss::RtPropCaptureDraw draw;
  draw.pipeline = data.current.handle;
  draw.index_va = state->index_va;
  draw.index_avail = state->index_size_bytes;
  draw.index_size = state->index_stride;
  for (int i = 0; i < 4; ++i) draw.vbs[i] = {state->vbs[i].va, state->vbs[i].size, state->vbs[i].stride};
  draw.bound_rt_count = data.bound_rt_count;
  draw.bound_dsv_res = data.bound_dsv_res;
  draw.main_depth = g_depth.load(std::memory_order_relaxed);
  draw.index_count = index_count;
  draw.instance_count = instance_count;
  draw.first_index = first_index;
  draw.vertex_offset = vertex_offset;
  draw.first_instance = first_instance;
  const erdlss::RtPropCaptureHost host = {&g_rt_prop_blas,
                                          g_rt_hit_scene.ready() ? &g_rt_hit_scene : nullptr,
                                          g_frame.load(std::memory_order_relaxed),
                                          g_rt_settings.props_include_terrain.load(std::memory_order_relaxed),
                                          g_rt_timer.Enabled(),
                                          &LookupPropMaterial,
                                          &ReadCameraPosFast};
  erdlss::CapturePropForBlas(cmd_list, data.prop_cache, draw, host);
}

bool MaybeTagCategoryDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                          uint32_t first_index, int32_t vertex_offset, uint32_t first_instance,
                          bool emit_game_draw_first) {
  const auto view = ActiveRtDebugView();
  if (view != erdlss::RtDebugView::kMissing || !IsTrackedD3D12Device(cmd_list->get_device())) return false;
  return erdlss::RtDebugHooks::MaybeTagCategoryDraw(cmd_list, g_rt_cat_map, view, RayTracingActive(), g_depth.load(),
                                                    data.current.handle, g_frame.load(), index_count, instance_count,
                                                    first_index, vertex_offset, first_instance, emit_game_draw_first,
                                                    &RestoreTargets);
}

template <typename T>
bool EnsureRtModule(ID3D12Device* dev, T& mod, std::mutex& mtx, std::atomic<bool>& failed,
                    const char* unavailable_prefix, const char* ready_msg) {
  if (mod.ready()) return true;
  if (failed.load(std::memory_order_acquire) || dev == nullptr) return false;
  std::lock_guard lock(mtx);
  if (mod.ready()) return true;
  if (!mod.Init(dev)) {
    failed.store(true, std::memory_order_release);
    Log(reshade::log::level::error, std::string(unavailable_prefix) + ": " + mod.Status());
    return false;
  }
  Log(reshade::log::level::info, ready_msg);
  return true;
}

bool EnsureRtEnvMap(ID3D12Device* dev) {
  return EnsureRtModule(dev, g_rt_envmap, g_rt_envmap_mutex, g_rt_envmap_failed, "Directional EnvMap unavailable",
                        "Directional EnvMap initialized (128x128x6 TextureCube capture).");
}

bool EnsureRtHitScene(ID3D12Device* dev) {
  return EnsureRtModule(dev, g_rt_hit_scene, g_rt_hit_scene_mutex, g_rt_hit_scene_failed, "RT HitScene unavailable",
                        "RT HitScene initialized (bindless geometry, material maps and sun capture).");
}

bool EnsureRtIndirect(ID3D12Device* dev) {
  return EnsureRtModule(dev, g_rt_indirect, g_rt_indirect_mutex, g_rt_indirect_failed,
                        "RT AO / Reflections unavailable",
                        "RT AO / Reflections initialized (SM 6.6 Full-Res RTAO + 2-pass GGX Reflections + RtSurfaceCache + Layer 1 Screen History).");
}

bool EnsureRtSun(ID3D12Device* dev) {
  return EnsureRtModule(dev, g_rt_sun, g_rt_sun_mutex, g_rt_sun_failed, "Physical Direct Sun unavailable",
                        "Physical Direct Sun initialized (SM 6.6 physical BRDF + DXR 1.1 soft sun visibility).");
}

bool EnsureRtLocal(ID3D12Device* dev) {
  return EnsureRtModule(dev, g_rt_local, g_rt_local_mutex, g_rt_local_failed, "RT Local Light Shadows unavailable",
                        "RT Local Light Shadows initialized (SM 6.6 native ER tiled + hero + DXR 1.1 soft shadows).");
}

bool SkipErRtaoActive() {
  if (!g_rt_settings.ForRendering().rt_ao.load(std::memory_order_relaxed)) return false;
  const auto dbg = g_rt_debug_view.load(std::memory_order_relaxed);
  if (dbg == erdlss::RtDebugView::kAoRaw || dbg == erdlss::RtDebugView::kMask) return false;
  if (!RayTracingActive() || !g_rt_indirect.ready()) return false;
  const uint64_t frame = g_frame.load(std::memory_order_relaxed);
  if (!g_rt_indirect.AoRanRecently(frame)) return false;
  uint64_t tlas_frame = frame;
  return PeekActiveTlas(frame, &tlas_frame) != 0;
}

bool SkipErSunActive() {
  const auto& rt = g_rt_settings.ForRendering();
  const int vis_mode = rt.rt_sun_vis_mode.load(std::memory_order_relaxed);
  if (!rt.rt_sun.load(std::memory_order_relaxed) || vis_mode <= 0) return false;
  // Keep ER's native sun raygen running whenever a diagnostic view compares against ER's shadow mask.
  if (rt.rt_sun_debug_mode.load(std::memory_order_relaxed) == 2) return false;
  const auto dbg = g_rt_debug_view.load(std::memory_order_relaxed);
  if (dbg == erdlss::RtDebugView::kSunRaw || dbg == erdlss::RtDebugView::kMask) return false;
  const uint64_t frame = g_frame.load(std::memory_order_relaxed);
  if (!g_rt_sun.TracedRecently(frame)) return false;
  // Proactively confirm this frame's TLAS and alpha-synced HitScene are ready BEFORE skipping ER's sun raygen,
  // so a frame where custom tracing is unavailable automatically gets a fresh native ER shadow mask!
  uint64_t tlas_frame = frame;
  const D3D12_GPU_VIRTUAL_ADDRESS tlas_va = PeekActiveTlas(frame, &tlas_frame);
  if (tlas_va == 0 || !g_rt_hit_scene.ready()) return false;
  erdlss::RtHitSceneView hs;
  return g_rt_hit_scene.TryGetView(tlas_frame != 0 ? tlas_frame : frame, &hs) && hs.valid && hs.alpha_ready;
}

erdlss::RtDrawHost MakeRtDrawHost(const CmdData& data) {
  return {
      g_rt_envmap,
      g_rt_hit_scene,
      g_rt_indirect,
      g_rt_sun,
      g_rt_local,
      g_rt_prop_blas,
      g_rt_timer,
      &g_diag_capture,
      g_rt_settings.ForRendering(),
      g_frame,
      g_render_width,
      g_render_height,
      g_resource_cache_mutex,
      [](device* d) { return IsTrackedD3D12Device(d); },
      []() { return RayTracingActive(); },
      [](ID3D12Device* d) { return EnsureRtEnvMap(d); },
      [](ID3D12Device* d) { return EnsureRtIndirect(d); },
      [](ID3D12Device* d) { return EnsureRtSun(d); },
      [](ID3D12Device* d) { return EnsureRtLocal(d); },
      [](uint64_t f, uint64_t* out_tf) { return PeekActiveTlas(f, out_tf); },
      []() { return g_rt_raygen_route.ErSunSkippedForFrame(g_frame.load(std::memory_order_relaxed)); },
      []() { return g_rt_raygen_route.er_sun_ray_bias.load(std::memory_order_relaxed); },
      []() { return g_rt_raygen_route.er_ao_ray_bias.load(std::memory_order_relaxed); },
      [](command_list* cl, shader_stage st, uint32_t reg) { return BoundResource(cl, st, reg); },
      [](command_list* cl, shader_stage st, uint32_t reg, uint32_t off, void* out, uint32_t sz) {
        return ReadBoundConstants(cl, st, reg, off, out, sz);
      },
      [](command_list* cl, shader_stage st, uint32_t reg, buffer_range* r, int& at) {
        return BoundConstantRange(cl, st, reg, r, at);
      },
      [&data](command_list* cl) { RestoreTaaState(cl, data); },
  };
}

void CaptureRtIndirectComposite(command_list* cmd_list, const CmdData& data) {
  erdlss::CaptureRtIndirectComposite(MakeRtDrawHost(data), cmd_list);
}

bool RunRtDeferred(command_list* cmd_list, const CmdData& data, uint32_t vertex_count, uint32_t instance_count,
                   uint32_t first_vertex, uint32_t first_instance) {
  return erdlss::RunRtDeferred(MakeRtDrawHost(data), cmd_list, vertex_count, instance_count, first_vertex,
                               first_instance);
}

bool RunRtSun(command_list* cmd_list, const CmdData& data) {
  return erdlss::RunRtSun(MakeRtDrawHost(data), cmd_list);
}

bool RunRtLocal(command_list* cmd_list, const CmdData& data) {
  return erdlss::RunRtLocal(MakeRtDrawHost(data), cmd_list);
}

bool RunRtLocalHero(command_list* cmd_list, const CmdData& data, bool is_spot) {
  return erdlss::RunRtLocalHero(MakeRtDrawHost(data), cmd_list, is_spot);
}

void CaptureDirLightSunForHitScene(command_list* cmd_list, const CmdData& data) {
  erdlss::CaptureDirLightSunForHitScene(MakeRtDrawHost(data), cmd_list);
}

void CaptureHeroLightForHitScene(command_list* cmd_list, const CmdData& data, bool is_spot) {
  erdlss::CaptureHeroLightForHitScene(MakeRtDrawHost(data), cmd_list, is_spot);
}

void CaptureTileLightsForHitScene(command_list* cmd_list, const CmdData& data) {
  erdlss::CaptureTileLightsForHitScene(MakeRtDrawHost(data), cmd_list);
}

void CaptureLightCamera(command_list* cmd_list, const CmdData& data) {
  erdlss::LightAccCamera cam;
  if (!erdlss::ReadLightAccCamera(MakeRtDrawHost(data), cmd_list, &cam)) return;
  {
    std::lock_guard lock(g_last_light_cam_mutex);
    g_last_light_cam = cam;
    g_last_light_cam_frame = g_frame.load();
  }
  g_rt_prop_blas.UpdateCameraViewProj(cam.view_proj);
}

bool RunRtEnvMapRegion(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                       uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  return erdlss::RunRtEnvMapRegion(MakeRtDrawHost(data), cmd_list, data.pass == Pass::kEnvMapLerp, index_count,
                                   instance_count, first_index, vertex_offset, first_instance);
}

erdlss::RtRayGenHost MakeRtRayGenHost() {
  erdlss::RtRayGenHost host;
  host.resolve_upload = [](resource* buf, uint64_t* off, uint64_t sz) { return ResolveUpload(buf, off, sz); };
  host.retire_resource = [](resource r, uint64_t frame) {
    std::lock_guard retire(g_dlss_mutex);
    g_retired.push_back({r, frame});
  };
  host.log = [](reshade::log::level level, const std::string& msg) { Log(level, msg); };
  host.describe_resource = [](device* dev, resource r) { return Describe(dev, r); };
  host.on_dispatch_rays_stage = [](command_list* cl, bool is_ao) {
    if (cl != nullptr && IsTrackedD3D12Device(cl->get_device())) {
      g_rt_blas_batch.SetNextDispatchRaysStage(reinterpret_cast<ID3D12GraphicsCommandList*>(cl->get_native()),
                                               is_ao ? erdlss::RtStage::kAoRaygen : erdlss::RtStage::kSunRaygen);
    }
  };
  const auto debug_view = ActiveRtDebugView();
  if (debug_view == erdlss::RtDebugView::kInstances || debug_view == erdlss::RtDebugView::kHitDist ||
      debug_view == erdlss::RtDebugView::kAlpha || debug_view == erdlss::RtDebugView::kMissing) {
    const erdlss::RtExport shader = debug_view == erdlss::RtDebugView::kInstances ? erdlss::RtExport::kDebugInstances
                                    : debug_view == erdlss::RtDebugView::kHitDist ? erdlss::RtExport::kDebugHitDist
                                    : debug_view == erdlss::RtDebugView::kAlpha   ? erdlss::RtExport::kDebugAlpha
                                                                                  : erdlss::RtExport::kDebugMissing;
    const bool want_stats = (debug_view == erdlss::RtDebugView::kMissing);
    const uint64_t frame = g_frame.load();
    host.on_after_sun_dispatch = [shader, want_stats, frame](command_list* cl, const void* er_record, uint64_t er_size,
                                                 const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& miss_t,
                                                 const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& hit_t,
                                                 const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE& call_t,
                                                 uint32_t width, uint32_t height) {
      if (cl == nullptr || !IsTrackedD3D12Device(cl->get_device())) return;
      auto* const native_dev = reinterpret_cast<ID3D12Device*>(cl->get_device()->get_native());
      auto* const native_cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(cl->get_native());
      ID3D12GraphicsCommandList4* cmd4 = nullptr;
      if (FAILED(native_cmd->QueryInterface(IID_PPV_ARGS(&cmd4))) || cmd4 == nullptr) return;
      g_rt_blas_batch.SetNextDispatchRaysStage(native_cmd, erdlss::RtStage::kExtra);
      erdlss::ExtraPassDesc desc;
      desc.shader = shader;
      desc.width = width;
      desc.height = height;
      desc.format = DXGI_FORMAT_R8G8B8A8_UNORM;
      desc.enable_stats = want_stats;
      if (want_stats) {
        g_rt_cat_map.TryGetTexture(width, height, &desc.category_tex, &desc.category_rtv);
      }
      desc.tlas_va = PeekActiveTlas(frame, nullptr);
      desc.er_raygen_record = er_record;
      desc.er_raygen_size = er_size;
      desc.miss_table = miss_t;
      desc.hit_table = hit_t;
      desc.callable_table = call_t;
      g_rt_extra_pass.Dispatch(native_dev, cmd4, frame, desc);
      cmd4->Release();
    };
  }
  return host;
}

bool OnCopyAccelerationStructure(command_list* cmd_list, resource_view source, resource_view dest,
                                 acceleration_structure_copy_mode) {
  if (cmd_list != nullptr && source.handle != 0 && dest.handle != 0 && IsTrackedD3D12Device(cmd_list->get_device())) {
    g_rt_hit_scene.OnBlasCopied(source.handle, dest.handle);
    g_rt_tlas_add.OnNativeBlasCopied(source.handle, dest.handle);
  }
  return false;
}

// All consumers use the same CPU snapshot. An empty native build is valid, a failed read is not.
static bool ReadTlasInstances(device* dev, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs,
                              std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& instances) {
  instances.resize(inputs.NumDescs);
  if (!inputs.NumDescs) return true;
  resource buffer = {};
  uint64_t offset = inputs.InstanceDescs;
  const auto bytes = instances.size() * sizeof(instances[0]);
  void* mapped = nullptr;
  if (!ResolveUpload(&buffer, &offset, bytes) ||
      !dev->map_buffer_region(buffer, offset, bytes, map_access::read_only, &mapped) || !mapped) return false;
  StreamCopyFromWc(instances.data(), mapped, bytes);
  dev->unmap_buffer_region(buffer);
  return true;
}

bool DecodeNativeBlasGeom(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs, uint32_t index,
                          BlasGeomSrc& geom) {
  if (inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL || index >= inputs.NumDescs) return false;
  const D3D12_RAYTRACING_GEOMETRY_DESC* src = nullptr;
  if (inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY && inputs.pGeometryDescs)
    src = &inputs.pGeometryDescs[index];
  else if (inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS && inputs.ppGeometryDescs)
    src = inputs.ppGeometryDescs[index];
  if (!src || src->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) return false;
  const auto& tri = src->Triangles;
  geom.vb_va = tri.VertexBuffer.StartAddress;
  geom.vb_stride = static_cast<uint32_t>(tri.VertexBuffer.StrideInBytes ? tri.VertexBuffer.StrideInBytes : 12u);
  geom.ib_va = tri.IndexCount ? tri.IndexBuffer : 0;
  geom.index_count = tri.IndexCount;
  geom.ib_is_32bit = tri.IndexFormat == DXGI_FORMAT_R32_UINT;
  return true;
}

bool OnBuildAccelerationStructure(command_list* cmd_list, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& build) {
  const auto& inputs = build.Inputs;
  const auto type = inputs.Type;
  const auto flags = inputs.Flags;
  const bool update = (flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE) != 0;
  const uint64_t dest = build.DestAccelerationStructureData;
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kBuildAs);
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data != nullptr) ProfileWork(cmd_list, *data, 4);
  const auto& rt = g_rt_settings.ForRendering();
  float camera[3] = {};
  bool camera_valid = false;
  if (type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
    g_rt_range_hook.SnapshotFrame();
    std::lock_guard lock(g_camera_mutex);
    camera_valid = g_camera_valid;
    if (camera_valid) std::memcpy(camera, g_camera_pos, sizeof(camera));
  }
  const uint64_t frame = g_frame.load();
  const bool skipped = type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL && data &&
      g_rt_as_schedule.SkipBlas(dest, update,
                                data->signature, frame, rt, data->rt_group);
  if (IsTrackedD3D12Device(cmd_list->get_device())) {
    auto* const native_cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
    if (type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
      const uint32_t er_inst_count = inputs.NumDescs;
      uint64_t final_tlas_va = er_inst_count ? dest : 0;
      g_diag_capture.RecordEvent(erdlss::DiagCategory::kTlas, "BuildAS_Top", frame, dest, er_inst_count);
      ++g_rt_as_schedule.tlas_builds;
      // Even with props disabled, PrepareFromInstances can retain native instances. Leave the entire
      // build to ER during comparison. Still register native BLAS lifetimes below for a live re-enable.
      if (!rt.rt_plus_enabled.load(std::memory_order_relaxed)) {
        SetLastErTlas(0, frame);
        return false;
      }
      const bool want_props = rt.add_static_props.load(std::memory_order_relaxed);
      const bool want_hit_scene = rt.WantSceneCapture();
      auto* const native_dev = reinterpret_cast<ID3D12Device*>(cmd_list->get_device()->get_native());
      if (want_hit_scene) EnsureRtHitScene(native_dev);
      erdlss::RtTlasTarget target;
      if (dest && !build.SourceAccelerationStructureData &&
          flags == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE && g_rt_blas_batch.Ready() &&
          g_rt_blas_batch.IsRegisteredCommandList(native_cmd)) {
        target = {dest, g_rt_hit_scene.TlasResultBytes(dest)};
      }
      auto* hit = want_hit_scene && g_rt_hit_scene.ready() ? &g_rt_hit_scene : nullptr;
      if (inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY && er_inst_count <= 65536u) {
        const bool prepare = (target.va || hit) && er_inst_count <= 65535u;
        const bool distances = er_inst_count && camera_valid && RtAsSchedule::Throttling(rt);
        const bool dump = er_inst_count && g_rt_prop_dump.Armed();
        g_rt_as_schedule.last_tlas_instances = er_inst_count;
        if (!distances) g_rt_as_schedule.last_tlas_unique_blas = 0;
        static thread_local std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
        const bool read = (prepare || distances || dump) &&
                          ReadTlasInstances(cmd_list->get_device(), inputs, instances);
        if (distances) {
          if (read) g_rt_as_schedule.UpdateBlasDistances(instances, rt, camera);
          else ++g_rt_as_schedule.instance_fails;
        }
        if (dump && read) g_rt_prop_dump.CaptureTlasInstances(instances);
        if (prepare && !read) ++g_rt_tlas_add.fails;
        PreparedTlasBuild prepared;
        if (prepare && read && g_rt_tlas_add.PrepareFromInstances(
                native_dev, instances.data(), er_inst_count, frame, camera, camera_valid, &prepared,
                (target.va && want_props) ? &g_rt_prop_blas : nullptr, hit, target)) {
          if (!prepared.pre_tlas_prop_ops.empty()) {
            const uint32_t n_builds = static_cast<uint32_t>(prepared.pre_tlas_prop_ops.builds.size());
            const uint32_t n_comp = static_cast<uint32_t>(prepared.pre_tlas_prop_ops.compacts.size());
            g_diag_capture.RecordEvent(erdlss::DiagCategory::kTlas, "PropOps", frame,
                                       (static_cast<uint64_t>(n_builds) << 32) | n_comp, prepared.total_count);
          }
          if (target.va) {
            g_rt_blas_batch.SetNextTlasBuild(native_cmd, std::move(prepared.pre_tlas_prop_ops),
                                             prepared.tlas_desc, er_inst_count);
            if (prepared.has_tlas_change) final_tlas_va = target.va;
          }
        }
        if (hit && read) hit->EmitGpuTableUpload(native_cmd, frame);
      }
      SetLastErTlas(final_tlas_va, frame);
    } else if (type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL) {
      // Register native ER BLAS geometry VB/IB VAs so secondary hits reconstruct exact world normals.
      // Mark dynamic/animated BLASes (breakable fences, characters, shields, moving props) so both RtPropBlas
      // and RtSurfaceCache strictly exclude non-static movers.
      const bool is_dynamic_blas = update ||
          (flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE) != 0;
      if (inputs.NumDescs) {
        static thread_local std::vector<BlasGeomSrc> geoms;
        geoms.clear();
        geoms.resize(inputs.NumDescs);
        for (uint32_t i = 0; i < inputs.NumDescs; ++i) {
          auto& geom = geoms[i];
          if (!DecodeNativeBlasGeom(inputs, i, geom)) continue;
          geom.is_static = !is_dynamic_blas;

          // Static prop capture compares the bound IB base. An animated mesh can start
          // partway through it, so exclude the entire allocation when tracked.
          if (!is_dynamic_blas || !geom.ib_va || g_rt_prop_blas.IsDynamicIb(geom.ib_va)) continue;
          uint64_t start = geom.ib_va;
          uint64_t bytes = geom.index_count * (geom.ib_is_32bit ? 4ull : 2ull);
          if (auto* desc = cmd_list->get_device()->get_private_data<erdlss::Descriptors>()) {
            uint64_t size = 0;
            const auto range = desc->ResolveBufferVa(geom.ib_va, bytes, &size);
            if (range.buffer != 0 && size >= range.offset + bytes) {
              start -= range.offset;
              bytes = size;
            }
          }
          g_rt_prop_blas.RegisterDynamicIbRange(start, start + bytes);
        }
        if (dest) g_rt_hit_scene.RegisterNativeBlas(dest, geoms.data(), inputs.NumDescs);
      }
      g_rt_tlas_add.OnNativeBlasBuilt(dest, !is_dynamic_blas);
      if (skipped) g_rt_blas_batch.NotifySchedulerSkippedBuild(native_cmd, dest);
    }
  }
  return skipped;
}

bool OnDispatchRays(command_list* cmd_list, ID3D12GraphicsCommandList4* native, const D3D12_DISPATCH_RAYS_DESC& rays) {
  const auto width = rays.Width;
  const auto height = rays.Height;
  const auto depth = rays.Depth;
  const auto hit_size = rays.HitGroupTable.SizeInBytes;
  const auto hit_stride = rays.HitGroupTable.StrideInBytes;
  erdlss::ScopedCpuProf cpu_prof(erdlss::CpuBucket::kDispatchRays);
  if (auto* const data = cmd_list->get_private_data<CmdData>()) ProfileWork(cmd_list, *data, 3);
  const uint64_t frame = g_frame.load();
  g_last_rays_frame = frame;
  g_diag_capture.RecordEvent(erdlss::DiagCategory::kRays, "DispatchRays", frame,
                             (static_cast<uint64_t>(width) << 32) | height, depth);
  const auto& rt = g_rt_settings.ForRendering();
  const bool want_capture = rt.WantSceneCapture();
  if (g_rt_hit_scene.ready() && want_capture) {
    float sun_cb[8] = {};  // g_sceneCB +64: g_lightDir(0..2), +80: g_lightDiffColor(4..6)
    if (ReadBoundConstants(cmd_list, shader_stage::compute, 0, 64, sun_cb, sizeof(sun_cb))) {
      g_rt_hit_scene.RecordRtSceneSun(&sun_cb[0], &sun_cb[4], 1.0f);
    }
  }
  // Parse ER's HitGroupTable SBT once per frame for alpha-tested [A] foliage/cutout metadata.
  if (g_rt_hit_scene.ready() && want_capture && hit_size >= 64u &&
      hit_stride >= 64u && hit_size <= 16ull * 1024ull * 1024ull && IsTrackedD3D12Device(cmd_list->get_device())) {
    static std::atomic<uint64_t> s_last_alpha_sbt_frame{0};
    if (frame != 0 && s_last_alpha_sbt_frame.load(std::memory_order_acquire) != frame) {
      int32_t rt_types[4] = {0, 0, 0, 1};  // g_sceneCB +128: radianceIdx, shadowIdx, reserve, rayTypeNum
      ReadBoundConstants(cmd_list, shader_stage::compute, 0, 128, rt_types, sizeof(rt_types));
      const uint32_t shadow_idx = rt_types[1] >= 0 ? static_cast<uint32_t>(rt_types[1]) : 0u;
      const uint32_t ray_type_num = rt_types[3] > 0 ? static_cast<uint32_t>(rt_types[3]) : 1u;
      resource hbuf = {};
      uint64_t hoff = rays.HitGroupTable.StartAddress;
      void* mapped = nullptr;
      device* const rdev = cmd_list->get_device();
      auto* const desc = rdev->get_private_data<erdlss::Descriptors>();
      if (desc != nullptr && ResolveUpload(&hbuf, &hoff, hit_size) &&
          rdev->map_buffer_region(hbuf, hoff, hit_size, map_access::read_only, &mapped) && mapped != nullptr) {
        if (g_rt_hit_scene.BuildAndUploadAlphaTable(native, rdev, desc, static_cast<const uint8_t*>(mapped),
                                                    hit_size, hit_stride, shadow_idx, ray_type_num, frame)) {
          s_last_alpha_sbt_frame.store(frame, std::memory_order_release);
        }
        rdev->unmap_buffer_region(hbuf);
      }
    }
  }
  const bool want_props = rt.add_static_props.load(std::memory_order_relaxed);
  if (want_props && (rt.skip_mask.load() & 4) == 0) {
    float v[12] = {};
    if (ReadBoundConstants(cmd_list, shader_stage::compute, 0, 0, v, sizeof(v))) {
      const float fwd[3] = {v[2], v[6], v[10]};
      g_rt_prop_blas.UpdateCameraForward(fwd);
    }
    // Fallback when ER admits 0 native TLAS instances (e.g. high Birdseye Telescope views) and skips
    // BuildAS(TOP_LEVEL) while still dispatching rays: build a standalone TLAS for our static props.
    if (!g_rt_tlas_add.WasPreparedOnFrame(frame) && IsTrackedD3D12Device(cmd_list->get_device()) &&
        g_rt_blas_batch.Ready()) {
      if (g_rt_blas_batch.IsRegisteredCommandList(native)) {
        float camera[3] = {};
        bool camera_valid = false;
        {
          std::lock_guard lock(g_camera_mutex);
          camera_valid = g_camera_valid;
          if (camera_valid) std::memcpy(camera, g_camera_pos, sizeof(camera));
        }
        erdlss::PreparedTlasBuild prepared;
        auto* const native_dev = reinterpret_cast<ID3D12Device*>(cmd_list->get_device()->get_native());
        if (g_rt_tlas_add.PrepareFromInstances(
                native_dev, nullptr, 0, frame, camera, camera_valid, &prepared,
                want_props ? &g_rt_prop_blas : nullptr,
                (g_rt_hit_scene.ready() && want_capture) ? &g_rt_hit_scene : nullptr)) {
          if (g_rt_blas_batch.EmitStandaloneTlasBuild(native, prepared) && prepared.has_tlas_change) {
            SetLastErTlas(prepared.tlas_desc.DestAccelerationStructureData, frame);
          }
          if (g_rt_hit_scene.ready() && want_capture) {
            g_rt_hit_scene.EmitGpuTableUpload(native, frame);
          }
        }
      }
    }
  }
  return g_rt_raygen_route.OnDispatchRays(cmd_list, native, rays, frame, rt, ActiveRtDebugView(), MakeRtRayGenHost(),
                                          SkipErRtaoActive(), SkipErSunActive());
}

}  // namespace erdlss::addon
