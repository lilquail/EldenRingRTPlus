// RtHitScene core: lifecycle, bindless geometry/SRV tables, TLAS frame handoff, and status.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_hit_scene_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "cpu_prof.hpp"
#include "rt_prop_blas.hpp"

#include "kRtHitAlbedoBakePs.h"
#include "kRtHitAlbedoBakeVs.h"
#include "kRtHitCaptureSunPs.h"
#include "kRtHitCaptureSunVs.h"
#include "kRtHitExtractLightsPs.h"
#include "kRtHitExtractLightsVs.h"
#include "kRtHitMarkLightsPs.h"

namespace erdlss {
using namespace hit_scene_internal;

bool RtHitScene::Init(ID3D12Device* device) {
  DeferredReleaseList deferred;
  std::lock_guard lock(gpu_mutex_);
  if (ready_.load(std::memory_order_relaxed)) return true;
  if (device == nullptr) return false;
  device_ = device;

  // Shared shader-visible CBV_SRV_UAV heap:
  //   [0 .. kMaxBindlessRawBufs-1]: persistent bindless raw ByteAddressBuffer SRVs (t0[], space1)
  //   space2: persistent cutout textures followed by material maps, then the pass descriptor ring
  D3D12_DESCRIPTOR_HEAP_DESC hd = {};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = kTotalHeapDescriptors;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&shared_heap_))) || shared_heap_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }
  shared_heap_->SetName(L"ERDLSS_RtHitScene_SharedHeap");
  srv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

  // Initialize all persistent bindless slots as valid null SRVs so no uninitialized descriptor exists.
  const D3D12_CPU_DESCRIPTOR_HANDLE bindless_base = shared_heap_->GetCPUDescriptorHandleForHeapStart();
  for (uint32_t i = 0; i < kMaxBindlessRawBufs; ++i) {
    WriteRawBufSrv(device_, nullptr, 1u, {bindless_base.ptr + static_cast<SIZE_T>(i) * srv_inc_});
  }
  for (uint32_t i = 0; i < kMaxBindlessAlphaTexs + kMaterialSlots; ++i) {
    WriteNullSrv(device_, {bindless_base.ptr + static_cast<SIZE_T>(kMaxBindlessRawBufs + i) * srv_inc_},
                 DXGI_FORMAT_R8G8B8A8_UNORM);
  }

  // Cutout coverage and alpha-weighted foliage color. Opaque textures have their own bindless SRVs.
  albedo_palette_ = CreateRenderTarget(device_, kMaxBindlessAlphaTexs, 2, DXGI_FORMAT_R8G8B8A8_UNORM);
  if (albedo_palette_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }
  albedo_palette_->SetName(L"ERDLSS_RtHitScene_AlbedoPalette");

  D3D12_DESCRIPTOR_HEAP_DESC rtv_hd = {};
  rtv_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  rtv_hd.NumDescriptors = kMaterialSlots;
  if (FAILED(device_->CreateDescriptorHeap(&rtv_hd, IID_PPV_ARGS(&palette_rtv_heap_))) || palette_rtv_heap_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }
  device_->CreateRenderTargetView(albedo_palette_, nullptr, palette_rtv_heap_->GetCPUDescriptorHandleForHeapStart());

  // Material baker RS + PSO (b0 root constant, t0 SRV table, static linear clamp s0).
  const D3D12_DESCRIPTOR_RANGE bake_range = Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0);
  D3D12_ROOT_PARAMETER bake_params[2] = {};
  bake_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  bake_params[0].Constants = {0, 0, 1};
  bake_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  bake_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  bake_params[1].DescriptorTable = {1, &bake_range};
  bake_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

  D3D12_STATIC_SAMPLER_DESC linear_clamp = {};
  linear_clamp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  linear_clamp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  linear_clamp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  linear_clamp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  linear_clamp.MaxLOD = D3D12_FLOAT32_MAX;
  linear_clamp.ShaderRegister = 0;
  linear_clamp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

  D3D12_ROOT_SIGNATURE_DESC bake_rsd = {};
  bake_rsd.NumParameters = 2;
  bake_rsd.pParameters = bake_params;
  bake_rsd.NumStaticSamplers = 1;
  bake_rsd.pStaticSamplers = &linear_clamp;
  bake_rs_ = CreateRootSignature(device_, bake_rsd);
  if (bake_rs_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }

  D3D12_GRAPHICS_PIPELINE_STATE_DESC bpd = {};
  bpd.pRootSignature = bake_rs_;
  bpd.VS = {kRtHitAlbedoBakeVs, sizeof(kRtHitAlbedoBakeVs)};
  bpd.PS = {kRtHitAlbedoBakePs, sizeof(kRtHitAlbedoBakePs)};
  bpd.SampleMask = UINT_MAX;
  bpd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  bpd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  bpd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  bpd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  bpd.NumRenderTargets = 1;
  bpd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  bpd.SampleDesc.Count = 1;
  if (FAILED(device_->CreateGraphicsPipelineState(&bpd, IID_PPV_ARGS(&bake_pso_))) || bake_pso_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }

  // Persistent GPU DEFAULT-heap geometry tables copied atomically on BuildAS_Top(N) in lockstep with fixed_tlas_.
  gpu_inst_buf_ = CreateBuffer(device_, static_cast<uint64_t>(kInstHeaderUints + kMaxGpuInsts) * sizeof(uint32_t),
                               D3D12_HEAP_TYPE_DEFAULT, kAllShaderResource);
  gpu_geom_buf_ = CreateBuffer(device_, kLayersOffset + kLayerBytes,
                               D3D12_HEAP_TYPE_DEFAULT, kAllShaderResource);
  gpu_xform_buf_ = CreateBuffer(device_, static_cast<uint64_t>(kMaxGpuXforms) * 12ull * sizeof(float),
                                D3D12_HEAP_TYPE_DEFAULT, kAllShaderResource);
  gpu_alpha_buf_ = CreateBuffer(device_, static_cast<uint64_t>(kMaxGpuGeoms) * sizeof(RtAlphaMeta),
                                D3D12_HEAP_TYPE_DEFAULT, kAllShaderResource);
  if (gpu_inst_buf_ == nullptr || gpu_geom_buf_ == nullptr ||
      gpu_xform_buf_ == nullptr || gpu_alpha_buf_ == nullptr) {
    ShutdownLocked(&deferred.items);
    return false;
  }
  gpu_inst_buf_->SetName(L"ERDLSS_RtHitScene_GpuInstToGeom");
  gpu_geom_buf_->SetName(L"ERDLSS_RtHitScene_GpuGeomMeta");
  gpu_xform_buf_->SetName(L"ERDLSS_RtHitScene_GpuGeomXforms");
  gpu_alpha_buf_->SetName(L"ERDLSS_RtHitScene_GpuAlphaMeta");

  // Sun cbLight GPU reader (0 RTVs, 1x1 ps_6_5: root CBV b0 = ER cbLight, root UAV u0 = sun_uav_buf_).
  {
    D3D12_ROOT_PARAMETER sparams[2] = {};
    sparams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    sparams[0].Descriptor = {0, 0};
    sparams[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    sparams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    sparams[1].Descriptor = {0, 0};
    sparams[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_ROOT_SIGNATURE_DESC srsd = {};
    srsd.NumParameters = 2;
    srsd.pParameters = sparams;
    sun_cap_rs_ = CreateRootSignature(device_, srsd);
    if (sun_cap_rs_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC spd = {};
    spd.pRootSignature = sun_cap_rs_;
    spd.VS = {kRtHitCaptureSunVs, sizeof(kRtHitCaptureSunVs)};
    spd.PS = {kRtHitCaptureSunPs, sizeof(kRtHitCaptureSunPs)};
    spd.SampleMask = UINT_MAX;
    spd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    spd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    spd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    spd.NumRenderTargets = 0;
    spd.SampleDesc.Count = 1;
    if (FAILED(device_->CreateGraphicsPipelineState(&spd, IID_PPV_ARGS(&sun_cap_pso_))) || sun_cap_pso_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    sun_uav_buf_ = CreateBuffer(device_, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (sun_uav_buf_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    sun_uav_buf_->SetName(L"ERDLSS_RtHitScene_SunUav");
    for (SunReadbackSlot& s : sun_rb_ring_) {
      s.buf = CreateBuffer(device_, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
      if (s.buf == nullptr || FAILED(s.buf->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&s.mapped))))) {
        ShutdownLocked(&deferred.items);
        return false;
      }
      s.pending = false;
      s.frame = 0;
    }
    sun_rb_cursor_ = 0;
  }

  // Native ER tiled & hero local-light extractor (64 x 112 B = 7168 B; zero ER transitions).
  {
    hit_lights_buf_ = CreateBuffer(device_, static_cast<uint64_t>(kMaxHitLights) * sizeof(RtHitLight),
                                   D3D12_HEAP_TYPE_DEFAULT, kAllShaderResource,
                                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    active_mask_buf_ = CreateBuffer(device_, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (hit_lights_buf_ == nullptr || active_mask_buf_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    hit_lights_buf_->SetName(L"ERDLSS_RtHitScene_HitLights");
    active_mask_buf_->SetName(L"ERDLSS_RtHitScene_ActiveMask");

    D3D12_DESCRIPTOR_HEAP_DESC mhd = {};
    mhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    mhd.NumDescriptors = 1;
    mhd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    if (FAILED(device_->CreateDescriptorHeap(&mhd, IID_PPV_ARGS(&active_mask_cpu_heap_))) ||
        active_mask_cpu_heap_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC muv = {};
    muv.Format = DXGI_FORMAT_R32_UINT;
    muv.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    muv.Buffer.FirstElement = 0;
    muv.Buffer.NumElements = 4;
    muv.Buffer.StructureByteStride = 0;
    muv.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;
    device_->CreateUnorderedAccessView(active_mask_buf_, nullptr, &muv,
                                       active_mask_cpu_heap_->GetCPUDescriptorHandleForHeapStart());

    const D3D12_DESCRIPTOR_RANGE ext_ranges[2] = {
        Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0),
        Range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 4),
    };
    D3D12_ROOT_PARAMETER ext_params[2] = {};
    ext_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    ext_params[0].Descriptor = {0, 0};
    ext_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    ext_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ext_params[1].DescriptorTable = {2, ext_ranges};
    ext_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_ROOT_SIGNATURE_DESC ext_rsd = {};
    ext_rsd.NumParameters = 2;
    ext_rsd.pParameters = ext_params;
    extract_rs_ = CreateRootSignature(device_, ext_rsd);
    if (extract_rs_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC epd = {};
    epd.pRootSignature = extract_rs_;
    epd.VS = {kRtHitExtractLightsVs, sizeof(kRtHitExtractLightsVs)};
    epd.PS = {kRtHitExtractLightsPs, sizeof(kRtHitExtractLightsPs)};
    epd.SampleMask = UINT_MAX;
    epd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    epd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    epd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    epd.NumRenderTargets = 0;
    epd.SampleDesc.Count = 1;
    if (FAILED(device_->CreateGraphicsPipelineState(&epd, IID_PPV_ARGS(&extract_pso_))) || extract_pso_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    epd.PS = {kRtHitMarkLightsPs, sizeof(kRtHitMarkLightsPs)};
    if (FAILED(device_->CreateGraphicsPipelineState(&epd, IID_PPV_ARGS(&extract_mask_pso_))) ||
        extract_mask_pso_ == nullptr) {
      ShutdownLocked(&deferred.items);
      return false;
    }

    extract_cb_ring_ = CreateBuffer(device_, static_cast<uint64_t>(kExtractCbRingSlots) * kExtractCbStride,
                                    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (extract_cb_ring_ == nullptr ||
        FAILED(extract_cb_ring_->Map(0, nullptr, reinterpret_cast<void**>(&extract_cb_mapped_)))) {
      ShutdownLocked(&deferred.items);
      return false;
    }
    extract_cb_cursor_ = 0;
  }

  ready_.store(true, std::memory_order_release);
  return true;
}

void RtHitScene::Shutdown() {
  DeferredReleaseList deferred;
  std::lock_guard lock(gpu_mutex_);
  ShutdownLocked(&deferred.items);
}

void RtHitScene::ShutdownLocked(std::vector<IUnknown*>* to_release) {
  auto take = [to_release](auto*& p) {
    if (p != nullptr) {
      if (to_release != nullptr)
        to_release->push_back(p);
      else
        p->Release();
      p = nullptr;
    }
  };
  ready_.store(false, std::memory_order_release);
  for (FrameGeomRing& r : geom_ring_) {
    if (r.inst_buf != nullptr && r.inst_mapped != nullptr) r.inst_buf->Unmap(0, nullptr);
    if (r.geom_buf != nullptr && r.geom_mapped != nullptr) r.geom_buf->Unmap(0, nullptr);
    if (r.xform_buf != nullptr && r.xform_mapped != nullptr) r.xform_buf->Unmap(0, nullptr);
    if (r.alpha_buf != nullptr && r.alpha_mapped != nullptr) r.alpha_buf->Unmap(0, nullptr);
    take(r.inst_buf);
    take(r.geom_buf);
    take(r.xform_buf);
    take(r.alpha_buf);
    r = {};
  }
  for (RetiredResource& rr : retired_res_) take(rr.res);
  retired_res_.clear();
  take(bake_pso_);
  take(bake_rs_);
  take(palette_rtv_heap_);
  take(albedo_palette_);
  for (auto& map : material_maps_) take(map);
  take(gpu_inst_buf_);
  take(gpu_geom_buf_);
  take(gpu_xform_buf_);
  take(gpu_alpha_buf_);
  last_gpu_upload_frame_ = 0;
  last_alpha_upload_frame_ = 0;
  has_gpu_table_ = false;
  for (SunReadbackSlot& s : sun_rb_ring_) {
    if (s.buf != nullptr && s.mapped != nullptr) s.buf->Unmap(0, nullptr);
    s.mapped = nullptr;
    take(s.buf);
    s.pending = false;
    s.frame = 0;
  }
  take(sun_uav_buf_);
  take(sun_cap_pso_);
  take(sun_cap_rs_);
  sun_rb_cursor_ = 0;
  if (extract_cb_ring_ != nullptr && extract_cb_mapped_ != nullptr) {
    extract_cb_ring_->Unmap(0, nullptr);
    extract_cb_mapped_ = nullptr;
  }
  take(extract_cb_ring_);
  take(extract_mask_pso_);
  take(extract_pso_);
  take(extract_rs_);
  take(active_mask_cpu_heap_);
  take(active_mask_buf_);
  take(hit_lights_buf_);
  extract_cb_cursor_ = 0;
  take(shared_heap_);
  device_ = nullptr;
  has_geom_slot_ = false;
  palette_initialized_ = false;
  next_bindless_slot_ = 0;
  free_bindless_slots_.clear();
  retired_bindless_slots_.clear();
  next_alpha_slot_ = 0;
  free_alpha_slots_.clear();
  retired_alpha_slots_.clear();
  tex_to_alpha_slot_.clear();
  for (PendingAlphaCovBake& ab : pending_alpha_bakes_) take(ab.tex);
  pending_alpha_bakes_.clear();
  {
    std::unique_lock al(alpha_tex_mutex_);
    tracked_alpha_texs_.clear();
  }
  alpha_geom_count.store(0u, std::memory_order_relaxed);
  alpha_tex_count.store(0u, std::memory_order_relaxed);

  {
    std::unique_lock bl(buf_mutex_);
    buffers_.clear();
    native_buffers_.clear();
    native_streams_.clear();
    native_generation_ = 0;
    native_links = 0;
    sorted_buffer_count_ = 0;
    dead_buffer_count_ = 0;
    buffers_dirty_ = false;
    buf_destroy_gen_.fetch_add(1, std::memory_order_release);
    res_to_bindless_.clear();
    va_resolve_cache_.clear();
  }
  {
    std::unique_lock bl(blas_mutex_);
    native_blas_.clear();
    native_blas_vas_.clear();
    opaque_blas_.clear();
    opaque_blas_vas_.clear();
  }
  prop_blas_cache_.clear();
  scratch_inst_bases_.clear();
  scratch_metas_.clear();
  scratch_layers_.clear();
  scratch_xforms_.clear();
  scratch_alpha_out_.clear();
  sbt_parse_stamp_.clear();
  sbt_cached_alpha_.clear();
  sbt_cached_opaque_.clear();
  scratch_sbt_copy_.clear();
  sbt_parse_gen_ = 0;
  scratch_blas_opaque_table_.clear();
  scratch_blas_opaque_used_.clear();
  blas_opaque_gen_ = 0;
  {
    std::unique_lock ml(mat_mutex_);
    for (auto& pb : pending_bakes_) take(pb.tex);
    texture_handles_.clear();
    retired_maps_.clear();
    pending_bakes_.clear();
    next_map_slot_ = 1;
    for (auto& id : published_maps_) id.store(0, std::memory_order_relaxed);
    material_map_count = 0;
    last_native_streams = 0;
    last_native_textured = 0;
    last_textured_geoms = 0;
    last_layered_geoms = 0;
  }
  {
    std::lock_guard ll(light_mutex_);
    sun_params_ = {};
    hero_cache_.clear();
    hero_frame_ = 0;
    last_extract_frame_ = 0;
    last_tile_extract_frame_ = 0;
    active_hit_lights_ = 0;
  }
  last_light_count.store(0u, std::memory_order_relaxed);
}

bool RtHitScene::AllocPassDescriptors(uint32_t count, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                                      D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) {
  if (!ready_.load(std::memory_order_acquire) || shared_heap_ == nullptr || count == 0 ||
      count > kPassRingDescriptors) {
    return false;
  }
  // Lock-free wrap-around in the ring following all persistent SRVs.
  uint32_t cur = pass_ring_cursor_.load(std::memory_order_relaxed);
  uint32_t base = 0;
  for (;;) {
    uint32_t next = cur + count;
    if (next > kPassRingDescriptors) {
      base = 0;
      next = count;
    } else {
      base = cur;
    }
    if (pass_ring_cursor_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      break;
    }
  }
  const uint32_t idx = kMaterialBase + kMaterialSlots + base;
  out_cpu->ptr = shared_heap_->GetCPUDescriptorHandleForHeapStart().ptr + static_cast<SIZE_T>(idx) * srv_inc_;
  out_gpu->ptr = shared_heap_->GetGPUDescriptorHandleForHeapStart().ptr + static_cast<UINT64>(idx) * srv_inc_;
  return true;
}

void RtHitScene::EnsureBuffersSortedLocked() {
  if (!buffers_dirty_ && dead_buffer_count_ < 256u) return;
  if (dead_buffer_count_ > 0) {
    std::erase_if(buffers_, [](const BufferRangeEntry& e) { return !e.alive || e.res == nullptr; });
    dead_buffer_count_ = 0;
  }
  std::sort(buffers_.begin(), buffers_.end(),
            [](const BufferRangeEntry& a, const BufferRangeEntry& b) { return a.va_start < b.va_start; });
  uint64_t max_end = 0;
  for (BufferRangeEntry& e : buffers_) {
    if (e.va_end > max_end) max_end = e.va_end;
    e.prefix_max_va_end = max_end;
  }
  sorted_buffer_count_ = buffers_.size();
  buffers_dirty_ = false;
}

// Only expand a build at the base of an unambiguous live result buffer.
// An offset in a larger allocation tells us nothing about the space reserved for this TLAS.
uint64_t RtHitScene::TlasResultBytes(uint64_t va) {
  std::unique_lock lock(buf_mutex_);
  EnsureBuffersSortedLocked();
  auto it = std::lower_bound(buffers_.begin(), buffers_.end(), va,
                             [](const BufferRangeEntry& e, uint64_t v) { return e.va_start < v; });
  if (it == buffers_.end() || it->va_start != va || !it->alive ||
      (it != buffers_.begin() && (it - 1)->prefix_max_va_end > va) ||
      (it + 1 != buffers_.end() && (it + 1)->va_start < it->va_end))
    return 0;
  return it->va_end - va;
}

void RtHitScene::OnBufferCreated(ID3D12Resource* res, uint64_t gpu_va, uint64_t size_bytes) {
  if (res == nullptr || gpu_va == 0 || size_bytes < 16ull) return;
  std::unique_lock lock(buf_mutex_);
  native_buffers_.try_emplace(res, NativeBuffer{gpu_va, size_bytes, {}});
  buffers_.push_back({gpu_va, gpu_va + size_bytes, gpu_va + size_bytes, res, 0xFFFFFFFFu, true});
  buffers_dirty_ = true;
  buf_create_gen_.fetch_add(1, std::memory_order_release);
}

void RtHitScene::OnResourceDestroyed(ID3D12Resource* res, uint64_t gpu_va, uint64_t size_bytes) {
  if (res == nullptr) return;
  // 1. Evict from buffer registry in O(log N) via tombstone marking (zero vector memmove!) & retire bindless slot.
  uint32_t freed_slot = 0xFFFFFFFFu;
  if (gpu_va != 0 && size_bytes > 0) {
    std::unique_lock lock(buf_mutex_);
    ForgetNativeBufferLocked(res);
    auto it = res_to_bindless_.find(res);
    if (it != res_to_bindless_.end()) {
      freed_slot = it->second.slot;
      res_to_bindless_.erase(it);
    }
    // Check unsorted tail [sorted_buffer_count_, buffers_.size()).
    for (size_t i = sorted_buffer_count_; i < buffers_.size(); ++i) {
      if (buffers_[i].alive && buffers_[i].res == res) {
        buffers_[i].alive = false;
        buffers_[i].res = nullptr;
        ++dead_buffer_count_;
      }
    }
    // Binary search sorted prefix [0, sorted_buffer_count_) by exact gpu_va.
    if (sorted_buffer_count_ > 0) {
      const auto sorted_end = buffers_.begin() + static_cast<ptrdiff_t>(sorted_buffer_count_);
      auto lit = std::lower_bound(buffers_.begin(), sorted_end, gpu_va,
                                  [](const BufferRangeEntry& e, uint64_t v) { return e.va_start < v; });
      for (; lit != sorted_end && lit->va_start == gpu_va; ++lit) {
        if (lit->alive && lit->res == res) {
          lit->alive = false;
          lit->res = nullptr;
          ++dead_buffer_count_;
        }
      }
    }
    // Only resources that actually held a bindless slot could ever appear in va_resolve_cache_ or cached RtGeomMeta.
    // Ignoring unrelated transient CB/upload/staging buffer destroys preserves 99.9% cache hit rate during traversal!
    if (freed_slot != 0xFFFFFFFFu) {
      buf_destroy_gen_.fetch_add(1, std::memory_order_release);
      va_resolve_cache_.clear();
    }
  }
  if (freed_slot != 0xFFFFFFFFu) {
    std::lock_guard gl(gpu_mutex_);
    if (shared_heap_ != nullptr && device_ != nullptr && freed_slot < kMaxBindlessRawBufs) {
      D3D12_CPU_DESCRIPTOR_HANDLE dst = shared_heap_->GetCPUDescriptorHandleForHeapStart();
      dst.ptr += static_cast<SIZE_T>(freed_slot) * srv_inc_;
      WriteRawBufSrv(device_, nullptr, 1u, dst);
    }
    const uint64_t build = tables_built.load(std::memory_order_relaxed);
    shadow_slot_retired_[freed_slot].store(build, std::memory_order_release);
    retired_bindless_slots_.push_back({freed_slot, build});
  }

  // 2. Evict native BLAS & verified-opaque BLAS entries falling in this VA range in O(log N).
  if (gpu_va != 0 && size_bytes > 0) {
    const uint64_t va_end = gpu_va + size_bytes;
    bool any_match = false;
    {
      std::shared_lock rbl(blas_mutex_);
      const auto nit = native_blas_vas_.lower_bound(gpu_va);
      if (nit != native_blas_vas_.end() && *nit < va_end) {
        any_match = true;
      } else {
        const auto oit = opaque_blas_vas_.lower_bound(gpu_va);
        if (oit != opaque_blas_vas_.end() && *oit < va_end) any_match = true;
      }
    }
    if (any_match) {
      std::unique_lock bl(blas_mutex_);
      auto nit = native_blas_vas_.lower_bound(gpu_va);
      while (nit != native_blas_vas_.end() && *nit < va_end) {
        native_blas_.erase(*nit);
        nit = native_blas_vas_.erase(nit);
      }
      auto oit = opaque_blas_vas_.lower_bound(gpu_va);
      while (oit != opaque_blas_vas_.end() && *oit < va_end) {
        opaque_blas_.erase(*oit);
        oit = opaque_blas_vas_.erase(oit);
      }
    }
  }

  // 3. Evict textures from the material registry, pending bake queue, and bindless alpha texture table.
  // Buffers always pass gpu_va != 0; Texture2D resources pass gpu_va == 0.
  if (gpu_va == 0) {
    DeferredReleaseList deferred;
    {
      std::shared_lock read(mat_mutex_);
      if (texture_handles_.contains(res)) {
        read.unlock();
        std::unique_lock write(mat_mutex_);
        const auto it = texture_handles_.find(res);
        if (it != texture_handles_.end()) {
          for (uint32_t handle : it->second) {
            if (!handle) continue;
            const uint32_t slot = handle % kMaterialSlots;
            published_maps_[slot].store(0, std::memory_order_release);
            retired_maps_.push_back({handle, tables_built.load(std::memory_order_relaxed)});
            material_map_count.fetch_sub(1, std::memory_order_relaxed);
          }
          texture_handles_.erase(it);
          std::erase_if(pending_bakes_, [&](const PendingMaterialMap& pb) {
            if (pb.tex != res) return false;
            deferred.items.push_back(pb.tex);
            return true;
          });
        }
      }
    }

    // 3b. Evict from bindless alpha texture table only if tracked (never contend on gpu_mutex_ for unrelated textures!).
    bool hit_alpha = false;
    {
      std::shared_lock sal(alpha_tex_mutex_);
      hit_alpha = (tracked_alpha_texs_.find(res) != tracked_alpha_texs_.end());
    }
    if (hit_alpha) {
      {
        std::unique_lock ual(alpha_tex_mutex_);
        tracked_alpha_texs_.erase(res);
      }
      std::lock_guard gl(gpu_mutex_);
      auto ait = tex_to_alpha_slot_.find(res);
      if (ait != tex_to_alpha_slot_.end()) {
        const uint32_t aslot = ait->second;
        tex_to_alpha_slot_.erase(ait);
        if (shared_heap_ != nullptr && device_ != nullptr && aslot < kMaxBindlessAlphaTexs) {
          D3D12_CPU_DESCRIPTOR_HANDLE dst = shared_heap_->GetCPUDescriptorHandleForHeapStart();
          dst.ptr += static_cast<SIZE_T>(kMaxBindlessRawBufs + aslot) * srv_inc_;
          WriteNullSrv(device_, dst, DXGI_FORMAT_R8G8B8A8_UNORM);
        }
        const uint64_t build = tables_built.load(std::memory_order_relaxed);
        shadow_slot_retired_[kMaxBindlessRawBufs + aslot].store(build, std::memory_order_release);
        retired_alpha_slots_.push_back({aslot, build});
        alpha_tex_count.store(static_cast<uint32_t>(tex_to_alpha_slot_.size()), std::memory_order_relaxed);
      }
      if (!pending_alpha_bakes_.empty()) {
        for (auto pit = pending_alpha_bakes_.begin(); pit != pending_alpha_bakes_.end();) {
          if (pit->tex == res) {
            deferred.items.push_back(pit->tex);
            pit = pending_alpha_bakes_.erase(pit);
          } else {
            ++pit;
          }
        }
      }
    }
  }
}

void RtHitScene::RegisterNativeBlas(uint64_t blas_va, const BlasGeomSrc* geoms, uint32_t geom_count) {
  if (blas_va == 0 || geoms == nullptr || geom_count == 0) return;
  // Fast read-locked check: dynamic BLAS refits keep the exact same VB/IB VAs every frame -> skip unique_lock & preserve cache.
  {
    std::shared_lock rlock(blas_mutex_);
    auto it = native_blas_.find(blas_va);
    if (it != native_blas_.end() && it->second.geoms.size() == geom_count) {
      bool same = true;
      for (uint32_t i = 0; i < geom_count; ++i) {
        const BlasGeomSrc& a = it->second.geoms[i];
        const BlasGeomSrc& b = geoms[i];
        if (a.vb_va != b.vb_va || a.vb_stride != b.vb_stride || a.pos_offset != b.pos_offset ||
            a.index_count != b.index_count || a.ib_va != b.ib_va || a.ib_is_32bit != b.ib_is_32bit ||
            a.is_static != b.is_static || a.material != b.material || a.has_rot != b.has_rot ||
            (a.has_rot && std::memcmp(a.rot3x3, b.rot3x3, sizeof(a.rot3x3)) != 0)) {
          same = false;
          break;
        }
      }
      if (same) return;
    }
  }
  std::unique_lock lock(blas_mutex_);
  auto& entry = native_blas_[blas_va];
  entry.geoms.assign(geoms, geoms + geom_count);
  entry.cached_metas.clear();
  entry.attribute_vas.clear();
  entry.cached_ib_info.clear();
  entry.cached_destroy_gen = 0;
  entry.cached_create_gen = 0;
  entry.cached_resolved_geoms = 0;
  entry.cached_fully_resolved = false;
  native_blas_vas_.insert(blas_va);
  opaque_blas_.erase(blas_va);
  opaque_blas_vas_.erase(blas_va);
}

void RtHitScene::OnBlasCopied(uint64_t src_va, uint64_t dst_va) {
  if (src_va == 0 || dst_va == 0 || src_va == dst_va) return;
  std::unique_lock lock(blas_mutex_);
  auto it = native_blas_.find(src_va);
  if (it == native_blas_.end() || it->second.geoms.empty()) return;
  NativeBlasEntry copied = it->second;  // copy before modifying map (avoids iterator invalidation on rehash)
  native_blas_[dst_va] = std::move(copied);
  native_blas_vas_.insert(dst_va);
  if (opaque_blas_.find(src_va) != opaque_blas_.end()) {
    opaque_blas_.insert(dst_va);
    opaque_blas_vas_.insert(dst_va);
  } else {
    opaque_blas_.erase(dst_va);
    opaque_blas_vas_.erase(dst_va);
  }
  blas_copies.fetch_add(1, std::memory_order_relaxed);
}

void RtHitScene::CollectRetiredLocked(uint64_t frame, std::vector<IUnknown*>* to_release) {
  for (auto it = retired_res_.begin(); it != retired_res_.end();) {
    if (frame >= it->frame + kRetireFrames) {
      if (it->res != nullptr) {
        if (to_release != nullptr)
          to_release->push_back(it->res);
        else
          it->res->Release();
      }
      it = retired_res_.erase(it);
    } else {
      ++it;
    }
  }
  const uint64_t cur_build = tables_built.load(std::memory_order_relaxed);
  for (auto it = retired_bindless_slots_.begin(); it != retired_bindless_slots_.end();) {
    if (cur_build >= it->frame + kRetireFrames) {
      free_bindless_slots_.push_back(it->slot);
      it = retired_bindless_slots_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = retired_alpha_slots_.begin(); it != retired_alpha_slots_.end();) {
    if (cur_build >= it->frame + kRetireFrames) {
      free_alpha_slots_.push_back(it->slot);
      it = retired_alpha_slots_.erase(it);
    } else {
      ++it;
    }
  }
}

uint32_t RtHitScene::ResolveBufferSrvLocked(uint64_t va, uint64_t* out_byte_offset, uint64_t* out_res_size) {
  if (va == 0 || shared_heap_ == nullptr || device_ == nullptr) return 0xFFFFFFFFu;
  // Binary search buffers_ (sorted by va_start; caller holds buf_mutex_). Scan backward across overlapping placed buffers.
  auto it = std::upper_bound(buffers_.begin(), buffers_.end(), va,
                             [](uint64_t v, const BufferRangeEntry& e) { return v < e.va_start; });
  if (it == buffers_.begin()) return 0xFFFFFFFFu;
  --it;
  auto match = buffers_.end();
  for (auto scan = it;; --scan) {
    if (scan->prefix_max_va_end <= va) break;  // O(1) termination: no earlier buffer can cover va
    if (scan->alive && scan->res != nullptr && va >= scan->va_start && va < scan->va_end) {
      match = scan;
      break;
    }
    if (scan == buffers_.begin()) break;
  }
  if (match == buffers_.end()) return 0xFFFFFFFFu;
  it = match;

  *out_byte_offset = va - it->va_start;
  *out_res_size = it->va_end - it->va_start;

  auto sit = res_to_bindless_.find(it->res);
  if (sit != res_to_bindless_.end()) {
    return sit->second.slot;
  }

  // Lazily assign a persistent bindless raw-buffer SRV slot for this D3D12 buffer resource.
  uint32_t slot = 0xFFFFFFFFu;
  if (!free_bindless_slots_.empty()) {
    slot = free_bindless_slots_.back();
    free_bindless_slots_.pop_back();
  } else if (next_bindless_slot_ < kMaxBindlessRawBufs) {
    slot = next_bindless_slot_++;
  } else {
    return 0xFFFFFFFFu;
  }

  D3D12_CPU_DESCRIPTOR_HANDLE dst = shared_heap_->GetCPUDescriptorHandleForHeapStart();
  dst.ptr += static_cast<SIZE_T>(slot) * srv_inc_;
  const uint64_t res_size = it->va_end - it->va_start;
  WriteRawBufSrv(device_, it->res, static_cast<uint32_t>(std::min<uint64_t>(res_size / 4ull, 0x3FFFFFFFull)), dst);
  res_to_bindless_[it->res] = {slot, res_size};
  it->bindless_slot = slot;
  return slot;
}

bool RtHitScene::EnsureRingBuffersLocked(FrameGeomRing& slot, uint32_t need_inst, uint32_t need_geom,
                                         uint32_t need_xform, uint64_t frame) {
  need_inst = (std::max)(need_inst, 256u);
  need_geom = (std::max)(need_geom, 512u);
  need_xform = (std::max)(need_xform, 64u);

  if (slot.inst_buf == nullptr || slot.inst_cap < need_inst) {
    if (slot.inst_buf != nullptr) {
      if (slot.inst_mapped != nullptr) slot.inst_buf->Unmap(0, nullptr);
      retired_res_.push_back({slot.inst_buf, frame});
      slot.inst_buf = nullptr;
      slot.inst_mapped = nullptr;
    }
    const uint32_t cap = (std::max)(need_inst, slot.inst_cap * 2u);
    slot.inst_buf = CreateBuffer(device_, static_cast<uint64_t>(cap) * sizeof(uint32_t), D3D12_HEAP_TYPE_UPLOAD,
                                 D3D12_RESOURCE_STATE_GENERIC_READ);
    if (slot.inst_buf == nullptr ||
        FAILED(slot.inst_buf->Map(0, nullptr, reinterpret_cast<void**>(&slot.inst_mapped))))
      return false;
    slot.inst_cap = cap;
  }
  if (slot.geom_buf == nullptr || slot.geom_cap < need_geom) {
    if (slot.geom_buf != nullptr) {
      if (slot.geom_mapped != nullptr) slot.geom_buf->Unmap(0, nullptr);
      retired_res_.push_back({slot.geom_buf, frame});
      slot.geom_buf = nullptr;
      slot.geom_mapped = nullptr;
    }
    const uint32_t cap = (std::max)(need_geom, slot.geom_cap * 2u);
    slot.geom_buf = CreateBuffer(device_, static_cast<uint64_t>(cap) * sizeof(RtGeomMeta) + kLayerBytes,
                                 D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (slot.geom_buf == nullptr || FAILED(slot.geom_buf->Map(0, nullptr, reinterpret_cast<void**>(&slot.geom_mapped))))
      return false;
    slot.geom_cap = cap;
  }
  if (slot.xform_buf == nullptr || slot.xform_cap < need_xform) {
    if (slot.xform_buf != nullptr) {
      if (slot.xform_mapped != nullptr) slot.xform_buf->Unmap(0, nullptr);
      retired_res_.push_back({slot.xform_buf, frame});
      slot.xform_buf = nullptr;
      slot.xform_mapped = nullptr;
    }
    const uint32_t cap = (std::max)(need_xform, slot.xform_cap * 2u);
    slot.xform_buf = CreateBuffer(device_, static_cast<uint64_t>(cap) * 12ull * sizeof(float), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ);
    if (slot.xform_buf == nullptr ||
        FAILED(slot.xform_buf->Map(0, nullptr, reinterpret_cast<void**>(&slot.xform_mapped))))
      return false;
    slot.xform_cap = cap;
  }
  return true;
}

struct RtHitScene::ShadowSnapshot {
  std::vector<RtAlphaMeta> records;
  uint64_t build = 0;
};

bool RtHitScene::ShadowResourcesLive(const ShadowSnapshot& shadow) const {
  auto valid = [&](uint32_t slot) {
    return shadow_slot_retired_[slot].load(std::memory_order_acquire) < shadow.build;
  };
  for (const auto& am : shadow.records) {
    const uint32_t mode = am.packed0 & 3u;
    if (mode != 1u && mode != 2u) continue;
    const uint32_t tex = (am.packed0 >> 2u) & 0xFFFu;
    const uint32_t uv = (am.packed0 >> 14u) & 0x3FFFu;
    const uint32_t ib = am.packed1 & 0x3FFFu;
    if (tex >= kMaxBindlessAlphaTexs || uv >= kMaxBindlessRawBufs ||
        !valid(kMaxBindlessRawBufs + tex) || !valid(uv)) return false;
    if ((am.packed0 & (1u << 29u)) && (ib >= kMaxBindlessRawBufs || !valid(ib))) return false;
  }
  return true;
}

RtHitScene::RetainedShadow RtHitScene::CaptureShadow(uint64_t frame, uint32_t instance, uint64_t blas_va) const {
  // Before building the next TLAS, the CPU scratch arrays still contain the last live upload, including
  // resolved IB offsets. Different placements of one BLAS can have different hit records.
  std::lock_guard lock(gpu_mutex_);
  if (!has_geom_slot_ || last_alpha_upload_frame_ != frame) return {};
  const FrameGeomRing& r = geom_ring_[active_geom_slot_];
  if (r.frame != frame || instance >= r.inst_count) return {};
  const uint32_t first = scratch_inst_bases_[kInstHeaderUints + instance];
  if (first >= r.geom_blas_va.size() || r.geom_blas_va[first] != blas_va) return {};

  size_t end = first;
  bool casts = false;
  while (end < r.geom_blas_va.size() && r.geom_blas_va[end] == blas_va && r.geom_local_idx[end] == end - first) {
    if (end >= scratch_alpha_out_.size()) return {};
    const uint32_t flags = scratch_alpha_out_[end].packed0;
    if (flags & RtAlphaMeta::kFlagUnresolved) return {};
    if ((flags & 3u) != 3u) casts = true;
    ++end;
  }
  if (!casts) return {};
  auto shadow = std::make_shared<ShadowSnapshot>();
  shadow->build = tables_built.load(std::memory_order_relaxed);
  shadow->records.assign(scratch_alpha_out_.data() + first, scratch_alpha_out_.data() + end);
  return ShadowResourcesLive(*shadow) ? shadow : nullptr;
}

bool RtHitScene::BuildFrameGeometryTable(uint64_t frame, const D3D12_RAYTRACING_INSTANCE_DESC* instances,
                                         uint32_t count, const RtPropBlas* prop_blas, std::span<const RetainedShadow> retained,
                                         std::span<const RtMaterialBinding> prop_materials) {
  if (retained.size() > count) return false;
  const uint32_t retained_start = count - static_cast<uint32_t>(retained.size());
  // RtTlasAdd concatenates native instances, injected props, then retained native shadows.
  if (prop_materials.size() > retained_start) return false;
  const uint32_t props_start = retained_start - static_cast<uint32_t>(prop_materials.size());
  ScopedCpuProf cpu_prof(CpuBucket::kHitGeomTable);
  if (!ready_.load(std::memory_order_acquire) || instances == nullptr || count == 0) return false;

  DeferredReleaseList deferred;
  std::lock_guard glock(gpu_mutex_);
  CollectRetiredLocked(frame, &deferred.items);

  // Zero-contention fast path: steady frames hit cached native & prop RtGeomMeta without ever locking buf_mutex_
  // (preventing OnInitResource / OnDestroyResource streaming threads from stalling behind BuildFrameGeometryTable!).
  const uint64_t cur_destroy_gen = buf_destroy_gen_.load(std::memory_order_acquire);
  const uint64_t cur_create_gen = buf_create_gen_.load(std::memory_order_acquire);

  std::shared_lock blas_lock(blas_mutex_);
  RtPropBlas::ScopedGeomLookup prop_lookup(prop_blas);
  const uint64_t native_gen = native_generation_.load(std::memory_order_acquire);
  uint32_t linked = 0;

  const uint32_t capped_insts = (std::min)(count, kMaxGpuInsts);
  const uint32_t next_slot = static_cast<uint32_t>(tables_built.load(std::memory_order_relaxed) % kUploadRingSlots);
  FrameGeomRing& ring = geom_ring_[next_slot];

  // Reuse persistent member & ring vectors (zero per-frame heap alloc/free churn).
  auto& inst_bases = scratch_inst_bases_;
  auto& metas = scratch_metas_;
  auto& xforms = scratch_xforms_;
  inst_bases.assign(static_cast<size_t>(kInstHeaderUints) + capped_insts, 0xFFFFFFFFu);
  metas.clear();
  scratch_layers_.clear();
  scratch_layer_ids_.fill(0);
  xforms.clear();
  ring.geom_sbt_base.clear();
  ring.retained_alpha.clear();
  ring.geom_local_idx.clear();
  ring.geom_blas_va.clear();
  ring.geom_ib_info.clear();

  uint32_t resolved_insts = 0;
  uint32_t resolved_geoms = 0;
  // Called under buf_mutex_ on metadata misses only. Adjacent sections often
  // share buffers. Never reuse their slots across a resource destruction.
  struct RecentBuffer {
    uint64_t va = 0;
    ResolvedBufVa buffer;
  } last_vb, last_ib;
  auto resolve_buffer = [&](uint64_t va, RecentBuffer& last, uint64_t generation) -> ResolvedBufVa {
    if (!va) return {};
    if (generation == cur_destroy_gen && last.va == va) return last.buffer;
    ResolvedBufVa b;
    if (const auto it = va_resolve_cache_.find(va); it != va_resolve_cache_.end()) {
      b = it->second;
    } else {
      b.slot = ResolveBufferSrvLocked(va, &b.offset, &b.size);
      if (b.slot == 0xFFFFFFFFu) return {};
      va_resolve_cache_.emplace(va, b);
    }
    if (generation == cur_destroy_gen) last = {va, b};
    return b;
  };

  // Prop rotations are relative to the supplied transform table. Native BLAS
  // geometry uses instance transforms and carries its own static classification.
  auto resolve_geom = [&](const BlasGeomSrc& s, uint64_t generation, uint32_t& resolved,
                          std::vector<float>* transforms = nullptr) {
    RtGeomMeta m;
    const auto vb = resolve_buffer(s.vb_va, last_vb, generation);
    if (vb.slot < kMaxBindlessRawBufs && vb.size >= 12 && vb.offset + s.pos_offset <= vb.size - 12) {
      m.vb_srv = vb.slot;
      m.vb_offset = static_cast<uint32_t>(vb.offset + s.pos_offset);
      m.vb_stride = (std::max)(s.vb_stride, 12u);
      m.vb_max_byte = static_cast<uint32_t>((std::min)(vb.size - 12, uint64_t{UINT32_MAX}));
    }
    if (s.ib_va) {
      const auto ib = resolve_buffer(s.ib_va, last_ib, generation);
      m.ib_srv = RtGeomMeta::kMissingIndexBuffer;
      if (ib.slot < kMaxBindlessRawBufs && ib.size >= 4 && ib.offset <= ib.size - 4) {
        m.ib_srv = ib.slot;
        m.ib_offset = static_cast<uint32_t>(ib.offset);
        m.ib_max_byte = static_cast<uint32_t>((std::min)(ib.size - 4, uint64_t{UINT32_MAX}));
      }
    }
    if (m.vb_srv < kMaxBindlessRawBufs && m.ib_srv != RtGeomMeta::kMissingIndexBuffer) ++resolved;

    uint32_t xf = 0xFFFFu;
    if (transforms && s.has_rot && transforms->size() / 12 < (std::min)(0xFFFEu, kMaxGpuXforms)) {
      xf = static_cast<uint32_t>(transforms->size() / 12);
      for (unsigned row = 0; row < 9; row += 3) {
        transforms->insert(transforms->end(), {s.rot3x3[row], s.rot3x3[row + 1], s.rot3x3[row + 2], 0.0f});
      }
    }
    const uint32_t static_bit = (transforms || s.is_static) ? RtGeomMeta::kFlagStatic : 0u;
    m.packed_flags = (s.ib_is_32bit ? 1u : 0u) | static_bit | (xf << 16u);
    return m;
  };

  // Many placements share the same layer maps but have different instance tints.
  // Intern by value in frame scratch. Cached BLAS geometry never owns a frame index.
  const RtLayerSet* last_layer_ptr = nullptr;
  uint16_t last_layer_id = 0;
  auto bind_material = [&](RtGeomMeta& meta, const RtMaterialBinding& src) {
    if (!src.color && !src.layers) return;
    meta.material = src;
    meta.material.layer_index = 0;
    if (!src.layers) return;
    const RtLayerSet* const lp = src.layers.get();
    if (lp == last_layer_ptr && last_layer_id != 0u) {
      meta.material.layer_index = last_layer_id;
      return;
    }
    const auto& layers = *lp;
    uint32_t hash = layers.mask.handle * 31u + layers.detail.handle;
    for (const auto& map : layers.colors) hash = hash * 31u + map.handle + map.scale + map.bias;
    hash = (hash * 31u + layers.overlay.handle + layers.sharp_xy) * 2654435761u;
    size_t i = (hash ^ (hash >> 16)) % scratch_layer_ids_.size();
    while (const auto id = scratch_layer_ids_[i]) {
      if (scratch_layers_[id - 1] == layers) {
        meta.material.layer_index = id;
        last_layer_ptr = lp;
        last_layer_id = id;
        return;
      }
      i = (i + 1) % scratch_layer_ids_.size();
    }
    if (scratch_layers_.size() == kMaterialSlots) {
      meta.material = {};
      return;
    }
    scratch_layers_.push_back(layers);
    const uint16_t assigned = static_cast<uint16_t>(scratch_layers_.size());
    meta.material.layer_index = scratch_layer_ids_[i] = assigned;
    last_layer_ptr = lp;
    last_layer_id = assigned;
  };

  for (uint32_t i = 0; i < capped_insts; ++i) {
    const uint64_t blas_va = instances[i].AccelerationStructure;
    if (blas_va == 0) continue;

    auto nit = native_blas_.find(blas_va);
    if (nit != native_blas_.end() && !nit->second.geoms.empty()) {
      const NativeBlasEntry& entry = nit->second;
      const uint32_t src_count = static_cast<uint32_t>(entry.geoms.size());
      if (metas.size() + src_count > kMaxGpuGeoms) continue;
      ++resolved_insts;

      const uint32_t inst_sbt_base = instances[i].InstanceContributionToHitGroupIndex;
      const uint32_t geom_base = static_cast<uint32_t>(metas.size());
      inst_bases[kInstHeaderUints + i] = geom_base;

      // Populate per-BLAS RtGeomMeta cache once per bindless-destroy generation (locks buf_mutex_ ONLY on cache miss).
      // Partially-resolved BLASes (e.g. a startup buffer created before hook init) stay cached across frames and only
      // retry when a brand-new buffer is created (cur_create_gen changes).
      const bool native_cache_hit = entry.cached_destroy_gen == cur_destroy_gen &&
                                    entry.cached_native_generation == native_gen &&
                                    entry.cached_metas.size() == src_count &&
                                    (entry.cached_fully_resolved || entry.cached_create_gen == cur_create_gen);
      if (!native_cache_hit) {
        std::unique_lock buf_lock(buf_mutex_);
        EnsureBuffersSortedLocked();
        const uint64_t locked_gen = buf_destroy_gen_.load(std::memory_order_acquire);
        const uint64_t locked_cgen = buf_create_gen_.load(std::memory_order_acquire);
        entry.cached_metas.resize(src_count);
        entry.attribute_vas.resize(src_count);
        entry.cached_native_generation = native_generation_.load(std::memory_order_acquire);
        entry.cached_ib_info.resize(src_count);
        uint32_t entry_resolved = 0;
        for (uint32_t g = 0; g < src_count; ++g) {
          const BlasGeomSrc& s = entry.geoms[g];
          RtGeomMeta m = resolve_geom(s, locked_gen, entry_resolved);
          entry.attribute_vas[g] = ResolveNativeStreamLocked(s, m);
          entry.cached_metas[g] = m;
          FrameGeomRing::GeomIbInfo ib_info;
          ib_info.has_ib = (s.ib_va != 0) ? 1u : 0u;
          ib_info.ib_is_32 = s.ib_is_32bit ? 1u : 0u;
          ib_info.ib_srv = (m.ib_srv < kMaxBindlessRawBufs) ? m.ib_srv : 0x3FFFu;
          ib_info.ib_offset = m.ib_offset;
          entry.cached_ib_info[g] = ib_info;
        }
        entry.cached_resolved_geoms = entry_resolved;
        entry.cached_fully_resolved = (entry_resolved == src_count);
        entry.cached_destroy_gen = locked_gen;
        entry.cached_create_gen = locked_cgen;
      }

      resolved_geoms += entry.cached_resolved_geoms;
      metas.insert(metas.end(), entry.cached_metas.begin(), entry.cached_metas.end());
      // Only the stream belongs to the BLAS. Resolve the draw's tint and maps per placement.
      for (uint32_t g = 0; g < src_count; ++g) {
        auto& meta = metas[geom_base + g];
        if (const auto va = entry.attribute_vas[g]) {
          ++linked;
          if (const auto* binding = prop_lookup.NativeMaterial(va, meta.attr_stride, instances[i].Transform))
            bind_material(meta, *binding);
        } else {
          bind_material(meta, entry.geoms[g].material);
        }
      }
      if (i >= retained_start) {
        // ER has no SBT records for a culled instance. Never interpret its dummy hit index as
        // material data, or feed it back into the live BLAS opacity cache.
        const auto& shadow = retained[i - retained_start];
        if (shadow && shadow->records.size() == src_count && ShadowResourcesLive(*shadow)) {
          ring.retained_alpha.insert(ring.retained_alpha.end(), shadow->records.begin(), shadow->records.end());
        } else {
          // A null snapshot denotes an explicitly opaque placement. Never promote stale records to solid.
          RtAlphaMeta am{};
          if (shadow) am.packed0 = RtAlphaMeta::kFlagUnresolved;
          ring.retained_alpha.insert(ring.retained_alpha.end(), src_count, am);
        }
        continue;
      }

      // Pad any intervening prop geometries so SBT indices stay 1:1 with metas[].
      if (ring.geom_sbt_base.size() < geom_base) {
        const size_t pad = geom_base - ring.geom_sbt_base.size();
        ring.geom_sbt_base.insert(ring.geom_sbt_base.end(), pad, 0xFFFFFFFFu);
        ring.geom_local_idx.insert(ring.geom_local_idx.end(), pad, 0u);
        ring.geom_blas_va.insert(ring.geom_blas_va.end(), pad, 0ull);
        ring.geom_ib_info.insert(ring.geom_ib_info.end(), pad, FrameGeomRing::GeomIbInfo{});
      }

      ring.geom_ib_info.insert(ring.geom_ib_info.end(), entry.cached_ib_info.begin(), entry.cached_ib_info.end());
      ring.geom_sbt_base.insert(ring.geom_sbt_base.end(), src_count, inst_sbt_base);
      ring.geom_blas_va.insert(ring.geom_blas_va.end(), src_count, blas_va);
      const size_t old_local = ring.geom_local_idx.size();
      ring.geom_local_idx.resize(old_local + src_count);
      for (uint32_t g = 0; g < src_count; ++g) {
        ring.geom_local_idx[old_local + g] = static_cast<uint16_t>(g);
      }
      continue;
    }

    const BlasGeomSrc* src_ptr = nullptr;
    uint32_t src_count = 0;
    uint64_t prop_uid = 0;
    if (!prop_lookup.Lookup(blas_va, &src_ptr, &src_count, &prop_uid) || src_ptr == nullptr || src_count == 0) continue;
    if (metas.size() + src_count > kMaxGpuGeoms) continue;
    ++resolved_insts;

    const size_t dst_start = metas.size();
    inst_bases[kInstHeaderUints + i] = static_cast<uint32_t>(dst_start);

    const bool single_prop = src_count == 1 && i >= props_start && i < retained_start;
    if (!prop_uid) {
      std::unique_lock buf_lock(buf_mutex_);
      EnsureBuffersSortedLocked();
      const uint64_t generation = buf_destroy_gen_.load(std::memory_order_acquire);
      for (uint32_t g = 0; g < src_count; ++g)
        metas.push_back(resolve_geom(src_ptr[g], generation, resolved_geoms, &xforms));
    } else {
      // Cache relative transforms per prop/chunk uid. Rebase only when appending to the frame.
      PropBlasCacheEntry& pe = prop_blas_cache_[prop_uid];
      pe.last_used_frame = frame;
      const bool prop_cache_hit = pe.destroy_gen == cur_destroy_gen && pe.metas.size() == src_count &&
                                  (pe.fully_resolved || pe.create_gen == cur_create_gen);
      if (!prop_cache_hit) {
        std::unique_lock buf_lock(buf_mutex_);
        EnsureBuffersSortedLocked();
        const uint64_t locked_gen = buf_destroy_gen_.load(std::memory_order_acquire);
        const uint64_t locked_cgen = buf_create_gen_.load(std::memory_order_acquire);
        pe.metas.resize(src_count);
        pe.xforms.clear();
        uint32_t pe_resolved = 0;
        for (uint32_t g = 0; g < src_count; ++g) {
          pe.metas[g] = resolve_geom(src_ptr[g], locked_gen, pe_resolved, &pe.xforms);
        }
        pe.resolved_geoms = pe_resolved;
        pe.fully_resolved = (pe_resolved == src_count);
        pe.destroy_gen = locked_gen;
        pe.create_gen = locked_cgen;
      }
      resolved_geoms += pe.resolved_geoms;
      if (pe.xforms.empty()) {
        metas.insert(metas.end(), pe.metas.begin(), pe.metas.end());
      } else {
        const uint32_t base_xf = static_cast<uint32_t>(xforms.size() / 12u);
        const uint32_t num_xf = static_cast<uint32_t>(pe.xforms.size() / 12u);
        const bool fits = (base_xf + num_xf < 0xFFFEu && base_xf + num_xf <= kMaxGpuXforms);
        if (fits) {
          xforms.insert(xforms.end(), pe.xforms.begin(), pe.xforms.end());
        }
        metas.resize(dst_start + src_count);
        for (uint32_t g = 0; g < src_count; ++g) {
          RtGeomMeta m = pe.metas[g];
          const uint32_t rel_xf = m.packed_flags >> 16u;
          if (rel_xf != 0xFFFFu) {
            const uint32_t abs_xf = fits ? (base_xf + rel_xf) : 0xFFFFu;
            m.packed_flags = (m.packed_flags & 0xFFFFu) | (abs_xf << 16u);
          }
          metas[dst_start + g] = m;
        }
      }
    }
    // Chunks can stream materials independently of geometry. Individual props
    // sharing one BLAS take their binding from the matching TLAS placement.
    for (uint32_t g = 0; g < src_count; ++g)
      bind_material(metas[dst_start + g], single_prop ? prop_materials[i - props_start] : src_ptr[g].material);
  }

  // Keep prop_blas_cache_ bounded across long open-world traversal sessions.
  if (prop_blas_cache_.size() > 4096u) {
    for (auto pit = prop_blas_cache_.begin(); pit != prop_blas_cache_.end();) {
      if (frame > pit->second.last_used_frame + 120ull)
        pit = prop_blas_cache_.erase(pit);
      else
        ++pit;
    }
  }

  const uint32_t geom_count = static_cast<uint32_t>(metas.size());
  const uint32_t xform_count = static_cast<uint32_t>(xforms.size() / 12u);
  inst_bases[0] = capped_insts;
  inst_bases[1] = geom_count;
  inst_bases[2] = xform_count;
  inst_bases[3] = static_cast<uint32_t>(frame);

  const uint32_t inst_uints = kInstHeaderUints + capped_insts;
  if (!EnsureRingBuffersLocked(ring, inst_uints, geom_count, xform_count, frame)) return false;

  std::memcpy(ring.inst_mapped, inst_bases.data(), static_cast<size_t>(inst_uints) * sizeof(uint32_t));
  uint32_t textured_geoms = 0, layered_geoms = 0, native_textured = 0;
  ring.layer_count = static_cast<uint32_t>(scratch_layers_.size());
  if (geom_count > 0) {
    // Cached BLAS records outlive streamed textures. Validate the full handle on each
    // publication, including cache hits. Only the frame scratch copy receives GPU slots.
    auto gpu_slot = [&](uint32_t handle) {
      const uint32_t slot = handle % kMaterialSlots;
      return handle && published_maps_[slot].load(std::memory_order_acquire) == handle
                 ? kMaxBindlessAlphaTexs + slot : 0u;
    };
    for (auto& layers : scratch_layers_) {
      bool complete = true;
      auto publish = [&](RtMapBinding& map) {
        if (!map.handle) return;
        map.handle = gpu_slot(map.handle);
        if (!map.handle) complete = false;
      };
      for (auto& map : layers.colors) publish(map);
      for (auto& map : layers.surfaces) publish(map);
      publish(layers.mask);
      publish(layers.detail);
      publish(layers.overlay);
      if (!complete) layers = {};
    }
    for (auto& meta : metas) {
      auto& mat = meta.material;
      if (!mat.color && !mat.surface && !mat.layer_index) continue;
      mat.color = mat.color ? gpu_slot(mat.color) : 0u;
      mat.surface = mat.surface ? gpu_slot(mat.surface) : 0u;
      if (mat.layer_index) {
        // Never show just the first layer while another map is streaming.
        const auto& layers = scratch_layers_[mat.layer_index - 1];
        if (!mat.surface || !(layers.mask.handle || layers.detail.handle || layers.overlay.handle)) mat = {};
      }
      if (mat.color && meta.vb_srv < kMaxBindlessRawBufs && meta.ib_srv != RtGeomMeta::kMissingIndexBuffer) {
        ++textured_geoms;
        if (meta.attr_stride) ++native_textured;
        if (mat.layer_index) ++layered_geoms;
      }
    }
    if (ring.layer_count)
      std::memcpy(ring.geom_mapped + ring.geom_cap, scratch_layers_.data(), ring.layer_count * sizeof(RtLayerSet));
    std::memcpy(ring.geom_mapped, metas.data(), static_cast<size_t>(geom_count) * sizeof(RtGeomMeta));
  }
  if (xform_count > 0) {
    std::memcpy(ring.xform_mapped, xforms.data(), static_cast<size_t>(xform_count) * 12u * sizeof(float));
  }
  last_native_streams.store(linked, std::memory_order_relaxed);
  last_native_textured.store(native_textured, std::memory_order_relaxed);
  last_textured_geoms.store(textured_geoms, std::memory_order_relaxed);
  last_layered_geoms.store(layered_geoms, std::memory_order_relaxed);
  ring.inst_count = capped_insts;
  ring.geom_count = geom_count;
  ring.xform_count = xform_count;
  ring.frame = frame;
  active_geom_slot_ = next_slot;
  has_geom_slot_ = true;

  tables_built.fetch_add(1, std::memory_order_relaxed);
  last_inst_count.store(count, std::memory_order_relaxed);
  last_resolved_insts.store(resolved_insts, std::memory_order_relaxed);
  last_geom_count.store(geom_count, std::memory_order_relaxed);
  last_resolved_geoms.store(resolved_geoms, std::memory_order_relaxed);
  last_xform_count.store(xform_count, std::memory_order_relaxed);
  return true;
}

bool RtHitScene::EmitGpuTableUpload(ID3D12GraphicsCommandList* cmd, uint64_t frame) {
  if (cmd == nullptr || frame == 0 || !ready_.load(std::memory_order_acquire)) return false;
  std::lock_guard gl(gpu_mutex_);
  if (!has_geom_slot_ || gpu_inst_buf_ == nullptr || gpu_geom_buf_ == nullptr || gpu_xform_buf_ == nullptr)
    return false;

  const FrameGeomRing* matched = nullptr;
  for (uint32_t i = 0; i < kUploadRingSlots; ++i) {
    const uint32_t idx = (active_geom_slot_ + kUploadRingSlots - i) % kUploadRingSlots;
    const FrameGeomRing& cand = geom_ring_[idx];
    if (cand.frame == frame && cand.inst_buf != nullptr && cand.inst_count > 0) {
      matched = &cand;
      break;
    }
  }
  if (matched == nullptr) return false;
  const FrameGeomRing& r = *matched;

  D3D12_RESOURCE_BARRIER to_dst[3];
  D3D12_RESOURCE_BARRIER to_srv[3];
  UINT n = 0;
  to_dst[n] = Transition(gpu_inst_buf_, kAllShaderResource, D3D12_RESOURCE_STATE_COPY_DEST);
  to_srv[n] = Transition(gpu_inst_buf_, D3D12_RESOURCE_STATE_COPY_DEST, kAllShaderResource);
  ++n;
  if (r.geom_count > 0 && r.geom_buf != nullptr) {
    to_dst[n] = Transition(gpu_geom_buf_, kAllShaderResource, D3D12_RESOURCE_STATE_COPY_DEST);
    to_srv[n] = Transition(gpu_geom_buf_, D3D12_RESOURCE_STATE_COPY_DEST, kAllShaderResource);
    ++n;
  }
  if (r.xform_count > 0 && r.xform_buf != nullptr) {
    to_dst[n] = Transition(gpu_xform_buf_, kAllShaderResource, D3D12_RESOURCE_STATE_COPY_DEST);
    to_srv[n] = Transition(gpu_xform_buf_, D3D12_RESOURCE_STATE_COPY_DEST, kAllShaderResource);
    ++n;
  }

  cmd->ResourceBarrier(n, to_dst);
  cmd->CopyBufferRegion(gpu_inst_buf_, 0, r.inst_buf, 0,
                        static_cast<uint64_t>(kInstHeaderUints + r.inst_count) * sizeof(uint32_t));
  if (r.geom_count > 0 && r.geom_buf != nullptr) {
    cmd->CopyBufferRegion(gpu_geom_buf_, 0, r.geom_buf, 0, static_cast<uint64_t>(r.geom_count) * sizeof(RtGeomMeta));
    if (r.layer_count)
      cmd->CopyBufferRegion(gpu_geom_buf_, kLayersOffset, r.geom_buf, r.geom_cap * sizeof(RtGeomMeta),
                            r.layer_count * sizeof(RtLayerSet));
  }
  if (r.xform_count > 0 && r.xform_buf != nullptr) {
    cmd->CopyBufferRegion(gpu_xform_buf_, 0, r.xform_buf, 0,
                          static_cast<uint64_t>(r.xform_count) * 12ull * sizeof(float));
  }
  cmd->ResourceBarrier(n, to_srv);

  last_gpu_upload_frame_ = frame;
  has_gpu_table_ = true;
  return true;
}

uint32_t RtHitScene::RegisterRawBufForTest(uint64_t va, uint64_t* out_byte_offset, uint64_t* out_res_size) {
  std::lock_guard gl(gpu_mutex_);
  std::unique_lock buf_lock(buf_mutex_);
  EnsureBuffersSortedLocked();
  uint64_t off = 0, sz = 0;
  const uint32_t slot = ResolveBufferSrvLocked(va, &off, &sz);
  if (out_byte_offset != nullptr) *out_byte_offset = off;
  if (out_res_size != nullptr) *out_res_size = sz;
  return slot;
}

bool RtHitScene::IsKnownOpaqueBlas(uint64_t blas_va) const {
  if (blas_va == 0 || !ready_.load(std::memory_order_acquire)) return false;
  std::shared_lock bl(blas_mutex_);
  return opaque_blas_.find(blas_va) != opaque_blas_.end();
}

uint32_t RtHitScene::StampKnownOpaqueFlags(D3D12_RAYTRACING_INSTANCE_DESC* instances, uint32_t count) {
  if (instances == nullptr || count == 0 || !ready_.load(std::memory_order_acquire)) {
    last_opaque_stamped.store(0, std::memory_order_relaxed);
    return 0;
  }
  uint32_t stamped = 0;
  {
    std::shared_lock bl(blas_mutex_);
    if (!opaque_blas_.empty()) {
      constexpr uint32_t kOpaqueOverrideMask =
          D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE | D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE;
      for (uint32_t i = 0; i < count; ++i) {
        auto& inst = instances[i];
        if ((inst.Flags & kOpaqueOverrideMask) != 0u) continue;
        if (inst.AccelerationStructure != 0ull &&
            opaque_blas_.find(inst.AccelerationStructure) != opaque_blas_.end()) {
          inst.Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
          ++stamped;
        }
      }
    }
  }
  last_opaque_stamped.store(stamped, std::memory_order_relaxed);
  return stamped;
}

void RtHitScene::SetOpaqueBlasForTest(uint64_t blas_va, bool opaque) {
  if (blas_va == 0) return;
  std::unique_lock bl(blas_mutex_);
  if (opaque) {
    opaque_blas_.insert(blas_va);
    opaque_blas_vas_.insert(blas_va);
  } else {
    opaque_blas_.erase(blas_va);
    opaque_blas_vas_.erase(blas_va);
  }
}

bool RtHitScene::TryGetView(uint64_t tlas_frame, RtHitSceneView* out) const {
  if (out == nullptr || tlas_frame == 0 || !ready_.load(std::memory_order_acquire)) return false;
  std::lock_guard gl(gpu_mutex_);
  if (!has_gpu_table_ || !palette_initialized_ || shared_heap_ == nullptr || albedo_palette_ == nullptr ||
      hit_lights_buf_ == nullptr || gpu_inst_buf_ == nullptr || gpu_geom_buf_ == nullptr || gpu_xform_buf_ == nullptr)
    return false;

  // Reject stale GPU tables (e.g., 1st frame right after toggling scene capture back ON before BuildAS_Top runs).
  // During steady state, BuildAS_Top(N) copies frame N's table into gpu_*_buf_ strictly before GXLightDeferredAO(N)
  // executes on the GPU, so even if CPU recording sees last_gpu_upload_frame_ == N-1, GPU execution reads exact N!
  if (last_gpu_upload_frame_ == 0 || tlas_frame > last_gpu_upload_frame_ + 2ull ||
      last_gpu_upload_frame_ > tlas_frame + 2ull)
    return false;

  out->valid = true;
  // Parallel CPU recording can record DefAO / LocalLights during the ~0.5-2 ms window after BuildAS_Top(N) advances
  // last_gpu_upload_frame_ to N and before DispatchRays(N) advances last_alpha_upload_frame_ to N, while GPU execution
  // strictly orders BuildAS_Top(N) -> DispatchRays(N) -> LocalLights/DefAO(N) (both consume DispatchRays' shadow_ao).
  out->alpha_ready = (gpu_alpha_buf_ != nullptr && last_alpha_upload_frame_ != 0 &&
                      last_alpha_upload_frame_ + 2ull >= last_gpu_upload_frame_ &&
                      last_gpu_upload_frame_ + 2ull >= last_alpha_upload_frame_);
  out->shared_heap = shared_heap_;
  const D3D12_GPU_DESCRIPTOR_HANDLE heap_gpu_start = shared_heap_->GetGPUDescriptorHandleForHeapStart();
  out->bindless_raw_gpu = heap_gpu_start;
  out->bindless_textures_gpu = {heap_gpu_start.ptr + static_cast<UINT64>(kMaxBindlessRawBufs) * srv_inc_};
  out->srv_inc = srv_inc_;
  out->inst_to_geom_buf = gpu_inst_buf_;
  out->inst_count = kInstHeaderUints + kMaxGpuInsts;
  out->geom_meta_buf = gpu_geom_buf_;
  out->geom_count = kMaxGpuGeoms;
  out->geom_xform_buf = gpu_xform_buf_;
  out->xform_count = kMaxGpuXforms;
  out->alpha_meta_buf = gpu_alpha_buf_;
  out->albedo_palette = albedo_palette_;
  out->hit_lights_buf = hit_lights_buf_;
  {
    std::lock_guard ll(light_mutex_);
    out->sun = sun_params_;
    out->hit_lights_count = active_hit_lights_;
  }
  return true;
}

std::string RtHitScene::Status() const {
  if (!ready_.load(std::memory_order_acquire)) return "idle";
  uint32_t sun_flags = 0;
  {
    std::lock_guard ll(light_mutex_);
    sun_flags = sun_params_.flags;
  }
  char buf[384];
  std::snprintf(buf, sizeof(buf),
                "ready (inst=%u/%u opq=%u, geom=%u/%u, native=%u/%u links=%u, textured=%u, layered=%u, maps=%u, alpha=%u/%utex unres=%u, xf=%u, sun=%u, lights=%u, cmp=%llu)",
                last_resolved_insts.load(std::memory_order_relaxed),
                last_inst_count.load(std::memory_order_relaxed),
                last_opaque_stamped.load(std::memory_order_relaxed),
                last_resolved_geoms.load(std::memory_order_relaxed),
                last_geom_count.load(std::memory_order_relaxed),
                last_native_textured.load(std::memory_order_relaxed),
                last_native_streams.load(std::memory_order_relaxed),
                native_links.load(std::memory_order_relaxed),
                last_textured_geoms.load(std::memory_order_relaxed),
                last_layered_geoms.load(std::memory_order_relaxed),
                material_map_count.load(std::memory_order_relaxed),
                alpha_geom_count.load(std::memory_order_relaxed),
                alpha_tex_count.load(std::memory_order_relaxed),
                unresolved_alpha_count.load(std::memory_order_relaxed),
                last_xform_count.load(std::memory_order_relaxed),
                sun_flags,
                last_light_count.load(std::memory_order_relaxed),
                static_cast<unsigned long long>(blas_copies.load(std::memory_order_relaxed)));
  return buf;
}

}  // namespace erdlss
