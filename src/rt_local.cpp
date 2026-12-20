// Native ER RT Local Light Shadows pass (SM 6.6) replacing Elden Ring's GXRend_TileBasedLighting and
// hero point/spot light draws (GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1) in-place.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_local.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "d3d12_util.hpp"
#include "kRtLocalHeroPs.h"
#include "kRtLocalPs.h"
#include "kRtLocalVs.h"
#include "rt_hit_scene.hpp"

namespace erdlss {
namespace {

constexpr uint32_t kRtLocalFlagHasErTiles = 1u << 0u;
constexpr uint32_t kRtLocalFlagTraceEnabled = 1u << 1u;
constexpr uint32_t kRtLocalFlagTransmittance = 1u << 2u;
constexpr uint32_t kErPointStride = 208u;
constexpr uint32_t kErSpotStride = 192u;

struct alignas(16) RtLocalCbData {
  float inv_proj[16];
  float cam_mat[16];
  uint32_t tile_params[4];   // tileSize, tilesX, maxTiles, maxIndices
  uint32_t light_counts[4];  // maxPoints, maxSpots, 0 (pad), flags
  uint32_t trace_params[4];  // maxInstCount, maxGeomCount, debugMode, shadowRaysPerPx
  uint32_t frame_params[4];  // frameIndex, asuint(preExposure), 0 (pad), asuint(erCulledRayBias)
};
static_assert(sizeof(RtLocalCbData) <= 512u, "RtLocalCbData must fit in 512-byte CB ring slot");

struct alignas(16) RtLocalHeroCbData {
  float inv_proj[16];
  float cam_mat[16];
  float hero_pos_and_inv_r2[4];
  float hero_diff_and_inv_a[4];
  float hero_spec_and_spot[4];
  float hero_view_to_light[16];
  uint32_t trace_params[4];  // maxInstCount, maxGeomCount, debugMode, flags
  uint32_t frame_params[4];  // frameIndex, asuint(preExposure), 0 (pad), asuint(erCulledRayBias)
};
static_assert(sizeof(RtLocalHeroCbData) <= 512u, "RtLocalHeroCbData must fit in 512-byte CB ring slot");

}  // namespace

bool RtLocal::Init(ID3D12Device* device) {
  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    if (ready_.load(std::memory_order_relaxed)) return true;
    if (device == nullptr) return false;
    device_ = device;

    // Root signature (uses RtHitScene shared_heap):
    //   0: Root CBV b0 (RtLocalCB / RtLocalHeroCB)
    //   1: SRV table t0..t13 (14 SRVs: t0..t5 hit_geometry, t6..t9 G-bufs, t10..t13 ER tiles)
    //   2: UAV table u0 (optional fullscreen debug texture)
    //   3: Bindless raw buffer table t0[] space1 (kMaxBindlessRawBufs)
    //   4: Bindless alpha texture table t0[] space2 (kMaxBindlessAlphaTexs)
    //   Static sampler s0: wrap linear (alpha cutouts)
    D3D12_DESCRIPTOR_RANGE1 srv_tbl = {};
    srv_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srv_tbl.NumDescriptors = 14;
    srv_tbl.BaseShaderRegister = 0;
    srv_tbl.RegisterSpace = 0;
    srv_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

    D3D12_DESCRIPTOR_RANGE1 uav_tbl = {};
    uav_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav_tbl.NumDescriptors = 1;
    uav_tbl.BaseShaderRegister = 0;
    uav_tbl.RegisterSpace = 0;
    uav_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

    D3D12_DESCRIPTOR_RANGE1 raw_tbl = {};
    raw_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    raw_tbl.NumDescriptors = RtHitScene::kMaxBindlessRawBufs;
    raw_tbl.BaseShaderRegister = 0;
    raw_tbl.RegisterSpace = 1;
    raw_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

    D3D12_DESCRIPTOR_RANGE1 alpha_tbl = {};
    alpha_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    alpha_tbl.NumDescriptors = RtHitScene::kMaxBindlessAlphaTexs;
    alpha_tbl.BaseShaderRegister = 0;
    alpha_tbl.RegisterSpace = 2;
    alpha_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

    D3D12_ROOT_PARAMETER1 params[5] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = {1, &srv_tbl};
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable = {1, &uav_tbl};
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[3].DescriptorTable = {1, &raw_tbl};
    params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[4].DescriptorTable = {1, &alpha_tbl};
    params[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    const D3D12_STATIC_SAMPLER_DESC sampler =
        MakeStaticSampler(0, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_SHADER_VISIBILITY_PIXEL);

    const D3D12_ROOT_SIGNATURE_DESC1 rsd = {5, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    root_sig_ = CreateRootSignature11(device_, rsd);
    if (root_sig_ == nullptr) {
      init_error_ = "failed to create RtLocal root signature";
      ShutdownLocked(&to_release);
    }

    if (root_sig_ != nullptr) {
      cb_ring_ = CreateBuffer(device_, static_cast<UINT64>(kRingSlots) * kCbStride, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ);
      if (cb_ring_ == nullptr || FAILED(cb_ring_->Map(0, nullptr, reinterpret_cast<void**>(&cb_mapped_)))) {
        init_error_ = "failed to allocate RtLocal CB ring";
        ShutdownLocked(&to_release);
      }
    }

    if (cb_ring_ != nullptr) {
      if (GetOrCreatePsoLocked(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, false) == nullptr ||
          GetOrCreatePsoLocked(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, true) == nullptr) {
        init_error_ = "failed to prebuild default RtLocal PSOs";
        ShutdownLocked(&to_release);
      } else {
        ready_.store(true, std::memory_order_release);
        ok = true;
      }
    }
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
  return ok;
}

void RtLocal::ShutdownLocked(std::vector<IUnknown*>* to_release) {
  ready_.store(false, std::memory_order_release);
  auto detach = [&](auto*& p) {
    if (p != nullptr) {
      to_release->push_back(p);
      p = nullptr;
    }
  };
  for (PsoEntry& e : psos_) detach(e.pso);
  psos_.clear();
  if (cb_ring_ != nullptr && cb_mapped_ != nullptr) {
    cb_ring_->Unmap(0, nullptr);
    cb_mapped_ = nullptr;
  }
  detach(cb_ring_);
  detach(root_sig_);
  detach(debug_tex_);
  retired_.DrainInto(to_release);
  debug_w_ = 0;
  debug_h_ = 0;
  debug_frame_ = 0;
  device_ = nullptr;
  ring_cursor_ = 0;
}

void RtLocal::Shutdown() {
  std::vector<IUnknown*> to_release;
  {
    std::lock_guard lock(mutex_);
    ShutdownLocked(&to_release);
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
}

ID3D12PipelineState* RtLocal::GetOrCreatePsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool hero) {
  for (const PsoEntry& e : psos_) {
    if (e.rt0_fmt == rt0_fmt && e.rt1_fmt == rt1_fmt && e.hero == hero) return e.pso;
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
  pd.pRootSignature = root_sig_;
  pd.VS = {kRtLocalVs, sizeof(kRtLocalVs)};
  if (hero) {
    pd.PS = {kRtLocalHeroPs, sizeof(kRtLocalHeroPs)};
  } else {
    pd.PS = {kRtLocalPs, sizeof(kRtLocalPs)};
  }
  pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pd.RasterizerState.DepthClipEnable = FALSE;
  pd.BlendState.IndependentBlendEnable = FALSE;
  for (int i = 0; i < 2; ++i) {
    auto& rt = pd.BlendState.RenderTarget[i];
    rt.BlendEnable = TRUE;
    rt.SrcBlend = D3D12_BLEND_ONE;
    rt.DestBlend = D3D12_BLEND_ONE;
    rt.BlendOp = D3D12_BLEND_OP_ADD;
    rt.SrcBlendAlpha = D3D12_BLEND_ZERO;
    rt.DestBlendAlpha = D3D12_BLEND_ONE;
    rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  }
  pd.SampleMask = UINT_MAX;
  pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pd.NumRenderTargets = 2;
  pd.RTVFormats[0] = rt0_fmt;
  pd.RTVFormats[1] = rt1_fmt;
  pd.SampleDesc.Count = 1;

  ID3D12PipelineState* pso = nullptr;
  if (FAILED(device_->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))) || pso == nullptr) return nullptr;
  psos_.push_back({rt0_fmt, rt1_fmt, hero, pso});
  return pso;
}

bool RtLocal::EnsureDebugTexLocked(uint32_t width, uint32_t height, uint64_t frame) {
  if (debug_tex_ != nullptr && debug_w_ == width && debug_h_ == height) return true;
  if (debug_tex_ != nullptr) {
    retired_.Push(frame, debug_tex_);
    debug_tex_ = nullptr;
    debug_w_ = 0;
    debug_h_ = 0;
  }
  debug_tex_ = CreateTex2D(device_, width, height, DXGI_FORMAT_R8G8B8A8_UNORM,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                           L"EldenRingDLSS RtLocal Debug");
  if (debug_tex_ == nullptr) return false;
  debug_w_ = width;
  debug_h_ = height;
  return true;
}

void RtLocal::DispatchPassLocked(ID3D12GraphicsCommandList* cmd, ID3D12PipelineState* pso, const RtHitSceneView& hs,
                                 D3D12_CPU_DESCRIPTOR_HANDLE pass_cpu, D3D12_GPU_DESCRIPTOR_HANDLE pass_gpu,
                                 const PassBindings& b) {
  const uint32_t inc = hs.srv_inc;
  auto cpu_at = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    return {pass_cpu.ptr + static_cast<SIZE_T>(i) * inc};
  };
  auto gpu_at = [&](uint32_t i) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    return {pass_gpu.ptr + static_cast<UINT64>(i) * inc};
  };

  WriteTlasSrv(device_, b.tlas_va, cpu_at(0));

  // t1..t5: rt_hit_geometry bindings (t1 inst_to_geom and t5 alpha_meta for alpha-cutout traversal).
  WriteStructBufSrv(device_, hs.inst_to_geom_buf, (std::max)(hs.inst_count, 1u), sizeof(uint32_t), cpu_at(1));
  WriteStructBufSrv(device_, nullptr, 1u, sizeof(RtGeomMeta), cpu_at(2));
  WriteStructBufSrv(device_, nullptr, 1u, 16u, cpu_at(3));
  WriteNullSrv(device_, cpu_at(4), DXGI_FORMAT_R8G8B8A8_UNORM);
  WriteStructBufSrv(device_, hs.alpha_meta_buf, (std::max)(hs.geom_count, 1u), sizeof(RtAlphaMeta), cpu_at(5));

  // t6..t9: G-buffer SRVs
  WriteTex2DSrv(device_, b.gbuf0, ColorSrvFormat(b.gbuf0->GetDesc().Format), cpu_at(6));
  WriteTex2DSrv(device_, b.depth, DepthSrvFormat(b.depth->GetDesc().Format), cpu_at(7));
  WriteTex2DSrv(device_, b.gbuf1, ColorSrvFormat(b.gbuf1->GetDesc().Format), cpu_at(8));
  WriteTex2DSrv(device_, b.gbuf2, SrgbColorSrvFormat(b.gbuf2->GetDesc().Format), cpu_at(9));

  // t10..t13: ER native tiled local lights (t59..t62)
  WriteStructBufSrv(device_, b.light_indices, (std::max)(b.idx_elems, 1u), 4u, cpu_at(10));
  WriteStructBufSrv(device_, b.light_lookup, (std::max)(b.lk_elems, 1u), 12u, cpu_at(11));
  WriteStructBufSrv(device_, b.er_points, (std::max)(b.pt_elems, 1u), kErPointStride, cpu_at(12));
  WriteStructBufSrv(device_, b.er_spots, (std::max)(b.sp_elems, 1u), kErSpotStride, cpu_at(13));

  // u0: optional fullscreen debug texture.
  if (b.debug_mode != 0u && debug_tex_ != nullptr) {
    WriteTex2DUav(device_, debug_tex_, DXGI_FORMAT_R8G8B8A8_UNORM, cpu_at(14));
    const D3D12_RESOURCE_BARRIER to_uav =
        Transition(debug_tex_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->ResourceBarrier(1, &to_uav);
  } else {
    WriteTex2DUav(device_, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, cpu_at(14));
  }

  const D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {b.diff_rtv, b.spec_rtv};
  const D3D12_RECT sc = {
      static_cast<LONG>(std::floor(b.viewport.TopLeftX)),
      static_cast<LONG>(std::floor(b.viewport.TopLeftY)),
      static_cast<LONG>(std::ceil(b.viewport.TopLeftX + b.viewport.Width)),
      static_cast<LONG>(std::ceil(b.viewport.TopLeftY + b.viewport.Height)),
  };

  ID3D12DescriptorHeap* heaps[1] = {hs.shared_heap};
  cmd->SetDescriptorHeaps(1, heaps);
  cmd->SetGraphicsRootSignature(root_sig_);
  cmd->SetPipelineState(pso);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);
  cmd->RSSetViewports(1, &b.viewport);
  cmd->RSSetScissorRects(1, &sc);
  cmd->SetGraphicsRootConstantBufferView(0, b.cb0_va);
  cmd->SetGraphicsRootDescriptorTable(1, gpu_at(0));
  cmd->SetGraphicsRootDescriptorTable(2, gpu_at(14));
  cmd->SetGraphicsRootDescriptorTable(3, hs.bindless_raw_gpu);
  cmd->SetGraphicsRootDescriptorTable(4, hs.bindless_textures_gpu);

  cmd->DrawInstanced(3, 1, 0, 0);

  if (b.debug_mode != 0u && debug_tex_ != nullptr) {
    const D3D12_RESOURCE_BARRIER to_srv =
        Transition(debug_tex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    cmd->ResourceBarrier(1, &to_srv);
    debug_frame_ = b.frame;
  }
}

bool RtLocal::Run(ID3D12GraphicsCommandList* cmd, const RtLocalInputs& in) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr) return false;
  if (in.gbuf0 == nullptr || in.depth == nullptr || in.gbuf1 == nullptr || in.gbuf2 == nullptr) return false;
  if (in.diff_rtv.ptr == 0 || in.spec_rtv.ptr == 0 || in.viewport.Width < 1.0f || in.viewport.Height < 1.0f)
    return false;
  if (in.tlas_va == 0 || in.hit_scene == nullptr || !in.hit_scene->ready()) return false;

  RtHitSceneView hs;
  const uint64_t hs_frame = in.tlas_frame != 0 ? in.tlas_frame : in.frame;
  if (!in.hit_scene->TryGetView(hs_frame, &hs) || !hs.valid || hs.shared_heap == nullptr ||
      hs.inst_to_geom_buf == nullptr || hs.alpha_meta_buf == nullptr) {
    return false;
  }

  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    retired_.CollectInto(in.frame, kRetireFrames, &to_release);

    D3D12_CPU_DESCRIPTOR_HANDLE pass_cpu = {};
    D3D12_GPU_DESCRIPTOR_HANDLE pass_gpu = {};
    if (in.hit_scene->AllocPassDescriptors(kPassDescs, &pass_cpu, &pass_gpu)) {
      ID3D12PipelineState* pso = GetOrCreatePsoLocked(in.rt0_format, in.rt1_format, false);
      if (pso != nullptr) {
        const uint32_t slot = ring_cursor_++ % kRingSlots;
        const uint32_t active_w =
            in.active_width > 0 ? in.active_width : static_cast<uint32_t>(std::lround(in.viewport.Width));
        const uint32_t active_h =
            in.active_height > 0 ? in.active_height : static_cast<uint32_t>(std::lround(in.viewport.Height));
        const uint32_t debug_mode = ((in.debug_mode >= 1 && in.debug_mode <= 3) &&
                                     EnsureDebugTexLocked(active_w, active_h, in.frame))
                                        ? static_cast<uint32_t>(in.debug_mode)
                                        : 0u;

        const bool has_er_tiles = in.light_indices != nullptr && in.light_lookup != nullptr &&
                                  in.er_points != nullptr && in.er_spots != nullptr && in.tile_size > 0u &&
                                  in.tiles_x > 0u && in.tile_count > 0u;
        const uint32_t idx_elems =
            has_er_tiles ? static_cast<uint32_t>(in.light_indices->GetDesc().Width / 4ull) : 0u;
        const uint32_t lk_elems =
            has_er_tiles ? static_cast<uint32_t>(in.light_lookup->GetDesc().Width / 12ull) : 0u;
        const uint32_t pt_elems =
            has_er_tiles ? static_cast<uint32_t>(in.er_points->GetDesc().Width / kErPointStride) : 0u;
        const uint32_t sp_elems =
            has_er_tiles ? static_cast<uint32_t>(in.er_spots->GetDesc().Width / kErSpotStride) : 0u;
        const uint32_t eff_tiles = has_er_tiles ? (std::min)(in.tile_count, lk_elems) : 0u;

        const uint32_t rays_per_px = std::clamp(in.shadow_rays_per_px, 1u, 2u);
        const float pre_exp = (std::isfinite(in.pre_exposure) && in.pre_exposure > 1e-4f) ? in.pre_exposure : 1.0f;
        const float culled_bias = (std::isfinite(in.er_sun_ray_bias) && in.er_sun_ray_bias > 0.0f)
                                      ? std::clamp(in.er_sun_ray_bias, 0.0001f, 0.10f)
                                      : 0.007f;

        uint32_t flags = 0u;
        if (has_er_tiles && eff_tiles > 0u && idx_elems > 0u) flags |= kRtLocalFlagHasErTiles;
        if (in.trace_shadows) flags |= kRtLocalFlagTraceEnabled;
        if (in.enable_transmittance) flags |= kRtLocalFlagTransmittance;

        RtLocalCbData cb = {};
        std::memcpy(cb.inv_proj, in.inv_proj, sizeof(cb.inv_proj));
        std::memcpy(cb.cam_mat, in.cam_mat, sizeof(cb.cam_mat));
        cb.tile_params[0] = in.tile_size;
        cb.tile_params[1] = in.tiles_x;
        cb.tile_params[2] = eff_tiles;
        cb.tile_params[3] = idx_elems;
        cb.light_counts[0] = pt_elems;
        cb.light_counts[1] = sp_elems;
        cb.light_counts[2] = 0u;
        cb.light_counts[3] = flags;
        cb.trace_params[0] = hs.inst_count;
        cb.trace_params[1] = hs.alpha_ready ? hs.geom_count : 0u;
        cb.trace_params[2] = debug_mode;
        cb.trace_params[3] = rays_per_px;
        cb.frame_params[0] = static_cast<uint32_t>(in.frame & 0xFFFFFFFFull);
        std::memcpy(&cb.frame_params[1], &pre_exp, sizeof(uint32_t));
        cb.frame_params[2] = 0u;
        std::memcpy(&cb.frame_params[3], &culled_bias, sizeof(uint32_t));

        std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));
        PassBindings pb = {};
        pb.tlas_va = in.tlas_va;
        pb.cb0_va = cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride;
        pb.gbuf0 = in.gbuf0;
        pb.depth = in.depth;
        pb.gbuf1 = in.gbuf1;
        pb.gbuf2 = in.gbuf2;
        if (has_er_tiles) {
          pb.light_indices = in.light_indices;
          pb.light_lookup = in.light_lookup;
          pb.er_points = in.er_points;
          pb.er_spots = in.er_spots;
          pb.idx_elems = idx_elems;
          pb.lk_elems = lk_elems;
          pb.pt_elems = pt_elems;
          pb.sp_elems = sp_elems;
        }
        pb.diff_rtv = in.diff_rtv;
        pb.spec_rtv = in.spec_rtv;
        pb.viewport = in.viewport;
        pb.debug_mode = debug_mode;
        pb.frame = in.frame;
        DispatchPassLocked(cmd, pso, hs, pass_cpu, pass_gpu, pb);

        last_shadow_rays.store(rays_per_px, std::memory_order_relaxed);
        runs.fetch_add(1, std::memory_order_relaxed);
        ok = true;
      }
    }
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
  return ok;
}

bool RtLocal::RunHero(ID3D12GraphicsCommandList* cmd, const RtLocalHeroInputs& in) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr) return false;
  if (in.gbuf0 == nullptr || in.depth == nullptr || in.gbuf1 == nullptr || in.gbuf2 == nullptr) return false;
  if (in.diff_rtv.ptr == 0 || in.spec_rtv.ptr == 0 || in.viewport.Width < 1.0f || in.viewport.Height < 1.0f)
    return false;
  if (in.tlas_va == 0 || in.hit_scene == nullptr || !in.hit_scene->ready()) return false;
  if (!(in.inv_r2 > 1e-8f)) return false;

  RtHitSceneView hs;
  const uint64_t hs_frame = in.tlas_frame != 0 ? in.tlas_frame : in.frame;
  if (!in.hit_scene->TryGetView(hs_frame, &hs) || !hs.valid || hs.shared_heap == nullptr ||
      hs.inst_to_geom_buf == nullptr || hs.alpha_meta_buf == nullptr) {
    return false;
  }

  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    retired_.CollectInto(in.frame, kRetireFrames, &to_release);

    D3D12_CPU_DESCRIPTOR_HANDLE pass_cpu = {};
    D3D12_GPU_DESCRIPTOR_HANDLE pass_gpu = {};
    if (in.hit_scene->AllocPassDescriptors(kPassDescs, &pass_cpu, &pass_gpu)) {
      ID3D12PipelineState* pso = GetOrCreatePsoLocked(in.rt0_format, in.rt1_format, true);
      if (pso != nullptr) {
        const uint32_t slot = ring_cursor_++ % kRingSlots;
        const uint32_t active_w =
            in.active_width > 0 ? in.active_width : static_cast<uint32_t>(std::lround(in.viewport.Width));
        const uint32_t active_h =
            in.active_height > 0 ? in.active_height : static_cast<uint32_t>(std::lround(in.viewport.Height));
        const uint32_t debug_mode = ((in.debug_mode >= 1 && in.debug_mode <= 2) &&
                                     EnsureDebugTexLocked(active_w, active_h, in.frame))
                                        ? static_cast<uint32_t>(in.debug_mode)
                                        : 0u;

        const float pre_exp = (std::isfinite(in.pre_exposure) && in.pre_exposure > 1e-4f) ? in.pre_exposure : 1.0f;
        const float culled_bias = (std::isfinite(in.er_sun_ray_bias) && in.er_sun_ray_bias > 0.0f)
                                      ? std::clamp(in.er_sun_ray_bias, 0.0001f, 0.10f)
                                      : 0.007f;

        uint32_t flags = 0u;
        if (in.trace_shadows) flags |= kRtLocalFlagTraceEnabled;
        if (in.enable_transmittance) flags |= kRtLocalFlagTransmittance;

        const uint32_t is_spot_u = in.is_spot ? 1u : 0u;
        RtLocalHeroCbData cb = {};
        std::memcpy(cb.inv_proj, in.inv_proj, sizeof(cb.inv_proj));
        std::memcpy(cb.cam_mat, in.cam_mat, sizeof(cb.cam_mat));
        cb.hero_pos_and_inv_r2[0] = in.pos_world[0];
        cb.hero_pos_and_inv_r2[1] = in.pos_world[1];
        cb.hero_pos_and_inv_r2[2] = in.pos_world[2];
        cb.hero_pos_and_inv_r2[3] = in.inv_r2;
        cb.hero_diff_and_inv_a[0] = (std::max)(in.diff_color[0], 0.0f);
        cb.hero_diff_and_inv_a[1] = (std::max)(in.diff_color[1], 0.0f);
        cb.hero_diff_and_inv_a[2] = (std::max)(in.diff_color[2], 0.0f);
        cb.hero_diff_and_inv_a[3] = std::clamp(in.inv_a, 1e-4f, 100.0f);
        cb.hero_spec_and_spot[0] = (std::max)(in.spec_color[0], 0.0f);
        cb.hero_spec_and_spot[1] = (std::max)(in.spec_color[1], 0.0f);
        cb.hero_spec_and_spot[2] = (std::max)(in.spec_color[2], 0.0f);
        std::memcpy(&cb.hero_spec_and_spot[3], &is_spot_u, sizeof(uint32_t));
        if (in.is_spot) {
          std::memcpy(cb.hero_view_to_light, in.view_to_light, sizeof(cb.hero_view_to_light));
        }
        cb.trace_params[0] = hs.inst_count;
        cb.trace_params[1] = hs.alpha_ready ? hs.geom_count : 0u;
        cb.trace_params[2] = debug_mode;
        cb.trace_params[3] = flags;
        cb.frame_params[0] = static_cast<uint32_t>(in.frame & 0xFFFFFFFFull);
        std::memcpy(&cb.frame_params[1], &pre_exp, sizeof(uint32_t));
        cb.frame_params[2] = 0u;
        std::memcpy(&cb.frame_params[3], &culled_bias, sizeof(uint32_t));

        std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));
        PassBindings pb = {};
        pb.tlas_va = in.tlas_va;
        pb.cb0_va = cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride;
        pb.gbuf0 = in.gbuf0;
        pb.depth = in.depth;
        pb.gbuf1 = in.gbuf1;
        pb.gbuf2 = in.gbuf2;
        pb.diff_rtv = in.diff_rtv;
        pb.spec_rtv = in.spec_rtv;
        pb.viewport = in.viewport;
        pb.debug_mode = debug_mode;
        pb.frame = in.frame;
        DispatchPassLocked(cmd, pso, hs, pass_cpu, pass_gpu, pb);

        hero_runs.fetch_add(1, std::memory_order_relaxed);
        ok = true;
      }
    }
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
  return ok;
}

bool RtLocal::TryGetDebugOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                                uint32_t* out_h) const {
  if (out_res == nullptr || out_fmt == nullptr || out_w == nullptr || out_h == nullptr) return false;
  std::lock_guard lock(mutex_);
  if (debug_tex_ == nullptr || debug_w_ == 0 || debug_h_ == 0) return false;
  if (frame > debug_frame_ + 2ull) return false;
  *out_res = debug_tex_;
  *out_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
  *out_w = debug_w_;
  *out_h = debug_h_;
  return true;
}

std::string RtLocal::Status() const {
  if (!ready_.load(std::memory_order_acquire)) {
    std::lock_guard lock(mutex_);
    return init_error_.empty() ? "not initialized" : ("error: " + init_error_);
  }
  char buf[160];
  std::snprintf(buf, sizeof(buf), "ready (%u ray/px, runs=%llu, hero=%llu)",
                last_shadow_rays.load(std::memory_order_relaxed),
                static_cast<unsigned long long>(runs.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(hero_runs.load(std::memory_order_relaxed)));
  return buf;
}

}  // namespace erdlss
