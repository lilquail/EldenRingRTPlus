// Vanilla+ Full-Res RTAO & RT GGX Reflections Backend (RtIndirect, SM 6.6 + float16_t).
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_indirect.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "kRtIndirectAoBlitPs.h"
#include "kRtIndirectAoTraceCs.h"
#include "kRtIndirectCapCompCs.h"
#include "kRtIndirectCapDepthCs.h"
#include "kRtIndirectGiBlitPs.h"
#include "kRtIndirectGiBlitVs.h"
#include "kRtIndirectReflArgsCs.h"
#include "kRtIndirectReflShadeCs.h"
#include "kRtIndirectReflTraceCs.h"
#include "rt_envmap.hpp"
#include "rt_hit_scene.hpp"
#include "rt_timer.hpp"

namespace erdlss {
namespace {

constexpr uint32_t kTraceFlagAlpha = 1u << 0u;
constexpr uint32_t kTraceFlagHasEnv = 1u << 1u;
constexpr uint32_t kTraceFlagHasHist = 1u << 2u;
constexpr uint32_t kTraceFlagDropFill = 1u << 3u;
constexpr uint32_t kTraceFlagDebugSource = 1u << 4u;
constexpr uint32_t kTraceFlagPerfectMirror = 1u << 5u;

struct alignas(16) CapCompCbData {
  uint32_t dims_and_flags[4];
  float exp_and_pad[4];
};

struct alignas(16) CapDepthCbData {
  uint32_t dims[4];
};

struct alignas(16) TraceCbData {
  float inv_proj[16];
  float cam_mat[16];
  float prev_view_proj[16];
  float prev_cam_and_max_d[4];
  float origin_and_def_alb[4];
  float origin_delta_and_pad[4];
  float prev_depth_and_uv[4];
  float sun_dir0_and_flags[4];
  float sun_col0_and_pad[4];
  float sun_dir1_and_pad[4];
  float sun_col1_and_pad[4];
  float shadow_col_and_pad[4];
  float ao_params[4];
  float refl_params[4];
  uint32_t dims_and_frame[4];
  uint32_t scene_counts[4];
  uint32_t prev_dims_and_surf[4];
};
static_assert(sizeof(TraceCbData) <= 512u);

struct alignas(16) BlitCbData {
  float params[4];
};

// Inverts 4x4 inv_proj in float64 to recover exact projection matrix P, camera-relative VP = P * R_view,
// depth_scale = P[2][2], depth_bias = P[2][3], and row-major transpose(R_cam * inv_proj) for RtSurfaceCache.
bool DeriveCameraMatrices(const float inv_proj[16], const float view_mat[12], const float cam_mat[16],
                          float out_vp[16], float out_surf_ivp[16], float* out_depth_scale, float* out_depth_bias) {
  double p[4][4];
  if (!InvertProj4x4(inv_proj, p)) return false;
  if (out_depth_scale != nullptr) *out_depth_scale = static_cast<float>(p[2][2]);
  if (out_depth_bias != nullptr) *out_depth_bias = static_cast<float>(p[2][3]);
  MulProjViewRel(p, view_mat, out_vp);

  double A[4][4];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      A[r][c] = static_cast<double>(cam_mat[r * 4 + 0]) * inv_proj[0 * 4 + c] +
                static_cast<double>(cam_mat[r * 4 + 1]) * inv_proj[1 * 4 + c] +
                static_cast<double>(cam_mat[r * 4 + 2]) * inv_proj[2 * 4 + c];
    }
  }
  for (int c = 0; c < 4; ++c) A[3][c] = static_cast<double>(inv_proj[3 * 4 + c]);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out_surf_ivp[r * 4 + c] = static_cast<float>(A[c][r]);
    }
  }
  return true;
}

}  // namespace

bool RtIndirect::Init(ID3D12Device* device) {
  std::vector<IUnknown*> to_release;
  bool ok = false;
  bool need_sub_shutdown = false;
  {
    std::lock_guard lock(mutex_);
    if (ready_.load(std::memory_order_relaxed)) return true;
    if (device == nullptr) return false;
    device_ = device;
    srv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    auto fail = [&](const std::string& err) {
      init_error_ = err;
      ShutdownLocked(&to_release);
      need_sub_shutdown = true;
    };

    std::string sm_reason;
    if (!CheckSm66ComputeSupport(device_, &sm_reason)) {
      fail("SM 6.6 unsupported: " + sm_reason);
    } else if (!surf_.Init(device_)) {
      fail("RtSurfaceCache::Init failed");
    } else {
      // 1. Capture root signature (b0 CBV + t0..t1 SRV table + u0 UAV table).
      {
        D3D12_DESCRIPTOR_RANGE1 r_srv = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 r_uav = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_ROOT_PARAMETER1 params[3] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &r_srv};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &r_uav};
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        cap_rs_ = CreateRootSignature11(device_, {3, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
      }

      // 2. Unified Trace & Shade root signature (AO, Refl Trace, Refl Shade):
      //    [0] CBV b0
      //    [1] SRV t0 (TLAS)
      //    [2] SRV table t1..t15 (15 descriptors)
      //    [3] UAV table u0..u3 (4 descriptors: outIndirect, specHitDist, missQueue, missMeta)
      //    [4] SRV table t0[], space1 (unbounded bindless raw buffers)
      //    [5] SRV table t0[], space2 (unbounded bindless cutout + material textures)
      //    [6] SRV t17, space0 (terrain layer sets)
      {
        D3D12_DESCRIPTOR_RANGE1 r_srv = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 15, 1, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 r_uav = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, 0, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 r_s1 = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1,
                                        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE |
                                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                                        0};
        D3D12_DESCRIPTOR_RANGE1 r_s2 = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2,
                                        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE |
                                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                                        0};
        D3D12_ROOT_PARAMETER1 params[7] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_NONE};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &r_srv};
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable = {1, &r_uav};
        params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[4].DescriptorTable = {1, &r_s1};
        params[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[5].DescriptorTable = {1, &r_s2};
        params[5].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[6].Descriptor = {17, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        params[6].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        const D3D12_STATIC_SAMPLER_DESC samps[2] = {
            MakeStaticSampler(0, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_SHADER_VISIBILITY_ALL),
            MakeStaticSampler(1, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_SHADER_VISIBILITY_ALL),
        };
        trace_rs_ = CreateRootSignature11(device_, {7, params, 2, samps, D3D12_ROOT_SIGNATURE_FLAG_NONE});
      }

      // 3. Blit root signature (b0 CBV + t0..t2 SRV table).
      {
        D3D12_DESCRIPTOR_RANGE1 r_srv = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_ROOT_PARAMETER1 params[2] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &r_srv};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        blit_rs_ = CreateRootSignature11(device_, {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
      }

      // 4. Indirect dispatch-args builder root signature (b0 CBV + u0..u1 UAV table) & Dispatch CommandSignature.
      {
        D3D12_DESCRIPTOR_RANGE1 r_uav = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0,
                                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
        D3D12_ROOT_PARAMETER1 params[2] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &r_uav};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        args_rs_ = CreateRootSignature11(device_, {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});

        D3D12_INDIRECT_ARGUMENT_DESC arg = {};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC csd = {};
        csd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        csd.NumArgumentDescs = 1;
        csd.pArgumentDescs = &arg;
        if (FAILED(device_->CreateCommandSignature(&csd, nullptr, IID_PPV_ARGS(&dispatch_cmd_sig_)))) {
          dispatch_cmd_sig_ = nullptr;
        }
      }

      cap_comp_pso_ = cap_rs_ ? CreateComputePso(device_, cap_rs_, kRtIndirectCapCompCs, sizeof(kRtIndirectCapCompCs)) : nullptr;
      cap_depth_pso_ = cap_rs_ ? CreateComputePso(device_, cap_rs_, kRtIndirectCapDepthCs, sizeof(kRtIndirectCapDepthCs)) : nullptr;
      ao_trace_pso_ = trace_rs_ ? CreateComputePso(device_, trace_rs_, kRtIndirectAoTraceCs, sizeof(kRtIndirectAoTraceCs)) : nullptr;
      refl_trace_pso_ = trace_rs_ ? CreateComputePso(device_, trace_rs_, kRtIndirectReflTraceCs, sizeof(kRtIndirectReflTraceCs)) : nullptr;
      refl_shade_pso_ = trace_rs_ ? CreateComputePso(device_, trace_rs_, kRtIndirectReflShadeCs, sizeof(kRtIndirectReflShadeCs)) : nullptr;
      refl_args_pso_ = args_rs_ ? CreateComputePso(device_, args_rs_, kRtIndirectReflArgsCs, sizeof(kRtIndirectReflArgsCs)) : nullptr;

      miss_meta_ = CreateBuffer(device_, 64u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      if (miss_meta_ != nullptr) miss_meta_->SetName(L"ERDLSS_RtIndirect_MissMeta");
      miss_meta_inited_ = false;
      dispatch_args_ = CreateBuffer(device_, 64u, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      if (dispatch_args_ != nullptr) dispatch_args_->SetName(L"ERDLSS_RtIndirect_DispatchArgs");

      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kLocalHeapDescs;
      hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
      if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&local_heap_)))) local_heap_ = nullptr;

      cb_ring_ = CreateBuffer(device_, static_cast<uint64_t>(kCbRingSlots) * kCbStride, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ);
      if (cb_ring_ != nullptr) {
        cb_ring_->SetName(L"ERDLSS_RtIndirect_CbRing");
        if (FAILED(cb_ring_->Map(0, nullptr, reinterpret_cast<void**>(&cb_mapped_)))) cb_mapped_ = nullptr;
      }

      if (cap_rs_ == nullptr || trace_rs_ == nullptr || blit_rs_ == nullptr || args_rs_ == nullptr ||
          dispatch_cmd_sig_ == nullptr || cap_comp_pso_ == nullptr || cap_depth_pso_ == nullptr ||
          ao_trace_pso_ == nullptr || refl_trace_pso_ == nullptr || refl_shade_pso_ == nullptr ||
          refl_args_pso_ == nullptr || miss_meta_ == nullptr || dispatch_args_ == nullptr ||
          local_heap_ == nullptr || cb_ring_ == nullptr || cb_mapped_ == nullptr) {
        fail("Pipeline/resource creation failed");
      } else {
        clear_requested_.store(true, std::memory_order_release);
        ready_.store(true, std::memory_order_release);
        ok = true;
      }
    }
  }
  if (need_sub_shutdown) surf_.Shutdown();
  for (IUnknown* p : to_release) p->Release();
  return ok;
}

void RtIndirect::ShutdownLocked(std::vector<IUnknown*>* to_release) {
  ready_.store(false, std::memory_order_release);
  auto take = [&](auto*& p) {
    if (p != nullptr) {
      to_release->push_back(p);
      p = nullptr;
    }
  };
  if (cb_ring_ != nullptr && cb_mapped_ != nullptr) {
    cb_ring_->Unmap(0, nullptr);
    cb_mapped_ = nullptr;
  }
  take(cb_ring_);
  take(local_heap_);
  for (BlitPsoEntry& e : blit_psos_) take(e.pso);
  blit_psos_.clear();
  take(blit_rs_);
  take(dispatch_cmd_sig_);
  take(refl_args_pso_);
  take(args_rs_);
  take(refl_shade_pso_);
  take(refl_trace_pso_);
  take(ao_trace_pso_);
  take(trace_rs_);
  take(cap_depth_pso_);
  take(cap_comp_pso_);
  take(cap_rs_);
  take(ao_out_);
  take(refl_out_);
  take(spec_hit_dist_);
  take(prev_hdr_);
  take(prev_depth_);
  take(miss_queue_);
  take(miss_meta_);
  take(dispatch_args_);
  miss_queue_cap_ = 0;
  miss_meta_inited_ = false;
  retired_.DrainInto(to_release);
  tex_w_ = 0;
  tex_h_ = 0;
  has_prev_depth_ = false;
  prev_hdr_frame_ = 0;
  prev_depth_frame_ = 0;
  prev_active_w_ = 0;
  prev_active_h_ = 0;
  last_ao_active_w_ = 0;
  last_ao_active_h_ = 0;
  last_refl_active_w_ = 0;
  last_refl_active_h_ = 0;
  last_ao_frame_.store(0, std::memory_order_relaxed);
  last_refl_frame_.store(0, std::memory_order_relaxed);
  device_ = nullptr;
}

void RtIndirect::Shutdown() {
  std::vector<IUnknown*> to_release;
  {
    std::lock_guard lock(mutex_);
    ShutdownLocked(&to_release);
  }
  surf_.Shutdown();
  for (IUnknown* p : to_release) p->Release();
}

bool RtIndirect::EnsureRenderTargetsLocked(uint32_t w, uint32_t h, uint64_t frame,
                                           std::vector<IUnknown*>* to_release) {
  retired_.CollectInto(frame, 8ull, to_release);
  if (w == 0 || h == 0) return false;
  if (tex_w_ == w && tex_h_ == h && ao_out_ != nullptr && refl_out_ != nullptr && spec_hit_dist_ != nullptr &&
      prev_hdr_ != nullptr && prev_depth_ != nullptr && miss_queue_ != nullptr) {
    return true;
  }

  auto retire = [&](ID3D12Resource*& r) {
    if (r != nullptr) {
      retired_.Push(frame, r);
      r = nullptr;
    }
  };
  retire(ao_out_);
  retire(refl_out_);
  retire(spec_hit_dist_);
  retire(prev_hdr_);
  retire(prev_depth_);
  retire(miss_queue_);
  miss_queue_cap_ = 0;

  ao_out_ = CreateTex2D(device_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, L"ERDLSS_RtIndirect_AoOut");
  refl_out_ = CreateTex2D(device_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, L"ERDLSS_RtIndirect_ReflOut");
  spec_hit_dist_ = CreateTex2D(device_, w, h, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, L"ERDLSS_RtIndirect_SpecHitDist");
  prev_hdr_ = CreateTex2D(device_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, L"ERDLSS_RtIndirect_PrevHdr");
  prev_depth_ = CreateTex2D(device_, w, h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, L"ERDLSS_RtIndirect_PrevDepth");
  const uint32_t cap = w * h;
  miss_queue_ = CreateBuffer(device_, static_cast<uint64_t>(cap) * kMissRecStride, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  if (miss_queue_ != nullptr) miss_queue_->SetName(L"ERDLSS_RtIndirect_MissQueue");

  if (ao_out_ == nullptr || refl_out_ == nullptr || spec_hit_dist_ == nullptr || prev_hdr_ == nullptr ||
      prev_depth_ == nullptr || miss_queue_ == nullptr) {
    retire(ao_out_);
    retire(refl_out_);
    retire(spec_hit_dist_);
    retire(prev_hdr_);
    retire(prev_depth_);
    retire(miss_queue_);
    tex_w_ = 0;
    tex_h_ = 0;
    return false;
  }

  miss_queue_cap_ = cap;

  tex_w_ = w;
  tex_h_ = h;
  has_prev_depth_ = false;
  prev_hdr_frame_ = 0;
  prev_depth_frame_ = 0;
  return true;
}

ID3D12PipelineState* RtIndirect::GetOrCreateBlitPsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool dual_ao) {
  for (const BlitPsoEntry& e : blit_psos_) {
    if (e.rt0_fmt == rt0_fmt && e.rt1_fmt == rt1_fmt && e.dual_ao == dual_ao) return e.pso;
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
  pd.pRootSignature = blit_rs_;
  pd.VS = {kRtIndirectGiBlitVs, sizeof(kRtIndirectGiBlitVs)};
  if (dual_ao) {
    pd.PS = {kRtIndirectAoBlitPs, sizeof(kRtIndirectAoBlitPs)};
    pd.NumRenderTargets = (rt1_fmt != DXGI_FORMAT_UNKNOWN) ? 2 : 1;
    pd.RTVFormats[0] = rt0_fmt;
    pd.RTVFormats[1] = rt1_fmt;
    pd.BlendState.IndependentBlendEnable = TRUE;
    // RT[0]: alpha-blend unoccluded ER t6 * ao over ER's half-res RTAO diffuse IBL.
    pd.BlendState.RenderTarget[0].BlendEnable = TRUE;
    pd.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    pd.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    pd.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
    pd.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    // RT[1]: multiply ER's fallback specular IBL by full-res RTAO (overwritten when RT Reflections run).
    pd.BlendState.RenderTarget[1].BlendEnable = TRUE;
    pd.BlendState.RenderTarget[1].SrcBlend = D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[1].DestBlend = D3D12_BLEND_SRC_COLOR;
    pd.BlendState.RenderTarget[1].BlendOp = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[1].SrcBlendAlpha = D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[1].DestBlendAlpha = D3D12_BLEND_ONE;
    pd.BlendState.RenderTarget[1].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  } else {
    pd.PS = {kRtIndirectGiBlitPs, sizeof(kRtIndirectGiBlitPs)};
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = rt0_fmt;
    pd.BlendState.RenderTarget[0].BlendEnable = TRUE;
    pd.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    pd.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    pd.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ZERO;
    pd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
    pd.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  }
  pd.SampleMask = UINT_MAX;
  pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pd.SampleDesc.Count = 1;

  ID3D12PipelineState* pso = nullptr;
  if (FAILED(device_->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))) || pso == nullptr) return nullptr;
  blit_psos_.push_back({rt0_fmt, rt1_fmt, dual_ao, pso});
  return pso;
}

uint32_t RtIndirect::AllocLocalDescsLocked(uint32_t count, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                                           D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) {
  if (local_heap_ == nullptr || count == 0 || count > kLocalHeapDescs) return 0;
  if (local_heap_cursor_ + count > kLocalHeapDescs) local_heap_cursor_ = 0;
  const uint32_t base = local_heap_cursor_;
  local_heap_cursor_ += count;
  *out_cpu = {local_heap_->GetCPUDescriptorHandleForHeapStart().ptr + static_cast<SIZE_T>(base) * srv_inc_};
  *out_gpu = {local_heap_->GetGPUDescriptorHandleForHeapStart().ptr + static_cast<UINT64>(base) * srv_inc_};
  return base;
}

bool RtIndirect::CaptureComposite(ID3D12GraphicsCommandList* cmd, const RtIndirectCompositeInputs& in, RtTimer* timer) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr || in.diff_post_albedo == nullptr) return false;
  const D3D12_RESOURCE_DESC dd = in.diff_post_albedo->GetDesc();
  const uint32_t full_w = static_cast<uint32_t>(dd.Width);
  const uint32_t full_h = dd.Height;
  const uint32_t aw = (in.active_width > 0 && in.active_width <= full_w) ? in.active_width : full_w;
  const uint32_t ah = (in.active_height > 0 && in.active_height <= full_h) ? in.active_height : full_h;
  if (full_w == 0 || full_h == 0 || aw == 0 || ah == 0) return false;

  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    if (!EnsureRenderTargetsLocked(full_w, full_h, in.frame, &to_release)) {
      ok = false;
    } else {
      ScopedRtSpan tscope(timer, cmd, RtStage::kRtIndirectCap);
      const float pre_exp = (std::isfinite(in.pre_exposure) && in.pre_exposure > 1e-4f) ? in.pre_exposure : 1.0f;

      if (in.use_surface_cache && surf_.IsReady()) {
        ScopedRtSpan sscope(timer, cmd, RtStage::kRtSurfCache);
        SurfaceObserveEmissiveInputs ein;
        ein.emissive = in.emissive;
        ein.active_width = aw;
        ein.active_height = ah;
        ein.frame = in.frame;
        surf_.ObserveEmissive(cmd, ein, &to_release);
      }

      D3D12_CPU_DESCRIPTOR_HANDLE cpu = {};
      D3D12_GPU_DESCRIPTOR_HANDLE gpu = {};
      AllocLocalDescsLocked(3u, &cpu, &gpu);
      const auto slot = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        return {cpu.ptr + static_cast<SIZE_T>(i) * srv_inc_};
      };
      WriteTex2DSrv(device_, in.diff_post_albedo, ColorSrvFormat(dd.Format), slot(0));
      if (in.emissive != nullptr) {
        WriteTex2DSrv(device_, in.emissive, ColorSrvFormat(in.emissive->GetDesc().Format), slot(1));
      } else {
        WriteNullSrv(device_, slot(1), DXGI_FORMAT_R16G16B16A16_FLOAT);
      }
      WriteTex2DUav(device_, prev_hdr_, DXGI_FORMAT_R16G16B16A16_FLOAT, slot(2));

      CapCompCbData cb = {};
      cb.dims_and_flags[0] = aw;
      cb.dims_and_flags[1] = ah;
      cb.dims_and_flags[2] = (in.emissive != nullptr) ? 1u : 0u;
      cb.exp_and_pad[0] = 1.0f / pre_exp;

      const uint32_t cb_slot = cb_cursor_++ % kCbRingSlots;
      std::memcpy(cb_mapped_ + static_cast<size_t>(cb_slot) * kCbStride, &cb, sizeof(cb));
      const D3D12_GPU_VIRTUAL_ADDRESS cb_va = cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(cb_slot) * kCbStride;

      const auto to_uav = Transition(prev_hdr_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->ResourceBarrier(1, &to_uav);

      ID3D12DescriptorHeap* heaps[1] = {local_heap_};
      cmd->SetDescriptorHeaps(1, heaps);
      cmd->SetComputeRootSignature(cap_rs_);
      cmd->SetPipelineState(cap_comp_pso_);
      cmd->SetComputeRootConstantBufferView(0, cb_va);
      cmd->SetComputeRootDescriptorTable(1, gpu);
      cmd->SetComputeRootDescriptorTable(2, {gpu.ptr + 2ull * srv_inc_});
      cmd->Dispatch((aw + 7u) / 8u, (ah + 7u) / 8u, 1u);

      const auto to_srv = Transition(prev_hdr_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      cmd->ResourceBarrier(1, &to_srv);

      prev_hdr_frame_ = in.frame;
      comp_caps.fetch_add(1, std::memory_order_relaxed);
      ok = true;
    }
  }
  for (IUnknown* p : to_release) p->Release();
  return ok;
}

bool RtIndirect::RunDeferred(ID3D12GraphicsCommandList* cmd, const RtDeferredInputs& in) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr || in.tlas_va == 0) return false;
  if (in.gbuf0 == nullptr || in.depth == nullptr || in.gbuf1 == nullptr || in.gbuf2 == nullptr) return false;

  const bool do_ao = in.ao_enabled && in.er_diffuse_ibl != nullptr && in.diff_rtv.ptr != 0;
  const bool do_refl = in.refl_enabled && in.spec_rtv.ptr != 0;
  if (!do_ao && !do_refl) return false;

  const D3D12_RESOURCE_DESC dd = in.depth->GetDesc();
  const uint32_t full_w = static_cast<uint32_t>(dd.Width);
  const uint32_t full_h = dd.Height;
  const uint32_t aw = (in.active_width > 0 && in.active_width <= full_w) ? in.active_width : full_w;
  const uint32_t ah = (in.active_height > 0 && in.active_height <= full_h) ? in.active_height : full_h;
  if (full_w == 0 || full_h == 0 || aw == 0 || ah == 0) return false;

  float cur_vp[16] = {};
  float cur_surf_ivp[16] = {};
  float cur_depth_scale = 0.0f;
  float cur_depth_bias = 1.0f;
  if (!DeriveCameraMatrices(in.inv_proj, in.view_mat, in.cam_mat, cur_vp, cur_surf_ivp, &cur_depth_scale,
                            &cur_depth_bias)) {
    return false;
  }

  RtHitSceneView hs = {};
  const uint64_t hs_frame = in.tlas_frame != 0 ? in.tlas_frame : in.frame;
  const bool have_hs =
      (in.hit_scene != nullptr && in.hit_scene->TryGetView(hs_frame, &hs) && hs.valid && hs.shared_heap != nullptr);
  RtEnvMapView env = {};
  const bool have_env = (in.env_map != nullptr && in.env_map->TryGetView(in.frame, &env) && env.valid &&
                         env.env_cube != nullptr && env.env_calib != nullptr);
  const float pre_exp = (std::isfinite(in.pre_exposure) && in.pre_exposure > 1e-4f) ? in.pre_exposure : 1.0f;
  const uint32_t er_light_count =
      (have_hs && hs.hit_lights_buf != nullptr) ? (std::min)(hs.hit_lights_count, RtHitScene::kMaxHitLights) : 0u;

  const float ao_radius = std::clamp(in.ao_radius, 0.5f, 32.0f);
  const float ao_strength = std::clamp(in.ao_strength, 0.0f, 1.0f);
  const float ao_bias = (in.er_ao_ray_bias > 0.001f && in.er_ao_ray_bias < 0.25f) ? in.er_ao_ray_bias : 0.015f;
  last_ao_radius.store(ao_radius, std::memory_order_relaxed);

  const bool want_clear = clear_requested_.exchange(false, std::memory_order_acq_rel);

  std::vector<IUnknown*> to_release;
  bool any_ran = false;
  {
    std::lock_guard lock(mutex_);
    if (want_clear && surf_.IsReady()) surf_.Clear(cmd);

    // Update 5 cm static RtSurfaceCache inside mutex_ so parallel Composite/DeferredAO lists never race on surf_.
    const bool use_surf = do_refl && in.use_surface_cache && surf_.IsReady();
    if (use_surf) {
      ScopedRtSpan sscope(in.timer, cmd, RtStage::kRtSurfCache);
      SurfaceObserveDeferredInputs sdin;
      sdin.gbuf_normal = in.gbuf0;
      sdin.depth = in.depth;
      sdin.gbuf1 = in.gbuf1;
      sdin.gbuf2 = in.gbuf2;
      std::memcpy(sdin.inv_view_proj, cur_surf_ivp, sizeof(sdin.inv_view_proj));
      sdin.cam_pos[0] = in.cam_mat[3];
      sdin.cam_pos[1] = in.cam_mat[7];
      sdin.cam_pos[2] = in.cam_mat[11];
      std::memcpy(sdin.origin_accum, in.origin_accum, sizeof(sdin.origin_accum));
      sdin.depth_scale = cur_depth_scale;
      sdin.depth_bias = cur_depth_bias;
      sdin.pre_exposure = pre_exp;
      sdin.active_width = aw;
      sdin.active_height = ah;
      sdin.frame = in.frame;
      surf_.ObserveDeferred(cmd, sdin, &to_release);
      surf_.PublishPrevious(cmd, in.frame);
    }
    const SurfaceCacheView surf_view = use_surf ? surf_.View() : SurfaceCacheView{};

    if (!EnsureRenderTargetsLocked(full_w, full_h, in.frame, &to_release)) {
      any_ran = false;
    } else {
      const bool hist_ready = !want_clear && has_prev_depth_ && prev_hdr_frame_ != 0 && prev_depth_frame_ != 0 &&
                              in.frame <= prev_hdr_frame_ + 2ull && in.frame <= prev_depth_frame_ + 2ull &&
                              prev_active_w_ > 0 && prev_active_h_ > 0;
      const DXGI_FORMAT g0_fmt = ColorSrvFormat(in.gbuf0->GetDesc().Format);
      const DXGI_FORMAT dep_fmt = DepthSrvFormat(dd.Format);
      const DXGI_FORMAT g1_fmt = ColorSrvFormat(in.gbuf1->GetDesc().Format);
      const DXGI_FORMAT g2_fmt = SrgbColorSrvFormat(in.gbuf2->GetDesc().Format);

      // Helper writing the unified 19-descriptor trace/shade table (t1..t15 + u0..u3) into RtHitScene's shared heap.
      struct TraceBinding {
        ID3D12DescriptorHeap* heap = nullptr;
        D3D12_GPU_DESCRIPTOR_HANDLE tgpu = {};
        D3D12_GPU_DESCRIPTOR_HANDLE s1_gpu = {};
        D3D12_GPU_DESCRIPTOR_HANDLE s2_gpu = {};
        D3D12_GPU_VIRTUAL_ADDRESS cb_va = 0;
        D3D12_GPU_VIRTUAL_ADDRESS layers_va = 0;
        uint32_t inc = 0;
      };
      auto prepare_trace = [&](ID3D12Resource* out_u0, ID3D12Resource* out_u1, float max_ray_dist, bool hist_on,
                               uint32_t extra_flags) -> TraceBinding {
        TraceBinding b = {};
        D3D12_CPU_DESCRIPTOR_HANDLE tcpu = {};
        b.inc = srv_inc_;
        bool alpha_ok = false;

        if (have_hs && in.hit_scene->AllocPassDescriptors(19u, &tcpu, &b.tgpu)) {
          b.heap = hs.shared_heap;
          b.inc = hs.srv_inc;
          b.s1_gpu = hs.bindless_raw_gpu;
          b.s2_gpu = hs.bindless_textures_gpu;
          alpha_ok = in.use_alpha_test && hs.alpha_ready && hs.inst_count > 4u && hs.geom_count > 0u;
        } else {
          b.heap = local_heap_;
          AllocLocalDescsLocked(21u, &tcpu, &b.tgpu);
          b.s1_gpu = {b.tgpu.ptr + 19ull * b.inc};
          b.s2_gpu = {b.tgpu.ptr + 20ull * b.inc};
          WriteRawBufSrv(device_, nullptr, 1u, {tcpu.ptr + static_cast<SIZE_T>(19) * b.inc});
          WriteTex2DSrv(device_, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, {tcpu.ptr + static_cast<SIZE_T>(20) * b.inc});
        }

        const auto slot = [&](uint32_t idx) -> D3D12_CPU_DESCRIPTOR_HANDLE {
          return {tcpu.ptr + static_cast<SIZE_T>(idx) * b.inc};
        };

        // t1..t5: RtHitScene geometry + albedo palette (t4) + alpha metadata (t5)
        if (have_hs) {
          WriteStructBufSrv(device_, hs.inst_to_geom_buf, (std::max)(hs.inst_count, 1u), sizeof(uint32_t), slot(0));
          WriteStructBufSrv(device_, hs.geom_meta_buf, (std::max)(hs.geom_count, 1u), sizeof(RtGeomMeta), slot(1));
          WriteStructBufSrv(device_, hs.geom_xform_buf, (std::max)(hs.xform_count * 3u, 1u), 16u, slot(2));
          WriteTex2DSrv(device_, hs.albedo_palette, DXGI_FORMAT_R8G8B8A8_UNORM, slot(3));
          WriteStructBufSrv(device_, hs.alpha_meta_buf, (std::max)(hs.geom_count, 1u), sizeof(RtAlphaMeta), slot(4));
        } else {
          WriteStructBufSrv(device_, nullptr, 1u, sizeof(uint32_t), slot(0));
          WriteStructBufSrv(device_, nullptr, 1u, sizeof(RtGeomMeta), slot(1));
          WriteStructBufSrv(device_, nullptr, 1u, 16u, slot(2));
          WriteTex2DSrv(device_, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, slot(3));
          WriteStructBufSrv(device_, nullptr, 1u, sizeof(RtAlphaMeta), slot(4));
        }

        // t6..t9: primary G-buffer + depth
        WriteTex2DSrv(device_, in.gbuf0, g0_fmt, slot(5));
        WriteTex2DSrv(device_, in.depth, dep_fmt, slot(6));
        WriteTex2DSrv(device_, in.gbuf1, g1_fmt, slot(7));
        WriteTex2DSrv(device_, in.gbuf2, g2_fmt, slot(8));

        // t10..t11: directional environment cubemap + calibration
        if (have_env) {
          WriteCubeSrv(device_, env.env_cube, ColorSrvFormat(env.env_cube->GetDesc().Format), slot(9));
          WriteRawBufSrv(device_, env.env_calib, 8u, slot(10));
        } else {
          WriteCubeSrv(device_, nullptr, DXGI_FORMAT_R16G16B16A16_FLOAT, slot(9));
          WriteRawBufSrv(device_, nullptr, 8u, slot(10));
        }

        // t12: optional 5 cm RtSurfaceCache table
        if (surf_view.valid) {
          surf_.WriteQueryDescriptor(slot(11));
        } else {
          WriteStructBufSrv(device_, nullptr, 1u, RtSurfaceCache::kRecordStride, slot(11));
        }

        // t13: native ER tiled+hero local lights
        if (er_light_count > 0) {
          WriteStructBufSrv(device_, hs.hit_lights_buf, RtHitScene::kMaxHitLights, sizeof(RtHitLight), slot(12));
        } else {
          WriteStructBufSrv(device_, nullptr, 1u, sizeof(RtHitLight), slot(12));
        }

        // t14..t15: Layer 1 Screen History
        WriteTex2DSrv(device_, prev_hdr_, DXGI_FORMAT_R16G16B16A16_FLOAT, slot(13));
        WriteTex2DSrv(device_, prev_depth_, DXGI_FORMAT_R32_FLOAT, slot(14));

        // u0..u3: output textures + off-screen reflection miss queue & atomic counter
        WriteTex2DUav(device_, out_u0, DXGI_FORMAT_R16G16B16A16_FLOAT, slot(15));
        if (out_u1 != nullptr) {
          WriteTex2DUav(device_, out_u1, DXGI_FORMAT_R16_FLOAT, slot(16));
        } else {
          WriteTex2DUav(device_, nullptr, DXGI_FORMAT_R16_FLOAT, slot(16));
        }
        WriteStructBufUav(device_, miss_queue_, (std::max)(miss_queue_cap_, 1u), kMissRecStride, slot(17));
        WriteRawBufUav(device_, miss_meta_, 16u, slot(18));

        TraceCbData cb = {};
        std::memcpy(cb.inv_proj, in.inv_proj, sizeof(cb.inv_proj));
        std::memcpy(cb.cam_mat, in.cam_mat, sizeof(cb.cam_mat));
        std::memcpy(cb.prev_view_proj, prev_view_proj_, sizeof(cb.prev_view_proj));
        cb.prev_cam_and_max_d[0] = prev_cam_pos_[0];
        cb.prev_cam_and_max_d[1] = prev_cam_pos_[1];
        cb.prev_cam_and_max_d[2] = prev_cam_pos_[2];
        cb.prev_cam_and_max_d[3] = std::clamp(max_ray_dist, 10.0f, 1000.0f);
        cb.origin_and_def_alb[0] = in.origin_accum[0];
        cb.origin_and_def_alb[1] = in.origin_accum[1];
        cb.origin_and_def_alb[2] = in.origin_accum[2];
        cb.origin_and_def_alb[3] = (have_hs && hs.sun.default_albedo > 0.01f) ? hs.sun.default_albedo : 0.18f;
        cb.origin_delta_and_pad[0] = in.origin_accum[0] - prev_origin_accum_[0];
        cb.origin_delta_and_pad[1] = in.origin_accum[1] - prev_origin_accum_[1];
        cb.origin_delta_and_pad[2] = in.origin_accum[2] - prev_origin_accum_[2];
        cb.prev_depth_and_uv[0] = prev_depth_scale_;
        cb.prev_depth_and_uv[1] = prev_depth_bias_;
        cb.prev_depth_and_uv[2] = static_cast<float>(prev_active_w_) / static_cast<float>((std::max)(tex_w_, 1u));
        cb.prev_depth_and_uv[3] = static_cast<float>(prev_active_h_) / static_cast<float>((std::max)(tex_h_, 1u));

        const RtHitSunParams& sun = hs.sun;
        const uint32_t sun_flags = have_hs ? sun.flags : 0u;
        cb.sun_dir0_and_flags[0] = sun.sun_dir0[0];
        cb.sun_dir0_and_flags[1] = sun.sun_dir0[1];
        cb.sun_dir0_and_flags[2] = sun.sun_dir0[2];
        std::memcpy(&cb.sun_dir0_and_flags[3], &sun_flags, sizeof(uint32_t));
        cb.sun_col0_and_pad[0] = (std::max)(sun.sun_col0[0], 0.0f);
        cb.sun_col0_and_pad[1] = (std::max)(sun.sun_col0[1], 0.0f);
        cb.sun_col0_and_pad[2] = (std::max)(sun.sun_col0[2], 0.0f);
        cb.sun_dir1_and_pad[0] = sun.sun_dir1[0];
        cb.sun_dir1_and_pad[1] = sun.sun_dir1[1];
        cb.sun_dir1_and_pad[2] = sun.sun_dir1[2];
        cb.sun_col1_and_pad[0] = (std::max)(sun.sun_col1[0], 0.0f);
        cb.sun_col1_and_pad[1] = (std::max)(sun.sun_col1[1], 0.0f);
        cb.sun_col1_and_pad[2] = (std::max)(sun.sun_col1[2], 0.0f);
        cb.shadow_col_and_pad[0] = sun.shadow_color[0];
        cb.shadow_col_and_pad[1] = sun.shadow_color[1];
        cb.shadow_col_and_pad[2] = sun.shadow_color[2];

        cb.ao_params[0] = ao_radius;
        cb.ao_params[1] = ao_strength;
        cb.ao_params[2] = ao_bias;

        const float max_rough = std::clamp(in.refl_max_roughness, 0.05f, 1.0f);
        cb.refl_params[0] = max_rough;
        cb.refl_params[1] = (std::min)(0.15f, (std::max)(max_rough * 0.35f, 0.04f));
        std::memcpy(&cb.refl_params[2], &miss_queue_cap_, sizeof(uint32_t));

        cb.dims_and_frame[0] = aw;
        cb.dims_and_frame[1] = ah;
        cb.dims_and_frame[2] = static_cast<uint32_t>(in.frame);
        uint32_t flags = extra_flags;
        if (alpha_ok) flags |= kTraceFlagAlpha;
        if (have_env) flags |= kTraceFlagHasEnv;
        if (hist_on) flags |= kTraceFlagHasHist;
        if (in.drop_fake_fill) flags |= kTraceFlagDropFill;
        cb.dims_and_frame[3] = flags;
        cb.scene_counts[0] = have_hs ? hs.inst_count : 0u;
        cb.scene_counts[1] = have_hs ? hs.geom_count : 0u;
        cb.scene_counts[2] = have_hs ? hs.xform_count : 0u;
        cb.scene_counts[3] = 0u;
        cb.prev_dims_and_surf[0] = prev_active_w_;
        cb.prev_dims_and_surf[1] = prev_active_h_;
        cb.prev_dims_and_surf[2] = surf_view.valid ? surf_view.capacity : 0u;
        cb.prev_dims_and_surf[3] = er_light_count;

        const uint32_t cb_slot = cb_cursor_++ % kCbRingSlots;
        std::memcpy(cb_mapped_ + static_cast<size_t>(cb_slot) * kCbStride, &cb, sizeof(cb));
        b.cb_va = cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(cb_slot) * kCbStride;
        b.layers_va = have_hs ? hs.geom_meta_buf->GetGPUVirtualAddress() + RtHitScene::kLayersOffset : b.cb_va;
        return b;
      };
      auto bind_trace = [&](const TraceBinding& b, ID3D12PipelineState* pso) {
        ID3D12DescriptorHeap* heaps[1] = {b.heap};
        cmd->SetDescriptorHeaps(1, heaps);
        cmd->SetComputeRootSignature(trace_rs_);
        cmd->SetPipelineState(pso);
        cmd->SetComputeRootConstantBufferView(0, b.cb_va);
        cmd->SetComputeRootShaderResourceView(1, in.tlas_va);
        cmd->SetComputeRootDescriptorTable(2, b.tgpu);
        cmd->SetComputeRootDescriptorTable(3, {b.tgpu.ptr + 15ull * b.inc});
        cmd->SetComputeRootDescriptorTable(4, b.s1_gpu);
        cmd->SetComputeRootDescriptorTable(5, b.s2_gpu);
        cmd->SetComputeRootShaderResourceView(6, b.layers_va);
      };

      const D3D12_VIEWPORT vp =
          (in.viewport.Width > 0.0f && in.viewport.Height > 0.0f)
              ? in.viewport
              : D3D12_VIEWPORT{0.0f, 0.0f, static_cast<float>(aw), static_cast<float>(ah), 0.0f, 1.0f};
      const D3D12_RECT scissor = {static_cast<LONG>(vp.TopLeftX), static_cast<LONG>(vp.TopLeftY),
                                  static_cast<LONG>(vp.TopLeftX + vp.Width),
                                  static_cast<LONG>(vp.TopLeftY + vp.Height)};

      auto dispatch_blit = [&](ID3D12Resource* tex, ID3D12Resource* er_ibl, D3D12_CPU_DESCRIPTOR_HANDLE rtv0,
                               D3D12_CPU_DESCRIPTOR_HANDLE rtv1, DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt,
                               bool dual_ao, float blend) {
        ID3D12PipelineState* pso = GetOrCreateBlitPsoLocked(rt0_fmt, dual_ao ? rt1_fmt : DXGI_FORMAT_UNKNOWN, dual_ao);
        if (pso == nullptr) return;

        D3D12_CPU_DESCRIPTOR_HANDLE bcpu = {};
        D3D12_GPU_DESCRIPTOR_HANDLE bgpu = {};
        AllocLocalDescsLocked(3u, &bcpu, &bgpu);
        WriteTex2DSrv(device_, tex, DXGI_FORMAT_R16G16B16A16_FLOAT, bcpu);
        WriteTex2DSrv(device_, in.depth, dep_fmt, {bcpu.ptr + srv_inc_});
        if (er_ibl != nullptr) {
          WriteTex2DSrv(device_, er_ibl, ColorSrvFormat(er_ibl->GetDesc().Format), {bcpu.ptr + 2ull * srv_inc_});
        } else {
          WriteNullSrv(device_, {bcpu.ptr + 2ull * srv_inc_}, DXGI_FORMAT_R16G16B16A16_FLOAT);
        }

        BlitCbData bcb = {};
        bcb.params[0] = pre_exp;
        bcb.params[1] = std::clamp(blend, 0.0f, 1.0f);
        const uint32_t bslot = cb_cursor_++ % kCbRingSlots;
        std::memcpy(cb_mapped_ + static_cast<size_t>(bslot) * kCbStride, &bcb, sizeof(bcb));
        const D3D12_GPU_VIRTUAL_ADDRESS bva =
            cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(bslot) * kCbStride;

        ID3D12DescriptorHeap* bheaps[1] = {local_heap_};
        cmd->SetDescriptorHeaps(1, bheaps);
        cmd->SetGraphicsRootSignature(blit_rs_);
        cmd->SetPipelineState(pso);
        cmd->SetGraphicsRootConstantBufferView(0, bva);
        cmd->SetGraphicsRootDescriptorTable(1, bgpu);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd->RSSetViewports(1, &vp);
        cmd->RSSetScissorRects(1, &scissor);
        if (dual_ao && rtv1.ptr != 0 && rt1_fmt != DXGI_FORMAT_UNKNOWN) {
          const D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {rtv0, rtv1};
          cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);
        } else {
          cmd->OMSetRenderTargets(1, &rtv0, FALSE, nullptr);
        }
        cmd->DrawInstanced(3, 1, 0, 0);
      };

      // 1. Full-Res Closest-Hit RTAO (replaces ER half-res RTAO diffuse IBL in RT[0] + modulates RT[1] fallback spec).
      if (do_ao) {
        ScopedRtSpan tscope(in.timer, cmd, RtStage::kRtAo);
        const auto to_uav =
            Transition(ao_out_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd->ResourceBarrier(1, &to_uav);

        const TraceBinding ao_bind = prepare_trace(ao_out_, nullptr, ao_radius, false, 0u);
        bind_trace(ao_bind, ao_trace_pso_);
        cmd->Dispatch((aw + 7u) / 8u, (ah + 7u) / 8u, 1u);

        const auto to_ps =
            Transition(ao_out_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd->ResourceBarrier(1, &to_ps);

        dispatch_blit(ao_out_, in.er_diffuse_ibl, in.diff_rtv, in.spec_rtv, in.rt0_format, in.rt1_format, true, 1.0f);

        last_ao_active_w_ = aw;
        last_ao_active_h_ = ah;
        last_ao_frame_.store(in.frame, std::memory_order_release);
        ao_runs.fetch_add(1, std::memory_order_relaxed);
        any_ran = true;
      }

      // 2. Two-Pass Opaque GGX Reflections (RT[1] + DLSS-RR SpecularHitDistance):
      //    Pass 1 (kRtRefl): lean 1-RayQuery screen-order primary trace + sky/Layer 1 + wave-compacted miss queue.
      //    Pass 2 (kRtReflShade): 100%-active ExecuteIndirect off-screen hit shading + blit to RT[1].
      if (do_refl) {
        if (!miss_meta_inited_) {
          const uint32_t zslot = cb_cursor_++ % kCbRingSlots;
          std::memset(cb_mapped_ + static_cast<size_t>(zslot) * kCbStride, 0, 16u);
          cmd->CopyBufferRegion(miss_meta_, 0, cb_ring_, static_cast<UINT64>(zslot) * kCbStride, 16u);
          const auto meta_to_uav =
              Transition(miss_meta_, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
          cmd->ResourceBarrier(1, &meta_to_uav);
          miss_meta_inited_ = true;
        }

        const uint32_t extra = ((in.refl_debug_mode == 2) ? kTraceFlagDebugSource : 0u) |
                               ((in.refl_debug_mode == 3) ? kTraceFlagPerfectMirror : 0u);
        const TraceBinding refl_bind = prepare_trace(refl_out_, spec_hit_dist_, in.refl_max_ray_dist,
                                                     in.use_screen_history && hist_ready, extra);

        {
          ScopedRtSpan tscope(in.timer, cmd, RtStage::kRtRefl);
          const D3D12_RESOURCE_BARRIER to_uav[2] = {
              Transition(refl_out_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
              Transition(spec_hit_dist_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
          };
          cmd->ResourceBarrier(2, to_uav);

          bind_trace(refl_bind, refl_trace_pso_);
          cmd->Dispatch((aw + 7u) / 8u, (ah + 7u) / 8u, 1u);

          const D3D12_RESOURCE_BARRIER after_trace[3] = {
              UavBarrier(miss_queue_),
              UavBarrier(miss_meta_),
              Transition(dispatch_args_, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
          };
          cmd->ResourceBarrier(3, after_trace);

          D3D12_CPU_DESCRIPTOR_HANDLE acpu = {};
          D3D12_GPU_DESCRIPTOR_HANDLE agpu = {};
          AllocLocalDescsLocked(2u, &acpu, &agpu);
          WriteRawBufUav(device_, miss_meta_, 16u, acpu);
          WriteRawBufUav(device_, dispatch_args_, 16u, {acpu.ptr + srv_inc_});

          uint32_t args_cb[4] = {miss_queue_cap_, 0u, 0u, 0u};
          const uint32_t aslot = cb_cursor_++ % kCbRingSlots;
          std::memcpy(cb_mapped_ + static_cast<size_t>(aslot) * kCbStride, args_cb, sizeof(args_cb));
          const D3D12_GPU_VIRTUAL_ADDRESS ava =
              cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(aslot) * kCbStride;

          ID3D12DescriptorHeap* aheaps[1] = {local_heap_};
          cmd->SetDescriptorHeaps(1, aheaps);
          cmd->SetComputeRootSignature(args_rs_);
          cmd->SetPipelineState(refl_args_pso_);
          cmd->SetComputeRootConstantBufferView(0, ava);
          cmd->SetComputeRootDescriptorTable(1, agpu);
          cmd->Dispatch(1u, 1u, 1u);

          const D3D12_RESOURCE_BARRIER before_shade[2] = {
              UavBarrier(miss_meta_),
              Transition(dispatch_args_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
          };
          cmd->ResourceBarrier(2, before_shade);
        }

        {
          ScopedRtSpan sscope(in.timer, cmd, RtStage::kRtReflShade);
          bind_trace(refl_bind, refl_shade_pso_);
          cmd->ExecuteIndirect(dispatch_cmd_sig_, 1u, dispatch_args_, 0u, nullptr, 0u);

          const D3D12_RESOURCE_BARRIER to_srv[2] = {
              Transition(refl_out_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
              Transition(spec_hit_dist_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
          };
          cmd->ResourceBarrier(2, to_srv);

          // Skip ER RT[1] composite for hit-source (2) and perfect-mirror (3) diagnostics so prev_hdr_ stays clean.
          if (in.refl_debug_mode != 2 && in.refl_debug_mode != 3 && in.refl_blend > 1e-4f) {
            dispatch_blit(refl_out_, nullptr, in.spec_rtv, {}, in.rt1_format, DXGI_FORMAT_UNKNOWN, false,
                          in.refl_blend);
          }
        }

        last_refl_active_w_ = aw;
        last_refl_active_h_ = ah;
        last_refl_frame_.store(in.frame, std::memory_order_release);
        refl_runs.fetch_add(1, std::memory_order_relaxed);
        any_ran = true;
      }

      // 3. Snapshot current reversed-Z depth & camera/origin metadata for next frame's Layer 1 Screen History.
      if (do_refl) {
        ScopedRtSpan tscope(in.timer, cmd, RtStage::kRtIndirectCap);
        D3D12_CPU_DESCRIPTOR_HANDLE dcpu = {};
        D3D12_GPU_DESCRIPTOR_HANDLE dgpu = {};
        AllocLocalDescsLocked(3u, &dcpu, &dgpu);
        WriteTex2DSrv(device_, in.depth, dep_fmt, dcpu);
        WriteNullSrv(device_, {dcpu.ptr + srv_inc_}, DXGI_FORMAT_R16G16B16A16_FLOAT);
        WriteTex2DUav(device_, prev_depth_, DXGI_FORMAT_R32_FLOAT, {dcpu.ptr + 2ull * srv_inc_});

        CapDepthCbData dcb = {};
        dcb.dims[0] = aw;
        dcb.dims[1] = ah;
        const uint32_t dslot = cb_cursor_++ % kCbRingSlots;
        std::memcpy(cb_mapped_ + static_cast<size_t>(dslot) * kCbStride, &dcb, sizeof(dcb));
        const D3D12_GPU_VIRTUAL_ADDRESS dva =
            cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(dslot) * kCbStride;

        const auto to_uav = Transition(prev_depth_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd->ResourceBarrier(1, &to_uav);

        ID3D12DescriptorHeap* dheaps[1] = {local_heap_};
        cmd->SetDescriptorHeaps(1, dheaps);
        cmd->SetComputeRootSignature(cap_rs_);
        cmd->SetPipelineState(cap_depth_pso_);
        cmd->SetComputeRootConstantBufferView(0, dva);
        cmd->SetComputeRootDescriptorTable(1, dgpu);
        cmd->SetComputeRootDescriptorTable(2, {dgpu.ptr + 2ull * srv_inc_});
        cmd->Dispatch((aw + 7u) / 8u, (ah + 7u) / 8u, 1u);

        const auto to_srv = Transition(prev_depth_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd->ResourceBarrier(1, &to_srv);

        std::memcpy(prev_view_proj_, cur_vp, sizeof(prev_view_proj_));
        prev_cam_pos_[0] = in.cam_mat[3];
        prev_cam_pos_[1] = in.cam_mat[7];
        prev_cam_pos_[2] = in.cam_mat[11];
        std::memcpy(prev_origin_accum_, in.origin_accum, sizeof(prev_origin_accum_));
        prev_depth_scale_ = cur_depth_scale;
        prev_depth_bias_ = cur_depth_bias;
        prev_active_w_ = aw;
        prev_active_h_ = ah;
        prev_depth_frame_ = in.frame;
        has_prev_depth_ = true;
      }
    }
  }
  for (IUnknown* p : to_release) p->Release();
  return any_ran;
}

bool RtIndirect::TryGetAoOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                                uint32_t* out_h) const {
  if (out_res == nullptr) return false;
  std::lock_guard lock(mutex_);
  const uint64_t last = last_ao_frame_.load(std::memory_order_acquire);
  if (!ready_.load(std::memory_order_acquire) || ao_out_ == nullptr || last == 0 || frame > last + 4ull) {
    return false;
  }
  *out_res = ao_out_;
  if (out_fmt != nullptr) *out_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
  if (out_w != nullptr) *out_w = last_ao_active_w_;
  if (out_h != nullptr) *out_h = last_ao_active_h_;
  return true;
}

bool RtIndirect::TryGetReflOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
                                  uint32_t* out_h) const {
  if (out_res == nullptr) return false;
  std::lock_guard lock(mutex_);
  const uint64_t last = last_refl_frame_.load(std::memory_order_acquire);
  if (!ready_.load(std::memory_order_acquire) || refl_out_ == nullptr || last == 0 || frame > last + 4ull) {
    return false;
  }
  *out_res = refl_out_;
  if (out_fmt != nullptr) *out_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
  if (out_w != nullptr) *out_w = last_refl_active_w_;
  if (out_h != nullptr) *out_h = last_refl_active_h_;
  return true;
}

bool RtIndirect::TryGetSpecularHitDistance(uint64_t frame, ID3D12Resource** out_res, uint32_t expected_w,
                                           uint32_t expected_h, uint64_t* out_frame) const {
  if (out_res == nullptr) return false;
  std::lock_guard lock(mutex_);
  const uint64_t last = last_refl_frame_.load(std::memory_order_acquire);
  if (!ready_.load(std::memory_order_acquire) || spec_hit_dist_ == nullptr || last == 0 || frame > last + 4ull) {
    return false;
  }
  if ((expected_w != 0 && expected_w != tex_w_) || (expected_h != 0 && expected_h != tex_h_)) return false;
  *out_res = spec_hit_dist_;
  if (out_frame != nullptr) *out_frame = last;
  return true;
}

std::string RtIndirect::Status() const {
  std::lock_guard lock(mutex_);
  if (!ready_.load(std::memory_order_acquire)) {
    return init_error_.empty() ? "not initialized" : ("failed: " + init_error_);
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf), "ready (%ux%u, ao=%llu r=%.1fm, refl=%llu, cap=%llu)", tex_w_, tex_h_,
                static_cast<unsigned long long>(ao_runs.load(std::memory_order_relaxed)),
                last_ao_radius.load(std::memory_order_relaxed),
                static_cast<unsigned long long>(refl_runs.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(comp_caps.load(std::memory_order_relaxed)));
  return buf;
}

}  // namespace erdlss
