// Physical Direct Sun pass (SM 6.6) replacing Elden Ring's GXLightAcc_DDirLightShadowed1 in-place.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_sun.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "d3d12_util.hpp"
#include "kRtSunPs.h"
#include "kRtSunTracePs.h"
#include "kRtSunVs.h"
#include "rt_hit_scene.hpp"

namespace erdlss {
namespace {

constexpr float kDegToRad = 0.017453292519943295f;
constexpr uint32_t kRtSunFlagDropFakeFill = 1u << 0u;
constexpr uint32_t kRtSunFlagErSunSkipped = 1u << 1u;
constexpr uint32_t kRtSunFlagTransmittance = 1u << 3u;

struct alignas(16) RtSunCbData {
  float inv_proj[16];
  float cam_mat[16];
  float shadow_col_and_exp[4];
  float sun_params[4];
  uint32_t trace_params[4];        // maxInstCount, maxGeomCount, debugMode, asuint(maxDist)
  uint32_t frame_params[4];        // frameIndex, asuint(shadowTanHalfAngle), asuint(erCulledRayBias), nativeOnly
  uint32_t light_group_params[4];  // available 224B ErDirLightSet records in b1 (1..256), pad
};
static_assert(sizeof(RtSunCbData) <= 256u, "RtSunCbData must fit in 256-byte CB ring slot");

}  // namespace

bool RtSun::Init(ID3D12Device* device) {
  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    if (ready_.load(std::memory_order_relaxed)) return true;
    if (device == nullptr) return false;
    device_ = device;
    srv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    // 1. ER shadow-mask visibility root signature:
    //    0: Root CBV b0 (RtSunCB)
    //    1: CBV table b1 (ER live cbLight with hardware SizeInBytes bounds checking)
    //    2: SRV table t0..t4 (gbuf0, depth, gbuf1, gbuf2, shadowAo)
    //    Static sampler s0: linear clamp
    {
      D3D12_DESCRIPTOR_RANGE1 cb_tbl = {};
      cb_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      cb_tbl.NumDescriptors = 1;
      cb_tbl.BaseShaderRegister = 1;
      cb_tbl.RegisterSpace = 0;
      cb_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

      D3D12_DESCRIPTOR_RANGE1 table = {};
      table.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      table.NumDescriptors = 5;
      table.BaseShaderRegister = 0;
      table.RegisterSpace = 0;
      table.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;

      D3D12_ROOT_PARAMETER1 params[3] = {};
      params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
      params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[1].DescriptorTable = {1, &cb_tbl};
      params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[2].DescriptorTable = {1, &table};
      params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      D3D12_STATIC_SAMPLER_DESC sampler = {};
      sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
      sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
      sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
      sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
      sampler.MaxAnisotropy = 1;
      sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
      sampler.MaxLOD = D3D12_FLOAT32_MAX;
      sampler.ShaderRegister = 0;
      sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      D3D12_ROOT_SIGNATURE_DESC1 rsd = {3, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE};
      root_sig_er_ = CreateRootSignature11(device_, rsd);
      if (root_sig_er_ == nullptr) {
        init_error_ = "failed to create RtSun ER-vis root signature";
        ShutdownLocked(&to_release);
      }
    }

    // 2. DXR 1.1 traced visibility root signature:
    //    0: Root CBV b0 (RtSunCB)
    //    1: CBV table b1 (ER live cbLight with hardware SizeInBytes bounds checking)
    //    2: SRV table t0..t10 (11 SRVs: tlas, instToGeom, geomMeta, geomXforms, null palette, alphaMeta, gbuf0..shadowAo)
    //    3: UAV table u0 (optional debug output texture)
    //    4: Bindless raw buffer table t0[] space1 (kMaxBindlessRawBufs)
    //    5: Bindless alpha texture table t0[] space2 (kMaxBindlessAlphaTexs)
    //    Static samplers: s0 = wrap linear (alpha cutouts), s1 = clamp linear (shadowAo)
    if (root_sig_er_ != nullptr) {
      D3D12_DESCRIPTOR_RANGE1 cb_tbl = {};
      cb_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      cb_tbl.NumDescriptors = 1;
      cb_tbl.BaseShaderRegister = 1;
      cb_tbl.RegisterSpace = 0;
      cb_tbl.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;

      D3D12_DESCRIPTOR_RANGE1 srv_tbl = {};
      srv_tbl.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      srv_tbl.NumDescriptors = 11;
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

      D3D12_ROOT_PARAMETER1 params[6] = {};
      params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
      params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[1].DescriptorTable = {1, &cb_tbl};
      params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[2].DescriptorTable = {1, &srv_tbl};
      params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[3].DescriptorTable = {1, &uav_tbl};
      params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[4].DescriptorTable = {1, &raw_tbl};
      params[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[5].DescriptorTable = {1, &alpha_tbl};
      params[5].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

      const D3D12_STATIC_SAMPLER_DESC samplers[2] = {
          MakeStaticSampler(0, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_SHADER_VISIBILITY_PIXEL),
          MakeStaticSampler(1, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_SHADER_VISIBILITY_PIXEL),
      };

      D3D12_ROOT_SIGNATURE_DESC1 rsd = {6, params, 2, samplers, D3D12_ROOT_SIGNATURE_FLAG_NONE};
      root_sig_trace_ = CreateRootSignature11(device_, rsd);
      if (root_sig_trace_ == nullptr) {
        init_error_ = "failed to create RtSun traced root signature";
        ShutdownLocked(&to_release);
      }
    }

    if (root_sig_trace_ != nullptr) {
      cb_ring_ = CreateBuffer(device_, static_cast<UINT64>(kRingSlots) * kCbStride, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ);
      if (cb_ring_ == nullptr || FAILED(cb_ring_->Map(0, nullptr, reinterpret_cast<void**>(&cb_mapped_)))) {
        init_error_ = "failed to allocate RtSun CB ring";
        ShutdownLocked(&to_release);
      }
    }

    if (cb_ring_ != nullptr) {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kRingSlots * kErVisDescsPerSlot;
      hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
      if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv_heap_))) || srv_heap_ == nullptr) {
        init_error_ = "failed to allocate RtSun SRV heap";
        ShutdownLocked(&to_release);
      }
    }

    if (srv_heap_ != nullptr) {
      if (GetOrCreatePsoLocked(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, false) == nullptr) {
        init_error_ = "failed to prebuild default RtSun ER-vis PSO";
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

void RtSun::ShutdownLocked(std::vector<IUnknown*>* to_release) {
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
  detach(srv_heap_);
  detach(root_sig_er_);
  detach(root_sig_trace_);
  detach(debug_tex_);
  retired_.DrainInto(to_release);
  debug_w_ = 0;
  debug_h_ = 0;
  debug_frame_ = 0;
  device_ = nullptr;
  ring_cursor_ = 0;
}

void RtSun::Shutdown() {
  std::vector<IUnknown*> to_release;
  {
    std::lock_guard lock(mutex_);
    ShutdownLocked(&to_release);
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
}

ID3D12PipelineState* RtSun::GetOrCreatePsoLocked(DXGI_FORMAT rt0_fmt, DXGI_FORMAT rt1_fmt, bool traced) {
  for (const PsoEntry& e : psos_) {
    if (e.rt0_fmt == rt0_fmt && e.rt1_fmt == rt1_fmt && e.traced == traced) return e.pso;
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
  pd.pRootSignature = traced ? root_sig_trace_ : root_sig_er_;
  pd.VS = {kRtSunVs, sizeof(kRtSunVs)};
  if (traced) {
    pd.PS = {kRtSunTracePs, sizeof(kRtSunTracePs)};
  } else {
    pd.PS = {kRtSunPs, sizeof(kRtSunPs)};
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
  psos_.push_back({rt0_fmt, rt1_fmt, traced, pso});
  return pso;
}

bool RtSun::EnsureDebugTexLocked(uint32_t width, uint32_t height, uint64_t frame) {
  if (debug_tex_ != nullptr && debug_w_ == width && debug_h_ == height) return true;
  if (debug_tex_ != nullptr) {
    retired_.Push(frame, debug_tex_);
    debug_tex_ = nullptr;
    debug_w_ = 0;
    debug_h_ = 0;
  }
  debug_tex_ = CreateTex2D(device_, width, height, DXGI_FORMAT_R8G8B8A8_UNORM,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                           L"EldenRingDLSS RtSun Debug Vis");
  if (debug_tex_ == nullptr) return false;
  debug_w_ = width;
  debug_h_ = height;
  return true;
}

bool RtSun::Run(ID3D12GraphicsCommandList* cmd, const RtSunInputs& in) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr || in.cb_light_va == 0) return false;
  if (in.cb_light_size < kErDirLightSetStride) return false;
  if (in.gbuf0 == nullptr || in.depth == nullptr || in.gbuf1 == nullptr || in.gbuf2 == nullptr ||
      in.shadow_ao == nullptr)
    return false;
  if (in.diff_rtv.ptr == 0 || in.spec_rtv.ptr == 0 || in.viewport.Width < 1.0f || in.viewport.Height < 1.0f)
    return false;
  const uint32_t cb_light_bytes = (std::min)(in.cb_light_size, 65536u);
  const uint32_t light_group_count =
      (std::clamp)(cb_light_bytes / kErDirLightSetStride, 1u, kMaxErDirLightGroups);
  const uint32_t cb_light_cbv_size =
      static_cast<uint32_t>((std::min<uint64_t>)(AlignUp256(cb_light_bytes), 65536u));

  RtHitSceneView hs;
  bool use_trace = false;
  if (in.trace_visibility && in.tlas_va != 0 && in.hit_scene != nullptr && in.hit_scene->ready()) {
    const uint64_t hs_frame = in.tlas_frame != 0 ? in.tlas_frame : in.frame;
    if (in.hit_scene->TryGetView(hs_frame, &hs) && hs.valid && hs.alpha_ready && hs.shared_heap != nullptr &&
        hs.inst_to_geom_buf != nullptr && hs.alpha_meta_buf != nullptr) {
      use_trace = true;
    }
  }

  std::vector<IUnknown*> to_release;
  bool ok = false;
  {
    std::lock_guard lock(mutex_);
    retired_.CollectInto(in.frame, kRetireFrames, &to_release);

    D3D12_CPU_DESCRIPTOR_HANDLE pass_cpu = {};
    D3D12_GPU_DESCRIPTOR_HANDLE pass_gpu = {};
    if (use_trace) {
      if (!in.hit_scene->AllocPassDescriptors(kTracePassDescs, &pass_cpu, &pass_gpu)) {
        use_trace = false;
      }
    }

    ID3D12PipelineState* pso = GetOrCreatePsoLocked(in.rt0_format, in.rt1_format, use_trace);
    if (pso == nullptr && use_trace) {
      use_trace = false;
      pso = GetOrCreatePsoLocked(in.rt0_format, in.rt1_format, false);
    }
    if (pso != nullptr) {
      const uint32_t slot = ring_cursor_++ % kRingSlots;
      const uint32_t active_w =
          in.active_width > 0 ? in.active_width : static_cast<uint32_t>(std::lround(in.viewport.Width));
      const uint32_t active_h =
          in.active_height > 0 ? in.active_height : static_cast<uint32_t>(std::lround(in.viewport.Height));
      const uint32_t debug_mode = (use_trace && in.debug_mode >= 1 && in.debug_mode <= 2 &&
                                   EnsureDebugTexLocked(active_w, active_h, in.frame))
                                      ? static_cast<uint32_t>(in.debug_mode)
                                      : 0u;

      const float shadow_diam_deg = std::clamp(in.angular_diameter_deg, 0.0f, 5.0f);
      const float spec_diam_deg = (std::max)(shadow_diam_deg, 0.53f);
      const float shadow_half_rad = 0.5f * shadow_diam_deg * kDegToRad;
      const float spec_half_rad = 0.5f * spec_diam_deg * kDegToRad;
      const float shadow_tan_half = (shadow_half_rad > 1e-6f) ? std::tan(shadow_half_rad) : 0.0f;
      const float spec_tan_half = (spec_half_rad > 1e-6f) ? std::tan(spec_half_rad) : 0.0f;

      RtSunCbData cb = {};
      std::memcpy(cb.inv_proj, in.inv_proj, sizeof(cb.inv_proj));
      std::memcpy(cb.cam_mat, in.cam_mat, sizeof(cb.cam_mat));
      cb.shadow_col_and_exp[0] = std::clamp(in.shadow_color[0], 0.0f, 1.0f);
      cb.shadow_col_and_exp[1] = std::clamp(in.shadow_color[1], 0.0f, 1.0f);
      cb.shadow_col_and_exp[2] = std::clamp(in.shadow_color[2], 0.0f, 1.0f);
      cb.shadow_col_and_exp[3] = (std::isfinite(in.pre_exposure) && in.pre_exposure > 1e-4f) ? in.pre_exposure : 1.0f;
      cb.sun_params[0] = (std::isfinite(in.dyn_scale[0]) && in.dyn_scale[0] > 0.0f) ? in.dyn_scale[0] : 1.0f;
      cb.sun_params[1] = (std::isfinite(in.dyn_scale[1]) && in.dyn_scale[1] > 0.0f) ? in.dyn_scale[1] : 1.0f;
      cb.sun_params[2] = spec_tan_half;
      uint32_t flags = 0u;
      if (in.drop_fake_fill) flags |= kRtSunFlagDropFakeFill;
      if (in.er_sun_skipped) flags |= kRtSunFlagErSunSkipped;
      if (in.enable_transmittance) flags |= kRtSunFlagTransmittance;
      std::memcpy(&cb.sun_params[3], &flags, sizeof(uint32_t));
      cb.trace_params[0] = use_trace ? hs.inst_count : 0u;
      cb.trace_params[1] = use_trace ? hs.geom_count : 0u;
      cb.trace_params[2] = debug_mode;
      const float max_d = (in.max_ray_dist <= 0.0f) ? 100000.0f : std::clamp(in.max_ray_dist, 1.0f, 100000.0f);
      std::memcpy(&cb.trace_params[3], &max_d, sizeof(uint32_t));
      cb.frame_params[0] = static_cast<uint32_t>(in.frame & 0xFFFFFFFFull);
      std::memcpy(&cb.frame_params[1], &shadow_tan_half, sizeof(uint32_t));
      const bool bias_from_er = std::isfinite(in.er_sun_ray_bias) && in.er_sun_ray_bias > 0.0f;
      const float culled_bias = bias_from_er ? std::clamp(in.er_sun_ray_bias, 0.0001f, 0.10f) : 0.007f;
      std::memcpy(&cb.frame_params[2], &culled_bias, sizeof(uint32_t));
      cb.frame_params[3] = in.native_instances_only ? 1u : 0u;
      cb.light_group_params[0] = light_group_count;
      last_culled_bias.store(culled_bias, std::memory_order_relaxed);
      last_bias_from_er.store(bias_from_er, std::memory_order_relaxed);

      std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));
      const D3D12_GPU_VIRTUAL_ADDRESS cb0_va = cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride;

      const D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {in.diff_rtv, in.spec_rtv};
      const D3D12_RECT sc = {
          static_cast<LONG>(std::floor(in.viewport.TopLeftX)),
          static_cast<LONG>(std::floor(in.viewport.TopLeftY)),
          static_cast<LONG>(std::ceil(in.viewport.TopLeftX + in.viewport.Width)),
          static_cast<LONG>(std::ceil(in.viewport.TopLeftY + in.viewport.Height)),
      };

      if (use_trace) {
        const uint32_t inc = hs.srv_inc;
        auto cpu_at = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE {
          return {pass_cpu.ptr + static_cast<SIZE_T>(i) * inc};
        };
        auto gpu_at = [&](uint32_t i) -> D3D12_GPU_DESCRIPTOR_HANDLE {
          return {pass_gpu.ptr + static_cast<UINT64>(i) * inc};
        };

        // t0: TLAS SRV
        WriteTlasSrv(device_, in.tlas_va, cpu_at(0));

        // t1..t5: scene buffers (t2/t3/t4 intentionally NULL so PS never touches unused buffers or NON_PIXEL palette!)
        WriteStructBufSrv(device_, hs.inst_to_geom_buf, hs.inst_count, sizeof(uint32_t), cpu_at(1));
        WriteStructBufSrv(device_, nullptr, 1u, sizeof(RtGeomMeta), cpu_at(2));
        WriteStructBufSrv(device_, nullptr, 1u, 16u, cpu_at(3));
        WriteNullSrv(device_, cpu_at(4), DXGI_FORMAT_R8G8B8A8_UNORM);
        WriteStructBufSrv(device_, hs.alpha_meta_buf, hs.geom_count, sizeof(RtAlphaMeta), cpu_at(5));

        // t6..t10: G-buffers + ER shadowAo
        WriteTex2DSrv(device_, in.gbuf0, ColorSrvFormat(in.gbuf0->GetDesc().Format), cpu_at(6));
        WriteTex2DSrv(device_, in.depth, DepthSrvFormat(in.depth->GetDesc().Format), cpu_at(7));
        WriteTex2DSrv(device_, in.gbuf1, ColorSrvFormat(in.gbuf1->GetDesc().Format), cpu_at(8));
        WriteTex2DSrv(device_, in.gbuf2, SrgbColorSrvFormat(in.gbuf2->GetDesc().Format), cpu_at(9));
        WriteTex2DSrv(device_, in.shadow_ao, ColorSrvFormat(in.shadow_ao->GetDesc().Format), cpu_at(10));

        // u0: debug output texture (null UAV when debug_mode == 0)
        if (debug_mode != 0u && debug_tex_ != nullptr) {
          WriteTex2DUav(device_, debug_tex_, DXGI_FORMAT_R8G8B8A8_UNORM, cpu_at(11));
          const D3D12_RESOURCE_BARRIER to_uav =
              Transition(debug_tex_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
          cmd->ResourceBarrier(1, &to_uav);
        } else {
          WriteTex2DUav(device_, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, cpu_at(11));
        }

        // b1: ER live cbLight CBV (hardware bounds-checked to cb_light_cbv_size)
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbvd = {};
        cbvd.BufferLocation = in.cb_light_va;
        cbvd.SizeInBytes = cb_light_cbv_size;
        device_->CreateConstantBufferView(&cbvd, cpu_at(12));

        ID3D12DescriptorHeap* heaps[1] = {hs.shared_heap};
        cmd->SetDescriptorHeaps(1, heaps);
        cmd->SetGraphicsRootSignature(root_sig_trace_);
        cmd->SetPipelineState(pso);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);
        cmd->RSSetViewports(1, &in.viewport);
        cmd->RSSetScissorRects(1, &sc);
        cmd->SetGraphicsRootConstantBufferView(0, cb0_va);
        cmd->SetGraphicsRootDescriptorTable(1, gpu_at(12));
        cmd->SetGraphicsRootDescriptorTable(2, gpu_at(0));
        cmd->SetGraphicsRootDescriptorTable(3, gpu_at(11));
        cmd->SetGraphicsRootDescriptorTable(4, hs.bindless_raw_gpu);
        cmd->SetGraphicsRootDescriptorTable(5, hs.bindless_textures_gpu);

        cmd->DrawInstanced(3, 1, 0, 0);

        if (debug_mode != 0u && debug_tex_ != nullptr) {
          const D3D12_RESOURCE_BARRIER to_srv =
              Transition(debug_tex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
          cmd->ResourceBarrier(1, &to_srv);
          debug_frame_ = in.frame;
        }
        traced_runs.fetch_add(1, std::memory_order_relaxed);
        last_traced_frame.store(in.frame, std::memory_order_relaxed);
      } else {
        const uint32_t desc_base = slot * kErVisDescsPerSlot;
        const D3D12_CPU_DESCRIPTOR_HANDLE cpu_base = {
            srv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + static_cast<SIZE_T>(desc_base) * srv_inc_};
        const D3D12_GPU_DESCRIPTOR_HANDLE gpu_base = {
            srv_heap_->GetGPUDescriptorHandleForHeapStart().ptr + static_cast<UINT64>(desc_base) * srv_inc_};

        D3D12_CONSTANT_BUFFER_VIEW_DESC cbvd = {};
        cbvd.BufferLocation = in.cb_light_va;
        cbvd.SizeInBytes = cb_light_cbv_size;
        device_->CreateConstantBufferView(&cbvd, {cpu_base.ptr + static_cast<SIZE_T>(0) * srv_inc_});

        WriteTex2DSrv(device_, in.gbuf0, ColorSrvFormat(in.gbuf0->GetDesc().Format),
                      {cpu_base.ptr + static_cast<SIZE_T>(1) * srv_inc_});
        WriteTex2DSrv(device_, in.depth, DepthSrvFormat(in.depth->GetDesc().Format),
                      {cpu_base.ptr + static_cast<SIZE_T>(2) * srv_inc_});
        WriteTex2DSrv(device_, in.gbuf1, ColorSrvFormat(in.gbuf1->GetDesc().Format),
                      {cpu_base.ptr + static_cast<SIZE_T>(3) * srv_inc_});
        WriteTex2DSrv(device_, in.gbuf2, SrgbColorSrvFormat(in.gbuf2->GetDesc().Format),
                      {cpu_base.ptr + static_cast<SIZE_T>(4) * srv_inc_});
        WriteTex2DSrv(device_, in.shadow_ao, ColorSrvFormat(in.shadow_ao->GetDesc().Format),
                      {cpu_base.ptr + static_cast<SIZE_T>(5) * srv_inc_});

        ID3D12DescriptorHeap* heaps[1] = {srv_heap_};
        cmd->SetDescriptorHeaps(1, heaps);
        cmd->SetGraphicsRootSignature(root_sig_er_);
        cmd->SetPipelineState(pso);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);
        cmd->RSSetViewports(1, &in.viewport);
        cmd->RSSetScissorRects(1, &sc);
        cmd->SetGraphicsRootConstantBufferView(0, cb0_va);
        cmd->SetGraphicsRootDescriptorTable(1, gpu_base);
        cmd->SetGraphicsRootDescriptorTable(2, {gpu_base.ptr + static_cast<UINT64>(1) * srv_inc_});

        cmd->DrawInstanced(3, 1, 0, 0);
      }

      last_was_traced.store(use_trace, std::memory_order_relaxed);
      last_angular_deg.store(shadow_diam_deg, std::memory_order_relaxed);
      runs.fetch_add(1, std::memory_order_relaxed);
      ok = true;
    }
  }
  for (IUnknown* u : to_release) {
    if (u != nullptr) u->Release();
  }
  return ok;
}

bool RtSun::TryGetDebugOutput(uint64_t frame, ID3D12Resource** out_res, DXGI_FORMAT* out_fmt, uint32_t* out_w,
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

std::string RtSun::Status() const {
  if (!ready_.load(std::memory_order_acquire)) {
    std::lock_guard lock(mutex_);
    return init_error_.empty() ? "not initialized" : ("error: " + init_error_);
  }
  char buf[128];
  const bool traced = last_was_traced.load(std::memory_order_relaxed);
  const float deg = last_angular_deg.load(std::memory_order_relaxed);
  if (traced) {
    const float bias_mm = last_culled_bias.load(std::memory_order_relaxed) * 1000.0f;
    const bool from_er = last_bias_from_er.load(std::memory_order_relaxed);
    std::snprintf(buf, sizeof(buf), "ready (RT %.2f deg, bias=%.1fmm %s, runs=%llu, rt=%llu)", deg, bias_mm,
                  from_er ? "ER" : "def", static_cast<unsigned long long>(runs.load()),
                  static_cast<unsigned long long>(traced_runs.load()));
  } else {
    std::snprintf(buf, sizeof(buf), "ready (ER vis, runs=%llu)", static_cast<unsigned long long>(runs.load()));
  }
  return buf;
}

}  // namespace erdlss
