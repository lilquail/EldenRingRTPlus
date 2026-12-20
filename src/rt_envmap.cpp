// Directional Environment Radiance capture & mip/calibration implementation.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_envmap.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "d3d12_util.hpp"
#include "kRtEnvBakePs.h"
#include "kRtEnvBakeVs.h"
#include "kRtEnvCalibrateCs.h"
#include "kRtEnvDownsampleCs.h"

namespace erdlss {

namespace {

constexpr DXGI_FORMAT kEnvCubeFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
constexpr uint32_t kCbStride = 256;
constexpr uint32_t kCalibBytes = 32;
constexpr D3D12_RESOURCE_STATES kAllSrv =
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

struct alignas(16) RtEnvBakeCB {
  float env_conv_row0[4];  // xyz = row0, w = interpRatio
  float env_conv_row1[4];  // xyz = row1, w = colorScale
  float env_conv_row2[4];  // xyz = row2, w = blendAlpha
  uint32_t face_and_flags[4];
};
static_assert(sizeof(RtEnvBakeCB) <= kCbStride);

struct alignas(16) RtEnvFinalCB {
  float sh_lum[4];
  uint32_t dims[4];
};
static_assert(sizeof(RtEnvFinalCB) <= kCbStride);

DXGI_FORMAT CubeSrvFormat(DXGI_FORMAT fmt) {
  if (fmt == DXGI_FORMAT_BC6H_TYPELESS) return DXGI_FORMAT_BC6H_UF16;
  return ColorSrvFormat(fmt);
}

void WriteTex2DArrayMipSrv(ID3D12Device* dev, ID3D12Resource* res, uint32_t mip, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
  d.Format = kEnvCubeFormat;
  d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  d.Texture2DArray.MostDetailedMip = mip;
  d.Texture2DArray.MipLevels = 1;
  d.Texture2DArray.FirstArraySlice = 0;
  d.Texture2DArray.ArraySize = 6;
  dev->CreateShaderResourceView(res, &d, dst);
}

void WriteTex2DArrayMipUav(ID3D12Device* dev, ID3D12Resource* res, uint32_t mip, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
  d.Format = kEnvCubeFormat;
  d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
  d.Texture2DArray.MipSlice = mip;
  d.Texture2DArray.FirstArraySlice = 0;
  d.Texture2DArray.ArraySize = 6;
  dev->CreateUnorderedAccessView(res, nullptr, &d, dst);
}

ID3D12RootSignature* CreateBakeRootSig(ID3D12Device* dev) {
  D3D12_DESCRIPTOR_RANGE range = {};
  range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  range.NumDescriptors = 2;  // t0, t1
  range.BaseShaderRegister = 0;
  range.OffsetInDescriptorsFromTableStart = 0;

  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[0].Descriptor = {0, 0};  // b0
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {1, &range};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

  const D3D12_STATIC_SAMPLER_DESC samp =
      MakeStaticSampler(0, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_SHADER_VISIBILITY_PIXEL);

  D3D12_ROOT_SIGNATURE_DESC desc = {};
  desc.NumParameters = 2;
  desc.pParameters = params;
  desc.NumStaticSamplers = 1;
  desc.pStaticSamplers = &samp;
  return CreateRootSignature(dev, desc);
}

ID3D12PipelineState* CreateBakePso(ID3D12Device* dev, ID3D12RootSignature* rs, bool blend) {
  D3D12_GRAPHICS_PIPELINE_STATE_DESC p = {};
  p.pRootSignature = rs;
  p.VS = {kRtEnvBakeVs, sizeof(kRtEnvBakeVs)};
  p.PS = {kRtEnvBakePs, sizeof(kRtEnvBakePs)};
  p.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  if (blend) {
    p.BlendState.RenderTarget[0].BlendEnable = TRUE;
    p.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    p.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    p.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    p.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
    p.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
    p.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
  }
  p.SampleMask = UINT_MAX;
  p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  p.NumRenderTargets = 1;
  p.RTVFormats[0] = kEnvCubeFormat;
  p.SampleDesc.Count = 1;
  ID3D12PipelineState* pso = nullptr;
  dev->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&pso));
  return pso;
}

ID3D12RootSignature* CreateFinalRootSig(ID3D12Device* dev) {
  D3D12_DESCRIPTOR_RANGE ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 2;  // t0..t1 (only t0 used; keeps slot layout uniform)
  ranges[0].BaseShaderRegister = 0;
  ranges[0].OffsetInDescriptorsFromTableStart = 0;

  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 2;  // u0, u1
  ranges[1].BaseShaderRegister = 0;
  ranges[1].OffsetInDescriptorsFromTableStart = 2;

  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[0].Descriptor = {0, 0};  // b0
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2, ranges};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  D3D12_ROOT_SIGNATURE_DESC desc = {};
  desc.NumParameters = 2;
  desc.pParameters = params;
  return CreateRootSignature(dev, desc);
}

}  // namespace

bool RtEnvMap::Init(ID3D12Device* device) {
  std::lock_guard lock(mutex_);
  if (ready_.load(std::memory_order_relaxed)) return true;
  if (device == nullptr) {
    init_error_ = "null device";
    return false;
  }
  device_ = device;

  bake_rs_ = CreateBakeRootSig(device_);
  if (bake_rs_ == nullptr) {
    init_error_ = "bake root sig failed";
    return false;
  }
  bake_replace_pso_ = CreateBakePso(device_, bake_rs_, false);
  bake_blend_pso_ = CreateBakePso(device_, bake_rs_, true);
  if (bake_replace_pso_ == nullptr || bake_blend_pso_ == nullptr) {
    init_error_ = "bake PSO failed";
    return false;
  }

  final_rs_ = CreateFinalRootSig(device_);
  if (final_rs_ == nullptr) {
    init_error_ = "final root sig failed";
    return false;
  }
  downsample_pso_ = CreateComputePso(device_, final_rs_, kRtEnvDownsampleCs, sizeof(kRtEnvDownsampleCs));
  calibrate_pso_ = CreateComputePso(device_, final_rs_, kRtEnvCalibrateCs, sizeof(kRtEnvCalibrateCs));
  if (downsample_pso_ == nullptr || calibrate_pso_ == nullptr) {
    init_error_ = "final compute PSO failed";
    return false;
  }

  // Owned 128x128x6 R16G16B16A16_FLOAT 5-mip cubemap (~1.0 MB): mip 0 is rendered directly by PSEnvBake
  // and mips 1..4 are box-filtered in-place by CSEnvDownsample (zero extra cubemap or copy!).
  const D3D12_HEAP_PROPERTIES def_hp = {D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC cd = {};
  cd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  cd.Width = kFaceSize;
  cd.Height = kFaceSize;
  cd.DepthOrArraySize = 6;
  cd.MipLevels = kMipCount;
  cd.Format = kEnvCubeFormat;
  cd.SampleDesc.Count = 1;
  cd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cd, kAllSrv, nullptr,
                                              IID_PPV_ARGS(&env_cube_)))) {
    init_error_ = "env cube alloc failed";
    return false;
  }
  env_cube_->SetName(L"ERDLSS RtEnvMap Cube");

  env_calib_ = CreateBuffer(device_, kCalibBytes, D3D12_HEAP_TYPE_DEFAULT, kAllSrv,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"ERDLSS RtEnvMap Calib");
  if (env_calib_ == nullptr) {
    init_error_ = "env calib buffer alloc failed";
    return false;
  }

  D3D12_DESCRIPTOR_HEAP_DESC rh = {};
  rh.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  rh.NumDescriptors = 6;
  if (FAILED(device_->CreateDescriptorHeap(&rh, IID_PPV_ARGS(&rtv_heap_)))) {
    init_error_ = "rtv heap failed";
    return false;
  }
  rtv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv_h = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  for (uint32_t f = 0; f < 6; ++f) {
    D3D12_RENDER_TARGET_VIEW_DESC rd = {};
    rd.Format = kEnvCubeFormat;
    rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
    rd.Texture2DArray.MipSlice = 0;
    rd.Texture2DArray.FirstArraySlice = f;
    rd.Texture2DArray.ArraySize = 1;
    device_->CreateRenderTargetView(env_cube_, &rd, rtv_h);
    rtv_h.ptr += rtv_inc_;
  }

  D3D12_DESCRIPTOR_HEAP_DESC sh = {};
  sh.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  sh.NumDescriptors = kRingSlots * kDescriptorsPerSlot;
  sh.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  if (FAILED(device_->CreateDescriptorHeap(&sh, IID_PPV_ARGS(&srv_ring_)))) {
    init_error_ = "srv ring failed";
    return false;
  }
  srv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

  cb_ring_ = CreateBuffer(device_, static_cast<UINT64>(kRingSlots) * kCbStride, D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
  if (cb_ring_ == nullptr) {
    init_error_ = "cb ring failed";
    return false;
  }
  void* mapped = nullptr;
  const D3D12_RANGE zero_range = {0, 0};
  if (FAILED(cb_ring_->Map(0, &zero_range, &mapped)) || mapped == nullptr) {
    init_error_ = "cb ring map failed";
    return false;
  }
  cb_mapped_ = static_cast<uint8_t*>(mapped);

  ready_.store(true, std::memory_order_release);
  return true;
}

void RtEnvMap::Shutdown() {
  DeferredReleaseList to_release;
  std::lock_guard lock(mutex_);
  ready_.store(false, std::memory_order_release);
  if (cb_ring_ != nullptr) {
    cb_ring_->Unmap(0, nullptr);
    to_release.Take(cb_ring_);
    cb_mapped_ = nullptr;
  }
  to_release.Take(srv_ring_);
  to_release.Take(rtv_heap_);
  to_release.Take(env_calib_);
  to_release.Take(env_cube_);
  to_release.Take(calibrate_pso_);
  to_release.Take(downsample_pso_);
  to_release.Take(final_rs_);
  to_release.Take(bake_blend_pso_);
  to_release.Take(bake_replace_pso_);
  to_release.Take(bake_rs_);
  device_ = nullptr;
  baked_frame_ = 0;
  baked_regions_this_frame_ = 0;
  finalized_frame_ = 0;
  std::memset(accum_sh_lum_, 0, sizeof(accum_sh_lum_));
}

uint32_t RtEnvMap::AllocRingSlotLocked() {
  const uint32_t s = ring_next_;
  ring_next_ = (ring_next_ + 1u) % kRingSlots;
  return s;
}

bool RtEnvMap::RecordRegion(ID3D12GraphicsCommandList* cmd, const RtEnvRegionInputs& in) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr || in.cube0 == nullptr) return false;
  const D3D12_RESOURCE_DESC d0 = in.cube0->GetDesc();
  if (d0.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d0.DepthOrArraySize != 6) return false;
  bool use_cube1 = false;
  DXGI_FORMAT fmt1 = DXGI_FORMAT_R16G16B16A16_FLOAT;
  if (in.cube1 != nullptr) {
    const D3D12_RESOURCE_DESC d1 = in.cube1->GetDesc();
    if (d1.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d1.DepthOrArraySize == 6) {
      use_cube1 = true;
      fmt1 = CubeSrvFormat(d1.Format);
    }
  }
  const DXGI_FORMAT fmt0 = CubeSrvFormat(d0.Format);

  std::lock_guard lock(mutex_);
  const bool first_on_frame = (in.frame != baked_frame_);
  const float alpha = first_on_frame ? 1.0f : std::clamp(in.blend_alpha, 0.0f, 1.0f);
  if (!first_on_frame && alpha <= 0.001f) return false;

  if (first_on_frame) {
    baked_frame_ = in.frame;
    baked_regions_this_frame_ = 1u;
    std::memcpy(accum_sh_lum_, in.sh_lum, sizeof(accum_sh_lum_));
  } else {
    ++baked_regions_this_frame_;
    for (int i = 0; i < 4; ++i) accum_sh_lum_[i] = accum_sh_lum_[i] * (1.0f - alpha) + in.sh_lum[i] * alpha;
  }

  // Transition mip 0 of all 6 faces of env_cube_ (ALL_SRV -> RENDER_TARGET).
  D3D12_RESOURCE_BARRIER to_rt[6];
  for (uint32_t f = 0; f < 6; ++f) {
    to_rt[f] = {};
    to_rt[f].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_rt[f].Transition.pResource = env_cube_;
    to_rt[f].Transition.Subresource = f * kMipCount;
    to_rt[f].Transition.StateBefore = kAllSrv;
    to_rt[f].Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
  }
  cmd->ResourceBarrier(6, to_rt);

  const uint32_t srv_slot = AllocRingSlotLocked();
  D3D12_CPU_DESCRIPTOR_HANDLE scpu = srv_ring_->GetCPUDescriptorHandleForHeapStart();
  scpu.ptr += static_cast<SIZE_T>(srv_slot) * kDescriptorsPerSlot * srv_inc_;
  D3D12_GPU_DESCRIPTOR_HANDLE sgpu = srv_ring_->GetGPUDescriptorHandleForHeapStart();
  sgpu.ptr += static_cast<UINT64>(srv_slot) * kDescriptorsPerSlot * srv_inc_;
  WriteCubeSrv(device_, in.cube0, fmt0, scpu);
  scpu.ptr += srv_inc_;
  WriteCubeSrv(device_, use_cube1 ? in.cube1 : in.cube0, use_cube1 ? fmt1 : fmt0, scpu);

  const D3D12_VIEWPORT vp = {0.0f, 0.0f, static_cast<float>(kFaceSize), static_cast<float>(kFaceSize), 0.0f, 1.0f};
  const D3D12_RECT sc = {0, 0, static_cast<LONG>(kFaceSize), static_cast<LONG>(kFaceSize)};
  cmd->RSSetViewports(1, &vp);
  cmd->RSSetScissorRects(1, &sc);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  cmd->SetDescriptorHeaps(1, &srv_ring_);
  cmd->SetGraphicsRootSignature(bake_rs_);
  cmd->SetPipelineState(first_on_frame ? bake_replace_pso_ : bake_blend_pso_);
  cmd->SetGraphicsRootDescriptorTable(1, sgpu);

  const float scale = std::clamp(in.color_scale, 0.0f, 16.0f);
  const float interp = std::clamp(in.interp_ratio, 0.0f, 1.0f);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  for (uint32_t f = 0; f < 6; ++f) {
    const uint32_t cslot = AllocRingSlotLocked();
    RtEnvBakeCB cb = {};
    cb.env_conv_row0[0] = in.env_conv[0];
    cb.env_conv_row0[1] = in.env_conv[1];
    cb.env_conv_row0[2] = in.env_conv[2];
    cb.env_conv_row0[3] = interp;
    cb.env_conv_row1[0] = in.env_conv[4];
    cb.env_conv_row1[1] = in.env_conv[5];
    cb.env_conv_row1[2] = in.env_conv[6];
    cb.env_conv_row1[3] = scale;
    cb.env_conv_row2[0] = in.env_conv[8];
    cb.env_conv_row2[1] = in.env_conv[9];
    cb.env_conv_row2[2] = in.env_conv[10];
    cb.env_conv_row2[3] = alpha;
    cb.face_and_flags[0] = f;
    cb.face_and_flags[1] = use_cube1 ? 1u : 0u;
    std::memcpy(cb_mapped_ + static_cast<size_t>(cslot) * kCbStride, &cb, sizeof(cb));

    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    cmd->SetGraphicsRootConstantBufferView(0, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(cslot) * kCbStride);
    cmd->DrawInstanced(3, 1, 0, 0);
    rtv.ptr += rtv_inc_;
  }

  D3D12_RESOURCE_BARRIER to_srv[6];
  for (uint32_t f = 0; f < 6; ++f) {
    to_srv[f] = {};
    to_srv[f].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_srv[f].Transition.pResource = env_cube_;
    to_srv[f].Transition.Subresource = f * kMipCount;
    to_srv[f].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    to_srv[f].Transition.StateAfter = kAllSrv;
  }
  cmd->ResourceBarrier(6, to_srv);

  region_bakes.fetch_add(1, std::memory_order_relaxed);
  last_frame_regions.store(baked_regions_this_frame_, std::memory_order_relaxed);
  return true;
}

bool RtEnvMap::Finalize(ID3D12GraphicsCommandList* cmd, uint64_t frame) {
  if (!ready_.load(std::memory_order_acquire) || cmd == nullptr) return false;
  std::lock_guard lock(mutex_);
  if (baked_frame_ == 0 || frame > baked_frame_ + 4u) return false;
  if (finalized_frame_ == frame) return true;

  cmd->SetDescriptorHeaps(1, &srv_ring_);
  cmd->SetComputeRootSignature(final_rs_);
  cmd->SetPipelineState(downsample_pso_);

  // Generate mips 1..4 on our owned env_cube_ (64 -> 32 -> 16 -> 8).
  for (uint32_t dst_mip = 1; dst_mip < kMipCount; ++dst_mip) {
    const uint32_t dst_size = kFaceSize >> dst_mip;
    D3D12_RESOURCE_BARRIER to_uav[6];
    for (uint32_t f = 0; f < 6; ++f) {
      to_uav[f] = {};
      to_uav[f].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      to_uav[f].Transition.pResource = env_cube_;
      to_uav[f].Transition.Subresource = dst_mip + f * kMipCount;
      to_uav[f].Transition.StateBefore = kAllSrv;
      to_uav[f].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    cmd->ResourceBarrier(6, to_uav);

    const uint32_t slot = AllocRingSlotLocked();
    RtEnvFinalCB cb = {};
    cb.dims[0] = dst_size;
    cb.dims[1] = dst_mip - 1u;
    std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));

    D3D12_CPU_DESCRIPTOR_HANDLE cpu = srv_ring_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(slot) * kDescriptorsPerSlot * srv_inc_;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = srv_ring_->GetGPUDescriptorHandleForHeapStart();
    gpu.ptr += static_cast<UINT64>(slot) * kDescriptorsPerSlot * srv_inc_;
    WriteTex2DArrayMipSrv(device_, env_cube_, dst_mip - 1u, cpu);
    cpu.ptr += srv_inc_;
    WriteTex2DArrayMipSrv(device_, env_cube_, dst_mip - 1u, cpu);
    cpu.ptr += srv_inc_;
    WriteTex2DArrayMipUav(device_, env_cube_, dst_mip, cpu);
    cpu.ptr += srv_inc_;
    WriteRawBufUav(device_, nullptr, 1u, cpu);

    cmd->SetComputeRootConstantBufferView(0, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride);
    cmd->SetComputeRootDescriptorTable(1, gpu);
    cmd->Dispatch((dst_size + 7u) / 8u, (dst_size + 7u) / 8u, 6u);

    D3D12_RESOURCE_BARRIER to_srv[6];
    for (uint32_t f = 0; f < 6; ++f) {
      to_srv[f] = {};
      to_srv[f].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      to_srv[f].Transition.pResource = env_cube_;
      to_srv[f].Transition.Subresource = dst_mip + f * kMipCount;
      to_srv[f].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      to_srv[f].Transition.StateAfter = kAllSrv;
    }
    cmd->ResourceBarrier(6, to_srv);
  }

  // Integrate mip 4 (8x8x6) -> env_calib_ (diffScale matching ER's blended region g_ivShLuminance).
  const D3D12_RESOURCE_BARRIER cal_to_uav = Transition(env_calib_, kAllSrv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd->ResourceBarrier(1, &cal_to_uav);

  const uint32_t cslot = AllocRingSlotLocked();
  RtEnvFinalCB ccb = {};
  std::memcpy(ccb.sh_lum, accum_sh_lum_, sizeof(ccb.sh_lum));
  ccb.dims[0] = kFaceSize >> (kMipCount - 1u);
  ccb.dims[1] = kMipCount - 1u;
  std::memcpy(cb_mapped_ + static_cast<size_t>(cslot) * kCbStride, &ccb, sizeof(ccb));

  D3D12_CPU_DESCRIPTOR_HANDLE ccpu = srv_ring_->GetCPUDescriptorHandleForHeapStart();
  ccpu.ptr += static_cast<SIZE_T>(cslot) * kDescriptorsPerSlot * srv_inc_;
  D3D12_GPU_DESCRIPTOR_HANDLE cgpu = srv_ring_->GetGPUDescriptorHandleForHeapStart();
  cgpu.ptr += static_cast<UINT64>(cslot) * kDescriptorsPerSlot * srv_inc_;
  WriteTex2DArrayMipSrv(device_, env_cube_, kMipCount - 1u, ccpu);
  ccpu.ptr += srv_inc_;
  WriteTex2DArrayMipSrv(device_, env_cube_, kMipCount - 1u, ccpu);
  ccpu.ptr += srv_inc_;
  WriteTex2DArrayMipUav(device_, nullptr, 0u, ccpu);
  ccpu.ptr += srv_inc_;
  WriteRawBufUav(device_, env_calib_, kCalibBytes / 4u, ccpu);

  cmd->SetPipelineState(calibrate_pso_);
  cmd->SetComputeRootConstantBufferView(0, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(cslot) * kCbStride);
  cmd->SetComputeRootDescriptorTable(1, cgpu);
  cmd->Dispatch(1u, 1u, 1u);

  const D3D12_RESOURCE_BARRIER cal_to_srv = Transition(env_calib_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAllSrv);
  cmd->ResourceBarrier(1, &cal_to_srv);

  finalized_frame_ = frame;
  return true;
}

bool RtEnvMap::TryGetView(uint64_t frame, RtEnvMapView* out) const {
  if (out == nullptr || !ready_.load(std::memory_order_acquire)) return false;
  std::lock_guard lock(mutex_);
  if (finalized_frame_ == 0 || env_cube_ == nullptr || env_calib_ == nullptr) return false;
  if (frame > finalized_frame_ + 4u || frame > baked_frame_ + 4u) return false;
  out->env_cube = env_cube_;
  out->env_calib = env_calib_;
  out->frame = finalized_frame_;
  out->valid = true;
  return true;
}

std::string RtEnvMap::Status() const {
  if (!ready_.load(std::memory_order_acquire)) return init_error_.empty() ? "not initialized" : init_error_;
  char buf[128];
  std::snprintf(buf, sizeof(buf), "ready (ER cube, 128x128x6, bakes=%llu, regions/f=%u)",
                static_cast<unsigned long long>(region_bakes.load(std::memory_order_relaxed)),
                last_frame_regions.load(std::memory_order_relaxed));
  return buf;
}

}  // namespace erdlss
