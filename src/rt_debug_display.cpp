// SPDX-License-Identifier: MIT

#include "rt_debug_display.hpp"

#include <algorithm>
#include <climits>

#include "d3d12_util.hpp"
#include "kRtDebugDisplayPs.h"
#include "kRtDebugDisplayVs.h"

namespace erdlss {

const char* RtDebugDisplay::ViewName(RtDebugView view) {
  switch (view) {
    case RtDebugView::kOff: return "off";
    case RtDebugView::kSunRaw: return "sun-raw";
    case RtDebugView::kAoRaw: return "ao-raw";
    case RtDebugView::kMask: return "mask";
    case RtDebugView::kInstances: return "instances";
    case RtDebugView::kHitDist: return "hitdist";
    case RtDebugView::kAlpha: return "alpha";
    case RtDebugView::kMissing: return "missing";
    default: return "off";
  }
}

bool RtDebugDisplay::ParseView(const std::string& text, RtDebugView* out) {
  if (out == nullptr) return false;
  if (text == "off" || text == "0" || text == "none") {
    *out = RtDebugView::kOff;
    return true;
  }
  if (text == "sun-raw" || text == "sun" || text == "1") {
    *out = RtDebugView::kSunRaw;
    return true;
  }
  if (text == "ao-raw" || text == "ao" || text == "2") {
    *out = RtDebugView::kAoRaw;
    return true;
  }
  if (text == "mask" || text == "3") {
    *out = RtDebugView::kMask;
    return true;
  }
  if (text == "instances" || text == "inst" || text == "4") {
    *out = RtDebugView::kInstances;
    return true;
  }
  if (text == "hitdist" || text == "dist" || text == "5") {
    *out = RtDebugView::kHitDist;
    return true;
  }
  if (text == "alpha" || text == "layers" || text == "6") {
    *out = RtDebugView::kAlpha;
    return true;
  }
  if (text == "missing" || text == "miss" || text == "7") {
    *out = RtDebugView::kMissing;
    return true;
  }
  return false;
}

DXGI_FORMAT RtDebugDisplay::TypelessToRtvFormat(DXGI_FORMAT fmt) {
  return fmt == DXGI_FORMAT_R8_TYPELESS ? fmt : ColorSrvFormat(fmt);
}

bool RtDebugDisplay::Init(ID3D12Device* device) {
  if (Ready()) return true;
  if (device == nullptr) return false;
  device_ = device;

  const D3D12_DESCRIPTOR_RANGE srv = Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0);
  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[0].DescriptorTable = {1, &srv};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[1].Constants = {0, 0, 7};  // sourceSize(2), targetSize(2), colorSpace, mode, exposure
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

  const D3D12_ROOT_SIGNATURE_DESC rs = {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  rs_ = CreateRootSignature(device, rs);

  const D3D12_DESCRIPTOR_HEAP_DESC srv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots,
                                               D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
  const D3D12_DESCRIPTOR_HEAP_DESC rtv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kSlots, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                                               0};
  if (rs_ == nullptr || FAILED(device->CreateDescriptorHeap(&srv_desc, IID_PPV_ARGS(&srv_heap_))) ||
      FAILED(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtv_heap_)))) {
    status_ = "root signature or descriptor heap creation failed";
    Shutdown();
    return false;
  }
  srv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  rtv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  status_ = "ready";
  return true;
}

void RtDebugDisplay::Shutdown() {
  for (auto& [fmt, pso] : psos_) Release(pso);
  psos_.clear();
  Release(srv_heap_);
  Release(rtv_heap_);
  Release(rs_);
  device_ = nullptr;
}

ID3D12PipelineState* RtDebugDisplay::GetOrCreatePso(DXGI_FORMAT rtv_format, bool alpha_blend) {
  for (const auto& [key, pso] : psos_) {
    if (key.format == rtv_format && key.alpha_blend == alpha_blend) return pso;
  }
  if (device_ == nullptr || rs_ == nullptr) return nullptr;

  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = rs_;
  pso_desc.VS = {kRtDebugDisplayVs, sizeof(kRtDebugDisplayVs)};
  pso_desc.PS = {kRtDebugDisplayPs, sizeof(kRtDebugDisplayPs)};
  pso_desc.SampleMask = UINT_MAX;
  pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pso_desc.RasterizerState.DepthClipEnable = FALSE;
  pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pso_desc.SampleDesc.Count = 1;
  pso_desc.NumRenderTargets = 1;
  D3D12_RENDER_TARGET_BLEND_DESC& rt = pso_desc.BlendState.RenderTarget[0];
  rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  if (alpha_blend) {
    rt.BlendEnable = TRUE;
    rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
    rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    rt.BlendOp = D3D12_BLEND_OP_ADD;
    rt.SrcBlendAlpha = D3D12_BLEND_ONE;
    rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
    rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
  }
  pso_desc.RTVFormats[0] = rtv_format;
  ID3D12PipelineState* pso = nullptr;
  if (FAILED(device_->CreateGraphicsPipelineState(&pso_desc, IID_PPV_ARGS(&pso))) || pso == nullptr) {
    status_ = "PSO creation failed";
    return nullptr;
  }
  psos_.push_back({{rtv_format, alpha_blend}, pso});
  return pso;
}

bool RtDebugDisplay::Draw(ID3D12GraphicsCommandList* cmd, ID3D12Resource* back_buffer, ID3D12Resource* src,
                          DXGI_FORMAT src_fmt, uint32_t src_w, uint32_t src_h, uint32_t color_space,
                          RtDebugChannelMode mode, float exposure) {
  if (!Ready() || cmd == nullptr || back_buffer == nullptr || src == nullptr || src_w == 0 || src_h == 0) return false;

  const D3D12_RESOURCE_DESC bb = back_buffer->GetDesc();
  if (bb.Width == 0 || bb.Height == 0) return false;
  const DXGI_FORMAT rtv_fmt = TypelessToRtvFormat(bb.Format);
  const bool alpha_blend = (mode == RtDebugChannelMode::kAlphaOverlay);
  ID3D12PipelineState* const pso = GetOrCreatePso(rtv_fmt, alpha_blend);
  if (pso == nullptr) return false;

  // Trust ReShade's reported swapchain color space (Elden Ring uses R10G10B10A2_UNORM in SDR as well as HDR10 PQ).
  uint32_t cs = color_space;
  if (cs == 0u && rtv_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) cs = 2u;

  const uint32_t slot = next_++ % kSlots;
  D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu = srv_heap_->GetCPUDescriptorHandleForHeapStart();
  srv_cpu.ptr += static_cast<SIZE_T>(slot) * srv_increment_;
  D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu = srv_heap_->GetGPUDescriptorHandleForHeapStart();
  srv_gpu.ptr += static_cast<UINT64>(slot) * srv_increment_;

  WriteTex2DSrv(device_, src, ColorSrvFormat(src_fmt), srv_cpu);

  D3D12_CPU_DESCRIPTOR_HANDLE rtv_cpu = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  rtv_cpu.ptr += static_cast<SIZE_T>(slot) * rtv_increment_;
  D3D12_RENDER_TARGET_VIEW_DESC rv = {};
  rv.Format = rtv_fmt;
  rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
  device_->CreateRenderTargetView(back_buffer, &rv, rtv_cpu);

  const D3D12_RESOURCE_BARRIER to_rt =
      Transition(back_buffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
  cmd->ResourceBarrier(1, &to_rt);

  cmd->OMSetRenderTargets(1, &rtv_cpu, FALSE, nullptr);
  cmd->SetDescriptorHeaps(1, &srv_heap_);
  cmd->SetGraphicsRootSignature(rs_);
  cmd->SetPipelineState(pso);
  cmd->SetGraphicsRootDescriptorTable(0, srv_gpu);

  struct {
    uint32_t src_w, src_h, bb_w, bb_h, cs, mode;
    float exposure;
  } constants = {
      src_w, src_h, static_cast<uint32_t>(bb.Width), bb.Height, cs, static_cast<uint32_t>(mode),
      (exposure > 0.01f && exposure < 1000.0f) ? exposure : 12.0f,
  };
  cmd->SetGraphicsRoot32BitConstants(1, 7, &constants, 0);

  const D3D12_VIEWPORT vp = {0.0f, 0.0f, static_cast<float>(bb.Width), static_cast<float>(bb.Height), 0.0f, 1.0f};
  const D3D12_RECT scissor = {0, 0, static_cast<LONG>(bb.Width), static_cast<LONG>(bb.Height)};
  cmd->RSSetViewports(1, &vp);
  cmd->RSSetScissorRects(1, &scissor);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  cmd->DrawInstanced(3, 1, 0, 0);
  return true;
}

}  // namespace erdlss
