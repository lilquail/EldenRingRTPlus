// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_category_map.hpp"

#include <cstring>
#include <string_view>

#include "d3d12_util.hpp"
#include "kRtCatPs0.h"
#include "kRtCatPs0Dxil.h"
#include "kRtCatPs1.h"
#include "kRtCatPs1Dxil.h"
#include "kRtCatPs2.h"
#include "kRtCatPs2Dxil.h"
#include "kRtCatPs3.h"
#include "kRtCatPs3Dxil.h"
#include "kRtCatPs4.h"
#include "kRtCatPs4Dxil.h"
#include "kRtCatPs5.h"
#include "kRtCatPs5Dxil.h"

namespace erdlss {

RtDrawCategory RtCategoryMap::ClassifyMaterial(const std::string& name) {
  if (name.empty()) return RtDrawCategory::kOther;
  if (name.find("SpeedTree") != std::string::npos) return RtDrawCategory::kSpeedTree;
  // DLC directional grass uses a rigid VS, including the [Far_ColorAdjust] variant.
  for (const char* key : {"Grass", "[directional_grass]", "Vesitation", "[Sway]", "WorldTree_Leaves"}) {
    if (name.find(key) != std::string::npos) return RtDrawCategory::kGrass;
  }
  if (name.find("_Skin") != std::string::npos || name.rfind("C[", 0) == 0 || name.rfind("P[", 0) == 0) {
    return RtDrawCategory::kCharacter;
  }
  for (const char* key : {"[Mb", "MultiBlend", "Terrain", "Ground", "Land", "_Field", "Snow", "Water", "Road"}) {
    if (name.find(key) != std::string::npos) return RtDrawCategory::kTerrain;
  }
  return RtDrawCategory::kProp;
}

const char* RtCategoryMap::CategoryName(RtDrawCategory cat) {
  switch (cat) {
    case RtDrawCategory::kGrass: return "Grass";
    case RtDrawCategory::kSpeedTree: return "Tree";
    case RtDrawCategory::kCharacter: return "Char";
    case RtDrawCategory::kTerrain: return "Terr";
    case RtDrawCategory::kProp: return "Prop";
    default: return "Other";
  }
}

bool RtCategoryMap::IsDxilBytecode(const std::vector<uint8_t>& bytes) {
  // DXBC container header: "DXBC" (4), hash (16), version (4), total size (4), chunk count (4), chunk offsets...
  if (bytes.size() < 32 || std::memcmp(bytes.data(), "DXBC", 4) != 0) return false;
  uint32_t chunk_count = 0;
  std::memcpy(&chunk_count, bytes.data() + 28, sizeof(chunk_count));
  if (chunk_count > 64u || 32u + chunk_count * 4u > bytes.size()) return false;
  for (uint32_t i = 0; i < chunk_count; ++i) {
    uint32_t offset = 0;
    std::memcpy(&offset, bytes.data() + 32u + i * 4u, sizeof(offset));
    if (offset + 4u <= bytes.size() && std::memcmp(bytes.data() + offset, "DXIL", 4) == 0) return true;
  }
  return false;
}

D3D12_SHADER_BYTECODE RtCategoryMap::PixelShaderFor(RtDrawCategory cat, bool dxil) {
  switch (cat) {
    case RtDrawCategory::kGrass:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs1Dxil, sizeof(kRtCatPs1Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs1, sizeof(kRtCatPs1)};
    case RtDrawCategory::kSpeedTree:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs2Dxil, sizeof(kRtCatPs2Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs2, sizeof(kRtCatPs2)};
    case RtDrawCategory::kCharacter:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs3Dxil, sizeof(kRtCatPs3Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs3, sizeof(kRtCatPs3)};
    case RtDrawCategory::kTerrain:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs4Dxil, sizeof(kRtCatPs4Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs4, sizeof(kRtCatPs4)};
    case RtDrawCategory::kProp:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs5Dxil, sizeof(kRtCatPs5Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs5, sizeof(kRtCatPs5)};
    default:
      return dxil ? D3D12_SHADER_BYTECODE{kRtCatPs0Dxil, sizeof(kRtCatPs0Dxil)}
                  : D3D12_SHADER_BYTECODE{kRtCatPs0, sizeof(kRtCatPs0)};
  }
}

void RtCategoryMap::Shutdown() {
  DeferredReleaseList to_release;
  {
    std::unique_lock lock(pipe_mutex_);
    for (auto& [h, e] : pipelines_) {
      to_release.Take(e.tag_pso);
      to_release.Take(e.desc.root_signature);
    }
    pipelines_.clear();
  }
  {
    std::lock_guard lock(tex_mutex_);
    to_release.Take(cat_tex_);
    to_release.Take(rtv_heap_);
    cat_rtv_ = {};
    rtv_inc_ = 0;
    rtv_slot_ = 0;
    width_ = height_ = 0;
    retired_.DrainInto(&to_release.items);
  }
}

void RtCategoryMap::RegisterPipeline(uint64_t pipeline_handle, RtCategoryPipelineDesc desc) {
  if (pipeline_handle == 0 || desc.root_signature == nullptr || desc.vs.empty()) return;
  desc.root_signature->AddRef();
  ID3D12PipelineState* old_pso = nullptr;
  DeferredReleaseList to_release;
  {
    std::unique_lock lock(pipe_mutex_);
    auto it = pipelines_.find(pipeline_handle);
    if (it != pipelines_.end()) {
      old_pso = it->second.tag_pso;
      to_release.Take(it->second.desc.root_signature);
      it->second.tag_pso = nullptr;
      it->second.desc = std::move(desc);
      it->second.build_failed = false;
    } else {
      pipelines_.emplace(pipeline_handle, Entry{std::move(desc), nullptr, false});
    }
  }
  if (old_pso != nullptr) {
    std::lock_guard lock(tex_mutex_);
    retired_.Push(last_frame_.load(std::memory_order_relaxed), old_pso);
  }
}

void RtCategoryMap::UnregisterPipeline(uint64_t pipeline_handle) {
  if (pipeline_handle == 0) return;
  ID3D12PipelineState* old_pso = nullptr;
  DeferredReleaseList to_release;
  {
    std::unique_lock lock(pipe_mutex_);
    auto it = pipelines_.find(pipeline_handle);
    if (it != pipelines_.end()) {
      old_pso = it->second.tag_pso;
      to_release.Take(it->second.desc.root_signature);
      pipelines_.erase(it);
    }
  }
  if (old_pso != nullptr) {
    std::lock_guard lock(tex_mutex_);
    retired_.Push(last_frame_.load(std::memory_order_relaxed), old_pso);
  }
}

ID3D12PipelineState* RtCategoryMap::GetOrCreateTagPso(ID3D12Device* device, uint64_t pipeline_handle) {
  if (device == nullptr || pipeline_handle == 0) return nullptr;
  {
    std::shared_lock lock(pipe_mutex_);
    const auto it = pipelines_.find(pipeline_handle);
    if (it == pipelines_.end() || it->second.build_failed) return nullptr;
    if (it->second.tag_pso != nullptr) return it->second.tag_pso;
  }

  // Upgrade to unique lock and compile lazily on first draw while `rtview missing` is active.
  DeferredReleaseList to_release;
  std::unique_lock lock(pipe_mutex_);
  auto it = pipelines_.find(pipeline_handle);
  if (it == pipelines_.end() || it->second.build_failed) return nullptr;
  if (it->second.tag_pso != nullptr) return it->second.tag_pso;

  Entry& e = it->second;
  std::vector<D3D12_INPUT_ELEMENT_DESC> il = e.desc.elements;
  for (size_t i = 0; i < il.size() && i < e.desc.semantics.size(); ++i) {
    il[i].SemanticName = e.desc.semantics[i].c_str();
  }

  const bool dxil = IsDxilBytecode(e.desc.vs);
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = e.desc.root_signature;
  pso_desc.VS = {e.desc.vs.data(), e.desc.vs.size()};
  pso_desc.PS = PixelShaderFor(e.desc.category, dxil);
  if (!e.desc.hs.empty()) pso_desc.HS = {e.desc.hs.data(), e.desc.hs.size()};
  if (!e.desc.ds.empty()) pso_desc.DS = {e.desc.ds.data(), e.desc.ds.size()};
  if (!e.desc.gs.empty()) pso_desc.GS = {e.desc.gs.data(), e.desc.gs.size()};
  pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED;
  pso_desc.SampleMask = e.desc.sample_mask;
  pso_desc.RasterizerState = e.desc.rasterizer;
  pso_desc.DepthStencilState.DepthEnable = TRUE;
  pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
  pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
  pso_desc.DepthStencilState.StencilEnable = FALSE;
  pso_desc.InputLayout = {il.data(), static_cast<UINT>(il.size())};
  pso_desc.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
  pso_desc.PrimitiveTopologyType = e.desc.topology;
  pso_desc.NumRenderTargets = 1;
  pso_desc.RTVFormats[0] = DXGI_FORMAT_R8_UNORM;
  pso_desc.DSVFormat = e.desc.dsv_format;
  pso_desc.SampleDesc.Count = e.desc.sample_count > 0 ? e.desc.sample_count : 1;

  ID3D12PipelineState* pso = nullptr;
  if (FAILED(device->CreateGraphicsPipelineState(&pso_desc, IID_PPV_ARGS(&pso))) || pso == nullptr) {
    e.build_failed = true;
    to_release.Take(e.desc.root_signature);
    ++pso_failures;
    return nullptr;
  }
  e.tag_pso = pso;
  to_release.Take(e.desc.root_signature);
  e.desc.vs.clear();
  e.desc.vs.shrink_to_fit();
  e.desc.hs.clear();
  e.desc.hs.shrink_to_fit();
  e.desc.ds.clear();
  e.desc.ds.shrink_to_fit();
  e.desc.gs.clear();
  e.desc.gs.shrink_to_fit();
  e.desc.elements.clear();
  e.desc.elements.shrink_to_fit();
  e.desc.semantics.clear();
  e.desc.semantics.shrink_to_fit();
  ++psos_compiled;
  return pso;
}

void RtCategoryMap::CollectRetired(uint64_t frame) {
  DeferredReleaseList to_release;
  std::lock_guard lock(tex_mutex_);
  retired_.CollectInto(frame, kRetireFrames, &to_release.items);
}

bool RtCategoryMap::EnsureTextureLocked(ID3D12Device* device, uint32_t width, uint32_t height, uint64_t frame) {
  if (device == nullptr || width == 0 || height == 0) return false;
  if (cat_tex_ != nullptr && rtv_heap_ != nullptr && width_ == width && height_ == height) return true;
  if (cat_tex_ != nullptr) {
    retired_.Push(frame, cat_tex_);
    cat_tex_ = nullptr;
  }
  width_ = height_ = 0;
  if (rtv_heap_ == nullptr) {
    const D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvSlots, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    if (FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap_))) || rtv_heap_ == nullptr) return false;
    rtv_inc_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    rtv_slot_ = 0;
  }

  D3D12_HEAP_PROPERTIES hp = {};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC td = {};
  td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  td.Width = width;
  td.Height = height;
  td.DepthOrArraySize = 1;
  td.MipLevels = 1;
  td.Format = DXGI_FORMAT_R8_UNORM;
  td.SampleDesc.Count = 1;
  td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

  D3D12_CLEAR_VALUE cv = {};
  cv.Format = DXGI_FORMAT_R8_UNORM;

  ID3D12Resource* tex = nullptr;
  if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv,
                                             IID_PPV_ARGS(&tex))) ||
      tex == nullptr) {
    return false;
  }
  // Advance the RTV ring slot on resize so in-flight command lists referencing an older texture keep a valid RTV.
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  rtv.ptr += static_cast<SIZE_T>(rtv_slot_ % kRtvSlots) * static_cast<SIZE_T>(rtv_inc_);
  rtv_slot_ = (rtv_slot_ + 1u) % kRtvSlots;
  D3D12_RENDER_TARGET_VIEW_DESC rv = {};
  rv.Format = DXGI_FORMAT_R8_UNORM;
  rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
  device->CreateRenderTargetView(tex, &rv, rtv);

  cat_tex_ = tex;
  cat_rtv_ = rtv;
  width_ = width;
  height_ = height;
  return true;
}

bool RtCategoryMap::TagDraw(ID3D12Device* device, ID3D12GraphicsCommandList* cmd, uint64_t pipeline_handle,
                            D3D12_CPU_DESCRIPTOR_HANDLE game_dsv, uint32_t width, uint32_t height, uint64_t frame,
                            uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                            uint32_t first_instance, bool emit_game_draw_first) {
  if (device == nullptr || cmd == nullptr || game_dsv.ptr == 0 || index_count == 0 || instance_count == 0) return false;
  ID3D12PipelineState* const tag_pso = GetOrCreateTagPso(device, pipeline_handle);
  if (tag_pso == nullptr) return false;

  D3D12_CPU_DESCRIPTOR_HANDLE rtv{};
  last_frame_.store(frame, std::memory_order_relaxed);
  {
    DeferredReleaseList to_release;
    std::lock_guard lock(tex_mutex_);
    retired_.CollectInto(frame, kRetireFrames, &to_release.items);
    if (!EnsureTextureLocked(device, width, height, frame)) return false;
    rtv = cat_rtv_;
  }

  // Newly created DEFAULT-heap textures start zeroed, and RtExtraPass clears cat_tex_ after copying it each frame,
  // avoiding any clear race across parallel G-buffer worker command lists.
  if (emit_game_draw_first) {
    cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
  }
  cmd->SetPipelineState(tag_pso);
  cmd->OMSetRenderTargets(1, &rtv, FALSE, &game_dsv);
  cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
  ++draws_tagged;
  return true;
}

bool RtCategoryMap::TryGetTexture(uint32_t width, uint32_t height, ID3D12Resource** out_tex,
                                  D3D12_CPU_DESCRIPTOR_HANDLE* out_rtv) const {
  std::lock_guard lock(tex_mutex_);
  if (cat_tex_ == nullptr || width_ < width || height_ < height) return false;
  if (out_tex != nullptr) *out_tex = cat_tex_;
  if (out_rtv != nullptr) *out_rtv = cat_rtv_;
  return true;
}

}  // namespace erdlss
