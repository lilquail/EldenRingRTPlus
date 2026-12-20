// Per-pixel G-buffer draw category map for `rtview missing` breakdown (Grass, SpeedTree, Character, Terrain, Prop, Other).
//
// Zero GPU allocations, zero PSO builds, and zero draw overhead when `rtview missing` is off.
// When active, lazily compiles a DepthFunc=EQUAL, DepthWrite=ZERO tag PSO (reusing ER's exact VS/HS/DS/GS, input
// layout, rasterizer, and root signature with a zero-input constant PS) for each depth-writing main-scene pipeline
// drawn on screen, tagging every depth-winning opaque or alpha-tested pixel into an R8_UNORM texture.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "d3d12_util.hpp"

namespace erdlss {

enum class RtDrawCategory : uint8_t {
  kOther = 0,      // Unclassified / non-material depth writer
  kGrass = 1,      // Grass, Vesitation, [Sway], WorldTree_Leaves
  kSpeedTree = 2,  // SpeedTree trees & shrubs
  kCharacter = 3,  // Skinned characters, NPCs, enemies (C[, P[, _Skin)
  kTerrain = 4,    // Multi-blend terrain, ground, land, road, snow, water
  kProp = 5,       // Static map / FLVER props (M[, S[, etc.)
  kCount = 6,
};

struct RtCategoryPipelineDesc {
  RtDrawCategory category = RtDrawCategory::kOther;
  ID3D12RootSignature* root_signature = nullptr;
  std::vector<uint8_t> vs;
  std::vector<uint8_t> hs;
  std::vector<uint8_t> ds;
  std::vector<uint8_t> gs;
  std::vector<std::string> semantics;
  std::vector<D3D12_INPUT_ELEMENT_DESC> elements;  // SemanticName patched from `semantics` when creating PSO
  D3D12_RASTERIZER_DESC rasterizer = {};
  D3D12_PRIMITIVE_TOPOLOGY_TYPE topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  DXGI_FORMAT dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  UINT sample_mask = 0xFFFFFFFFu;
  UINT sample_count = 1;
};

class RtCategoryMap {
 public:
  static RtDrawCategory ClassifyMaterial(const std::string& material_name);
  static const char* CategoryName(RtDrawCategory cat);

  void Shutdown();

  // Stores lightweight metadata for a depth-writing pipeline (no D3D12 PSO built until `TagDraw` runs).
  void RegisterPipeline(uint64_t pipeline_handle, RtCategoryPipelineDesc desc);
  void UnregisterPipeline(uint64_t pipeline_handle);

  // Records a DepthFunc=EQUAL category tag draw into the R8_UNORM category texture right after ER's draw.
  // When `emit_game_draw_first` is true, issues ER's original DrawIndexedInstanced first (so returning true tells
  // ReShade to skip emitting the original draw a second time); caller restores ER's PSO and render targets on true.
  bool TagDraw(ID3D12Device* device, ID3D12GraphicsCommandList* cmd, uint64_t pipeline_handle,
               D3D12_CPU_DESCRIPTOR_HANDLE game_dsv, uint32_t width, uint32_t height, uint64_t frame,
               uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
               uint32_t first_instance, bool emit_game_draw_first);

  // Returns the current R8_UNORM category texture and its RTV handle when allocated at >= `(width, height)`.
  // Under DLSS upscaling, the G-buffer DSV is full output size while RT rays run at render size (top-left subrect).
  // Texture is kept in D3D12_RESOURCE_STATE_RENDER_TARGET and cleared by RtExtraPass after each frame's copy.
  bool TryGetTexture(uint32_t width, uint32_t height, ID3D12Resource** out_tex,
                     D3D12_CPU_DESCRIPTOR_HANDLE* out_rtv) const;

  // Drains retired PSOs/textures even while `rtview missing` is inactive.
  void CollectRetired(uint64_t frame);

  std::atomic<uint64_t> draws_tagged{0};
  std::atomic<uint64_t> psos_compiled{0};
  std::atomic<uint64_t> pso_failures{0};

 private:
  static constexpr uint64_t kRetireFrames = 6;
  static constexpr uint32_t kRtvSlots = 8;

  struct Entry {
    RtCategoryPipelineDesc desc;
    ID3D12PipelineState* tag_pso = nullptr;
    bool build_failed = false;
  };

  static bool IsDxilBytecode(const std::vector<uint8_t>& bytes);
  static D3D12_SHADER_BYTECODE PixelShaderFor(RtDrawCategory cat, bool dxil);
  ID3D12PipelineState* GetOrCreateTagPso(ID3D12Device* device, uint64_t pipeline_handle);
  bool EnsureTextureLocked(ID3D12Device* device, uint32_t width, uint32_t height, uint64_t frame);

  mutable std::shared_mutex pipe_mutex_;
  std::unordered_map<uint64_t, Entry> pipelines_;

  mutable std::mutex tex_mutex_;
  ID3D12Resource* cat_tex_ = nullptr;
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;
  D3D12_CPU_DESCRIPTOR_HANDLE cat_rtv_{};
  uint32_t rtv_inc_ = 0;
  uint32_t rtv_slot_ = 0;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  std::atomic<uint64_t> last_frame_{0};
  DeferredRetireQueue retired_;
};

}  // namespace erdlss
