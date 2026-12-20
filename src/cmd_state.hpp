// Flat, zero-allocation native ID3D12GraphicsCommandList state tracker and barrier hook.
// Replaces ReShade's state_tracking (std::unordered_map + std::vector on bind_descriptor_tables /
// bind_render_targets / bind_viewports / bind_scissor_rects / bind_pipeline_states) and ReShade's
// bind_index_buffer / bind_vertex_buffers / barrier events by hooking the native command-list vtable
// directly below ReShade.
// SPDX-License-Identifier: MIT

#pragma once

#include <reshade.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

struct ID3D12Device;
struct ID3D12DescriptorHeap;
struct ID3D12GraphicsCommandList;
struct ID3D12GraphicsCommandList4;
struct D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC;
struct D3D12_DISPATCH_RAYS_DESC;
struct D3D12_RESOURCE_BARRIER;
enum D3D12_RESOURCE_STATES;
enum D3D_PRIMITIVE_TOPOLOGY;

namespace erdlss {

// Converts D3D12_RESOURCE_STATES to reshade::api::resource_usage (matching ReShade's D3D12 mapping).
reshade::api::resource_usage FromD3d12ResourceState(D3D12_RESOURCE_STATES state) noexcept;

// Converts D3D_PRIMITIVE_TOPOLOGY to reshade::api::primitive_topology.
reshade::api::primitive_topology FromD3d12Topology(D3D_PRIMITIVE_TOPOLOGY topo) noexcept;

// Flat per-command-list state (zero heap allocations, zero hash maps, zero std::vector).
struct CmdState {
  static constexpr uint32_t kMaxRtvs = 8;          // D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT
  static constexpr uint32_t kMaxViewports = 16;    // D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE
  static constexpr uint32_t kMaxRootParams = 64;   // D3D12 root signature max 64 DWORDs => <= 64 root params
  static constexpr uint32_t kMaxVbs = 4;           // slots 0..3 (PropCap / Wind)

  // Bound for the lifetime of the game list, including Reset and ClearState. Returning true
  // consumes the original command. Internal add-on commands bypass both callbacks.
  struct DxrCallbacks {
    reshade::api::command_list* owner = nullptr;
    bool (*build)(reshade::api::command_list*, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC&) = nullptr;
    bool (*dispatch)(reshade::api::command_list*, ID3D12GraphicsCommandList4*, const D3D12_DISPATCH_RAYS_DESC&) = nullptr;
  } dxr;

  struct BoundVb {
    uint64_t va = 0;
    uint64_t size = 0;
    uint32_t stride = 0;
  };

  // Render targets & depth-stencil (handles are D3D12_CPU_DESCRIPTOR_HANDLE.ptr == resource_view.handle).
  reshade::api::resource_view render_targets[kMaxRtvs] = {};
  uint32_t rt_count = 0;
  reshade::api::resource_view depth_stencil = {0};
  bool rt_dirty = true;  // set on OMSetRenderTargets / Reset / ClearState for lazy CmdData RT/DSV metadata refresh

  // Viewports & scissor rects.
  reshade::api::viewport viewports[kMaxViewports] = {};
  uint32_t viewport_count = 0;
  reshade::api::rect scissor_rects[kMaxViewports] = {};
  uint32_t scissor_count = 0;

  // Dynamic IA/OM states.
  reshade::api::primitive_topology primitive_topology = reshade::api::primitive_topology::undefined;
  uint32_t stencil_ref = 0;

  // Bound descriptor heaps (from SetDescriptorHeaps).
  ID3D12DescriptorHeap* descriptor_heaps[2] = {};
  uint32_t descriptor_heap_count = 0;

  // Bound graphics & compute root signatures + descriptor tables (descriptor_table.handle == GPU_DESCRIPTOR_HANDLE.ptr).
  reshade::api::pipeline_layout gfx_layout = {0};
  reshade::api::descriptor_table gfx_tables[kMaxRootParams] = {};
  uint32_t gfx_table_count = 0;

  reshade::api::pipeline_layout cmp_layout = {0};
  reshade::api::descriptor_table cmp_tables[kMaxRootParams] = {};
  uint32_t cmp_table_count = 0;

  // Bound IA index buffer & vertex buffers (direct from D3D12_INDEX/VERTEX_BUFFER_VIEW, zero VA lookup).
  uint64_t index_va = 0;
  uint64_t index_size_bytes = 0;
  uint32_t index_stride = 0;  // 2 (R16_UINT) or 4 (R32_UINT)
  BoundVb vbs[kMaxVbs] = {};

  void Clear() noexcept {
    rt_count = 0;
    depth_stencil = {0};
    rt_dirty = true;
    viewport_count = 0;
    scissor_count = 0;
    primitive_topology = reshade::api::primitive_topology::undefined;
    stencil_ref = 0;
    descriptor_heaps[0] = nullptr;
    descriptor_heaps[1] = nullptr;
    descriptor_heap_count = 0;
    gfx_layout = {0};
    gfx_table_count = 0;
    cmp_layout = {0};
    cmp_table_count = 0;
    index_va = 0;
    index_size_bytes = 0;
    index_stride = 0;
    for (uint32_t i = 0; i < kMaxVbs; ++i) vbs[i] = {};
  }
};

// RAII thread-local suppression guard: prevents the add-on's own internal native D3D12 command-list overrides
// (RtExtraPass, WaterSsr, Wind, NGX, RestoreState, etc.) from mutating the tracked game CmdState.
class ScopedSuppressCmdState {
 public:
  ScopedSuppressCmdState() noexcept;
  ~ScopedSuppressCmdState() noexcept;
  ScopedSuppressCmdState(const ScopedSuppressCmdState&) = delete;
  ScopedSuppressCmdState& operator=(const ScopedSuppressCmdState&) = delete;

  static bool Active() noexcept;
};

class CmdStateTracker {
 public:
  using BarrierCallback = void (*)(uint32_t count, const D3D12_RESOURCE_BARRIER* barriers);

  CmdStateTracker() = default;
  ~CmdStateTracker();

  // Initializes descriptor increment size and optional native ResourceBarrier observer for the primary device.
  void Init(ID3D12Device* native_device, BarrierCallback on_barrier = nullptr);
  // Restores patched command-list vtables (chain-safe) and frees tracked CmdState objects.
  void Shutdown();
  // Static emergency teardown for DLL_PROCESS_DETACH.
  static void RemoveHooks();

  // Registers a command list and ensures its vtable is hooked. Safe to call repeatedly.
  CmdState* AttachCommandList(ID3D12GraphicsCommandList* cl);
  // Unregisters a command list on destruction (recycles its CmdState into an internal pool until Shutdown).
  void DetachCommandList(ID3D12GraphicsCommandList* cl);

  // Lock-free O(1) lookup (2-entry TLS MRU cache -> open-addressing table -> rare overflow map).
  CmdState* Find(ID3D12GraphicsCommandList* cl) const noexcept;

  uint32_t rtv_increment() const noexcept { return rtv_inc_.load(std::memory_order_relaxed); }
  BarrierCallback barrier_callback() const noexcept { return on_barrier_.load(std::memory_order_acquire); }

 private:
  static constexpr uint32_t kTableSize = 2048;  // power of 2
  struct Bucket {
    std::atomic<uint64_t> key{0};
    std::atomic<CmdState*> ptr{nullptr};
  };

  Bucket table_[kTableSize]{};
  std::atomic<bool> overflow_{false};
  std::atomic<uint64_t> gen_{1};
  std::atomic<uint32_t> rtv_inc_{32};
  std::atomic<BarrierCallback> on_barrier_{nullptr};

  mutable std::mutex mutex_;
  std::unordered_map<uint64_t, CmdState*> overflow_map_;
  std::vector<CmdState*> owned_states_;
  std::vector<CmdState*> free_states_;
};

// Process-wide singleton used by addon.cpp and RT helpers.
CmdStateTracker& GlobalCmdState();

// Convenience lookup from a ReShade command_list wrapper (zero COM/GUID lookup; hits 2-entry TLS MRU cache).
inline CmdState* GetCmdState(reshade::api::command_list* cmd_list) noexcept {
  if (cmd_list == nullptr) return nullptr;
  return GlobalCmdState().Find(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()));
}

}  // namespace erdlss
