// Tracks root signatures (pipeline layouts) and the contents of descriptor heaps, so the resource bound to a
// shader register at a draw can be looked up. Adapted from ReShade's examples/utils/descriptor_tracking
// (Copyright (C) 2021 Patrick Mours, BSD-3-Clause OR MIT), extended to keep the ranges of root signature 1.1
// tables, resolve registers through a whole layout, and hook the native ID3D12Device descriptor vtable slots
// directly below ReShade (eliminating ReShade's per-call proxy/translation overhead on Elden Ring's ~180k
// descriptor copies & updates/frame).
// SPDX-License-Identifier: MIT

#pragma once

#include <reshade.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct ID3D12Device;
struct ID3D12DescriptorHeap;
struct ID3D12Resource;
struct D3D12_CONSTANT_BUFFER_VIEW_DESC;
struct D3D12_SHADER_RESOURCE_VIEW_DESC;
struct D3D12_UNORDERED_ACCESS_VIEW_DESC;
struct D3D12_CPU_DESCRIPTOR_HANDLE;

namespace erdlss {

enum class RegisterKind { kConstantBuffer, kShaderResource, kUnorderedAccess, kSampler };

class __declspec(uuid("7d3f0a52-8b1e-4d6a-9c3e-2f5b8e4a1c07")) Descriptors {
 public:
  ~Descriptors();

  // Registers the add-on events the tracking needs. Call once from DllMain after register_addon.
  static void RegisterEvents();
  // Restores any active native ID3D12Device descriptor vtable hooks (safe to call on DLL_PROCESS_DETACH).
  static void RemoveNativeHooks();

  // Installs / removes chain-safe native ID3D12Device vtable hooks for descriptor tracking.
  // Called automatically from OnInitDevice/OnDestroyDevice; also callable directly in standalone tests.
  bool InstallNativeHook(ID3D12Device* native_device);
  void RemoveNativeHook();

  // Tracks / untracks a D3D12 buffer's GPU virtual address range for lazy CBV resolution in Buffer()/FindVsMaterialCbs().
  // Called automatically from OnInitResource/OnDestroyResource; also callable directly in standalone tests.
  void TrackBuffer(uint64_t resource_handle, uint64_t gpu_va, uint64_t size);
  void UntrackBuffer(uint64_t resource_handle, uint64_t gpu_va = 0);
  reshade::api::buffer_range ResolveBufferVa(uint64_t va, uint64_t size, uint64_t* resource_size = nullptr) const;

  // Finds the heap slot holding the descriptor bound to `reg` (in register space `space`) for `stage`,
  // given the layout and the descriptor tables bound per root parameter (index = parameter).
  bool Find(reshade::api::device* device, reshade::api::pipeline_layout layout,
            const reshade::api::descriptor_table* tables, uint32_t table_count, reshade::api::shader_stage stage,
            RegisterKind kind, uint32_t reg, uint32_t space, reshade::api::descriptor_heap* heap,
            uint32_t* offset) const;

  // Fast 1-shot lookup of vertex-stage material constant buffers (b4, b5, b10) using precomputed layout slots.
  void FindVsMaterialCbs(reshade::api::device* device, reshade::api::pipeline_layout layout,
                         const reshade::api::descriptor_table* tables, uint32_t table_count,
                         reshade::api::buffer_range* out_b4, reshade::api::buffer_range* out_b5,
                         reshade::api::buffer_range* out_b10) const;

  // Pixel-stage inputs for static prop hit shading. Resolve each table once per draw.
  static constexpr uint32_t kPropTextures = 12;
  struct PropPixelInputs {
    reshade::api::resource_view textures[kPropTextures] = {};
    reshade::api::buffer_range scroll = {};  // VS b11
    reshade::api::buffer_range constants[3] = {};  // b1..3
  };
  PropPixelInputs FindPropPixelInputs(reshade::api::device* device, reshade::api::pipeline_layout layout,
                                      const reshade::api::descriptor_table* tables, uint32_t table_count,
                                      uint32_t texture_count) const;

  reshade::api::resource_view View(reshade::api::descriptor_heap heap, uint32_t offset) const;
  // A root parameter as tracked: tables keep their ranges; root constants keep one range whose count is the number of
  // 32-bit values; root descriptors keep their single range.
  struct ParamInfo {
    reshade::api::pipeline_layout_param_type type;
    std::vector<reshade::api::descriptor_range> ranges;
  };
  std::vector<ParamInfo> Params(reshade::api::pipeline_layout layout) const;

  // True when root parameters 0-6 are the vertex-stage tables of the game's material layout: b0-3, b4-13, t0-3,
  // t4-19, t20-65, s0-3, s4-15 (what the wind stream-output root signature mirrors).
  bool HasMaterialVertexTables(reshade::api::pipeline_layout layout) const;
  // One line per root parameter: its type and register ranges (for development logs).
  std::string Describe(reshade::api::pipeline_layout layout) const;
  reshade::api::buffer_range Buffer(reshade::api::descriptor_heap heap, uint32_t offset) const;

  // Resolves a shader-visible GPU descriptor handle (e.g. from DXR HitGroupTable SBT) + slot offset.
  struct GpuDescriptorInfo {
    reshade::api::descriptor_type type = reshade::api::descriptor_type::sampler;
    reshade::api::resource_view view = {0};
    uint32_t byte_offset = 0;
    reshade::api::buffer_range cbv = {};
    uint64_t cbv_va = 0;
    uint32_t cbv_size = 0;
  };
  struct GpuTableHandle {
    const void* heap = nullptr;
    uint32_t base_idx = 0;
  };
  bool ResolveGpuTable(uint64_t gpu_ptr, GpuTableHandle* out) const;
  bool ReadGpuTableSlot(const GpuTableHandle& tbl, uint32_t slot_offset, GpuDescriptorInfo* out) const;
  bool ResolveGpuDescriptor(uint64_t gpu_ptr, uint32_t slot_offset, GpuDescriptorInfo* out) const;

  // Native D3D12 vtable hook callbacks (called from static trampolines in descriptors.cpp).
  void OnNativeCreateDescriptorHeap(ID3D12DescriptorHeap* heap, uint32_t num_descriptors, bool shader_visible = false);
  void OnNativeCreateCbv(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest);
  void OnNativeCreateSrv(ID3D12Resource* res, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                         D3D12_CPU_DESCRIPTOR_HANDLE dest);
  void OnNativeCreateUav(ID3D12Resource* res, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                         D3D12_CPU_DESCRIPTOR_HANDLE dest);
  void OnNativeCopyDescriptors(uint32_t num_dst_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* dst_starts,
                               const uint32_t* dst_sizes, uint32_t num_src_ranges,
                               const D3D12_CPU_DESCRIPTOR_HANDLE* src_starts, const uint32_t* src_sizes);
  void OnNativeCopyDescriptorsSimple(uint32_t num_descriptors, D3D12_CPU_DESCRIPTOR_HANDLE dst_start,
                                     D3D12_CPU_DESCRIPTOR_HANDLE src_start);

 private:
  struct Param {
    reshade::api::pipeline_layout_param_type type = reshade::api::pipeline_layout_param_type::push_descriptors;
    std::vector<reshade::api::descriptor_range> ranges;
  };
  struct MaterialSlot {
    uint32_t param = UINT32_MAX;
    uint32_t binding = 0;
  };
  struct LayoutData {
    std::vector<Param> params;
    MaterialSlot vs_b4;
    MaterialSlot vs_b5;
    MaterialSlot vs_b10;
    MaterialSlot vs_b11;
    MaterialSlot ps_textures[kPropTextures];
    MaterialSlot ps_constants[3];
  };
  struct alignas(16) Descriptor {
    static constexpr uint32_t kSizeMask = 0x00FFFFFFu;
    uint64_t handle = 0;     // resource_view.handle (CPU descriptor ptr) OR CBV GPU VA (resolved lazily on read)
    uint32_t offset = 0;     // reserved (0 for native CBV/SRV/UAV)
    uint32_t size_type = 0;  // low 24 bits: CBV size (kSizeMask = UINT64_MAX); high 8 bits: descriptor_type

    reshade::api::descriptor_type Type() const noexcept {
      return static_cast<reshade::api::descriptor_type>(size_type >> 24);
    }
    void SetView(reshade::api::descriptor_type t, reshade::api::resource_view v, uint32_t byte_off = 0) noexcept {
      handle = v.handle;
      offset = byte_off;
      size_type = static_cast<uint32_t>(t) << 24;
    }
    void SetNativeCbv(uint64_t gpu_va, uint32_t size_bytes) noexcept {
      handle = gpu_va;
      offset = 0;
      const uint32_t enc_sz = size_bytes >= kSizeMask ? kSizeMask : size_bytes;
      size_type = (static_cast<uint32_t>(reshade::api::descriptor_type::constant_buffer) << 24) | enc_sz;
    }
    uint64_t CbvSize() const noexcept {
      const uint32_t enc_sz = size_type & kSizeMask;
      return enc_sz == kSizeMask ? UINT64_MAX : static_cast<uint64_t>(enc_sz);
    }
  };
  static_assert(sizeof(Descriptor) == 16, "Descriptor should stay compact (16 B = quarter cache line)");

  struct HeapData {
    uint64_t handle = 0;
    uintptr_t cpu_start = 0;
    uintptr_t cpu_end = 0;
    uint64_t gpu_start = 0;
    uint64_t gpu_end = 0;
    Descriptor* data = nullptr;
    uint32_t capacity = 0;
  };

  struct CpuRange {
    uintptr_t start = 0;
    uintptr_t end = 0;
    HeapData* hd = nullptr;
  };
  struct GpuRange {
    uint64_t start = 0;
    uint64_t end = 0;
    HeapData* hd = nullptr;
  };
  struct RangeSnapshot {
    std::vector<CpuRange> entries;
  };
  struct GpuRangeSnapshot {
    std::vector<GpuRange> entries;
  };

  struct BufferEntry {
    uint64_t va_start = 0;
    uint64_t va_end = 0;
    uint64_t resource_handle = 0;
  };

  static constexpr uint32_t kHeapTableSize = 8192;    // power of 2, lock-free open-addressing O(1) lookup
  static constexpr uint32_t kLayoutTableSize = 1024;  // power of 2, lock-free open-addressing O(1) lookup

  struct HeapBucket {
    std::atomic<uint64_t> handle{0};
    std::atomic<HeapData*> ptr{nullptr};
  };
  struct LayoutBucket {
    std::atomic<uint64_t> handle{0};
    std::atomic<const LayoutData*> ptr{nullptr};
  };

  static Descriptors* GetForDevice(reshade::api::device* device);
  HeapData* FindHeap(uint64_t handle) const;
  HeapData* ResolveCpuHandle(uintptr_t ptr, uint32_t* out_idx) const noexcept;
  HeapData* ResolveCpuHandleWithGen(uintptr_t ptr, uint64_t gen, uint32_t* out_idx) const noexcept;
  uint32_t IndexFromByteOffset(uintptr_t byte_offset) const noexcept;
  static void CopySlots(HeapData* dst_hd, uint32_t dst_idx, const HeapData* src_hd, uint32_t src_idx,
                        uint32_t count) noexcept;
  reshade::api::buffer_range ResolveCbv(const Descriptor& d) const;
  const LayoutData* FindLayout(uint64_t handle) const;

  static void OnInitDevice(reshade::api::device* device);
  static void OnDestroyDevice(reshade::api::device* device);
  static void OnInitPipelineLayout(reshade::api::device* device, uint32_t count,
                                   const reshade::api::pipeline_layout_param* params,
                                   reshade::api::pipeline_layout layout);
  static void OnDestroyPipelineLayout(reshade::api::device* device, reshade::api::pipeline_layout layout);
  static void OnInitResource(reshade::api::device* device, const reshade::api::resource_desc& desc,
                             const reshade::api::subresource_data* initial_data,
                             reshade::api::resource_usage initial_state, reshade::api::resource res);
  static void OnDestroyResource(reshade::api::device* device, reshade::api::resource res);

  // Native D3D12 CBV_SRV_UAV descriptor increment size (queried once in InstallNativeHook).
  uint32_t stride_ = 32;
  uint32_t stride_shift_ = 5;
  bool stride_is_pow2_ = true;
  ID3D12Device* hooked_native_device_ = nullptr;

  // Lock-free O(1) open-addressing hash table keyed by ID3D12DescriptorHeap* handle (used by View/Buffer/FindVsMaterialCbs).
  HeapBucket heap_table_[kHeapTableSize]{};
  std::atomic<bool> heap_overflow_{false};
  mutable std::mutex heaps_mutex_;
  std::unordered_map<uint64_t, HeapData*> overflow_heaps_;
  std::vector<HeapData*> owned_heaps_;
  std::vector<void*> owned_vm_allocs_;  // VirtualAlloc blocks freed in ~Descriptors()

  // Lock-free RCU snapshot of sorted CBV_SRV_UAV CPU & GPU descriptor ranges (used by native hooks & SBT lookup).
  std::atomic<const RangeSnapshot*> range_snapshot_{nullptr};
  std::atomic<uint64_t> range_gen_{1};
  std::vector<CpuRange> cpu_ranges_;
  std::vector<RangeSnapshot*> owned_snapshots_;
  std::atomic<const GpuRangeSnapshot*> gpu_range_snapshot_{nullptr};
  std::vector<GpuRange> gpu_ranges_;
  std::vector<GpuRangeSnapshot*> owned_gpu_snapshots_;

  // Sorted buffer GPU VA table for lazy CBV -> buffer_range resolution on read.
  mutable std::shared_mutex buffers_mutex_;
  std::vector<BufferEntry> buffers_;
  std::atomic<uint64_t> buffer_gen_{1};
  std::atomic<bool> has_overlapping_buffers_{false};

  LayoutBucket layout_table_[kLayoutTableSize]{};
  std::atomic<bool> layout_overflow_{false};
  mutable std::mutex layouts_mutex_;
  std::unordered_map<uint64_t, LayoutData*> overflow_layouts_;
  std::vector<LayoutData*> owned_layouts_;
};

}  // namespace erdlss
