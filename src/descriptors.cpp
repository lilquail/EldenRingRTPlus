// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>

#include "descriptors.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#include "cpu_prof.hpp"

using namespace reshade::api;

namespace erdlss {
namespace {

std::atomic<device*> g_fast_desc_device{nullptr};
std::atomic<Descriptors*> g_fast_desc_self{nullptr};
std::atomic<uint64_t> g_fast_desc_gen{1};

// Native ID3D12Device descriptor vtable hook state (chain-safe, single primary device).
// Exact immutable ID3D12DeviceVtbl slot indices from Windows SDK d3d12.h:
//   0..2 IUnknown, 3..6 ID3D12Object, 7 GetNodeCount, 8..13 Create*/CheckFeatureSupport,
//   14 CreateDescriptorHeap, 15 GetDescriptorHandleIncrementSize, 16 CreateRootSignature,
//   17 CreateConstantBufferView, 18 CreateShaderResourceView, 19 CreateUnorderedAccessView,
//   20..22 RTV/DSV/Sampler, 23 CopyDescriptors, 24 CopyDescriptorsSimple.
constexpr size_t kCreateDescriptorHeapSlot = 14;
constexpr size_t kCreateConstantBufferViewSlot = 17;
constexpr size_t kCreateShaderResourceViewSlot = 18;
constexpr size_t kCreateUnorderedAccessViewSlot = 19;
constexpr size_t kCopyDescriptorsSlot = 23;
constexpr size_t kCopyDescriptorsSimpleSlot = 24;

enum HookIndex : size_t {
  kHookCreateDescriptorHeap = 0,
  kHookCreateCbv = 1,
  kHookCreateSrv = 2,
  kHookCreateUav = 3,
  kHookCopyDescriptors = 4,
  kHookCopyDescriptorsSimple = 5,
  kHookCount = 6,
};

using CreateDescriptorHeapFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID,
                                                           void**);
using CreateCbvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_CONSTANT_BUFFER_VIEW_DESC*,
                                             D3D12_CPU_DESCRIPTOR_HANDLE);
using CreateSrvFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*,
                                             D3D12_CPU_DESCRIPTOR_HANDLE);
using CreateUavFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*,
                                             const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using CopyDescriptorsFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*,
                                                   UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*,
                                                   D3D12_DESCRIPTOR_HEAP_TYPE);
using CopyDescriptorsSimpleFn = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE,
                                                         D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE);

struct DeviceVtableHook {
  void** vtable = nullptr;
  void* orig[kHookCount] = {};
  void* hook[kHookCount] = {};
  bool installed[kHookCount] = {};
};

constexpr size_t kHookVtableSlots[kHookCount] = {
    kCreateDescriptorHeapSlot,      kCreateConstantBufferViewSlot, kCreateShaderResourceViewSlot,
    kCreateUnorderedAccessViewSlot, kCopyDescriptorsSlot,          kCopyDescriptorsSimpleSlot,
};

std::mutex g_dev_hook_mutex;
DeviceVtableHook g_dev_hook;
std::atomic<ID3D12Device*> g_hooked_native_device{nullptr};
std::atomic<Descriptors*> g_hooked_desc_self{nullptr};

HRESULT STDMETHODCALLTYPE HookedCreateDescriptorHeap(ID3D12Device* self, const D3D12_DESCRIPTOR_HEAP_DESC* pDesc,
                                                     REFIID riid, void** ppvHeap) {
  const auto orig = reinterpret_cast<CreateDescriptorHeapFn>(g_dev_hook.orig[kHookCreateDescriptorHeap]);
  const HRESULT hr = orig(self, pDesc, riid, ppvHeap);
  if (SUCCEEDED(hr) && pDesc != nullptr && pDesc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
      pDesc->NumDescriptors > 0 && ppvHeap != nullptr && *ppvHeap != nullptr &&
      self == g_hooked_native_device.load(std::memory_order_acquire)) {
    if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
      const bool shader_visible = (pDesc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
      ID3D12DescriptorHeap* heap = nullptr;
      if (riid == __uuidof(ID3D12DescriptorHeap)) {
        heap = static_cast<ID3D12DescriptorHeap*>(*ppvHeap);
        desc->OnNativeCreateDescriptorHeap(heap, pDesc->NumDescriptors, shader_visible);
      } else {
        auto* const unk = static_cast<IUnknown*>(*ppvHeap);
        if (SUCCEEDED(unk->QueryInterface(IID_PPV_ARGS(&heap))) && heap != nullptr) {
          desc->OnNativeCreateDescriptorHeap(heap, pDesc->NumDescriptors, shader_visible);
          heap->Release();
        }
      }
    }
  }
  return hr;
}

void STDMETHODCALLTYPE HookedCreateConstantBufferView(ID3D12Device* self,
                                                      const D3D12_CONSTANT_BUFFER_VIEW_DESC* pDesc,
                                                      D3D12_CPU_DESCRIPTOR_HANDLE DestDescriptor) {
  const auto orig = reinterpret_cast<CreateCbvFn>(g_dev_hook.orig[kHookCreateCbv]);
  orig(self, pDesc, DestDescriptor);
  if (self != g_hooked_native_device.load(std::memory_order_acquire)) return;
  if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
    desc->OnNativeCreateCbv(pDesc, DestDescriptor);
  }
}

void STDMETHODCALLTYPE HookedCreateShaderResourceView(ID3D12Device* self, ID3D12Resource* pResource,
                                                      const D3D12_SHADER_RESOURCE_VIEW_DESC* pDesc,
                                                      D3D12_CPU_DESCRIPTOR_HANDLE DestDescriptor) {
  const auto orig = reinterpret_cast<CreateSrvFn>(g_dev_hook.orig[kHookCreateSrv]);
  orig(self, pResource, pDesc, DestDescriptor);
  if (self != g_hooked_native_device.load(std::memory_order_acquire)) return;
  if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
    desc->OnNativeCreateSrv(pResource, pDesc, DestDescriptor);
  }
}

void STDMETHODCALLTYPE HookedCreateUnorderedAccessView(ID3D12Device* self, ID3D12Resource* pResource,
                                                       ID3D12Resource* pCounterResource,
                                                       const D3D12_UNORDERED_ACCESS_VIEW_DESC* pDesc,
                                                       D3D12_CPU_DESCRIPTOR_HANDLE DestDescriptor) {
  const auto orig = reinterpret_cast<CreateUavFn>(g_dev_hook.orig[kHookCreateUav]);
  orig(self, pResource, pCounterResource, pDesc, DestDescriptor);
  if (self != g_hooked_native_device.load(std::memory_order_acquire)) return;
  if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
    desc->OnNativeCreateUav(pResource, pDesc, DestDescriptor);
  }
}

void STDMETHODCALLTYPE HookedCopyDescriptors(ID3D12Device* self, UINT NumDestDescriptorRanges,
                                             const D3D12_CPU_DESCRIPTOR_HANDLE* pDestDescriptorRangeStarts,
                                             const UINT* pDestDescriptorRangeSizes, UINT NumSrcDescriptorRanges,
                                             const D3D12_CPU_DESCRIPTOR_HANDLE* pSrcDescriptorRangeStarts,
                                             const UINT* pSrcDescriptorRangeSizes,
                                             D3D12_DESCRIPTOR_HEAP_TYPE DescriptorHeapsType) {
  const auto orig = reinterpret_cast<CopyDescriptorsFn>(g_dev_hook.orig[kHookCopyDescriptors]);
  orig(self, NumDestDescriptorRanges, pDestDescriptorRangeStarts, pDestDescriptorRangeSizes, NumSrcDescriptorRanges,
       pSrcDescriptorRangeStarts, pSrcDescriptorRangeSizes, DescriptorHeapsType);
  if (DescriptorHeapsType != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || NumDestDescriptorRanges == 0 ||
      NumSrcDescriptorRanges == 0 || self != g_hooked_native_device.load(std::memory_order_acquire)) {
    return;
  }
  if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
    desc->OnNativeCopyDescriptors(NumDestDescriptorRanges, pDestDescriptorRangeStarts, pDestDescriptorRangeSizes,
                                  NumSrcDescriptorRanges, pSrcDescriptorRangeStarts, pSrcDescriptorRangeSizes);
  }
}

void STDMETHODCALLTYPE HookedCopyDescriptorsSimple(ID3D12Device* self, UINT NumDescriptors,
                                                   D3D12_CPU_DESCRIPTOR_HANDLE DestDescriptorRangeStart,
                                                   D3D12_CPU_DESCRIPTOR_HANDLE SrcDescriptorRangeStart,
                                                   D3D12_DESCRIPTOR_HEAP_TYPE DescriptorHeapsType) {
  const auto orig = reinterpret_cast<CopyDescriptorsSimpleFn>(g_dev_hook.orig[kHookCopyDescriptorsSimple]);
  orig(self, NumDescriptors, DestDescriptorRangeStart, SrcDescriptorRangeStart, DescriptorHeapsType);
  if (DescriptorHeapsType != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || NumDescriptors == 0 ||
      self != g_hooked_native_device.load(std::memory_order_acquire)) {
    return;
  }
  if (Descriptors* const desc = g_hooked_desc_self.load(std::memory_order_acquire)) {
    desc->OnNativeCopyDescriptorsSimple(NumDescriptors, DestDescriptorRangeStart, SrcDescriptorRangeStart);
  }
}

void* const kHookFns[kHookCount] = {
    reinterpret_cast<void*>(&HookedCreateDescriptorHeap),
    reinterpret_cast<void*>(&HookedCreateConstantBufferView),
    reinterpret_cast<void*>(&HookedCreateShaderResourceView),
    reinterpret_cast<void*>(&HookedCreateUnorderedAccessView),
    reinterpret_cast<void*>(&HookedCopyDescriptors),
    reinterpret_cast<void*>(&HookedCopyDescriptorsSimple),
};

bool PatchVtableSlot(DeviceVtableHook& h, size_t idx) {
  void** const slot = &h.vtable[kHookVtableSlots[idx]];
  void* const fn = kHookFns[idx];
  if (h.installed[idx] || *slot == fn) {
    h.installed[idx] = true;
    h.hook[idx] = fn;
    return true;
  }
  DWORD protect = 0;
  if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) return false;
  h.orig[idx] = *slot;
  h.hook[idx] = fn;
  std::atomic_thread_fence(std::memory_order_release);
  *slot = fn;
  VirtualProtect(slot, sizeof(void*), protect, &protect);
  h.installed[idx] = true;
  return true;
}

void RestoreVtableHooksLocked() {
  if (g_dev_hook.vtable == nullptr) return;
  bool any_chained = false;
  for (size_t i = 0; i < kHookCount; ++i) {
    if (!g_dev_hook.installed[i] || g_dev_hook.hook[i] == nullptr || g_dev_hook.orig[i] == nullptr) continue;
    void** const slot = &g_dev_hook.vtable[kHookVtableSlots[i]];
    if (*slot == g_dev_hook.hook[i]) {
      DWORD protect = 0;
      if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
        *slot = g_dev_hook.orig[i];
        VirtualProtect(slot, sizeof(void*), protect, &protect);
        g_dev_hook.installed[i] = false;
      } else {
        any_chained = true;
      }
    } else {
      // Another layer wrapped this slot after us; keep orig intact so outer layers continue chaining cleanly.
      any_chained = true;
    }
  }
  if (!any_chained) g_dev_hook.vtable = nullptr;
}

// Per-thread 4-entry MRU cache mapping native descriptor_heap handles -> HeapData* without touching the shared 128 KB
// hash table across parallel worker threads.
struct TlsHeapPtrCache {
  const Descriptors* owner = nullptr;
  uint64_t gen = 0;
  static constexpr uint32_t kSlots = 4;
  uint64_t handles[kSlots] = {};
  void* ptrs[kSlots] = {};

  void* Lookup(const Descriptors* o, uint64_t g, uint64_t h) noexcept {
    if (owner != o || gen != g) {
      owner = o;
      gen = g;
      for (uint32_t i = 0; i < kSlots; ++i) {
        handles[i] = 0;
        ptrs[i] = nullptr;
      }
      return nullptr;
    }
    if (handles[0] == h) return ptrs[0];
    for (uint32_t i = 1; i < kSlots; ++i) {
      if (handles[i] == h) {
        void* const p = ptrs[i];
        for (uint32_t j = i; j > 0; --j) {
          handles[j] = handles[j - 1];
          ptrs[j] = ptrs[j - 1];
        }
        handles[0] = h;
        ptrs[0] = p;
        return p;
      }
    }
    return nullptr;
  }

  void Insert(uint64_t h, void* p) noexcept {
    for (uint32_t i = kSlots - 1; i > 0; --i) {
      handles[i] = handles[i - 1];
      ptrs[i] = ptrs[i - 1];
    }
    handles[0] = h;
    ptrs[0] = p;
  }
};
thread_local TlsHeapPtrCache g_tls_heap_cache;

// Per-thread 4-entry cache mapping D3D12_CPU_DESCRIPTOR_HANDLE.ptr ranges -> HeapData*.
// Slots 0 and 1 are read-only on hit so alternating CopyDescriptorsSimple(dst_heap, src_heap) calls
// never ping-pong or write to TLS on steady copies.
struct TlsCpuRangeCache {
  const Descriptors* owner = nullptr;
  uint64_t gen = 0;
  static constexpr uint32_t kSlots = 4;
  uintptr_t starts[kSlots] = {};
  uintptr_t ends[kSlots] = {};
  void* ptrs[kSlots] = {};

  void* Lookup(const Descriptors* o, uint64_t g, uintptr_t ptr, uintptr_t* out_start) noexcept {
    if (owner != o || gen != g) {
      owner = o;
      gen = g;
      for (uint32_t i = 0; i < kSlots; ++i) {
        starts[i] = 0;
        ends[i] = 0;
        ptrs[i] = nullptr;
      }
      return nullptr;
    }
    if (ptr >= starts[0] && ptr < ends[0]) {
      *out_start = starts[0];
      return ptrs[0];
    }
    if (ptr >= starts[1] && ptr < ends[1]) {
      *out_start = starts[1];
      return ptrs[1];
    }
    for (uint32_t i = 2; i < kSlots; ++i) {
      if (ptr >= starts[i] && ptr < ends[i]) {
        const uintptr_t s = starts[i];
        const uintptr_t e = ends[i];
        void* const p = ptrs[i];
        for (uint32_t j = i; j > 1; --j) {
          starts[j] = starts[j - 1];
          ends[j] = ends[j - 1];
          ptrs[j] = ptrs[j - 1];
        }
        starts[1] = s;
        ends[1] = e;
        ptrs[1] = p;
        *out_start = s;
        return p;
      }
    }
    return nullptr;
  }

  void Insert(uintptr_t start, uintptr_t end, void* p) noexcept {
    for (uint32_t i = kSlots - 1; i > 0; --i) {
      starts[i] = starts[i - 1];
      ends[i] = ends[i - 1];
      ptrs[i] = ptrs[i - 1];
    }
    starts[0] = start;
    ends[0] = end;
    ptrs[0] = p;
  }
};
thread_local TlsCpuRangeCache g_tls_cpu_range_cache;

// Per-thread 2-entry cache mapping shader-visible GPU descriptor handles -> HeapData* (for SBT parsing).
struct TlsGpuRangeCache {
  const Descriptors* owner = nullptr;
  uint64_t gen = 0;
  uint64_t starts[2] = {};
  uint64_t ends[2] = {};
  void* ptrs[2] = {};

  void* Lookup(const Descriptors* o, uint64_t g, uint64_t ptr, uint64_t* out_start) noexcept {
    if (owner != o || gen != g) {
      owner = o;
      gen = g;
      starts[0] = starts[1] = 0;
      ends[0] = ends[1] = 0;
      ptrs[0] = ptrs[1] = nullptr;
      return nullptr;
    }
    if (ptr >= starts[0] && ptr < ends[0]) {
      *out_start = starts[0];
      return ptrs[0];
    }
    if (ptr >= starts[1] && ptr < ends[1]) {
      *out_start = starts[1];
      return ptrs[1];
    }
    return nullptr;
  }

  void Insert(uint64_t start, uint64_t end, void* p) noexcept {
    starts[1] = starts[0];
    ends[1] = ends[0];
    ptrs[1] = ptrs[0];
    starts[0] = start;
    ends[0] = end;
    ptrs[0] = p;
  }
};
thread_local TlsGpuRangeCache g_tls_gpu_range_cache;

// Per-thread 4-entry MRU cache mapping CBV GPU VAs -> (ID3D12Resource*, base VA) for lazy Buffer() resolution.
struct TlsBufferVaCache {
  const Descriptors* owner = nullptr;
  uint64_t gen = 0;
  static constexpr uint32_t kSlots = 4;
  uint64_t starts[kSlots] = {};
  uint64_t ends[kSlots] = {};
  uint64_t handles[kSlots] = {};

  bool Lookup(const Descriptors* o, uint64_t g, uint64_t va, uint64_t size, bool check_end, uint64_t* out_handle,
              uint64_t* out_start, uint64_t* resource_size) noexcept {
    if (owner != o || gen != g) {
      owner = o;
      gen = g;
      for (uint32_t i = 0; i < kSlots; ++i) {
        starts[i] = 0;
        ends[i] = 0;
        handles[i] = 0;
      }
      return false;
    }
    auto fits = [&](uint32_t i) noexcept {
      if (va < starts[i] || va >= ends[i]) return false;
      return !check_end || size == UINT64_MAX || (va - starts[i]) + size <= (ends[i] - starts[i]);
    };
    if (fits(0)) {
      *out_handle = handles[0];
      *out_start = starts[0];
      if (resource_size) *resource_size = ends[0] - starts[0];
      return true;
    }
    for (uint32_t i = 1; i < kSlots; ++i) {
      if (fits(i)) {
        const uint64_t s = starts[i];
        const uint64_t e = ends[i];
        const uint64_t h = handles[i];
        for (uint32_t j = i; j > 0; --j) {
          starts[j] = starts[j - 1];
          ends[j] = ends[j - 1];
          handles[j] = handles[j - 1];
        }
        starts[0] = s;
        ends[0] = e;
        handles[0] = h;
        *out_handle = h;
        *out_start = s;
        if (resource_size) *resource_size = e - s;
        return true;
      }
    }
    return false;
  }

  void Insert(uint64_t start, uint64_t end, uint64_t h) noexcept {
    for (uint32_t i = kSlots - 1; i > 0; --i) {
      starts[i] = starts[i - 1];
      ends[i] = ends[i - 1];
      handles[i] = handles[i - 1];
    }
    starts[0] = start;
    ends[0] = end;
    handles[0] = h;
  }
};
thread_local TlsBufferVaCache g_tls_buf_va_cache;

// 1-in-32 sampling for high-frequency descriptor hooks (~180k/f) so live profiling never inflates Desc cost.
constexpr uint32_t kDescProfSampleShift = 5;
constexpr uint32_t kDescProfSampleStride = 1u << kDescProfSampleShift;
constexpr uint32_t kDescProfSampleMask = kDescProfSampleStride - 1u;
thread_local uint32_t g_tls_desc_sample_ctr = 0;

inline uint32_t HashHandle(uint64_t h, uint32_t mask) {
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 33;
  return static_cast<uint32_t>(h) & mask;
}

bool Matches(RegisterKind kind, descriptor_type type) {
  switch (kind) {
    case RegisterKind::kConstantBuffer:
      return type == descriptor_type::constant_buffer;
    case RegisterKind::kShaderResource:
      return type == descriptor_type::shader_resource_view || type == descriptor_type::buffer_shader_resource_view ||
             type == descriptor_type::acceleration_structure;
    case RegisterKind::kUnorderedAccess:
      return type == descriptor_type::unordered_access_view || type == descriptor_type::buffer_unordered_access_view;
    case RegisterKind::kSampler:
      return type == descriptor_type::sampler || type == descriptor_type::sampler_with_resource_view;
  }
  return false;
}

}  // namespace

Descriptors::~Descriptors() {
  RemoveNativeHook();
  for (void* p : owned_vm_allocs_) {
    if (p != nullptr) VirtualFree(p, 0, MEM_RELEASE);
  }
  for (HeapData* h : owned_heaps_) delete h;
  for (RangeSnapshot* s : owned_snapshots_) delete s;
  for (GpuRangeSnapshot* s : owned_gpu_snapshots_) delete s;
  for (LayoutData* l : owned_layouts_) delete l;
}

void Descriptors::RegisterEvents() {
  reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
  reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
  reshade::register_event<reshade::addon_event::init_pipeline_layout>(OnInitPipelineLayout);
  reshade::register_event<reshade::addon_event::destroy_pipeline_layout>(OnDestroyPipelineLayout);
  reshade::register_event<reshade::addon_event::init_resource>(OnInitResource);
  reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
}

void Descriptors::RemoveNativeHooks() {
  std::lock_guard lock(g_dev_hook_mutex);
  g_hooked_native_device.store(nullptr, std::memory_order_release);
  g_hooked_desc_self.store(nullptr, std::memory_order_release);
  g_fast_desc_gen.fetch_add(1, std::memory_order_acq_rel);
  RestoreVtableHooksLocked();
}

bool Descriptors::InstallNativeHook(ID3D12Device* native_device) {
  if (native_device == nullptr) return false;
  std::lock_guard lock(g_dev_hook_mutex);
  ID3D12Device* const current = g_hooked_native_device.load(std::memory_order_acquire);
  if (current == native_device && g_hooked_desc_self.load(std::memory_order_acquire) == this) {
    return true;
  }
  if (current != nullptr && current != native_device) {
    return false;
  }

  const uint32_t inc = native_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  if (inc == 0) return false;
  stride_ = inc;
  stride_is_pow2_ = std::has_single_bit(inc);
  stride_shift_ = stride_is_pow2_ ? static_cast<uint32_t>(std::countr_zero(inc)) : 0u;

  void** const vtable = *reinterpret_cast<void***>(native_device);
  if (vtable == nullptr) return false;
  if (g_dev_hook.vtable != nullptr && g_dev_hook.vtable != vtable) {
    // Another vtable stayed chained from a previous device; don't clobber its orig table.
    return false;
  }
  g_dev_hook.vtable = vtable;

  // Publish target pointers before patching vtable slots so any immediate call sees valid state.
  g_hooked_desc_self.store(this, std::memory_order_release);
  g_hooked_native_device.store(native_device, std::memory_order_release);

  for (size_t i = 0; i < kHookCount; ++i) {
    if (!PatchVtableSlot(g_dev_hook, i)) {
      g_hooked_native_device.store(nullptr, std::memory_order_release);
      g_hooked_desc_self.store(nullptr, std::memory_order_release);
      RestoreVtableHooksLocked();
      return false;
    }
  }
  hooked_native_device_ = native_device;
  return true;
}

void Descriptors::RemoveNativeHook() {
  std::lock_guard lock(g_dev_hook_mutex);
  if (hooked_native_device_ == nullptr) return;
  if (g_hooked_native_device.load(std::memory_order_acquire) == hooked_native_device_ &&
      g_hooked_desc_self.load(std::memory_order_acquire) == this) {
    g_hooked_native_device.store(nullptr, std::memory_order_release);
    g_hooked_desc_self.store(nullptr, std::memory_order_release);
    g_fast_desc_gen.fetch_add(1, std::memory_order_acq_rel);
    RestoreVtableHooksLocked();
  }
  hooked_native_device_ = nullptr;
}

void Descriptors::TrackBuffer(uint64_t resource_handle, uint64_t gpu_va, uint64_t size) {
  if (resource_handle == 0 || gpu_va == 0 || size == 0) return;
  const uint64_t va_end = gpu_va + size;
  if (va_end <= gpu_va) return;

  std::unique_lock lock(buffers_mutex_);
  auto it = std::lower_bound(buffers_.begin(), buffers_.end(), gpu_va,
                             [](const BufferEntry& e, uint64_t v) { return e.va_start < v; });
  for (auto scan = it; scan != buffers_.end() && scan->va_start == gpu_va; ++scan) {
    if (scan->resource_handle == resource_handle) {
      scan->va_end = va_end;
      buffer_gen_.fetch_add(1, std::memory_order_acq_rel);
      return;
    }
  }
  const size_t idx = static_cast<size_t>(it - buffers_.begin());
  buffers_.insert(it, BufferEntry{gpu_va, va_end, resource_handle});

  bool overlap = false;
  if (idx > 0 && buffers_[idx - 1].va_end > gpu_va) overlap = true;
  if (idx + 1 < buffers_.size() && va_end > buffers_[idx + 1].va_start) overlap = true;
  if (overlap) {
    has_overlapping_buffers_.store(true, std::memory_order_release);
    buffer_gen_.fetch_add(1, std::memory_order_acq_rel);
  }
}

void Descriptors::UntrackBuffer(uint64_t resource_handle, uint64_t gpu_va) {
  if (resource_handle == 0) return;
  std::unique_lock lock(buffers_mutex_);
  bool removed = false;
  if (gpu_va != 0) {
    auto it = std::lower_bound(buffers_.begin(), buffers_.end(), gpu_va,
                               [](const BufferEntry& e, uint64_t v) { return e.va_start < v; });
    for (; it != buffers_.end() && it->va_start == gpu_va; ++it) {
      if (it->resource_handle == resource_handle) {
        buffers_.erase(it);
        removed = true;
        break;
      }
    }
  }
  if (!removed) {
    const auto old_size = buffers_.size();
    std::erase_if(buffers_, [resource_handle](const BufferEntry& e) { return e.resource_handle == resource_handle; });
    removed = buffers_.size() != old_size;
  }
  if (removed) {
    buffer_gen_.fetch_add(1, std::memory_order_acq_rel);
  }
}

Descriptors* Descriptors::GetForDevice(device* dev) {
  if (dev != nullptr && dev == g_fast_desc_device.load(std::memory_order_acquire)) {
    return g_fast_desc_self.load(std::memory_order_acquire);
  }
  return dev != nullptr ? dev->get_private_data<Descriptors>() : nullptr;
}

uint32_t Descriptors::IndexFromByteOffset(uintptr_t byte_offset) const noexcept {
  return stride_is_pow2_ ? static_cast<uint32_t>(byte_offset >> stride_shift_)
                         : static_cast<uint32_t>(byte_offset / stride_);
}

Descriptors::HeapData* Descriptors::FindHeap(uint64_t handle) const {
  if (handle == 0) return nullptr;
  const uint64_t gen = g_fast_desc_gen.load(std::memory_order_acquire);
  if (auto* const cached = static_cast<HeapData*>(g_tls_heap_cache.Lookup(this, gen, handle))) {
    return cached;
  }
  constexpr uint32_t kMask = kHeapTableSize - 1u;
  uint32_t slot = HashHandle(handle, kMask);
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t key = heap_table_[slot].handle.load(std::memory_order_acquire);
    if (key == handle) {
      HeapData* const hd = heap_table_[slot].ptr.load(std::memory_order_acquire);
      if (hd != nullptr) g_tls_heap_cache.Insert(handle, hd);
      return hd;
    }
    if (key == 0) break;
    slot = (slot + 1u) & kMask;
  }
  if (!heap_overflow_.load(std::memory_order_acquire)) return nullptr;
  std::lock_guard lock(heaps_mutex_);
  const auto it = overflow_heaps_.find(handle);
  if (it == overflow_heaps_.end()) return nullptr;
  if (it->second != nullptr) g_tls_heap_cache.Insert(handle, it->second);
  return it->second;
}

Descriptors::HeapData* Descriptors::ResolveCpuHandleWithGen(uintptr_t ptr, uint64_t gen,
                                                            uint32_t* out_idx) const noexcept {
  if (ptr == 0) return nullptr;
  uintptr_t start = 0;
  if (auto* const cached = static_cast<HeapData*>(g_tls_cpu_range_cache.Lookup(this, gen, ptr, &start))) {
    *out_idx = IndexFromByteOffset(ptr - start);
    return cached;
  }
  const RangeSnapshot* const snap = range_snapshot_.load(std::memory_order_acquire);
  if (snap == nullptr || snap->entries.empty()) return nullptr;
  const auto& entries = snap->entries;
  size_t lo = 0;
  size_t hi = entries.size();
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (entries[mid].start <= ptr)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == 0) return nullptr;
  const CpuRange& r = entries[lo - 1];
  if (ptr < r.start || ptr >= r.end) return nullptr;
  g_tls_cpu_range_cache.Insert(r.start, r.end, r.hd);
  *out_idx = IndexFromByteOffset(ptr - r.start);
  return r.hd;
}

Descriptors::HeapData* Descriptors::ResolveCpuHandle(uintptr_t ptr, uint32_t* out_idx) const noexcept {
  return ResolveCpuHandleWithGen(ptr, range_gen_.load(std::memory_order_acquire), out_idx);
}

void Descriptors::CopySlots(HeapData* dst_hd, uint32_t dst_idx, const HeapData* src_hd, uint32_t src_idx,
                            uint32_t count) noexcept {
  if (dst_hd == nullptr || dst_hd->data == nullptr || dst_idx >= dst_hd->capacity || count == 0) return;
  const uint32_t dst_n = (std::min)(count, dst_hd->capacity - dst_idx);
  if (src_hd == nullptr || src_hd->data == nullptr || src_idx >= src_hd->capacity) {
    std::memset(dst_hd->data + dst_idx, 0, static_cast<size_t>(dst_n) * sizeof(Descriptor));
    return;
  }
  const uint32_t src_n = (std::min)(dst_n, src_hd->capacity - src_idx);
  if (src_n == 1u) {
    dst_hd->data[dst_idx] = src_hd->data[src_idx];
  } else {
    const size_t bytes = static_cast<size_t>(src_n) * sizeof(Descriptor);
    if (src_hd == dst_hd)
      std::memmove(dst_hd->data + dst_idx, src_hd->data + src_idx, bytes);
    else
      std::memcpy(dst_hd->data + dst_idx, src_hd->data + src_idx, bytes);
  }
  if (src_n < dst_n) {
    std::memset(dst_hd->data + dst_idx + src_n, 0, static_cast<size_t>(dst_n - src_n) * sizeof(Descriptor));
  }
}

void Descriptors::OnNativeCreateDescriptorHeap(ID3D12DescriptorHeap* heap, uint32_t num_descriptors,
                                               bool shader_visible) {
  if (heap == nullptr || num_descriptors == 0) return;
  const uintptr_t cpu_start = static_cast<uintptr_t>(heap->GetCPUDescriptorHandleForHeapStart().ptr);
  const uintptr_t span = static_cast<uintptr_t>(num_descriptors) * static_cast<uintptr_t>(stride_);
  const uintptr_t cpu_end = cpu_start + span;
  if (cpu_start == 0 || cpu_end <= cpu_start) return;

  uint64_t gpu_start = 0;
  uint64_t gpu_end = 0;
  if (shader_visible) {
    gpu_start = heap->GetGPUDescriptorHandleForHeapStart().ptr;
    const uint64_t gspan = static_cast<uint64_t>(num_descriptors) * static_cast<uint64_t>(stride_);
    if (gpu_start != 0 && gpu_start + gspan > gpu_start) gpu_end = gpu_start + gspan;
  }

  void* const mem = VirtualAlloc(nullptr, static_cast<SIZE_T>(num_descriptors) * sizeof(Descriptor),
                                 MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (mem == nullptr) return;

  auto* const hd = new HeapData();
  const uint64_t handle = reinterpret_cast<uint64_t>(heap);
  hd->handle = handle;
  hd->cpu_start = cpu_start;
  hd->cpu_end = cpu_end;
  hd->gpu_start = gpu_start;
  hd->gpu_end = gpu_end;
  hd->data = static_cast<Descriptor*>(mem);
  hd->capacity = num_descriptors;

  std::lock_guard lock(heaps_mutex_);
  owned_vm_allocs_.push_back(mem);
  owned_heaps_.push_back(hd);

  // Drop any stale CPU range that overlaps the newly allocated heap's address range (e.g., freed & recycled heap).
  std::erase_if(cpu_ranges_, [cpu_start, cpu_end](const CpuRange& r) { return r.start < cpu_end && cpu_start < r.end; });
  auto ins = std::lower_bound(cpu_ranges_.begin(), cpu_ranges_.end(), cpu_start,
                              [](const CpuRange& r, uintptr_t s) { return r.start < s; });
  cpu_ranges_.insert(ins, CpuRange{cpu_start, cpu_end, hd});

  auto* const snap = new RangeSnapshot{cpu_ranges_};
  owned_snapshots_.push_back(snap);
  range_snapshot_.store(snap, std::memory_order_release);
  if (gpu_start != 0 && gpu_end > gpu_start) {
    std::erase_if(gpu_ranges_, [gpu_start, gpu_end](const GpuRange& r) { return r.start < gpu_end && gpu_start < r.end; });
    auto gins = std::lower_bound(gpu_ranges_.begin(), gpu_ranges_.end(), gpu_start,
                                 [](const GpuRange& r, uint64_t s) { return r.start < s; });
    gpu_ranges_.insert(gins, GpuRange{gpu_start, gpu_end, hd});
    auto* const gsnap = new GpuRangeSnapshot{gpu_ranges_};
    owned_gpu_snapshots_.push_back(gsnap);
    gpu_range_snapshot_.store(gsnap, std::memory_order_release);
  }
  range_gen_.fetch_add(1, std::memory_order_acq_rel);

  // Publish into the lock-free O(1) open-addressing table (overwrite if COM pointer address was recycled).
  constexpr uint32_t kMask = kHeapTableSize - 1u;
  uint32_t slot = HashHandle(handle, kMask);
  bool inserted = false;
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t key = heap_table_[slot].handle.load(std::memory_order_relaxed);
    if (key == handle) {
      heap_table_[slot].ptr.store(hd, std::memory_order_release);
      inserted = true;
      break;
    }
    if (key == 0) {
      heap_table_[slot].ptr.store(hd, std::memory_order_relaxed);
      heap_table_[slot].handle.store(handle, std::memory_order_release);
      inserted = true;
      break;
    }
    slot = (slot + 1u) & kMask;
  }
  if (!inserted) {
    overflow_heaps_[handle] = hd;
    heap_overflow_.store(true, std::memory_order_release);
  }
  g_fast_desc_gen.fetch_add(1, std::memory_order_acq_rel);
}

void Descriptors::OnNativeCreateCbv(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
  const bool sample = GlobalCpuProfiler().Enabled() && ((++g_tls_desc_sample_ctr & kDescProfSampleMask) == 0u);
  const uint64_t prof_t0 = sample ? CpuProfiler::NowTsc() : 0;

  uint32_t idx = 0;
  if (HeapData* const hd = ResolveCpuHandle(static_cast<uintptr_t>(dest.ptr), &idx)) {
    if (idx < hd->capacity && hd->data != nullptr) {
      if (desc != nullptr && desc->BufferLocation != 0 && desc->SizeInBytes != 0)
        hd->data[idx].SetNativeCbv(desc->BufferLocation, desc->SizeInBytes);
      else
        hd->data[idx] = Descriptor{};
    }
  }

  if (sample) {
    const uint64_t t1 = CpuProfiler::NowTsc();
    const uint64_t dt = t1 > prof_t0 ? (t1 - prof_t0) : 0;
    GlobalCpuProfiler().RecordPair(CpuBucket::kDescriptors, CpuBucket::kDescUpdate, dt << kDescProfSampleShift,
                                   kDescProfSampleStride);
  }
}

void Descriptors::OnNativeCreateSrv(ID3D12Resource* res, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                    D3D12_CPU_DESCRIPTOR_HANDLE dest) {
  const bool sample = GlobalCpuProfiler().Enabled() && ((++g_tls_desc_sample_ctr & kDescProfSampleMask) == 0u);
  const uint64_t prof_t0 = sample ? CpuProfiler::NowTsc() : 0;

  uint32_t idx = 0;
  if (HeapData* const hd = ResolveCpuHandle(static_cast<uintptr_t>(dest.ptr), &idx)) {
    if (idx < hd->capacity && hd->data != nullptr) {
      if (desc != nullptr && desc->ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
        hd->data[idx].SetView(descriptor_type::acceleration_structure, resource_view{static_cast<uint64_t>(dest.ptr)});
      } else if (res != nullptr) {
        const bool is_buf = desc != nullptr && desc->ViewDimension == D3D12_SRV_DIMENSION_BUFFER;
        const descriptor_type t = is_buf ? descriptor_type::buffer_shader_resource_view
                                         : descriptor_type::shader_resource_view;
        uint32_t byte_off = 0;
        if (is_buf) {
          const uint64_t elem_stride =
              (desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) ? 4ull
                                                               : static_cast<uint64_t>(desc->Buffer.StructureByteStride);
          const uint64_t off64 = desc->Buffer.FirstElement * elem_stride;
          if (off64 <= 0xFFFFFFFFull) byte_off = static_cast<uint32_t>(off64);
        }
        hd->data[idx].SetView(t, resource_view{static_cast<uint64_t>(dest.ptr)}, byte_off);
      } else {
        hd->data[idx] = Descriptor{};
      }
    }
  }

  if (sample) {
    const uint64_t t1 = CpuProfiler::NowTsc();
    const uint64_t dt = t1 > prof_t0 ? (t1 - prof_t0) : 0;
    GlobalCpuProfiler().RecordPair(CpuBucket::kDescriptors, CpuBucket::kDescUpdate, dt << kDescProfSampleShift,
                                   kDescProfSampleStride);
  }
}

void Descriptors::OnNativeCreateUav(ID3D12Resource* res, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                    D3D12_CPU_DESCRIPTOR_HANDLE dest) {
  const bool sample = GlobalCpuProfiler().Enabled() && ((++g_tls_desc_sample_ctr & kDescProfSampleMask) == 0u);
  const uint64_t prof_t0 = sample ? CpuProfiler::NowTsc() : 0;

  uint32_t idx = 0;
  if (HeapData* const hd = ResolveCpuHandle(static_cast<uintptr_t>(dest.ptr), &idx)) {
    if (idx < hd->capacity && hd->data != nullptr) {
      if (res != nullptr) {
        const descriptor_type t = (desc != nullptr && desc->ViewDimension == D3D12_UAV_DIMENSION_BUFFER)
                                      ? descriptor_type::buffer_unordered_access_view
                                      : descriptor_type::unordered_access_view;
        hd->data[idx].SetView(t, resource_view{static_cast<uint64_t>(dest.ptr)});
      } else {
        hd->data[idx] = Descriptor{};
      }
    }
  }

  if (sample) {
    const uint64_t t1 = CpuProfiler::NowTsc();
    const uint64_t dt = t1 > prof_t0 ? (t1 - prof_t0) : 0;
    GlobalCpuProfiler().RecordPair(CpuBucket::kDescriptors, CpuBucket::kDescUpdate, dt << kDescProfSampleShift,
                                   kDescProfSampleStride);
  }
}

void Descriptors::OnNativeCopyDescriptorsSimple(uint32_t num_descriptors, D3D12_CPU_DESCRIPTOR_HANDLE dst_start,
                                                D3D12_CPU_DESCRIPTOR_HANDLE src_start) {
  const bool sample = GlobalCpuProfiler().Enabled() && ((++g_tls_desc_sample_ctr & kDescProfSampleMask) == 0u);
  const uint64_t prof_t0 = sample ? CpuProfiler::NowTsc() : 0;

  const uint64_t gen = range_gen_.load(std::memory_order_acquire);
  uint32_t dst_idx = 0;
  uint32_t src_idx = 0;
  HeapData* const dst_hd = ResolveCpuHandleWithGen(static_cast<uintptr_t>(dst_start.ptr), gen, &dst_idx);
  if (dst_hd != nullptr) {
    const HeapData* const src_hd = ResolveCpuHandleWithGen(static_cast<uintptr_t>(src_start.ptr), gen, &src_idx);
    CopySlots(dst_hd, dst_idx, src_hd, src_idx, num_descriptors);
  }

  if (sample) {
    const uint64_t t1 = CpuProfiler::NowTsc();
    const uint64_t dt = t1 > prof_t0 ? (t1 - prof_t0) : 0;
    GlobalCpuProfiler().RecordPair(CpuBucket::kDescriptors, CpuBucket::kDescCopy, dt << kDescProfSampleShift,
                                   kDescProfSampleStride);
  }
}

void Descriptors::OnNativeCopyDescriptors(uint32_t num_dst_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* dst_starts,
                                          const uint32_t* dst_sizes, uint32_t num_src_ranges,
                                          const D3D12_CPU_DESCRIPTOR_HANDLE* src_starts, const uint32_t* src_sizes) {
  if (dst_starts == nullptr || src_starts == nullptr) return;
  const bool sample = GlobalCpuProfiler().Enabled() && ((++g_tls_desc_sample_ctr & kDescProfSampleMask) == 0u);
  const uint64_t prof_t0 = sample ? CpuProfiler::NowTsc() : 0;

  const uint64_t gen = range_gen_.load(std::memory_order_acquire);

  // Fast path for the common D3D12 gather copy: 1 contiguous destination range populated from N single-descriptor
  // source handles (src_sizes == nullptr). Resolves dst once and keeps the active src heap bounds in registers.
  if (num_dst_ranges == 1u && src_sizes == nullptr) {
    const uint32_t dst_count = dst_sizes != nullptr ? dst_sizes[0] : 1u;
    const uint32_t total = (std::min)(dst_count, num_src_ranges);
    uint32_t dst_idx = 0;
    HeapData* const dst_hd =
        total > 0 ? ResolveCpuHandleWithGen(static_cast<uintptr_t>(dst_starts[0].ptr), gen, &dst_idx) : nullptr;
    if (dst_hd != nullptr && dst_hd->data != nullptr && dst_idx < dst_hd->capacity) {
      const uint32_t n = (std::min)(total, dst_hd->capacity - dst_idx);
      Descriptor* const dst_out = dst_hd->data + dst_idx;
      const HeapData* src_hd = nullptr;
      uintptr_t s_start = 0;
      uintptr_t s_end = 0;
      for (uint32_t i = 0; i < n; ++i) {
        const uintptr_t sptr = static_cast<uintptr_t>(src_starts[i].ptr);
        uint32_t src_idx = 0;
        if (sptr >= s_start && sptr < s_end) {
          src_idx = IndexFromByteOffset(sptr - s_start);
        } else {
          src_hd = ResolveCpuHandleWithGen(sptr, gen, &src_idx);
          if (src_hd != nullptr) {
            s_start = src_hd->cpu_start;
            s_end = src_hd->cpu_end;
          } else {
            s_start = 0;
            s_end = 0;
          }
        }
        if (src_hd != nullptr && src_hd->data != nullptr && src_idx < src_hd->capacity) {
          dst_out[i] = src_hd->data[src_idx];
        } else {
          dst_out[i] = Descriptor{};
        }
      }
    }
  } else {
    uint32_t di = 0;
    uint32_t si = 0;
    uint32_t drem = 0;
    uint32_t srem = 0;
    HeapData* dst_hd = nullptr;
    const HeapData* src_hd = nullptr;
    uint32_t dst_idx = 0;
    uint32_t src_idx = 0;

    while ((drem > 0 || di < num_dst_ranges) && (srem > 0 || si < num_src_ranges)) {
      while (drem == 0 && di < num_dst_ranges) {
        drem = dst_sizes != nullptr ? dst_sizes[di] : 1u;
        if (drem > 0) {
          dst_hd = ResolveCpuHandleWithGen(static_cast<uintptr_t>(dst_starts[di].ptr), gen, &dst_idx);
        }
        ++di;
      }
      while (srem == 0 && si < num_src_ranges) {
        srem = src_sizes != nullptr ? src_sizes[si] : 1u;
        if (srem > 0) {
          src_hd = ResolveCpuHandleWithGen(static_cast<uintptr_t>(src_starts[si].ptr), gen, &src_idx);
        }
        ++si;
      }
      if (drem == 0 || srem == 0) break;

      const uint32_t chunk = (std::min)(drem, srem);
      if (dst_hd != nullptr) {
        CopySlots(dst_hd, dst_idx, src_hd, src_idx, chunk);
      }
      dst_idx += chunk;
      src_idx += chunk;
      drem -= chunk;
      srem -= chunk;
    }
  }

  if (sample) {
    const uint64_t t1 = CpuProfiler::NowTsc();
    const uint64_t dt = t1 > prof_t0 ? (t1 - prof_t0) : 0;
    GlobalCpuProfiler().RecordPair(CpuBucket::kDescriptors, CpuBucket::kDescCopy, dt << kDescProfSampleShift,
                                   kDescProfSampleStride);
  }
}

buffer_range Descriptors::ResolveBufferVa(uint64_t va, uint64_t size, uint64_t* resource_size) const {
  if (resource_size) *resource_size = 0;
  if (va == 0) return {};
  const uint64_t gen = buffer_gen_.load(std::memory_order_acquire);
  const bool overlapping = has_overlapping_buffers_.load(std::memory_order_acquire);
  uint64_t res_handle = 0;
  uint64_t va_start = 0;
  if (g_tls_buf_va_cache.Lookup(this, gen, va, size, overlapping, &res_handle, &va_start, resource_size)) {
    return {{res_handle}, va - va_start, size};
  }

  std::shared_lock lock(buffers_mutex_);
  if (buffers_.empty()) return {};
  auto it = std::upper_bound(buffers_.begin(), buffers_.end(), va,
                             [](uint64_t v, const BufferEntry& e) { return v < e.va_start; });
  if (it == buffers_.begin()) return {};
  --it;

  const BufferEntry* best = nullptr;
  if (va >= it->va_start && va < it->va_end) {
    best = &(*it);
  }
  if (overlapping &&
      (best == nullptr || (size != UINT64_MAX && (va - best->va_start) + size > (best->va_end - best->va_start)))) {
    for (auto scan = it;; --scan) {
      if (va >= scan->va_start && va < scan->va_end) {
        if (best == nullptr) best = &(*scan);
        if (size == UINT64_MAX || (va - scan->va_start) + size <= (scan->va_end - scan->va_start)) {
          best = &(*scan);
          break;
        }
      }
      if (scan == buffers_.begin()) break;
    }
  }
  if (best == nullptr) return {};
  if (resource_size) *resource_size = best->va_end - best->va_start;
  g_tls_buf_va_cache.Insert(best->va_start, best->va_end, best->resource_handle);
  return {{best->resource_handle}, va - best->va_start, size};
}

buffer_range Descriptors::ResolveCbv(const Descriptor& d) const {
  const descriptor_type t = d.Type();
  if (t != descriptor_type::constant_buffer && t != descriptor_type::shader_storage_buffer) return {};
  return ResolveBufferVa(d.handle, d.CbvSize());
}

const Descriptors::LayoutData* Descriptors::FindLayout(uint64_t handle) const {
  if (handle == 0) return nullptr;
  constexpr uint32_t kMask = kLayoutTableSize - 1u;
  uint32_t slot = HashHandle(handle, kMask);
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t key = layout_table_[slot].handle.load(std::memory_order_acquire);
    if (key == handle) return layout_table_[slot].ptr.load(std::memory_order_acquire);
    if (key == 0) break;
    slot = (slot + 1u) & kMask;
  }
  if (!layout_overflow_.load(std::memory_order_acquire)) return nullptr;
  std::lock_guard lock(layouts_mutex_);
  const auto it = overflow_layouts_.find(handle);
  return it != overflow_layouts_.end() ? it->second : nullptr;
}

bool Descriptors::Find(device* device, pipeline_layout layout, const descriptor_table* tables, uint32_t table_count,
                       shader_stage stage, RegisterKind kind, uint32_t reg, uint32_t space, descriptor_heap* heap,
                       uint32_t* offset) const {
  if (tables == nullptr || table_count == 0) return false;
  const LayoutData* const ld = FindLayout(layout.handle);
  if (ld == nullptr) return false;
  const std::vector<Param>& params = ld->params;
  for (size_t index = 0; index < params.size() && index < table_count; ++index) {
    if (tables[index] == 0) continue;
    const Param& param = params[index];
    if (param.type != pipeline_layout_param_type::descriptor_table &&
        param.type != pipeline_layout_param_type::descriptor_table_with_flags)
      continue;
    for (const descriptor_range& range : param.ranges) {
      if ((range.visibility & stage) == 0 || !Matches(kind, range.type) || range.dx_register_space != space) continue;
      if (reg < range.dx_register_index || (range.count != UINT32_MAX && reg - range.dx_register_index >= range.count))
        continue;
      device->get_descriptor_heap_offset(tables[index], range.binding + (reg - range.dx_register_index), 0, heap,
                                         offset);
      return true;
    }
  }
  return false;
}

void Descriptors::FindVsMaterialCbs(device* device, pipeline_layout layout, const descriptor_table* tables,
                                    uint32_t table_count, buffer_range* out_b4, buffer_range* out_b5,
                                    buffer_range* out_b10) const {
  if (out_b4 != nullptr) *out_b4 = {};
  if (out_b5 != nullptr) *out_b5 = {};
  if (out_b10 != nullptr) *out_b10 = {};
  if (tables == nullptr || table_count == 0) return;
  const LayoutData* const ld = FindLayout(layout.handle);
  if (ld == nullptr) return;

  auto read_cb = [this](const HeapData* hd, uint32_t off) -> buffer_range {
    if (hd == nullptr || hd->data == nullptr || off >= hd->capacity) return {};
    return ResolveCbv(hd->data[off]);
  };

  // Fast path: ER's material root signature places VS b4, b5, and b10 in the exact same descriptor table (param 1).
  const uint32_t p4 = ld->vs_b4.param;
  if (p4 != UINT32_MAX && p4 == ld->vs_b5.param && p4 == ld->vs_b10.param && p4 < table_count && tables[p4] != 0) {
    descriptor_heap heap = {0};
    uint32_t base_off = 0;
    device->get_descriptor_heap_offset(tables[p4], 0, 0, &heap, &base_off);
    const HeapData* const hd = FindHeap(heap.handle);
    if (hd != nullptr) {
      if (out_b4 != nullptr) *out_b4 = read_cb(hd, base_off + ld->vs_b4.binding);
      if (out_b5 != nullptr) *out_b5 = read_cb(hd, base_off + ld->vs_b5.binding);
      if (out_b10 != nullptr) *out_b10 = read_cb(hd, base_off + ld->vs_b10.binding);
    }
    return;
  }

  auto fetch_slot = [&](const MaterialSlot& slot, buffer_range* out) {
    if (out == nullptr || slot.param == UINT32_MAX || slot.param >= table_count || tables[slot.param] == 0) return;
    descriptor_heap heap = {0};
    uint32_t off = 0;
    device->get_descriptor_heap_offset(tables[slot.param], slot.binding, 0, &heap, &off);
    *out = read_cb(FindHeap(heap.handle), off);
  };
  fetch_slot(ld->vs_b4, out_b4);
  fetch_slot(ld->vs_b5, out_b5);
  fetch_slot(ld->vs_b10, out_b10);
}

Descriptors::PropPixelInputs Descriptors::FindPropPixelInputs(device* device, pipeline_layout layout,
                                                               const descriptor_table* tables,
                                                               uint32_t table_count, uint32_t texture_count) const {
  PropPixelInputs out;
  const auto* ld = FindLayout(layout.handle);
  if (!ld || !tables) return out;
  uint32_t param = UINT32_MAX;
  const HeapData* hd = nullptr;
  uint32_t base = 0;
  auto resolve = [&](const MaterialSlot& slot) -> const Descriptor* {
    if (slot.param >= table_count || tables[slot.param] == 0) return nullptr;
    if (param != slot.param) {
      param = slot.param;
      descriptor_heap heap = {};
      device->get_descriptor_heap_offset(tables[param], 0, 0, &heap, &base);
      hd = FindHeap(heap.handle);
    }
    if (!hd || !hd->data || base >= hd->capacity || slot.binding >= hd->capacity - base) return nullptr;
    return &hd->data[base + slot.binding];
  };
  if (const auto* d = resolve(ld->vs_b11)) out.scroll = ResolveCbv(*d);
  for (uint32_t i = 0; i < texture_count && i < kPropTextures; ++i) {
    const auto* d = resolve(ld->ps_textures[i]);
    if (d && Matches(RegisterKind::kShaderResource, d->Type())) out.textures[i] = resource_view{d->handle};
  }
  for (uint32_t i = 0; i < 3; ++i) {
    if (const auto* d = resolve(ld->ps_constants[i])) out.constants[i] = ResolveCbv(*d);
  }
  return out;
}

resource_view Descriptors::View(descriptor_heap heap, uint32_t offset) const {
  const HeapData* const hd = FindHeap(heap.handle);
  if (hd == nullptr || hd->data == nullptr || offset >= hd->capacity) return {0};
  const Descriptor& d = hd->data[offset];
  const descriptor_type t = d.Type();
  return Matches(RegisterKind::kShaderResource, t) || Matches(RegisterKind::kUnorderedAccess, t) ||
                 t == descriptor_type::sampler_with_resource_view
             ? resource_view{d.handle}
             : resource_view{0};
}

buffer_range Descriptors::Buffer(descriptor_heap heap, uint32_t offset) const {
  const HeapData* const hd = FindHeap(heap.handle);
  if (hd == nullptr || hd->data == nullptr || offset >= hd->capacity) return {};
  return ResolveCbv(hd->data[offset]);
}

bool Descriptors::ResolveGpuTable(uint64_t gpu_ptr, GpuTableHandle* out) const {
  if (gpu_ptr == 0 || out == nullptr) return false;
  const uint64_t gen = range_gen_.load(std::memory_order_acquire);
  uint64_t start = 0;
  if (auto* const cached = static_cast<const HeapData*>(g_tls_gpu_range_cache.Lookup(this, gen, gpu_ptr, &start))) {
    if (cached->data == nullptr) return false;
    out->heap = cached;
    out->base_idx = IndexFromByteOffset(static_cast<uintptr_t>(gpu_ptr - start));
    return true;
  }
  const GpuRangeSnapshot* const snap = gpu_range_snapshot_.load(std::memory_order_acquire);
  if (snap == nullptr || snap->entries.empty()) return false;
  const auto& entries = snap->entries;
  size_t lo = 0;
  size_t hi = entries.size();
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (entries[mid].start <= gpu_ptr)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == 0) return false;
  const GpuRange& r = entries[lo - 1];
  if (gpu_ptr < r.start || gpu_ptr >= r.end || r.hd == nullptr || r.hd->data == nullptr) return false;
  g_tls_gpu_range_cache.Insert(r.start, r.end, r.hd);
  out->heap = r.hd;
  out->base_idx = IndexFromByteOffset(static_cast<uintptr_t>(gpu_ptr - r.start));
  return true;
}

bool Descriptors::ReadGpuTableSlot(const GpuTableHandle& tbl, uint32_t slot_offset, GpuDescriptorInfo* out) const {
  if (tbl.heap == nullptr || out == nullptr) return false;
  *out = {};
  const auto* const hd = static_cast<const HeapData*>(tbl.heap);
  const uint32_t idx = tbl.base_idx + slot_offset;
  if (idx >= hd->capacity) return false;
  const Descriptor& d = hd->data[idx];
  if (d.handle == 0) return false;
  out->type = d.Type();
  if (out->type == descriptor_type::constant_buffer || out->type == descriptor_type::shader_storage_buffer) {
    out->cbv_va = d.handle;
    const uint64_t sz = d.CbvSize();
    out->cbv_size = sz == UINT64_MAX ? 0u : static_cast<uint32_t>(sz);
    out->cbv = ResolveCbv(d);
    return out->cbv.buffer != 0;
  }
  out->view = resource_view{d.handle};
  out->byte_offset = d.offset;
  return true;
}

bool Descriptors::ResolveGpuDescriptor(uint64_t gpu_ptr, uint32_t slot_offset, GpuDescriptorInfo* out) const {
  GpuTableHandle tbl;
  return ResolveGpuTable(gpu_ptr, &tbl) && ReadGpuTableSlot(tbl, slot_offset, out);
}

std::vector<Descriptors::ParamInfo> Descriptors::Params(pipeline_layout layout) const {
  std::vector<ParamInfo> out;
  const LayoutData* const ld = FindLayout(layout.handle);
  if (ld == nullptr) return out;
  for (const Param& param : ld->params) out.push_back({param.type, param.ranges});
  return out;
}

bool Descriptors::HasMaterialVertexTables(pipeline_layout layout) const {
  const LayoutData* const ld = FindLayout(layout.handle);
  if (ld == nullptr || ld->params.size() < 7) return false;
  struct Expected {
    descriptor_type type;
    uint32_t first, count;
  };
  static const Expected kExpected[] = {
      {descriptor_type::constant_buffer, 0, 4},       {descriptor_type::constant_buffer, 4, 10},
      {descriptor_type::shader_resource_view, 0, 4},  {descriptor_type::shader_resource_view, 4, 16},
      {descriptor_type::shader_resource_view, 20, 46}, {descriptor_type::sampler, 0, 4},
      {descriptor_type::sampler, 4, 12},
  };
  for (size_t i = 0; i < 7; ++i) {
    const Param& param = ld->params[i];
    if ((param.type != pipeline_layout_param_type::descriptor_table &&
         param.type != pipeline_layout_param_type::descriptor_table_with_flags) ||
        param.ranges.size() != 1)
      return false;
    const descriptor_range& r = param.ranges[0];
    const bool view = kExpected[i].type == descriptor_type::shader_resource_view;
    const bool type_ok = view ? Matches(RegisterKind::kShaderResource, r.type) : r.type == kExpected[i].type;
    if (!type_ok || r.dx_register_index != kExpected[i].first || r.count != kExpected[i].count ||
        r.dx_register_space != 0 || r.binding != 0 || (r.visibility & shader_stage::vertex) == 0)
      return false;
  }
  return true;
}

std::string Descriptors::Describe(pipeline_layout layout) const {
  const LayoutData* const ld = FindLayout(layout.handle);
  if (ld == nullptr) return "unknown layout\n";
  static const char* kTypes[] = {"table", "root constants", "root descriptor", "push ranges", "table", "push ranges"};
  static const char* kKinds[] = {"s", "s+view", "t", "u", "t(buf)", "u(buf)", "b", "st", "b(dyn)", "st(dyn)", "as"};
  std::string out;
  for (size_t i = 0; i < ld->params.size(); ++i) {
    const Param& param = ld->params[i];
    const auto type = static_cast<uint32_t>(param.type);
    out += "  [" + std::to_string(i) + "] " + (type < 6 ? kTypes[type] : "?") + ":";
    for (const descriptor_range& r : param.ranges) {
      if (param.type == pipeline_layout_param_type::push_constants) {
        out += " b" + std::to_string(r.dx_register_index) + " (" + std::to_string(r.count) + " dwords) vis" +
               std::to_string(static_cast<uint32_t>(r.visibility)) + ";";
        continue;
      }
      const auto kind = static_cast<uint32_t>(r.type);
      const std::string last =
          r.count == UINT32_MAX ? "+" : r.count > 1 ? "-" + std::to_string(r.dx_register_index + r.count - 1) : "";
      out += " " + std::string(kind < 11 ? kKinds[kind] : "?") + std::to_string(r.dx_register_index) + last +
             (r.dx_register_space != 0 ? " space" + std::to_string(r.dx_register_space) : "") + " @" +
             std::to_string(r.binding) + " vis" + std::to_string(static_cast<uint32_t>(r.visibility)) + ";";
    }
    out += "\n";
  }
  return out;
}

void Descriptors::OnInitDevice(device* dev) {
  auto* const self = dev->create_private_data<Descriptors>();
  if (dev->get_api() == device_api::d3d12) {
    self->InstallNativeHook(reinterpret_cast<ID3D12Device*>(dev->get_native()));
  }
  if (g_fast_desc_device.load(std::memory_order_acquire) == nullptr) {
    g_fast_desc_gen.fetch_add(1, std::memory_order_acq_rel);
    g_fast_desc_self.store(self, std::memory_order_release);
    g_fast_desc_device.store(dev, std::memory_order_release);
  }
}

void Descriptors::OnDestroyDevice(device* dev) {
  if (auto* const self = dev->get_private_data<Descriptors>()) {
    self->RemoveNativeHook();
  }
  if (g_fast_desc_device.load(std::memory_order_acquire) == dev) {
    g_fast_desc_device.store(nullptr, std::memory_order_release);
    g_fast_desc_self.store(nullptr, std::memory_order_release);
    g_fast_desc_gen.fetch_add(1, std::memory_order_acq_rel);
  }
  dev->destroy_private_data<Descriptors>();
}

void Descriptors::OnInitResource(device* dev, const resource_desc& desc, const subresource_data*, resource_usage,
                                 resource res) {
  if (dev == nullptr || desc.type != resource_type::buffer || res == 0 || dev->get_api() != device_api::d3d12) return;
  auto* const self = GetForDevice(dev);
  if (self == nullptr) return;
  auto* const native = reinterpret_cast<ID3D12Resource*>(res.handle);
  if (native == nullptr) return;
  const uint64_t va = native->GetGPUVirtualAddress();
  if (va != 0 && desc.buffer.size > 0) {
    self->TrackBuffer(res.handle, va, desc.buffer.size);
  }
}

void Descriptors::OnDestroyResource(device* dev, resource res) {
  if (dev == nullptr || res == 0 || dev->get_api() != device_api::d3d12) return;
  auto* const self = GetForDevice(dev);
  if (self == nullptr) return;
  const resource_desc desc = dev->get_resource_desc(res);
  if (desc.type != resource_type::buffer) return;
  auto* const native = reinterpret_cast<ID3D12Resource*>(res.handle);
  const uint64_t va = native != nullptr ? native->GetGPUVirtualAddress() : 0;
  self->UntrackBuffer(res.handle, va);
}

void Descriptors::OnInitPipelineLayout(device* device, uint32_t count, const pipeline_layout_param* params,
                                       pipeline_layout layout) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return;
  auto* ld = new LayoutData();
  ld->params.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    ld->params[i].type = params[i].type;
    switch (params[i].type) {
      case pipeline_layout_param_type::descriptor_table:
        ld->params[i].ranges.assign(params[i].descriptor_table.ranges,
                                    params[i].descriptor_table.ranges + params[i].descriptor_table.count);
        break;
      case pipeline_layout_param_type::descriptor_table_with_flags:
        for (uint32_t r = 0; r < params[i].descriptor_table_with_flags.count; ++r)
          ld->params[i].ranges.push_back(params[i].descriptor_table_with_flags.ranges[r]);  // slices off the flags
        break;
      case pipeline_layout_param_type::push_descriptors:
        ld->params[i].ranges.push_back(params[i].push_descriptors);
        break;
      case pipeline_layout_param_type::push_constants: {
        const constant_range& c = params[i].push_constants;
        ld->params[i].ranges.push_back({c.binding, c.dx_register_index, c.dx_register_space, c.count, c.visibility, 1,
                                        descriptor_type::constant_buffer});
        break;
      }
      default:
        break;
    }
    if (params[i].type == pipeline_layout_param_type::descriptor_table ||
        params[i].type == pipeline_layout_param_type::descriptor_table_with_flags) {
      for (const descriptor_range& r : ld->params[i].ranges) {
        if (r.dx_register_space != 0) continue;
        auto match = [&](uint32_t reg, MaterialSlot& out) {
          if (out.param == UINT32_MAX && reg >= r.dx_register_index && reg - r.dx_register_index < r.count)
            out = {i, r.binding + (reg - r.dx_register_index)};
        };
        if ((r.visibility & shader_stage::vertex) != 0 && r.type == descriptor_type::constant_buffer) {
          match(4, ld->vs_b4);
          match(5, ld->vs_b5);
          match(10, ld->vs_b10);
          match(11, ld->vs_b11);
        }
        if ((r.visibility & shader_stage::pixel) != 0) {
          if (r.type == descriptor_type::constant_buffer) {
            for (uint32_t j = 0; j < 3; ++j) match(j + 1, ld->ps_constants[j]);
          } else if (Matches(RegisterKind::kShaderResource, r.type)) {
            for (uint32_t j = 0; j < kPropTextures; ++j) match(j, ld->ps_textures[j]);
          }
        }
      }
    }
  }

  std::lock_guard lock(self->layouts_mutex_);
  self->owned_layouts_.push_back(ld);
  constexpr uint32_t kMask = kLayoutTableSize - 1u;
  uint32_t slot = HashHandle(layout.handle, kMask);
  bool inserted = false;
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t key = self->layout_table_[slot].handle.load(std::memory_order_relaxed);
    if (key == layout.handle) {
      self->layout_table_[slot].ptr.store(ld, std::memory_order_release);
      inserted = true;
      break;
    }
    if (key == 0) {
      self->layout_table_[slot].ptr.store(ld, std::memory_order_relaxed);
      self->layout_table_[slot].handle.store(layout.handle, std::memory_order_release);
      inserted = true;
      break;
    }
    slot = (slot + 1u) & kMask;
  }
  if (!inserted) {
    self->overflow_layouts_[layout.handle] = ld;
    self->layout_overflow_.store(true, std::memory_order_release);
  }
}

void Descriptors::OnDestroyPipelineLayout(device* device, pipeline_layout layout) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return;
  std::lock_guard lock(self->layouts_mutex_);
  constexpr uint32_t kMask = kLayoutTableSize - 1u;
  uint32_t slot = HashHandle(layout.handle, kMask);
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t key = self->layout_table_[slot].handle.load(std::memory_order_relaxed);
    if (key == layout.handle) {
      self->layout_table_[slot].ptr.store(nullptr, std::memory_order_release);
      return;
    }
    if (key == 0) break;
    slot = (slot + 1u) & kMask;
  }
  const auto it = self->overflow_layouts_.find(layout.handle);
  if (it != self->overflow_layouts_.end()) it->second = nullptr;
}

}  // namespace erdlss
