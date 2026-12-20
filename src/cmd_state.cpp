// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>

#include "cmd_state.hpp"

#include <algorithm>
#include <cstring>

using namespace reshade::api;

namespace erdlss {

static_assert(sizeof(D3D12_VIEWPORT) == sizeof(viewport), "D3D12_VIEWPORT and reshade::api::viewport must match");
static_assert(sizeof(D3D12_RECT) == sizeof(rect), "D3D12_RECT and reshade::api::rect must match");

namespace {

thread_local uint32_t g_tls_suppress_depth = 0;

// Per-thread 2-entry MRU cache mapping ID3D12GraphicsCommandList* -> CmdState*.
struct TlsCmdStateCache {
  const CmdStateTracker* owner = nullptr;
  uint64_t gen = 0;
  uint64_t key0 = 0, key1 = 0;
  CmdState* val0 = nullptr;
  CmdState* val1 = nullptr;

  CmdState* Lookup(const CmdStateTracker* o, uint64_t g, uint64_t k) noexcept {
    if (owner != o || gen != g) {
      owner = o;
      gen = g;
      key0 = key1 = 0;
      val0 = val1 = nullptr;
      return nullptr;
    }
    if (key0 == k) return val0;
    if (key1 == k) {
      std::swap(key0, key1);
      std::swap(val0, val1);
      return val0;
    }
    return nullptr;
  }

  void Insert(uint64_t k, CmdState* v) noexcept {
    key1 = key0;
    val1 = val0;
    key0 = k;
    val0 = v;
  }
};
thread_local TlsCmdStateCache g_tls_cmd_cache;

inline uint32_t HashPtr(uint64_t h, uint32_t mask) noexcept {
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 33;
  return static_cast<uint32_t>(h) & mask;
}

// Exact immutable ID3D12GraphicsCommandListVtbl slot indices (verified against Windows SDK d3d12.h).
constexpr size_t kSlotReset = 10;
constexpr size_t kSlotClearState = 11;
constexpr size_t kSlotIASetPrimitiveTopology = 20;
constexpr size_t kSlotRSSetViewports = 21;
constexpr size_t kSlotRSSetScissorRects = 22;
constexpr size_t kSlotOMSetStencilRef = 24;
constexpr size_t kSlotResourceBarrier = 26;
constexpr size_t kSlotSetDescriptorHeaps = 28;
constexpr size_t kSlotSetComputeRootSignature = 29;
constexpr size_t kSlotSetGraphicsRootSignature = 30;
constexpr size_t kSlotSetComputeRootDescriptorTable = 31;
constexpr size_t kSlotSetGraphicsRootDescriptorTable = 32;
constexpr size_t kSlotIASetIndexBuffer = 43;
constexpr size_t kSlotIASetVertexBuffers = 44;
constexpr size_t kSlotOMSetRenderTargets = 46;

enum HookIdx : size_t {
  kHReset = 0,
  kHClearState,
  kHIASetPrimitiveTopology,
  kHRSSetViewports,
  kHRSSetScissorRects,
  kHOMSetStencilRef,
  kHResourceBarrier,
  kHSetDescriptorHeaps,
  kHSetComputeRootSignature,
  kHSetGraphicsRootSignature,
  kHSetComputeRootDescriptorTable,
  kHSetGraphicsRootDescriptorTable,
  kHIASetIndexBuffer,
  kHIASetVertexBuffers,
  kHOMSetRenderTargets,
  kHookCount,
};

constexpr size_t kHookSlots[kHookCount] = {
    kSlotReset,
    kSlotClearState,
    kSlotIASetPrimitiveTopology,
    kSlotRSSetViewports,
    kSlotRSSetScissorRects,
    kSlotOMSetStencilRef,
    kSlotResourceBarrier,
    kSlotSetDescriptorHeaps,
    kSlotSetComputeRootSignature,
    kSlotSetGraphicsRootSignature,
    kSlotSetComputeRootDescriptorTable,
    kSlotSetGraphicsRootDescriptorTable,
    kSlotIASetIndexBuffer,
    kSlotIASetVertexBuffers,
    kSlotOMSetRenderTargets,
};

using ResetFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using ClearStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using IASetPrimitiveTopologyFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, D3D12_PRIMITIVE_TOPOLOGY);
using RSSetViewportsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_VIEWPORT*);
using RSSetScissorRectsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RECT*);
using OMSetStencilRefFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT);
using ResourceBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using SetDescriptorHeapsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using SetRootSignatureFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using SetRootDescriptorTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using IASetIndexBufferFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, const D3D12_INDEX_BUFFER_VIEW*);
using IASetVertexBuffersFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT,
                                                      const D3D12_VERTEX_BUFFER_VIEW*);
using OMSetRenderTargetsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT,
                                                      const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                                      const D3D12_CPU_DESCRIPTOR_HANDLE*);

constexpr size_t kMaxHookedVtables = 8;
struct CmdVtableHook {
  void** vtable = nullptr;
  void* orig[kHookCount] = {};
  void* hook[kHookCount] = {};
  bool installed[kHookCount] = {};
};

std::mutex g_vtable_mutex;
CmdVtableHook g_vtables[kMaxHookedVtables] = {};
std::atomic<size_t> g_vtable_count{0};
std::atomic<CmdStateTracker*> g_active_tracker{nullptr};

inline const CmdVtableHook* FindVtable(const void* self) noexcept {
  if (self == nullptr) return nullptr;
  void** const vt = *reinterpret_cast<void** const*>(self);
  const size_t n = g_vtable_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    if (g_vtables[i].vtable == vt) return &g_vtables[i];
  }
  return nullptr;
}

inline CmdState* LookupActive(ID3D12GraphicsCommandList* self) noexcept {
  if (g_tls_suppress_depth != 0) return nullptr;
  CmdStateTracker* const t = g_active_tracker.load(std::memory_order_acquire);
  return t != nullptr ? t->Find(self) : nullptr;
}

HRESULT STDMETHODCALLTYPE HookReset(ID3D12GraphicsCommandList* self, ID3D12CommandAllocator* alloc,
                                    ID3D12PipelineState* pso) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHReset] == nullptr) return E_FAIL;
  const HRESULT hr = reinterpret_cast<ResetFn>(vh->orig[kHReset])(self, alloc, pso);
  if (SUCCEEDED(hr)) {
    if (CmdState* const s = LookupActive(self)) s->Clear();
  }
  return hr;
}

void STDMETHODCALLTYPE HookClearState(ID3D12GraphicsCommandList* self, ID3D12PipelineState* pso) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHClearState] == nullptr) return;
  reinterpret_cast<ClearStateFn>(vh->orig[kHClearState])(self, pso);
  if (CmdState* const s = LookupActive(self)) s->Clear();
}

void STDMETHODCALLTYPE HookIASetPrimitiveTopology(ID3D12GraphicsCommandList* self, D3D12_PRIMITIVE_TOPOLOGY topo) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHIASetPrimitiveTopology] == nullptr) return;
  reinterpret_cast<IASetPrimitiveTopologyFn>(vh->orig[kHIASetPrimitiveTopology])(self, topo);
  if (CmdState* const s = LookupActive(self)) {
    s->primitive_topology = FromD3d12Topology(topo);
  }
}

void STDMETHODCALLTYPE HookRSSetViewports(ID3D12GraphicsCommandList* self, UINT count, const D3D12_VIEWPORT* vps) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHRSSetViewports] == nullptr) return;
  reinterpret_cast<RSSetViewportsFn>(vh->orig[kHRSSetViewports])(self, count, vps);
  if (CmdState* const s = LookupActive(self)) {
    const uint32_t n = vps != nullptr ? (std::min)(static_cast<uint32_t>(count), CmdState::kMaxViewports) : 0u;
    if (n > 0) std::memcpy(s->viewports, vps, static_cast<size_t>(n) * sizeof(viewport));
    s->viewport_count = n;
  }
}

void STDMETHODCALLTYPE HookRSSetScissorRects(ID3D12GraphicsCommandList* self, UINT count, const D3D12_RECT* rects) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHRSSetScissorRects] == nullptr) return;
  reinterpret_cast<RSSetScissorRectsFn>(vh->orig[kHRSSetScissorRects])(self, count, rects);
  if (CmdState* const s = LookupActive(self)) {
    const uint32_t n = rects != nullptr ? (std::min)(static_cast<uint32_t>(count), CmdState::kMaxViewports) : 0u;
    if (n > 0) std::memcpy(s->scissor_rects, rects, static_cast<size_t>(n) * sizeof(rect));
    s->scissor_count = n;
  }
}

void STDMETHODCALLTYPE HookOMSetStencilRef(ID3D12GraphicsCommandList* self, UINT ref) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHOMSetStencilRef] == nullptr) return;
  reinterpret_cast<OMSetStencilRefFn>(vh->orig[kHOMSetStencilRef])(self, ref);
  if (CmdState* const s = LookupActive(self)) {
    s->stencil_ref = ref;
  }
}

void STDMETHODCALLTYPE HookResourceBarrier(ID3D12GraphicsCommandList* self, UINT count,
                                           const D3D12_RESOURCE_BARRIER* barriers) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHResourceBarrier] == nullptr) return;
  reinterpret_cast<ResourceBarrierFn>(vh->orig[kHResourceBarrier])(self, count, barriers);
  if (g_tls_suppress_depth != 0 || count == 0 || barriers == nullptr) return;
  CmdStateTracker* const t = g_active_tracker.load(std::memory_order_acquire);
  if (t == nullptr) return;
  const auto cb = t->barrier_callback();
  if (cb != nullptr && t->Find(self) != nullptr) {
    cb(count, barriers);
  }
}

void STDMETHODCALLTYPE HookSetDescriptorHeaps(ID3D12GraphicsCommandList* self, UINT count,
                                              ID3D12DescriptorHeap* const* heaps) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHSetDescriptorHeaps] == nullptr) return;
  reinterpret_cast<SetDescriptorHeapsFn>(vh->orig[kHSetDescriptorHeaps])(self, count, heaps);
  if (CmdState* const s = LookupActive(self)) {
    const uint32_t n = heaps != nullptr ? (std::min)(static_cast<uint32_t>(count), 2u) : 0u;
    s->descriptor_heaps[0] = n >= 1u ? heaps[0] : nullptr;
    s->descriptor_heaps[1] = n >= 2u ? heaps[1] : nullptr;
    s->descriptor_heap_count = n;
  }
}

void STDMETHODCALLTYPE HookSetComputeRootSignature(ID3D12GraphicsCommandList* self, ID3D12RootSignature* rs) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHSetComputeRootSignature] == nullptr) return;
  reinterpret_cast<SetRootSignatureFn>(vh->orig[kHSetComputeRootSignature])(self, rs);
  if (CmdState* const s = LookupActive(self)) {
    const pipeline_layout pl{reinterpret_cast<uint64_t>(rs)};
    if (s->cmp_layout != pl) {
      s->cmp_layout = pl;
      s->cmp_table_count = 0;
    }
  }
}

void STDMETHODCALLTYPE HookSetGraphicsRootSignature(ID3D12GraphicsCommandList* self, ID3D12RootSignature* rs) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHSetGraphicsRootSignature] == nullptr) return;
  reinterpret_cast<SetRootSignatureFn>(vh->orig[kHSetGraphicsRootSignature])(self, rs);
  if (CmdState* const s = LookupActive(self)) {
    const pipeline_layout pl{reinterpret_cast<uint64_t>(rs)};
    if (s->gfx_layout != pl) {
      s->gfx_layout = pl;
      s->gfx_table_count = 0;
    }
  }
}

void STDMETHODCALLTYPE HookSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* self, UINT param_idx,
                                                         D3D12_GPU_DESCRIPTOR_HANDLE base) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHSetComputeRootDescriptorTable] == nullptr) return;
  reinterpret_cast<SetRootDescriptorTableFn>(vh->orig[kHSetComputeRootDescriptorTable])(self, param_idx, base);
  if (CmdState* const s = LookupActive(self)) {
    if (param_idx < CmdState::kMaxRootParams) {
      if (param_idx >= s->cmp_table_count) {
        for (uint32_t i = s->cmp_table_count; i < param_idx; ++i) s->cmp_tables[i] = {0};
        s->cmp_table_count = param_idx + 1u;
      }
      s->cmp_tables[param_idx] = {base.ptr};
    }
  }
}

void STDMETHODCALLTYPE HookSetGraphicsRootDescriptorTable(ID3D12GraphicsCommandList* self, UINT param_idx,
                                                          D3D12_GPU_DESCRIPTOR_HANDLE base) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHSetGraphicsRootDescriptorTable] == nullptr) return;
  reinterpret_cast<SetRootDescriptorTableFn>(vh->orig[kHSetGraphicsRootDescriptorTable])(self, param_idx, base);
  if (CmdState* const s = LookupActive(self)) {
    if (param_idx < CmdState::kMaxRootParams) {
      if (param_idx >= s->gfx_table_count) {
        for (uint32_t i = s->gfx_table_count; i < param_idx; ++i) s->gfx_tables[i] = {0};
        s->gfx_table_count = param_idx + 1u;
      }
      s->gfx_tables[param_idx] = {base.ptr};
    }
  }
}

void STDMETHODCALLTYPE HookIASetIndexBuffer(ID3D12GraphicsCommandList* self, const D3D12_INDEX_BUFFER_VIEW* view) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHIASetIndexBuffer] == nullptr) return;
  reinterpret_cast<IASetIndexBufferFn>(vh->orig[kHIASetIndexBuffer])(self, view);
  if (CmdState* const s = LookupActive(self)) {
    if (view != nullptr && view->BufferLocation != 0) {
      s->index_va = view->BufferLocation;
      s->index_size_bytes = view->SizeInBytes;
      s->index_stride = (view->Format == DXGI_FORMAT_R32_UINT) ? 4u : (view->Format == DXGI_FORMAT_R16_UINT ? 2u : 0u);
    } else {
      s->index_va = 0;
      s->index_size_bytes = 0;
      s->index_stride = 0;
    }
  }
}

void STDMETHODCALLTYPE HookIASetVertexBuffers(ID3D12GraphicsCommandList* self, UINT start_slot, UINT num_views,
                                              const D3D12_VERTEX_BUFFER_VIEW* views) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHIASetVertexBuffers] == nullptr) return;
  reinterpret_cast<IASetVertexBuffersFn>(vh->orig[kHIASetVertexBuffers])(self, start_slot, num_views, views);
  if (start_slot >= CmdState::kMaxVbs || num_views == 0) return;
  if (CmdState* const s = LookupActive(self)) {
    for (uint32_t i = 0; i < num_views; ++i) {
      const uint32_t slot = start_slot + i;
      if (slot >= CmdState::kMaxVbs) break;
      if (views != nullptr && views[i].BufferLocation != 0) {
        s->vbs[slot] = {views[i].BufferLocation, views[i].SizeInBytes, views[i].StrideInBytes};
      } else {
        s->vbs[slot] = {};
      }
    }
  }
}

void STDMETHODCALLTYPE HookOMSetRenderTargets(ID3D12GraphicsCommandList* self, UINT num_rtvs,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* rtvs, BOOL single_handle,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* dsv) {
  const CmdVtableHook* const vh = FindVtable(self);
  if (vh == nullptr || vh->orig[kHOMSetRenderTargets] == nullptr) return;
  reinterpret_cast<OMSetRenderTargetsFn>(vh->orig[kHOMSetRenderTargets])(self, num_rtvs, rtvs, single_handle, dsv);
  if (g_tls_suppress_depth != 0) return;
  CmdStateTracker* const t = g_active_tracker.load(std::memory_order_acquire);
  if (t == nullptr) return;
  CmdState* const s = t->Find(self);
  if (s == nullptr) return;
  const uint32_t n = rtvs != nullptr ? (std::min)(static_cast<uint32_t>(num_rtvs), CmdState::kMaxRtvs) : 0u;
  if (single_handle && n > 0) {
    const SIZE_T inc = static_cast<SIZE_T>(t->rtv_increment());
    const SIZE_T base = rtvs[0].ptr;
    for (uint32_t i = 0; i < n; ++i) {
      s->render_targets[i] = {static_cast<uint64_t>(base + static_cast<SIZE_T>(i) * inc)};
    }
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      s->render_targets[i] = {static_cast<uint64_t>(rtvs[i].ptr)};
    }
  }
  s->rt_count = n;
  s->depth_stencil = dsv != nullptr ? resource_view{static_cast<uint64_t>(dsv->ptr)} : resource_view{0};
  s->rt_dirty = true;
}

void* const kHookFns[kHookCount] = {
    reinterpret_cast<void*>(&HookReset),
    reinterpret_cast<void*>(&HookClearState),
    reinterpret_cast<void*>(&HookIASetPrimitiveTopology),
    reinterpret_cast<void*>(&HookRSSetViewports),
    reinterpret_cast<void*>(&HookRSSetScissorRects),
    reinterpret_cast<void*>(&HookOMSetStencilRef),
    reinterpret_cast<void*>(&HookResourceBarrier),
    reinterpret_cast<void*>(&HookSetDescriptorHeaps),
    reinterpret_cast<void*>(&HookSetComputeRootSignature),
    reinterpret_cast<void*>(&HookSetGraphicsRootSignature),
    reinterpret_cast<void*>(&HookSetComputeRootDescriptorTable),
    reinterpret_cast<void*>(&HookSetGraphicsRootDescriptorTable),
    reinterpret_cast<void*>(&HookIASetIndexBuffer),
    reinterpret_cast<void*>(&HookIASetVertexBuffers),
    reinterpret_cast<void*>(&HookOMSetRenderTargets),
};

bool PatchSlot(CmdVtableHook& h, size_t idx) {
  void** const slot = &h.vtable[kHookSlots[idx]];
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

void RestoreAllVtablesLocked() {
  const size_t n = g_vtable_count.load(std::memory_order_acquire);
  for (size_t v = 0; v < n; ++v) {
    CmdVtableHook& h = g_vtables[v];
    if (h.vtable == nullptr) continue;
    for (size_t i = 0; i < kHookCount; ++i) {
      if (!h.installed[i] || h.hook[i] == nullptr || h.orig[i] == nullptr) continue;
      void** const slot = &h.vtable[kHookSlots[i]];
      if (*slot == h.hook[i]) {
        DWORD protect = 0;
        if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
          *slot = h.orig[i];
          VirtualProtect(slot, sizeof(void*), protect, &protect);
          h.installed[i] = false;
        }
      }
      // If another layer (e.g. RtBlasBatch) wrapped *slot after us, keep orig intact so chaining remains safe.
    }
  }
}

void EnsureVtableHooked(ID3D12GraphicsCommandList* cl) {
  if (cl == nullptr) return;
  void** const vt = *reinterpret_cast<void***>(cl);
  if (vt == nullptr) return;

  // Fast lock-free check if already hooked.
  const size_t n = g_vtable_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    if (g_vtables[i].vtable == vt) {
      // Check if previously restored and needs re-patching.
      if (g_vtables[i].installed[0]) return;
      break;
    }
  }

  std::lock_guard lock(g_vtable_mutex);
  CmdVtableHook* entry = nullptr;
  const size_t cur_n = g_vtable_count.load(std::memory_order_relaxed);
  for (size_t i = 0; i < cur_n; ++i) {
    if (g_vtables[i].vtable == vt) {
      entry = &g_vtables[i];
      break;
    }
  }
  if (entry == nullptr) {
    if (cur_n >= kMaxHookedVtables) return;
    entry = &g_vtables[cur_n];
    entry->vtable = vt;
    g_vtable_count.store(cur_n + 1, std::memory_order_release);
  }
  for (size_t i = 0; i < kHookCount; ++i) {
    PatchSlot(*entry, i);
  }
}

}  // namespace

resource_usage FromD3d12ResourceState(D3D12_RESOURCE_STATES state) noexcept {
  if (state == D3D12_RESOURCE_STATE_COMMON) return resource_usage::general;
  uint32_t out = static_cast<uint32_t>(state);
  if ((state & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER) != 0) {
    out |= static_cast<uint32_t>(resource_usage::constant_buffer);
  }
  return static_cast<resource_usage>(out);
}

primitive_topology FromD3d12Topology(D3D_PRIMITIVE_TOPOLOGY topo) noexcept {
  const uint32_t t = static_cast<uint32_t>(topo);
  if (t <= 5u || (t >= 10u && t <= 13u) || (t >= 33u && t <= 64u)) {
    return static_cast<primitive_topology>(t);
  }
  return primitive_topology::undefined;
}

ScopedSuppressCmdState::ScopedSuppressCmdState() noexcept { ++g_tls_suppress_depth; }
ScopedSuppressCmdState::~ScopedSuppressCmdState() noexcept { --g_tls_suppress_depth; }
bool ScopedSuppressCmdState::Active() noexcept { return g_tls_suppress_depth != 0; }

CmdStateTracker::~CmdStateTracker() { Shutdown(); }

void CmdStateTracker::Init(ID3D12Device* native_device, BarrierCallback on_barrier) {
  if (native_device != nullptr) {
    const uint32_t inc = native_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    if (inc != 0) rtv_inc_.store(inc, std::memory_order_relaxed);
  }
  on_barrier_.store(on_barrier, std::memory_order_release);
  g_active_tracker.store(this, std::memory_order_release);
  gen_.fetch_add(1, std::memory_order_acq_rel);
}

void CmdStateTracker::Shutdown() {
  on_barrier_.store(nullptr, std::memory_order_release);
  {
    std::lock_guard vlock(g_vtable_mutex);
    if (g_active_tracker.load(std::memory_order_acquire) == this) {
      g_active_tracker.store(nullptr, std::memory_order_release);
      RestoreAllVtablesLocked();
    }
  }
  std::lock_guard lock(mutex_);
  for (uint32_t i = 0; i < kTableSize; ++i) {
    table_[i].ptr.store(nullptr, std::memory_order_relaxed);
    table_[i].key.store(0, std::memory_order_relaxed);
  }
  overflow_map_.clear();
  overflow_.store(false, std::memory_order_release);
  free_states_.clear();
  for (CmdState* s : owned_states_) delete s;
  owned_states_.clear();
  gen_.fetch_add(1, std::memory_order_acq_rel);
}

void CmdStateTracker::RemoveHooks() {
  std::lock_guard vlock(g_vtable_mutex);
  g_active_tracker.store(nullptr, std::memory_order_release);
  RestoreAllVtablesLocked();
}

CmdState* CmdStateTracker::Find(ID3D12GraphicsCommandList* cl) const noexcept {
  const uint64_t key = reinterpret_cast<uint64_t>(cl);
  if (key == 0) return nullptr;
  const uint64_t g = gen_.load(std::memory_order_acquire);
  if (CmdState* const cached = g_tls_cmd_cache.Lookup(this, g, key)) {
    return cached;
  }
  constexpr uint32_t kMask = kTableSize - 1u;
  uint32_t slot = HashPtr(key, kMask);
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t k = table_[slot].key.load(std::memory_order_acquire);
    if (k == key) {
      CmdState* const p = table_[slot].ptr.load(std::memory_order_acquire);
      if (p != nullptr) g_tls_cmd_cache.Insert(key, p);
      return p;
    }
    if (k == 0) break;
    slot = (slot + 1u) & kMask;
  }
  if (!overflow_.load(std::memory_order_acquire)) return nullptr;
  std::lock_guard lock(mutex_);
  const auto it = overflow_map_.find(key);
  if (it == overflow_map_.end() || it->second == nullptr) return nullptr;
  g_tls_cmd_cache.Insert(key, it->second);
  return it->second;
}

CmdState* CmdStateTracker::AttachCommandList(ID3D12GraphicsCommandList* cl) {
  if (cl == nullptr) return nullptr;
  EnsureVtableHooked(cl);
  if (CmdState* const existing = Find(cl)) return existing;

  const uint64_t key = reinterpret_cast<uint64_t>(cl);
  std::lock_guard lock(mutex_);

  // Recheck under lock.
  constexpr uint32_t kMask = kTableSize - 1u;
  uint32_t slot = HashPtr(key, kMask);
  uint32_t free_slot = UINT32_MAX;
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t k = table_[slot].key.load(std::memory_order_relaxed);
    if (k == key) {
      CmdState* p = table_[slot].ptr.load(std::memory_order_relaxed);
      if (p != nullptr) return p;
      free_slot = slot;
      break;
    }
    if (k == 0) {
      if (free_slot == UINT32_MAX) free_slot = slot;
      break;
    }
    if (free_slot == UINT32_MAX && table_[slot].ptr.load(std::memory_order_relaxed) == nullptr) {
      free_slot = slot;
    }
    slot = (slot + 1u) & kMask;
  }
  if (const auto it = overflow_map_.find(key); it != overflow_map_.end() && it->second != nullptr) {
    return it->second;
  }

  CmdState* s = nullptr;
  if (!free_states_.empty()) {
    s = free_states_.back();
    free_states_.pop_back();
    s->Clear();
  } else {
    s = new CmdState();
    owned_states_.push_back(s);
  }

  if (free_slot != UINT32_MAX) {
    // ptr is guaranteed nullptr here (either empty slot or tombstoned slot): publish key first, then ptr with release.
    table_[free_slot].key.store(key, std::memory_order_release);
    table_[free_slot].ptr.store(s, std::memory_order_release);
  } else {
    overflow_map_[key] = s;
    overflow_.store(true, std::memory_order_release);
  }
  gen_.fetch_add(1, std::memory_order_acq_rel);
  return s;
}

void CmdStateTracker::DetachCommandList(ID3D12GraphicsCommandList* cl) {
  if (cl == nullptr) return;
  const uint64_t key = reinterpret_cast<uint64_t>(cl);
  std::lock_guard lock(mutex_);

  CmdState* detached = nullptr;
  constexpr uint32_t kMask = kTableSize - 1u;
  uint32_t slot = HashPtr(key, kMask);
  for (uint32_t probe = 0; probe < 32u; ++probe) {
    const uint64_t k = table_[slot].key.load(std::memory_order_relaxed);
    if (k == key) {
      detached = table_[slot].ptr.exchange(nullptr, std::memory_order_acq_rel);
      break;
    }
    if (k == 0) break;
    slot = (slot + 1u) & kMask;
  }
  if (detached == nullptr) {
    const auto it = overflow_map_.find(key);
    if (it != overflow_map_.end()) {
      detached = it->second;
      overflow_map_.erase(it);
    }
  }
  if (detached != nullptr) {
    detached->dxr = {};
    free_states_.push_back(detached);
    gen_.fetch_add(1, std::memory_order_acq_rel);
  }
}

CmdStateTracker& GlobalCmdState() {
  static CmdStateTracker instance;
  return instance;
}

}  // namespace erdlss
