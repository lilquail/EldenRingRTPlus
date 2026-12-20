// Chain-safe D3D12 command-list and command-queue vtable hooks for RtBlasBatch.
// SPDX-License-Identifier: MIT

#include "rt_blas_internal.hpp"

#include "cmd_state.hpp"
#include "cpu_prof.hpp"

#include <atomic>
#include <mutex>

namespace erdlss {

using rt_blas_internal::BuildASFn;
using rt_blas_internal::ResourceBarrierFn;

namespace {

constexpr size_t kExecuteCommandListsSlot = 10;
using ExecuteCommandListsFn = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);

constexpr size_t kMaxHookedVtables = 16;

struct BlasQueueVtableHook {
  void** vtable = nullptr;
  ExecuteCommandListsFn original = nullptr;
  bool installed = false;
};

std::mutex g_blas_queue_hook_mutex;
BlasQueueVtableHook g_blas_queue_hooks[kMaxHookedVtables] = {};
std::atomic<size_t> g_blas_queue_hook_count{0};
std::atomic<RtBlasBatch*> g_active_batcher{nullptr};

struct ScopedHookDepth {
  uint32_t& depth;
  explicit ScopedHookDepth(uint32_t& d) : depth(d) { ++depth; }
  ~ScopedHookDepth() { --depth; }
};

thread_local uint32_t g_blas_queue_depth = 0;
thread_local uint32_t g_blas_cmd_depth = 0;
thread_local uint64_t g_blas_driver_ticks = 0;

struct ScopedBlasHookProf {
  CpuBucket sub;
  uint64_t t0 = 0;
  uint64_t drv0 = 0;
  bool active = false;
  explicit ScopedBlasHookProf(CpuBucket s) : sub(s), active(GlobalCpuProfiler().Enabled()) {
    if (active) {
      t0 = CpuProfiler::NowTsc();
      drv0 = g_blas_driver_ticks;
    }
  }
  ~ScopedBlasHookProf() {
    if (active) {
      const uint64_t t1 = CpuProfiler::NowTsc();
      const uint64_t drv = g_blas_driver_ticks - drv0;
      const uint64_t elapsed = t1 > t0 ? (t1 - t0) : 0;
      GlobalCpuProfiler().RecordPair(CpuBucket::kBlasHook, sub, elapsed > drv ? (elapsed - drv) : 0);
    }
  }
};

void STDMETHODCALLTYPE BlasHookedExecuteCommandLists(ID3D12CommandQueue* self, UINT count,
                                                     ID3D12CommandList* const* lists) {
  ExecuteCommandListsFn original = nullptr;
  void** const vtable = self != nullptr ? *reinterpret_cast<void***>(self) : nullptr;
  const size_t n = g_blas_queue_hook_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    if (g_blas_queue_hooks[i].vtable == vtable) {
      original = g_blas_queue_hooks[i].original;
      break;
    }
  }
  if (original == nullptr) return;
  if (g_blas_queue_depth != 0) {
    original(self, count, lists);
    return;
  }
  ScopedHookDepth guard(g_blas_queue_depth);
  RtBlasBatch* const batcher = g_active_batcher.load(std::memory_order_acquire);
  if (batcher != nullptr) {
    const bool cprof = GlobalCpuProfiler().Enabled();
    static thread_local RtBlasBatch::Submission batch;
    uint64_t t0 = cprof ? CpuProfiler::NowTsc() : 0;
    const bool signal = batcher->BeginBatchExecute(self, lists, count, batch);
    uint64_t exec_ticks = cprof ? (CpuProfiler::NowTsc() - t0) : 0;
    if (!batch.expanded.empty()) {
      original(self, static_cast<UINT>(batch.expanded.size()), batch.expanded.data());
    } else {
      original(self, count, lists);
    }
    if (signal) {
      if (cprof) t0 = CpuProfiler::NowTsc();
      batcher->EndBatchExecute(self, batch);
      if (cprof) exec_ticks += (CpuProfiler::NowTsc() - t0);
    }
    if (cprof) GlobalCpuProfiler().Record(CpuBucket::kExecCl, exec_ticks);
    return;
  }
  original(self, count, lists);
}

// Exact ID3D12GraphicsCommandList4/6/7 COM vtable slots (immutable across Windows SDKs).
constexpr size_t kSlotClose = 9;
constexpr size_t kSlotReset = 10;
constexpr size_t kSlotClearState = 11;
constexpr size_t kSlotDrawInstanced = 12;
constexpr size_t kSlotDrawIndexedInstanced = 13;
constexpr size_t kSlotDispatch = 14;
constexpr size_t kSlotCopyBufferRegion = 15;
constexpr size_t kSlotCopyTextureRegion = 16;
constexpr size_t kSlotCopyResource = 17;
constexpr size_t kSlotCopyTiles = 18;
constexpr size_t kSlotResolveSubresource = 19;
constexpr size_t kSlotSetPipelineState = 25;
constexpr size_t kSlotResourceBarrier = 26;
constexpr size_t kSlotExecuteBundle = 27;
constexpr size_t kSlotClearDepthStencilView = 47;
constexpr size_t kSlotClearRenderTargetView = 48;
constexpr size_t kSlotClearUavUint = 49;
constexpr size_t kSlotClearUavFloat = 50;
constexpr size_t kSlotDiscardResource = 51;
constexpr size_t kSlotBeginQuery = 52;
constexpr size_t kSlotEndQuery = 53;
constexpr size_t kSlotResolveQueryData = 54;
constexpr size_t kSlotSetPredication = 55;
constexpr size_t kSlotExecuteIndirect = 59;
constexpr size_t kSlotAtomicCopyUint = 60;
constexpr size_t kSlotAtomicCopyUint64 = 61;
constexpr size_t kSlotResolveSubresourceRegion = 64;
constexpr size_t kSlotWriteBufferImmediate = 66;
constexpr size_t kSlotBeginRenderPass = 68;
constexpr size_t kSlotEndRenderPass = 69;
constexpr size_t kSlotInitializeMetaCommand = 70;
constexpr size_t kSlotExecuteMetaCommand = 71;
constexpr size_t kSlotBuildAS = 72;
constexpr size_t kSlotEmitPostbuild = 73;
constexpr size_t kSlotCopyAS = 74;
constexpr size_t kSlotSetPipelineState1 = 75;
constexpr size_t kSlotDispatchRays = 76;
constexpr size_t kSlotDispatchMesh = 79;
constexpr size_t kSlotEnhancedBarrier = 80;
constexpr size_t kMaxCmdSlots = 82;

using CloseFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*);
using ResetFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using ClearStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetPipelineStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using SetPipelineState1Fn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList4*, ID3D12StateObject*);
using DispatchRaysFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList4*, const D3D12_DISPATCH_RAYS_DESC*);

struct CmdListVtableHook {
  void** vtable = nullptr;
  void* orig[kMaxCmdSlots] = {};
  void* hook[kMaxCmdSlots] = {};
  bool installed[kMaxCmdSlots] = {};
  bool has_list6 = false;
  bool has_list7 = false;
  std::atomic<bool> fully_installed{false};  // true only after every required slot patched cleanly
};

std::mutex g_cmd_hook_mutex;
CmdListVtableHook g_cmd_hooks[kMaxHookedVtables] = {};
std::atomic<size_t> g_cmd_hook_count{0};

const CmdListVtableHook* FindCmdHook(const void* self) {
  if (self == nullptr) return nullptr;
  void** const vtable = *reinterpret_cast<void** const*>(self);
  const size_t n = g_cmd_hook_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    if (g_cmd_hooks[i].vtable == vtable) return &g_cmd_hooks[i];
  }
  return nullptr;
}

bool PatchSlot(CmdListVtableHook& h, size_t slot_idx, void* hook_fn) {
  void** const slot = &h.vtable[slot_idx];
  if (h.installed[slot_idx] || *slot == hook_fn) {
    h.installed[slot_idx] = true;
    h.hook[slot_idx] = hook_fn;
    return true;
  }
  DWORD protect = 0;
  if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) return false;
  h.orig[slot_idx] = *slot;
  h.hook[slot_idx] = hook_fn;
  *slot = hook_fn;
  VirtualProtect(slot, sizeof(void*), protect, &protect);
  h.installed[slot_idx] = true;
  return true;
}

void RestoreCmdHooks(CmdListVtableHook& h) {
  h.fully_installed.store(false, std::memory_order_release);
  for (size_t i = 0; i < kMaxCmdSlots; ++i) {
    if (!h.installed[i] || h.hook[i] == nullptr || h.orig[i] == nullptr) continue;
    void** const slot = &h.vtable[i];
    if (*slot == h.hook[i]) {
      DWORD protect = 0;
      if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
        *slot = h.orig[i];
        VirtualProtect(slot, sizeof(void*), protect, &protect);
        h.installed[i] = false;
      }
    }
    // If another layer wrapped `*slot` after us, keep `installed[i] = true` and `orig[i]` intact so the
    // outer layer keeps forwarding cleanly without a cycle.
  }
}

// ============================================================================
// Command-list trampolines
// ============================================================================

HRESULT STDMETHODCALLTYPE HookClose(ID3D12GraphicsCommandList* self) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotClose] == nullptr) return E_FAIL;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire))
    return reinterpret_cast<CloseFn>(h->orig[kSlotClose])(self);
  ScopedHookDepth guard(g_blas_cmd_depth);
  HRESULT pre = S_OK;
  {
    ScopedBlasHookProf cpu_prof(CpuBucket::kBlasCls);
    if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire))
      pre = b->HandleClose(self, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
  }
  const HRESULT hr = reinterpret_cast<CloseFn>(h->orig[kSlotClose])(self);
  return FAILED(hr) ? hr : pre;
}

HRESULT STDMETHODCALLTYPE HookReset(ID3D12GraphicsCommandList* self, ID3D12CommandAllocator* alloc,
                                    ID3D12PipelineState* pso) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotReset] == nullptr) return E_FAIL;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire))
    return reinterpret_cast<ResetFn>(h->orig[kSlotReset])(self, alloc, pso);
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) b->OnCommandListReset(self);
  const HRESULT hr = reinterpret_cast<ResetFn>(h->orig[kSlotReset])(self, alloc, pso);
  if (SUCCEEDED(hr) && pso != nullptr) {
    if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) b->HandleSetPipelineState(self, pso);
  }
  return hr;
}

void STDMETHODCALLTYPE HookClearState(ID3D12GraphicsCommandList* self, ID3D12PipelineState* pso) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotClearState] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<ClearStateFn>(h->orig[kSlotClearState])(self, pso);
    return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) {
    b->HandleBoundaryCommand(self, true, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
    if (pso != nullptr) b->HandleSetPipelineState(self, pso);
  }
  reinterpret_cast<ClearStateFn>(h->orig[kSlotClearState])(self, pso);
}

void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* self, ID3D12PipelineState* pso) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotSetPipelineState] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<SetPipelineStateFn>(h->orig[kSlotSetPipelineState])(self, pso);
    return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) b->HandleSetPipelineState(self, pso);
  reinterpret_cast<SetPipelineStateFn>(h->orig[kSlotSetPipelineState])(self, pso);
}

void STDMETHODCALLTYPE HookSetPipelineState1(ID3D12GraphicsCommandList4* self, ID3D12StateObject* so) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotSetPipelineState1] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<SetPipelineState1Fn>(h->orig[kSlotSetPipelineState1])(self, so);
    return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire))
    b->HandleSetPipelineState1(self, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
  reinterpret_cast<SetPipelineState1Fn>(h->orig[kSlotSetPipelineState1])(self, so);
}

void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* self, UINT x, UINT y, UINT z) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotDispatch] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<DispatchFn>(h->orig[kSlotDispatch])(self, x, y, z);
    return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  RtTimer* timer = nullptr;
  RtTimer::SpanToken denoise_tok;
  {
    ScopedBlasHookProf cpu_prof(CpuBucket::kBlasDsp);
    if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) {
      b->HandleDispatch(self, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
      timer = b->Timer();
      if (timer != nullptr && timer->Enabled()) {
        const RtStage stage = b->ClassifyCurrentPso(self);
        if (stage == RtStage::kAnim) {
          // Coalesce consecutive RT animation dispatches into one span so no EndQuery sits between batched objects.
          b->BeginAnimSpanIfNeeded(self);
        } else {
          b->CloseOpenAnimSpan(self);
          if (stage == RtStage::kDenoise) denoise_tok = timer->BeginSpan(self);
        }
      }
    }
  }
  reinterpret_cast<DispatchFn>(h->orig[kSlotDispatch])(self, x, y, z);
  if (denoise_tok.valid()) timer->EndSpan(self, denoise_tok, RtStage::kDenoise);
}

void STDMETHODCALLTYPE HookResourceBarrier(ID3D12GraphicsCommandList* self, UINT count,
                                           const D3D12_RESOURCE_BARRIER* barriers) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotResourceBarrier] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<ResourceBarrierFn>(h->orig[kSlotResourceBarrier])(self, count, barriers);
    return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) {
    ScopedBlasHookProf cpu_prof(CpuBucket::kBlasBar);
    b->HandleResourceBarrier(self, count, barriers, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
    return;
  }
  reinterpret_cast<ResourceBarrierFn>(h->orig[kSlotResourceBarrier])(self, count, barriers);
}

// Observe before entering the batching guard. A replay from a callback still needs
// normal boundary flushing and timing, but must never trigger the callback again.
const CmdState::DxrCallbacks* GameDxrCallbacks(ID3D12GraphicsCommandList4* cmd) {
  if (ScopedSuppressCmdState::Active()) return nullptr;
  const auto* state = GlobalCmdState().Find(cmd);
  return state && state->dxr.owner ? &state->dxr : nullptr;
}

void STDMETHODCALLTYPE HookBuildAS(ID3D12GraphicsCommandList4* self,
                                   const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT num_postbuild,
                                   const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotBuildAS] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<BuildASFn>(h->orig[kSlotBuildAS])(self, desc, num_postbuild, postbuild);
    return;
  }
  if (const auto* cb = GameDxrCallbacks(self); cb && cb->build && desc) {
    ScopedSuppressCmdState suppress;
    if (cb->build(cb->owner, *desc)) return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) {
    ScopedBlasHookProf cpu_prof(CpuBucket::kBlasBld);
    b->HandleBuildAS(self, desc, num_postbuild, postbuild, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
    return;
  }
  reinterpret_cast<BuildASFn>(h->orig[kSlotBuildAS])(self, desc, num_postbuild, postbuild);
}

void FlushBoundary(ID3D12GraphicsCommandList* self, const CmdListVtableHook* h) {
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) return;
  ScopedHookDepth guard(g_blas_cmd_depth);
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire))
    b->HandleBoundaryCommand(self, false, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
}

void STDMETHODCALLTYPE HookDispatchRays(ID3D12GraphicsCommandList4* self, const D3D12_DISPATCH_RAYS_DESC* desc) {
  const CmdListVtableHook* const h = FindCmdHook(self);
  if (h == nullptr || h->orig[kSlotDispatchRays] == nullptr) return;
  if (g_blas_cmd_depth != 0 || !h->fully_installed.load(std::memory_order_acquire)) {
    reinterpret_cast<DispatchRaysFn>(h->orig[kSlotDispatchRays])(self, desc);
    return;
  }
  if (const auto* cb = GameDxrCallbacks(self); cb && cb->dispatch && desc) {
    ScopedSuppressCmdState suppress;
    if (cb->dispatch(cb->owner, self, *desc)) return;
  }
  ScopedHookDepth guard(g_blas_cmd_depth);
  RtTimer* timer = nullptr;
  RtTimer::SpanToken tok;
  RtStage stage = RtStage::kSunRaygen;
  if (RtBlasBatch* const b = g_active_batcher.load(std::memory_order_acquire)) {
    b->HandleBoundaryCommand(self, false, h->orig[kSlotBuildAS], h->orig[kSlotResourceBarrier]);
    timer = b->Timer();
    if (timer != nullptr && timer->Enabled()) {
      stage = b->TakeNextDispatchRaysStage(self);
      tok = timer->BeginSpan(self);
    }
  }
  reinterpret_cast<DispatchRaysFn>(h->orig[kSlotDispatchRays])(self, desc);
  if (tok.valid()) timer->EndSpan(self, tok, stage);
}

// Generates a flush-then-forward vtable trampoline directly from a COM command-list method pointer.
template <size_t Slot, auto Method>
struct BoundaryHook;

template <size_t Slot, typename Iface, typename... Args, void (STDMETHODCALLTYPE Iface::*Method)(Args...)>
struct BoundaryHook<Slot, Method> {
  using Fn = void(STDMETHODCALLTYPE*)(Iface*, Args...);
  static void STDMETHODCALLTYPE Call(Iface* self, Args... args) {
    const CmdListVtableHook* const h = FindCmdHook(self);
    if (h == nullptr || h->orig[Slot] == nullptr) return;
    FlushBoundary(self, h);
    reinterpret_cast<Fn>(h->orig[Slot])(self, args...);
  }
};

struct SlotPatch {
  size_t slot;
  void* hook;
};

template <size_t Slot, auto Method>
SlotPatch BoundaryPatch() {
  return {Slot, reinterpret_cast<void*>(&BoundaryHook<Slot, Method>::Call)};
}

}  // namespace

namespace rt_blas_internal {

void SetActiveBatcher(RtBlasBatch* batcher) {
  g_active_batcher.store(batcher, std::memory_order_release);
}

void RemoveAllBlasHooks(RtBlasBatch* owner) {
  RtBlasBatch* expected = owner;
  if (!g_active_batcher.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel)) return;
  {
    std::lock_guard lock(g_blas_queue_hook_mutex);
    const size_t n = g_blas_queue_hook_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
      BlasQueueVtableHook& h = g_blas_queue_hooks[i];
      void** const slot = &h.vtable[kExecuteCommandListsSlot];
      if (*slot == reinterpret_cast<void*>(&BlasHookedExecuteCommandLists)) {
        DWORD protect = 0;
        if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
          *slot = reinterpret_cast<void*>(h.original);
          VirtualProtect(slot, sizeof(void*), protect, &protect);
          h.installed = false;
        }
      }
    }
  }
  {
    std::lock_guard lock(g_cmd_hook_mutex);
    const size_t n = g_cmd_hook_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) RestoreCmdHooks(g_cmd_hooks[i]);
  }
}

ScopedSuppressCmdHooks::ScopedSuppressCmdHooks() { ++g_blas_cmd_depth; }
ScopedSuppressCmdHooks::~ScopedSuppressCmdHooks() { --g_blas_cmd_depth; }

void AddBlasDriverTicks(uint64_t ticks) { g_blas_driver_ticks += ticks; }
uint64_t GetBlasDriverTicks() { return g_blas_driver_ticks; }

}  // namespace rt_blas_internal

bool RtBlasBatch::InstallQueueHook(ID3D12CommandQueue* queue) {
  if (queue == nullptr || !ready_.load(std::memory_order_acquire)) return false;
  if (!DeviceMatches(queue)) return false;
  void** const vtable = *reinterpret_cast<void***>(queue);
  if (vtable == nullptr) {
    queue_hook_failed_.store(true, std::memory_order_release);
    return false;
  }
  void** const slot = &vtable[kExecuteCommandListsSlot];
  std::lock_guard lock(g_blas_queue_hook_mutex);
  const size_t n = g_blas_queue_hook_count.load(std::memory_order_relaxed);
  for (size_t i = 0; i < n; ++i) {
    BlasQueueVtableHook& h = g_blas_queue_hooks[i];
    if (h.vtable != vtable) continue;
    if (h.installed || *slot == reinterpret_cast<void*>(&BlasHookedExecuteCommandLists)) {
      h.installed = true;
      g_active_batcher.store(this, std::memory_order_release);
      return true;
    }
    DWORD protect = 0;
    if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
      queue_hook_failed_.store(true, std::memory_order_release);
      return false;
    }
    h.original = reinterpret_cast<ExecuteCommandListsFn>(*slot);
    *slot = reinterpret_cast<void*>(&BlasHookedExecuteCommandLists);
    VirtualProtect(slot, sizeof(void*), protect, &protect);
    h.installed = true;
    g_active_batcher.store(this, std::memory_order_release);
    return true;
  }
  if (n >= kMaxHookedVtables) {
    queue_hook_failed_.store(true, std::memory_order_release);
    return false;
  }
  DWORD protect = 0;
  if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) {
    queue_hook_failed_.store(true, std::memory_order_release);
    return false;
  }
  const auto original = reinterpret_cast<ExecuteCommandListsFn>(*slot);
  g_blas_queue_hooks[n] = {vtable, original, true};
  g_blas_queue_hook_count.store(n + 1, std::memory_order_release);
  *slot = reinterpret_cast<void*>(&BlasHookedExecuteCommandLists);
  VirtualProtect(slot, sizeof(void*), protect, &protect);
  g_active_batcher.store(this, std::memory_order_release);
  return true;
}

bool RtBlasBatch::InstallCommandListHook(ID3D12GraphicsCommandList* cmd) {
  if (cmd == nullptr || !ready_.load(std::memory_order_acquire)) return false;
  const auto type = cmd->GetType();
  if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return false;
  if (!DeviceMatches(cmd)) return false;
  ID3D12GraphicsCommandList4* list4 = nullptr;
  if (FAILED(cmd->QueryInterface(IID_PPV_ARGS(&list4))) || list4 == nullptr) return false;
  void** const base_vtable = *reinterpret_cast<void***>(cmd);
  void** const vtable = *reinterpret_cast<void***>(list4);
  bool shared_layout = (vtable != nullptr && static_cast<const void*>(list4) == static_cast<const void*>(cmd) &&
                        vtable == base_vtable);
  ID3D12GraphicsCommandList6* list6 = nullptr;
  const bool has6 = SUCCEEDED(cmd->QueryInterface(IID_PPV_ARGS(&list6))) && list6 != nullptr;
  if (has6) {
    if (static_cast<const void*>(list6) != static_cast<const void*>(list4) ||
        *reinterpret_cast<void***>(list6) != vtable) {
      shared_layout = false;
    }
    list6->Release();
  }
  ID3D12GraphicsCommandList7* list7 = nullptr;
  const bool has7 = SUCCEEDED(cmd->QueryInterface(IID_PPV_ARGS(&list7))) && list7 != nullptr;
  if (has7) {
    if (static_cast<const void*>(list7) != static_cast<const void*>(list4) ||
        *reinterpret_cast<void***>(list7) != vtable) {
      shared_layout = false;
    }
    list7->Release();
  }
  list4->Release();
  if (!shared_layout) return false;

  {
    std::lock_guard lock(g_cmd_hook_mutex);
    const size_t n = g_cmd_hook_count.load(std::memory_order_relaxed);
    CmdListVtableHook* entry = nullptr;
    for (size_t i = 0; i < n; ++i) {
      if (g_cmd_hooks[i].vtable == vtable) {
        entry = &g_cmd_hooks[i];
        break;
      }
    }
    if (entry == nullptr) {
      if (n >= kMaxHookedVtables) return false;
      entry = &g_cmd_hooks[n];
      entry->vtable = vtable;
      entry->has_list6 = has6;
      entry->has_list7 = has7;
      entry->fully_installed.store(false, std::memory_order_release);
      g_cmd_hook_count.store(n + 1, std::memory_order_release);
    }

    g_active_batcher.store(this, std::memory_order_release);
    if (!entry->fully_installed.load(std::memory_order_acquire)) {
      static const SlotPatch kBasePatches[] = {
          {kSlotClose, reinterpret_cast<void*>(&HookClose)},
          {kSlotReset, reinterpret_cast<void*>(&HookReset)},
          {kSlotClearState, reinterpret_cast<void*>(&HookClearState)},
          BoundaryPatch<kSlotDrawInstanced, &ID3D12GraphicsCommandList::DrawInstanced>(),
          BoundaryPatch<kSlotDrawIndexedInstanced, &ID3D12GraphicsCommandList::DrawIndexedInstanced>(),
          {kSlotDispatch, reinterpret_cast<void*>(&HookDispatch)},
          BoundaryPatch<kSlotCopyBufferRegion, &ID3D12GraphicsCommandList::CopyBufferRegion>(),
          BoundaryPatch<kSlotCopyTextureRegion, &ID3D12GraphicsCommandList::CopyTextureRegion>(),
          BoundaryPatch<kSlotCopyResource, &ID3D12GraphicsCommandList::CopyResource>(),
          BoundaryPatch<kSlotCopyTiles, &ID3D12GraphicsCommandList::CopyTiles>(),
          BoundaryPatch<kSlotResolveSubresource, &ID3D12GraphicsCommandList::ResolveSubresource>(),
          {kSlotSetPipelineState, reinterpret_cast<void*>(&HookSetPipelineState)},
          {kSlotResourceBarrier, reinterpret_cast<void*>(&HookResourceBarrier)},
          BoundaryPatch<kSlotExecuteBundle, &ID3D12GraphicsCommandList::ExecuteBundle>(),
          BoundaryPatch<kSlotClearDepthStencilView, &ID3D12GraphicsCommandList::ClearDepthStencilView>(),
          BoundaryPatch<kSlotClearRenderTargetView, &ID3D12GraphicsCommandList::ClearRenderTargetView>(),
          BoundaryPatch<kSlotClearUavUint, &ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint>(),
          BoundaryPatch<kSlotClearUavFloat, &ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat>(),
          BoundaryPatch<kSlotDiscardResource, &ID3D12GraphicsCommandList::DiscardResource>(),
          BoundaryPatch<kSlotBeginQuery, &ID3D12GraphicsCommandList::BeginQuery>(),
          BoundaryPatch<kSlotEndQuery, &ID3D12GraphicsCommandList::EndQuery>(),
          BoundaryPatch<kSlotResolveQueryData, &ID3D12GraphicsCommandList::ResolveQueryData>(),
          BoundaryPatch<kSlotSetPredication, &ID3D12GraphicsCommandList::SetPredication>(),
          BoundaryPatch<kSlotExecuteIndirect, &ID3D12GraphicsCommandList::ExecuteIndirect>(),
          BoundaryPatch<kSlotAtomicCopyUint, &ID3D12GraphicsCommandList1::AtomicCopyBufferUINT>(),
          BoundaryPatch<kSlotAtomicCopyUint64, &ID3D12GraphicsCommandList1::AtomicCopyBufferUINT64>(),
          BoundaryPatch<kSlotResolveSubresourceRegion, &ID3D12GraphicsCommandList1::ResolveSubresourceRegion>(),
          BoundaryPatch<kSlotWriteBufferImmediate, &ID3D12GraphicsCommandList2::WriteBufferImmediate>(),
          BoundaryPatch<kSlotBeginRenderPass, &ID3D12GraphicsCommandList4::BeginRenderPass>(),
          BoundaryPatch<kSlotEndRenderPass, &ID3D12GraphicsCommandList4::EndRenderPass>(),
          BoundaryPatch<kSlotInitializeMetaCommand, &ID3D12GraphicsCommandList4::InitializeMetaCommand>(),
          BoundaryPatch<kSlotExecuteMetaCommand, &ID3D12GraphicsCommandList4::ExecuteMetaCommand>(),
          {kSlotBuildAS, reinterpret_cast<void*>(&HookBuildAS)},
          BoundaryPatch<kSlotEmitPostbuild,
                        &ID3D12GraphicsCommandList4::EmitRaytracingAccelerationStructurePostbuildInfo>(),
          BoundaryPatch<kSlotCopyAS, &ID3D12GraphicsCommandList4::CopyRaytracingAccelerationStructure>(),
          {kSlotSetPipelineState1, reinterpret_cast<void*>(&HookSetPipelineState1)},
          {kSlotDispatchRays, reinterpret_cast<void*>(&HookDispatchRays)},
      };
      bool ok = true;
      for (const SlotPatch& p : kBasePatches) ok &= PatchSlot(*entry, p.slot, p.hook);
      if (entry->has_list6) {
        const SlotPatch p = BoundaryPatch<kSlotDispatchMesh, &ID3D12GraphicsCommandList6::DispatchMesh>();
        ok &= PatchSlot(*entry, p.slot, p.hook);
      }
      if (entry->has_list7) {
        const SlotPatch p = BoundaryPatch<kSlotEnhancedBarrier, &ID3D12GraphicsCommandList7::Barrier>();
        ok &= PatchSlot(*entry, p.slot, p.hook);
      }
      if (!ok) {
        RestoreCmdHooks(*entry);
        return false;
      }
      entry->fully_installed.store(true, std::memory_order_release);
    }
  }

  // Compute lists forward native DXR events only. Animation batching is direct-list only.
  return type == D3D12_COMMAND_LIST_TYPE_COMPUTE || RegisterCmdState(cmd) != nullptr;
}

}  // namespace erdlss
