// Rigid BLAS construction and per-worker in-place BLAS refit grouping.
// Rigid builds use the game's triangle streams and destination, with private scratch.
// The modes below only select how animated refits are submitted.
//
// Hooks native ID3D12GraphicsCommandList4 (and ID3D12GraphicsCommandList7::Barrier when supported) plus
// ID3D12CommandQueue::ExecuteCommandLists (chain-safe) to:
//   - Mode kNative:        pass-through control.
//   - Mode kGroupBarriers: defer up to `group_cap` independent in-place refits on a worker command list (plus each
//                          grouped object's posed-VB UAV -> READ transition) and emit them back-to-back into disjoint
//                          scratch slices followed by one batched destination UAV ResourceBarrier, flushing
//                          conservatively on any hazard or unfamiliar command.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rt_prop_blas.hpp"
#include "rt_timer.hpp"

namespace erdlss {

struct PreparedTlasBuild;

class RtBlasBatch {
  struct GpuUse;
 public:
  enum class Mode : uint32_t {
    kNative = 0,
    kGroupBarriers = 3,  // preserves old ini value 3; values 1 and 2 remap here via NormalizeMode
  };

  static Mode NormalizeMode(int raw) { return raw <= 0 ? Mode::kNative : Mode::kGroupBarriers; }

  RtBlasBatch() = default;
  explicit RtBlasBatch(std::atomic<bool>& rt_plus_enabled) : rt_plus_enabled_(&rt_plus_enabled) {}

  struct Stats {
    uint64_t rigid_builds = 0;
    uint64_t rigid_passthrough = 0;
    uint64_t tlas_builds = 0;
    uint64_t tlas_passthrough = 0;
    uint64_t refits_intercepted = 0;
    uint64_t refits_grouped = 0;
    uint64_t groups_flushed = 0;
    uint64_t flushes_cap = 0;
    uint64_t flushes_close = 0;
    uint64_t flushes_hazard = 0;
    uint64_t flushes_boundary = 0;
    uint64_t early_flushes = 0;  // flushes_hazard + flushes_boundary
    uint64_t read_to_uav_hoisted = 0;
    uint64_t fallbacks = 0;
    uint64_t scratch_bytes_allocated = 0;
    uint32_t scratch_page_count = 0;
  };

  bool Init(ID3D12Device* device);
  void Shutdown();
  bool Ready() const { return ready_.load(std::memory_order_acquire); }

  void SetMode(Mode mode) { mode_.store(mode, std::memory_order_release); }
  Mode GetMode() const { return mode_.load(std::memory_order_acquire); }
  bool RtPlusEnabled() const { return !rt_plus_enabled_ || rt_plus_enabled_->load(std::memory_order_relaxed); }
  Mode ActiveMode() const { return RtPlusEnabled() ? GetMode() : Mode::kNative; }
  void SetGroupCap(uint32_t cap);
  uint32_t GetGroupCap() const { return group_cap_.load(std::memory_order_acquire); }
  void SetRequireKnownAnimPso(bool require) { require_known_anim_pso_.store(require, std::memory_order_release); }
  void SetMaxScratchBytes(uint64_t bytes) { max_scratch_bytes_.store(bytes, std::memory_order_release); }

  // Chain-safe vtable hooks on the tracked D3D12 device's direct command lists and queues.
  bool InstallCommandListHook(ID3D12GraphicsCommandList* cmd);
  bool InstallQueueHook(ID3D12CommandQueue* queue);
  bool QueueHookFailed() const { return queue_hook_failed_.load(std::memory_order_acquire); }

  // Optional allowlist of known RT animation and denoise compute PSOs.
  void RegisterAnimPso(ID3D12PipelineState* pso);
  void UnregisterAnimPso(ID3D12PipelineState* pso);
  void RegisterDenoisePso(ID3D12PipelineState* pso);
  void UnregisterDenoisePso(ID3D12PipelineState* pso);

  // Optional live GPU stage timer (null or disabled = zero overhead).
  void SetTimer(RtTimer* timer) { timer_.store(timer, std::memory_order_release); }
  RtTimer* Timer() const { return timer_.load(std::memory_order_acquire); }
  void SetNextDispatchRaysStage(ID3D12GraphicsCommandList* cmd, RtStage stage);
  RtStage TakeNextDispatchRaysStage(ID3D12GraphicsCommandList* cmd);
  void CloseOpenAnimSpan(ID3D12GraphicsCommandList* cmd);
  RtTimer::SpanToken BeginAnimSpanIfNeeded(ID3D12GraphicsCommandList* cmd);
  RtStage ClassifyCurrentPso(ID3D12GraphicsCommandList* cmd);

  // Called by addon.cpp when its distance/skip scheduler suppresses a native BLAS refit so we track the
  // orphaned native barrier pair separately and never confuse it with an intercepted build.
  void NotifySchedulerSkippedBuild(ID3D12GraphicsCommandList* cmd, D3D12_GPU_VIRTUAL_ADDRESS dst_va);

  // Consume prop builds and optional replacement together at the next native TLAS build.
  void SetNextTlasBuild(ID3D12GraphicsCommandList* cmd, PreTlasPropOps ops,
                        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& desc = {}, uint32_t er_count = 0);
  bool EmitStandaloneTlasBuild(ID3D12GraphicsCommandList* cmd, const PreparedTlasBuild& build);

  // Pin resources across the unlocked call to ExecuteCommandLists.
  struct Submission {
    std::vector<ID3D12CommandList*> expanded;
    std::vector<GpuUse*> uses;
  };
  bool BeginBatchExecute(ID3D12CommandQueue* queue, ID3D12CommandList* const* lists, UINT count, Submission& batch);
  void EndBatchExecute(ID3D12CommandQueue* queue, Submission& batch);
  void OnCommandListReset(ID3D12GraphicsCommandList* cmd);
  void OnCommandListDestroyed(ID3D12GraphicsCommandList* cmd);
  void OnQueueDestroyed(ID3D12CommandQueue* queue);

  Stats GetStats() const;
  void ResetCounters();
  size_t ScratchPageCount() const;
  size_t PreBarrierCmdCount() const;
  size_t PrebuildCacheSize() const;
  bool IsRegisteredCommandList(ID3D12GraphicsCommandList* cmd) const;
  std::string Status() const;
  static const char* ModeName(Mode mode);

  // Internal hook entrypoints (called by the static D3D12 vtable trampolines).
  void HandleBuildAS(ID3D12GraphicsCommandList4* cmd, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc,
                     UINT num_postbuild, const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild,
                     void* orig_build_fn, void* orig_barrier_fn);
  void HandleResourceBarrier(ID3D12GraphicsCommandList* cmd, UINT count, const D3D12_RESOURCE_BARRIER* barriers,
                             void* orig_build_fn, void* orig_barrier_fn);
  void HandleDispatch(ID3D12GraphicsCommandList* cmd, void* orig_build_fn, void* orig_barrier_fn);
  void HandleSetPipelineState(ID3D12GraphicsCommandList* cmd, ID3D12PipelineState* pso);
  void HandleSetPipelineState1(ID3D12GraphicsCommandList4* cmd, void* orig_build_fn, void* orig_barrier_fn);
  void HandleBoundaryCommand(ID3D12GraphicsCommandList* cmd, bool clear_pso, void* orig_build_fn, void* orig_barrier_fn);
  HRESULT HandleClose(ID3D12GraphicsCommandList* cmd, void* orig_build_fn, void* orig_barrier_fn);

 private:
  static constexpr uint64_t kDefaultScratchPageBytes = 512ull * 1024ull;  // 512 KiB per page
  static constexpr uint64_t kDefaultMaxScratchBytes = 32ull * 1024ull * 1024ull;  // 32 MiB cap
  static constexpr uint64_t kScratchAlignment = 256ull;

  struct BufferRange {
    ID3D12Resource* res = nullptr;
    uint64_t start = 0;
    uint64_t end = 0;  // exclusive
  };

  struct GeomShape {
    uint64_t vertex_stride = 0;
    D3D12_RAYTRACING_GEOMETRY_FLAGS flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    DXGI_FORMAT vertex_format = DXGI_FORMAT_UNKNOWN;
    UINT vertex_count = 0;
    DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
    UINT index_count = 0;
    bool has_transform = false;

    bool operator==(const GeomShape&) const = default;
  };

  struct BuildShapeKey {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    std::vector<GeomShape> geoms;

    bool operator==(const BuildShapeKey&) const = default;
  };

  struct BuildShapeKeyHash {
    size_t operator()(const BuildShapeKey& k) const noexcept;
  };

  // Reset drops the recording owner. Every queue which executed the recording must also finish.
  struct GpuUse {
    size_t pins = 0;  // one per recording plus each submission awaiting a queue signal
    std::vector<std::pair<ID3D12Fence*, uint64_t>> fences;
    bool Available() const;
  };

  struct ScratchPage : GpuUse {
    ID3D12Resource* resource = nullptr;
    uint64_t gpu = 0, capacity = 0, used = 0;
  };

  struct PreBarrierCmd : GpuUse {
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    bool open = true;
  };

  struct QueueFence {
    ID3D12Fence* fence = nullptr;
    uint64_t next_value = 0;
    std::vector<GpuUse*> retry;
  };

  struct PendingBuild {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc = {};
    uint32_t geom_offset = 0;
    ID3D12Resource* dst_resource = nullptr;  // captured from the matching [UAV(scratch), UAV(dst)] pair
  };

  enum class FlushReason : uint8_t {
    kCap = 0,
    kClose = 1,
    kHazard = 2,
    kBoundary = 3,
  };

  struct CmdState {
    void ClearHoisted() {
      for (const auto& barrier : hoisted_read_to_uav) barrier.Transition.pResource->Release();
      hoisted_read_to_uav.clear();
    }
    ~CmdState() { ClearHoisted(); }

    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12PipelineState* current_pso = nullptr;
    RtStage next_raygen_stage = RtStage::kSunRaygen;
    RtTimer::SpanToken open_anim_span = {};
    bool saw_known_anim_dispatch = false;
    PreBarrierCmd* pre = nullptr;
    bool hoisting_disabled = false;

    BufferRange active_anim_vb = {};
    bool active_anim_vb_dispatched = false;  // true only after a recognized anim dispatch wrote active_anim_vb
    BufferRange ready_vb = {};
    bool has_held_uav_to_read = false;
    D3D12_RESOURCE_BARRIER held_uav_to_read = {};

    D3D12_GPU_VIRTUAL_ADDRESS expect_scratch_va = 0;  // nonzero until the most recent build receives its UAV pair

    D3D12_GPU_VIRTUAL_ADDRESS skipped_dst_va = 0;

    PreTlasPropOps pre_tlas_prop_ops;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC next_tlas = {};
    uint32_t expected_tlas_count = 0;

    std::vector<ScratchPage*> pages;  // last page is the current lock-free bump allocator
    BufferRange last_game_scratch_range = {};  // 1-entry cache for ER's shared scratch resource

    std::vector<PendingBuild> pending_builds;
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> pending_geoms_pool;
    std::vector<D3D12_RESOURCE_BARRIER> pending_uav_to_read_barriers;
    VaRangeSet pending_read_intervals;
    VaRangeSet pending_dst_intervals;

    // Posed-VB READ->UAV transitions hoisted out of this worker command list into a pre-command-list submitted
    // immediately before `cmd`, eliminating per-object WFI stalls between consecutive animation dispatches.
    std::vector<D3D12_RESOURCE_BARRIER> hoisted_read_to_uav;
    VaRangeSet seen_intervals;

    // Reusable per-CL scratch containers (zero per-refit heap allocations).
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> tmp_geoms;
    std::vector<VaRange> tmp_read_ranges;
    std::vector<D3D12_RESOURCE_BARRIER> tmp_uav_barriers;
  };

  bool DeviceMatches(ID3D12DeviceChild* child) const;
  CmdState* RegisterCmdState(ID3D12GraphicsCommandList* cmd);
  CmdState* FindCmdState(ID3D12GraphicsCommandList* cmd);
  RtStage PsoStage(ID3D12PipelineState* pso) const;
  bool QueryUpdateScratchBytes(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs,
                               const std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>& geoms, uint64_t* out_bytes);
  bool AllocateScratch(CmdState& state, uint64_t bytes, D3D12_GPU_VIRTUAL_ADDRESS* out_gpu);
  bool ReservePreBarrierCmd(CmdState& state);
  HRESULT ClosePreBarrierCmd(CmdState& state);

  void EmitHeldUavToRead(CmdState& state, void* orig_barrier_fn);
  void FlushState(CmdState& state, bool is_closing, FlushReason reason, void* orig_build_fn, void* orig_barrier_fn);
  void ClearCmdRecordingState(CmdState& state);

  static bool RangesOverlap(uint64_t a_start, uint64_t a_end, uint64_t b_start, uint64_t b_end);
  static bool GetBufferRange(ID3D12Resource* res, BufferRange* out);
  static bool TouchesPending(const CmdState& state, uint64_t start, uint64_t end);
  bool PrepareRigidBuild(CmdState& state, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& source,
                         D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& build);
  static bool IsEligibleInPlaceTriangleUpdate(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc,
                                              UINT num_postbuild,
                                              const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild,
                                              std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>* out_geoms);

  std::atomic<bool> ready_{false};
  const std::atomic<bool>* const rt_plus_enabled_ = nullptr;
  std::atomic<Mode> mode_{Mode::kNative};
  std::atomic<uint32_t> group_cap_{128};
  std::atomic<bool> require_known_anim_pso_{false};
  std::atomic<uint64_t> max_scratch_bytes_{kDefaultMaxScratchBytes};
  std::atomic<bool> queue_hook_failed_{false};

  ID3D12Device* device_ = nullptr;
  ID3D12Device5* device5_ = nullptr;
  IUnknown* device_identity_ = nullptr;

  mutable std::shared_mutex cmd_states_mutex_;
  std::unordered_map<ID3D12GraphicsCommandList*, CmdState> cmd_states_;
  std::atomic<uint64_t> cmd_states_generation_{1};

  mutable std::shared_mutex anim_pso_mutex_;
  std::unordered_set<ID3D12PipelineState*> known_anim_psos_;
  std::unordered_set<ID3D12PipelineState*> known_denoise_psos_;
  std::atomic<uint64_t> anim_pso_generation_{1};
  std::atomic<RtTimer*> timer_{nullptr};

  mutable std::shared_mutex prebuild_mutex_;
  std::unordered_map<BuildShapeKey, uint64_t, BuildShapeKeyHash> prebuild_cache_;
  std::atomic<uint64_t> prebuild_generation_{1};

  mutable std::mutex pool_mutex_;
  uint64_t total_scratch_bytes_ = 0;
  std::unordered_map<ID3D12CommandQueue*, QueueFence> queue_fences_;
  std::vector<ID3D12Fence*> retired_fences_;
  // Appending never invalidates pointers held by a recording or submission.
  std::deque<ScratchPage> scratch_pages_;
  std::deque<PreBarrierCmd> pre_barrier_cmds_;

  std::atomic<uint64_t> tlas_builds_{0}, tlas_passthrough_{0};
  std::atomic<uint64_t> rigid_builds_{0}, rigid_passthrough_{0};
  std::atomic<uint64_t> refits_intercepted_{0};
  std::atomic<uint64_t> refits_grouped_{0};
  std::atomic<uint64_t> groups_flushed_{0};
  std::atomic<uint64_t> flushes_cap_{0};
  std::atomic<uint64_t> flushes_close_{0};
  std::atomic<uint64_t> flushes_hazard_{0};
  std::atomic<uint64_t> flushes_boundary_{0};
  std::atomic<uint64_t> read_to_uav_hoisted_{0};
  std::atomic<uint64_t> fallbacks_{0};
  std::string init_status_ = "not initialized";
};

}  // namespace erdlss
