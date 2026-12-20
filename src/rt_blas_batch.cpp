// SPDX-License-Identifier: MIT

#include "rt_blas_internal.hpp"
#include "rt_tlas_add.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "cpu_prof.hpp"
#include "d3d12_util.hpp"

namespace erdlss {

using rt_blas_internal::AddBlasDriverTicks;
using rt_blas_internal::BuildASFn;
using rt_blas_internal::RemoveAllBlasHooks;
using rt_blas_internal::ResourceBarrierFn;
using rt_blas_internal::SetActiveBatcher;

namespace {

uint64_t FormatStrideBytes(DXGI_FORMAT format) {
  switch (format) {
    case DXGI_FORMAT_R32G32B32_FLOAT:
      return 12;
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
      return 8;
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_SNORM:
      return 4;
    case DXGI_FORMAT_R32_UINT:
      return 4;
    case DXGI_FORMAT_R16_UINT:
      return 2;
    default:
      return 1;
  }
}

// Allowed read-only buffer states for a posed vertex buffer before/after animation compute dispatches.
// Elden Ring uses VERTEX_AND_CONSTANT_BUFFER | NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE (0xC1).
constexpr D3D12_RESOURCE_STATES kAllowedReadStates = D3D12_RESOURCE_STATE_GENERIC_READ;

bool IsPosedVbReadState(D3D12_RESOURCE_STATES s) {
  return (s & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) != 0 && (s & ~kAllowedReadStates) == 0;
}

inline void CallOrigBarrier(void* fn, ID3D12GraphicsCommandList* cmd, UINT count,
                            const D3D12_RESOURCE_BARRIER* barriers) {
  if (GlobalCpuProfiler().Enabled()) {
    const uint64_t t0 = CpuProfiler::NowTsc();
    reinterpret_cast<ResourceBarrierFn>(fn)(cmd, count, barriers);
    const uint64_t t1 = CpuProfiler::NowTsc();
    if (t1 > t0) AddBlasDriverTicks(t1 - t0);
  } else {
    reinterpret_cast<ResourceBarrierFn>(fn)(cmd, count, barriers);
  }
}

inline void CallOrigBuildAS(void* fn, ID3D12GraphicsCommandList4* cmd,
                            const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT num_postbuild,
                            const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild) {
  if (GlobalCpuProfiler().Enabled()) {
    const uint64_t t0 = CpuProfiler::NowTsc();
    reinterpret_cast<BuildASFn>(fn)(cmd, desc, num_postbuild, postbuild);
    const uint64_t t1 = CpuProfiler::NowTsc();
    if (t1 > t0) AddBlasDriverTicks(t1 - t0);
  } else {
    reinterpret_cast<BuildASFn>(fn)(cmd, desc, num_postbuild, postbuild);
  }
}

// Per-thread 1-entry cache to avoid shared_mutex contention across the 8 parallel RT worker threads.
struct TlsCmdCache {
  RtBlasBatch* owner = nullptr;
  uint64_t generation = 0;
  ID3D12GraphicsCommandList* cmd = nullptr;
  void* state = nullptr;
};
thread_local TlsCmdCache g_tls_cmd_cache;

}  // namespace

const char* RtBlasBatch::ModeName(Mode mode) {
  return mode == Mode::kNative ? "native" : "groupbarriers";
}

void RtBlasBatch::SetGroupCap(uint32_t cap) {
  group_cap_.store(std::clamp(cap, 1u, 256u), std::memory_order_release);
}

bool RtBlasBatch::Init(ID3D12Device* device) {
  std::lock_guard lock(pool_mutex_);
  if (ready_.load(std::memory_order_relaxed)) return true;
  if (device == nullptr) {
    init_status_ = "null device";
    return false;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5 = {};
  if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5))) ||
      opts5.RaytracingTier < D3D12_RAYTRACING_TIER_1_0) {
    init_status_ = "DXR unavailable";
    return false;
  }
  ID3D12Device5* dev5 = nullptr;
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dev5))) || dev5 == nullptr) {
    init_status_ = "ID3D12Device5 unavailable";
    return false;
  }
  IUnknown* identity = nullptr;
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&identity))) || identity == nullptr) {
    Release(dev5);
    init_status_ = "device identity unavailable";
    return false;
  }
  device_ = device;
  device5_ = dev5;
  device_identity_ = identity;
  queue_hook_failed_.store(false, std::memory_order_release);
  SetActiveBatcher(this);
  ready_.store(true, std::memory_order_release);
  init_status_ = "ready";
  return true;
}

bool RtBlasBatch::DeviceMatches(ID3D12DeviceChild* child) const {
  if (child == nullptr || device_identity_ == nullptr) return false;
  IUnknown* child_dev = nullptr;
  if (FAILED(child->GetDevice(IID_PPV_ARGS(&child_dev))) || child_dev == nullptr) return false;
  IUnknown* child_identity = nullptr;
  const bool ok = SUCCEEDED(child_dev->QueryInterface(IID_PPV_ARGS(&child_identity))) &&
                  child_identity == device_identity_;
  Release(child_identity);
  Release(child_dev);
  return ok;
}

void RtBlasBatch::Shutdown() {
  ready_.store(false, std::memory_order_release);
  RemoveAllBlasHooks(this);
  decltype(cmd_states_) old;
  {
    std::unique_lock lock(cmd_states_mutex_);
    cmd_states_generation_.fetch_add(1, std::memory_order_acq_rel);
    old.swap(cmd_states_);
  }
  old.clear();
  {
    std::unique_lock lock(anim_pso_mutex_);
    known_anim_psos_.clear();
    known_denoise_psos_.clear();
    anim_pso_generation_.fetch_add(1, std::memory_order_acq_rel);
  }
  {
    std::unique_lock lock(prebuild_mutex_);
    prebuild_cache_.clear();
    prebuild_generation_.fetch_add(1, std::memory_order_acq_rel);
  }
  {
    DeferredReleaseList to_release;
    std::lock_guard lock(pool_mutex_);
    for (auto& page : scratch_pages_) to_release.Take(page.resource);
    scratch_pages_.clear();
    total_scratch_bytes_ = 0;
    for (auto& pre : pre_barrier_cmds_) {
      to_release.Take(pre.list);
      to_release.Take(pre.alloc);
    }
    pre_barrier_cmds_.clear();
    for (auto& [queue, qf] : queue_fences_) to_release.Take(qf.fence);
    queue_fences_.clear();
    for (auto*& f : retired_fences_) to_release.Take(f);
    retired_fences_.clear();
    to_release.Take(device_identity_);
    to_release.Take(device5_);
    device_ = nullptr;
    init_status_ = "shut down";
  }
}

void RtBlasBatch::RegisterAnimPso(ID3D12PipelineState* pso) {
  if (pso == nullptr) return;
  std::unique_lock lock(anim_pso_mutex_);
  known_anim_psos_.insert(pso);
  anim_pso_generation_.fetch_add(1, std::memory_order_acq_rel);
}

void RtBlasBatch::UnregisterAnimPso(ID3D12PipelineState* pso) {
  if (pso == nullptr) return;
  std::unique_lock lock(anim_pso_mutex_);
  known_anim_psos_.erase(pso);
  anim_pso_generation_.fetch_add(1, std::memory_order_acq_rel);
}

void RtBlasBatch::RegisterDenoisePso(ID3D12PipelineState* pso) {
  if (pso == nullptr) return;
  std::unique_lock lock(anim_pso_mutex_);
  known_denoise_psos_.insert(pso);
  anim_pso_generation_.fetch_add(1, std::memory_order_acq_rel);
}

void RtBlasBatch::UnregisterDenoisePso(ID3D12PipelineState* pso) {
  if (pso == nullptr) return;
  std::unique_lock lock(anim_pso_mutex_);
  known_denoise_psos_.erase(pso);
  anim_pso_generation_.fetch_add(1, std::memory_order_acq_rel);
}

RtStage RtBlasBatch::PsoStage(ID3D12PipelineState* pso) const {
  if (!pso) return RtStage::kCount;
  struct Entry {
    const RtBlasBatch* owner = nullptr;
    uint64_t generation = 0;
    ID3D12PipelineState* pso = nullptr;
    RtStage stage = RtStage::kCount;
  };
  static thread_local Entry cache[64];
  const auto h = reinterpret_cast<uintptr_t>(pso);
  auto& e = cache[((h >> 4) ^ (h >> 12)) % std::size(cache)];
  const auto generation = anim_pso_generation_.load(std::memory_order_acquire);
  if (e.owner != this || e.generation != generation || e.pso != pso) {
    std::shared_lock lock(anim_pso_mutex_);
    e = {this, generation, pso, known_anim_psos_.contains(pso) ? RtStage::kAnim :
                               known_denoise_psos_.contains(pso) ? RtStage::kDenoise : RtStage::kCount};
  }
  return e.stage;
}

void RtBlasBatch::SetNextDispatchRaysStage(ID3D12GraphicsCommandList* cmd, RtStage stage) {
  if (CmdState* const state = FindCmdState(cmd)) state->next_raygen_stage = stage;
}

RtStage RtBlasBatch::TakeNextDispatchRaysStage(ID3D12GraphicsCommandList* cmd) {
  if (CmdState* const state = FindCmdState(cmd)) {
    const RtStage s = state->next_raygen_stage;
    state->next_raygen_stage = RtStage::kSunRaygen;
    return s;
  }
  return RtStage::kSunRaygen;
}

RtStage RtBlasBatch::ClassifyCurrentPso(ID3D12GraphicsCommandList* cmd) {
  CmdState* const state = FindCmdState(cmd);
  return state ? PsoStage(state->current_pso) : RtStage::kCount;
}

RtTimer::SpanToken RtBlasBatch::BeginAnimSpanIfNeeded(ID3D12GraphicsCommandList* cmd) {
  RtTimer* const timer = timer_.load(std::memory_order_acquire);
  if (timer == nullptr || !timer->Enabled()) return {};
  CmdState* const state = FindCmdState(cmd);
  if (state == nullptr) return {};
  if (!state->open_anim_span.valid()) state->open_anim_span = timer->BeginSpan(cmd);
  return state->open_anim_span;
}

void RtBlasBatch::CloseOpenAnimSpan(ID3D12GraphicsCommandList* cmd) {
  CmdState* const state = FindCmdState(cmd);
  if (state == nullptr || !state->open_anim_span.valid()) return;
  const RtTimer::SpanToken tok = state->open_anim_span;
  state->open_anim_span = {};
  if (RtTimer* const timer = timer_.load(std::memory_order_acquire)) timer->EndSpan(cmd, tok, RtStage::kAnim);
}

RtBlasBatch::CmdState* RtBlasBatch::FindCmdState(ID3D12GraphicsCommandList* cmd) {
  if (cmd == nullptr) return nullptr;
  const uint64_t gen = cmd_states_generation_.load(std::memory_order_acquire);
  if (g_tls_cmd_cache.owner == this && g_tls_cmd_cache.generation == gen && g_tls_cmd_cache.cmd == cmd) {
    return static_cast<CmdState*>(g_tls_cmd_cache.state);
  }
  std::shared_lock lock(cmd_states_mutex_);
  const auto it = cmd_states_.find(cmd);
  CmdState* const found = it == cmd_states_.end() ? nullptr : &it->second;
  g_tls_cmd_cache = {this, gen, cmd, found};
  return found;
}

RtBlasBatch::CmdState* RtBlasBatch::RegisterCmdState(ID3D12GraphicsCommandList* cmd) {
  if (cmd == nullptr) return nullptr;
  std::unique_lock lock(cmd_states_mutex_);
  auto [it, inserted] = cmd_states_.try_emplace(cmd);
  it->second.cmd = cmd;
  if (inserted) cmd_states_generation_.fetch_add(1, std::memory_order_acq_rel);
  g_tls_cmd_cache = {this, cmd_states_generation_.load(std::memory_order_relaxed), cmd, &it->second};
  return &it->second;
}

bool RtBlasBatch::IsRegisteredCommandList(ID3D12GraphicsCommandList* cmd) const {
  if (cmd == nullptr) return false;
  std::shared_lock lock(cmd_states_mutex_);
  return cmd_states_.find(cmd) != cmd_states_.end();
}

void RtBlasBatch::ClearCmdRecordingState(CmdState& state) {
  state.current_pso = nullptr;
  state.next_raygen_stage = RtStage::kSunRaygen;
  state.open_anim_span = {};
  state.saw_known_anim_dispatch = false;
  state.hoisting_disabled = false;
  state.active_anim_vb = {};
  state.active_anim_vb_dispatched = false;
  state.ready_vb = {};
  state.has_held_uav_to_read = false;
  state.held_uav_to_read = {};
  state.expect_scratch_va = 0;
  state.skipped_dst_va = 0;
  state.pre_tlas_prop_ops = {};
  state.next_tlas = {};
  state.expected_tlas_count = 0;
  state.last_game_scratch_range = {};
  state.pending_builds.clear();
  state.pending_geoms_pool.clear();
  state.pending_uav_to_read_barriers.clear();
  state.pending_read_intervals.clear();
  state.pending_dst_intervals.clear();
  state.ClearHoisted();
  state.seen_intervals.clear();
}

bool RtBlasBatch::RangesOverlap(uint64_t a_start, uint64_t a_end, uint64_t b_start, uint64_t b_end) {
  return a_start < b_end && b_start < a_end;
}

bool RtBlasBatch::GetBufferRange(ID3D12Resource* res, BufferRange* out) {
  if (res == nullptr) return false;
  const D3D12_RESOURCE_DESC d = res->GetDesc();
  if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || d.Width == 0) return false;
  const D3D12_GPU_VIRTUAL_ADDRESS base = res->GetGPUVirtualAddress();
  if (base == 0) return false;
  if (out != nullptr) *out = {res, base, base + d.Width};
  return true;
}

bool RtBlasBatch::TouchesPending(const CmdState& state, uint64_t start, uint64_t end) {
  if (state.pending_dst_intervals.overlaps(start, end)) return true;
  if (state.pending_read_intervals.overlaps(start, end)) return true;
  for (const auto* page : state.pages) {
    if (RangesOverlap(start, end, page->gpu, page->gpu + page->capacity)) return true;
  }
  return false;
}

static bool CopyTriangleGeometry(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& in,
                                 std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>* out_geoms) {
  if (in.NumDescs == 0) return false;

  if (in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY) {
    if (in.pGeometryDescs == nullptr) return false;
    out_geoms->assign(in.pGeometryDescs, in.pGeometryDescs + in.NumDescs);
  } else if (in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS) {
    if (in.ppGeometryDescs == nullptr) return false;
    out_geoms->clear();
    out_geoms->reserve(in.NumDescs);
    for (UINT i = 0; i < in.NumDescs; ++i) {
      if (in.ppGeometryDescs[i] == nullptr) return false;
      out_geoms->push_back(*in.ppGeometryDescs[i]);
    }
  } else {
    return false;
  }

  for (const D3D12_RAYTRACING_GEOMETRY_DESC& g : *out_geoms) {
    if (g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) return false;
    if (g.Triangles.VertexCount == 0 || g.Triangles.VertexBuffer.StartAddress == 0) return false;
    if (g.Triangles.IndexCount != 0 &&
        (g.Triangles.IndexBuffer == 0 ||
         (g.Triangles.IndexFormat != DXGI_FORMAT_R16_UINT && g.Triangles.IndexFormat != DXGI_FORMAT_R32_UINT))) {
      return false;
    }
  }
  return true;
}

bool RtBlasBatch::IsEligibleInPlaceTriangleUpdate(
    const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT num_postbuild,
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild,
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>* out_geoms) {
  if (desc == nullptr || num_postbuild != 0 || postbuild != nullptr) return false;
  const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& in = desc->Inputs;
  if (in.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL) return false;
  if (desc->DestAccelerationStructureData == 0 || desc->ScratchAccelerationStructureData == 0) return false;
  if (desc->SourceAccelerationStructureData != desc->DestAccelerationStructureData) return false;
  constexpr auto kRequiredFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
  if ((in.Flags & kRequiredFlags) != kRequiredFlags) return false;
  return CopyTriangleGeometry(in, out_geoms);
}

bool RtBlasBatch::PrepareRigidBuild(CmdState& state,
                                    const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& source,
                                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& build) {
  // Keep the game allocation, geometry order, transforms and per-section opacity.
  // The shared TLAS, the SBT and any later compaction still refer to the same BLAS.
  if (!source.DestAccelerationStructureData || !source.ScratchAccelerationStructureData ||
      !CopyTriangleGeometry(source.Inputs, &state.tmp_geoms)) return false;

  build = {};
  build.DestAccelerationStructureData = source.DestAccelerationStructureData;
  auto& in = build.Inputs;
  in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  in.NumDescs = source.Inputs.NumDescs;
  in.pGeometryDescs = state.tmp_geoms.data();
  in.Flags = (source.Inputs.Flags & ~D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD) |
             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;

  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
  device5_->GetRaytracingAccelerationStructurePrebuildInfo(&in, &info);
  if (!info.ResultDataMaxSizeInBytes || !info.ScratchDataSizeInBytes) return false;
  if (in.Flags != source.Inputs.Flags || in.DescsLayout != source.Inputs.DescsLayout) {
    // The destination may be a suballocation. Its containing resource's size
    // cannot tell us how much space ER reserved for this particular mesh.
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO original{};
    device5_->GetRaytracingAccelerationStructurePrebuildInfo(&source.Inputs, &original);
    if (info.ResultDataMaxSizeInBytes > original.ResultDataMaxSizeInBytes) return false;
  }
  return AllocateScratch(state, info.ScratchDataSizeInBytes, &build.ScratchAccelerationStructureData);
}

void RtBlasBatch::EmitHeldUavToRead(CmdState& state, void* orig_barrier_fn) {
  if (!state.has_held_uav_to_read) return;
  const D3D12_RESOURCE_BARRIER b = state.held_uav_to_read;
  state.has_held_uav_to_read = false;
  state.held_uav_to_read = {};
  if (orig_barrier_fn != nullptr) {
    CallOrigBarrier(orig_barrier_fn, state.cmd, 1, &b);
  }
}

void RtBlasBatch::FlushState(CmdState& state, bool is_closing, FlushReason reason, void* orig_build_fn,
                             void* orig_barrier_fn) {
  if (state.open_anim_span.valid()) {
    const RtTimer::SpanToken anim_tok = state.open_anim_span;
    state.open_anim_span = {};
    if (RtTimer* const timer = timer_.load(std::memory_order_acquire))
      timer->EndSpan(state.cmd, anim_tok, RtStage::kAnim);
  }
  EmitHeldUavToRead(state, orig_barrier_fn);

  if (state.pending_builds.empty() && !is_closing) return;
  const bool grouped = !state.pending_builds.empty();
  if (grouped) {
    switch (reason) {
      case FlushReason::kCap: flushes_cap_.fetch_add(1, std::memory_order_relaxed); break;
      case FlushReason::kClose: flushes_close_.fetch_add(1, std::memory_order_relaxed); break;
      case FlushReason::kHazard: flushes_hazard_.fetch_add(1, std::memory_order_relaxed); break;
      case FlushReason::kBoundary: flushes_boundary_.fetch_add(1, std::memory_order_relaxed); break;
    }
  }

  RtTimer* const timer = timer_.load(std::memory_order_acquire);
  RtTimer::SpanToken tok;
  if (grouped && timer && timer->Enabled()) tok = timer->BeginSpan(state.cmd);

  // 1. Batched posed-VB UAV -> READ transitions (only populated in kGroupBarriers).
  if (!state.pending_uav_to_read_barriers.empty() && orig_barrier_fn != nullptr) {
    CallOrigBarrier(orig_barrier_fn, state.cmd, static_cast<UINT>(state.pending_uav_to_read_barriers.size()),
                    state.pending_uav_to_read_barriers.data());
  }

  // 2. Consecutive in-place BLAS updates into disjoint private scratch slices.
  bool any_missing_dst_res = false;
  auto* const cmd4 = static_cast<ID3D12GraphicsCommandList4*>(state.cmd);
  const D3D12_RAYTRACING_GEOMETRY_DESC* const geoms_base = state.pending_geoms_pool.data();
  for (PendingBuild& pb : state.pending_builds) {
    pb.desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    pb.desc.Inputs.pGeometryDescs = geoms_base + pb.geom_offset;
    if (orig_build_fn != nullptr) {
      CallOrigBuildAS(orig_build_fn, cmd4, &pb.desc, 0, nullptr);
    }
    if (pb.dst_resource == nullptr) any_missing_dst_res = true;
  }

  // Pending destinations are disjoint, and a scratch page is acquired only once per recording.
  auto& barriers = state.tmp_uav_barriers;
  barriers.clear();
  if (any_missing_dst_res) {
    barriers.push_back(UavBarrier(nullptr));
  } else {
    for (const auto& build : state.pending_builds) barriers.push_back(UavBarrier(build.dst_resource));
    if (is_closing) {
      for (const auto* page : state.pages) barriers.push_back(UavBarrier(page->resource));
    }
  }
  if (orig_barrier_fn && !barriers.empty()) {
    CallOrigBarrier(orig_barrier_fn, state.cmd, static_cast<UINT>(barriers.size()), barriers.data());
  }
  if (!grouped) return;

  if (tok.valid()) timer->EndSpan(state.cmd, tok, RtStage::kBlas);

  const uint32_t k = static_cast<uint32_t>(state.pending_builds.size());
  groups_flushed_.fetch_add(1, std::memory_order_relaxed);
  refits_grouped_.fetch_add(k, std::memory_order_relaxed);

  if (!is_closing && !state.hoisting_disabled && !state.pending_read_intervals.empty()) {
    state.seen_intervals.merge_from(state.pending_read_intervals);
  }
  state.pending_builds.clear();
  state.pending_geoms_pool.clear();
  state.pending_uav_to_read_barriers.clear();
  state.pending_read_intervals.clear();
  state.pending_dst_intervals.clear();
  state.expect_scratch_va = 0;
}

void RtBlasBatch::NotifySchedulerSkippedBuild(ID3D12GraphicsCommandList* cmd, D3D12_GPU_VIRTUAL_ADDRESS dst_va) {
  if (cmd == nullptr || !ready_.load(std::memory_order_acquire)) return;
  if (ActiveMode() == Mode::kNative) return;
  auto* state = FindCmdState(cmd);
  if (!state) return;
  if (state->has_held_uav_to_read) {
    rt_blas_internal::ScopedSuppressCmdHooks suppress;
    cmd->ResourceBarrier(1, &state->held_uav_to_read);
    state->has_held_uav_to_read = false;
  }
  state->active_anim_vb = {};
  state->active_anim_vb_dispatched = false;
  state->ready_vb = {};
  state->skipped_dst_va = dst_va;
}

void RtBlasBatch::SetNextTlasBuild(ID3D12GraphicsCommandList* cmd, PreTlasPropOps ops,
                                   const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& desc, uint32_t er_count) {
  if (auto* state = FindCmdState(cmd)) {
    state->pre_tlas_prop_ops = std::move(ops);
    state->next_tlas = desc;
    state->expected_tlas_count = er_count;
  }
}

// Called inside the native hook or a ScopedSuppressCmdHooks scope, so injected commands never
// participate in refit grouping. Geometry pointers are valid only during the call to BuildAS.
static void EmitPropOps(ID3D12GraphicsCommandList4* cmd, const PreTlasPropOps& ops, RtTimer* timer) {
  if (ops.empty()) return;
  RtTimer::SpanToken tok;
  if (timer && timer->Enabled()) tok = timer->BeginSpan(cmd);
  for (const auto& build : ops.builds) {
    auto desc = build.desc;
    desc.Inputs.pGeometryDescs = ops.geoms.data() + build.geom_offset;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC query{};
    if (build.postbuild_offset != UINT64_MAX) {
      query.DestBuffer = ops.postbuild_uav->GetGPUVirtualAddress() + build.postbuild_offset;
      query.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
    }
    cmd->BuildRaytracingAccelerationStructure(&desc, query.DestBuffer ? 1u : 0u, query.DestBuffer ? &query : nullptr);
  }
  for (const auto& c : ops.compacts) {
    cmd->CopyRaytracingAccelerationStructure(c.dst_va, c.src_va, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
  }
  auto barrier = UavBarrier(nullptr);
  cmd->ResourceBarrier(1, &barrier);
  if (ops.postbuild_uav) {
    barrier = Transition(ops.postbuild_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->ResourceBarrier(1, &barrier);
    for (const auto& build : ops.builds) {
      const auto offset = build.postbuild_offset;
      if (offset != UINT64_MAX) cmd->CopyBufferRegion(ops.postbuild_rb, offset, ops.postbuild_uav, offset, sizeof(uint64_t));
    }
    std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
    cmd->ResourceBarrier(1, &barrier);
  }
  if (tok.valid()) timer->EndSpan(cmd, tok, RtStage::kPropBlas);
}

bool RtBlasBatch::EmitStandaloneTlasBuild(ID3D12GraphicsCommandList* cmd, const PreparedTlasBuild& build) {
  if (!Ready() || !IsRegisteredCommandList(cmd)) return false;
  ID3D12GraphicsCommandList4* cmd4 = nullptr;
  if (FAILED(cmd->QueryInterface(IID_PPV_ARGS(&cmd4)))) return false;
  rt_blas_internal::ScopedSuppressCmdHooks suppress;
  auto* timer = Timer();
  EmitPropOps(cmd4, build.pre_tlas_prop_ops, timer);
  if (build.has_tlas_change) {
    RtTimer::SpanToken tok;
    if (timer && timer->Enabled()) tok = timer->BeginSpan(cmd4);
    auto barrier = UavBarrier(nullptr);
    cmd4->ResourceBarrier(1, &barrier);
    cmd4->BuildRaytracingAccelerationStructure(&build.tlas_desc, 0, nullptr);
    barrier = UavBarrier(build.tlas_res);
    cmd4->ResourceBarrier(1, &barrier);
    if (tok.valid()) timer->EndSpan(cmd4, tok, RtStage::kCustomTlas);
  }
  cmd4->Release();
  return true;
}

void RtBlasBatch::HandleSetPipelineState(ID3D12GraphicsCommandList* cmd, ID3D12PipelineState* pso) {
  if (!ready_.load(std::memory_order_acquire)) return;
  if (CmdState* const state = FindCmdState(cmd)) {
    state->current_pso = pso;
  }
}

void RtBlasBatch::HandleSetPipelineState1(ID3D12GraphicsCommandList4* cmd, void* orig_build_fn, void* orig_barrier_fn) {
  HandleBoundaryCommand(cmd, true, orig_build_fn, orig_barrier_fn);
}

void RtBlasBatch::HandleBoundaryCommand(ID3D12GraphicsCommandList* cmd, bool clear_pso, void* orig_build_fn,
                                        void* orig_barrier_fn) {
  CmdState* const state = FindCmdState(cmd);
  if (state == nullptr) return;
  if (clear_pso) state->current_pso = nullptr;
  if (state->open_anim_span.valid()) CloseOpenAnimSpan(cmd);
  state->hoisting_disabled = true;
  state->active_anim_vb = {};
  state->active_anim_vb_dispatched = false;
  state->ready_vb = {};
  state->skipped_dst_va = 0;
  if (!state->pending_builds.empty() || state->has_held_uav_to_read) {
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
  }
}

void RtBlasBatch::HandleDispatch(ID3D12GraphicsCommandList* cmd, void* orig_build_fn, void* orig_barrier_fn) {
  if (!Ready()) return;
  CmdState* const state = FindCmdState(cmd);
  if (!state || (ActiveMode() == Mode::kNative && state->pending_builds.empty() && !state->has_held_uav_to_read)) return;

  const bool require_pso = require_known_anim_pso_.load(std::memory_order_acquire);
  const bool pso_ok = !require_pso || PsoStage(state->current_pso) == RtStage::kAnim;

  // If a build was just intercepted without its post-build barrier pair arriving first, flush before Dispatch.
  if (state->expect_scratch_va) {
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
  }
  if (state->has_held_uav_to_read) {
    EmitHeldUavToRead(*state, orig_barrier_fn);
  }
  state->skipped_dst_va = 0;

  // Between deferred refits, only allow recognized animation dispatches inside an active posed-VB window.
  if (!state->pending_builds.empty()) {
    const bool allowed = (state->active_anim_vb.res != nullptr) && pso_ok;
    if (!allowed) {
      FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
    }
  }

  if (state->active_anim_vb.res != nullptr && pso_ok) {
    state->active_anim_vb_dispatched = true;
    state->saw_known_anim_dispatch = true;
  } else {
    // An unrecognized dispatch invalidates any active animation window so a later UAV->READ is never held,
    // and disables further READ->UAV hoisting on this list in case it read arbitrary SRVs.
    state->active_anim_vb = {};
    state->active_anim_vb_dispatched = false;
    state->hoisting_disabled = true;
  }
}

void RtBlasBatch::HandleResourceBarrier(ID3D12GraphicsCommandList* cmd, UINT count,
                                        const D3D12_RESOURCE_BARRIER* barriers, void* orig_build_fn,
                                        void* orig_barrier_fn) {
  auto forward = [&]() { CallOrigBarrier(orig_barrier_fn, cmd, count, barriers); };

  if (!ready_.load(std::memory_order_acquire) || barriers == nullptr || count == 0) {
    forward();
    return;
  }
  const Mode mode = ActiveMode();
  CmdState* const state = FindCmdState(cmd);
  if (state == nullptr) {
    forward();
    return;
  }

  if (mode == Mode::kNative && state->pending_builds.empty() && !state->has_held_uav_to_read) {
    forward();
    return;
  }
  // Both intercepted and scheduler-skipped builds are followed by the same native UAV pair.
  if (state->expect_scratch_va || state->skipped_dst_va) {
    const auto skipped = std::exchange(state->skipped_dst_va, 0);
    const auto scratch_va = state->expect_scratch_va;
    const auto dst_va = scratch_va ? state->pending_builds.back().desc.DestAccelerationStructureData : skipped;
    BufferRange dst;
    auto& scratch = state->last_game_scratch_range;
    auto match_pair = [&]() {
      if (count != 2) return false;
      for (UINT i = 0; i < 2; ++i) {
        if (barriers[i].Type != D3D12_RESOURCE_BARRIER_TYPE_UAV ||
            barriers[i].Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE || !barriers[i].UAV.pResource) return false;
      }
      auto* resource = barriers[0].UAV.pResource;
      if (resource == barriers[1].UAV.pResource) return false;
      if (resource != scratch.res && !GetBufferRange(resource, &scratch)) return false;
      return (!scratch_va || (scratch.start <= scratch_va && scratch_va < scratch.end)) &&
             GetBufferRange(barriers[1].UAV.pResource, &dst) && dst.start <= dst_va && dst_va < dst.end;
    };
    if (match_pair()) {
      if (!state->hoisting_disabled) {
        state->seen_intervals.add(scratch.start, scratch.end);
        state->seen_intervals.add(dst.start, dst.end);
      }
      if (!state->expect_scratch_va) {
        if (TouchesPending(*state, scratch.start, scratch.end) || TouchesPending(*state, dst.start, dst.end))
          FlushState(*state, false, FlushReason::kHazard, orig_build_fn, orig_barrier_fn);
        forward();
        return;
      }
      state->expect_scratch_va = 0;
      state->pending_builds.back().dst_resource = dst.res;
      state->pending_dst_intervals.add(dst.start, dst.end);
      const bool hazard = state->pending_read_intervals.overlaps(dst.start, dst.end);
      if (hazard || state->pending_builds.size() >= GetGroupCap())
        FlushState(*state, false, hazard ? FlushReason::kHazard : FlushReason::kCap, orig_build_fn, orig_barrier_fn);
      return;
    }
    if (state->expect_scratch_va) {
      state->hoisting_disabled = true;
      FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
      forward();
      return;
    }
  }

  EmitHeldUavToRead(*state, orig_barrier_fn);

  // Single-element posed-VB READ -> UAV / UAV -> READ transitions.
  // Check state bitmasks BEFORE calling GetBufferRange() so non-posed-VB texture/RT transitions never call GetDesc().
  if (count == 1 && barriers[0].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
      barriers[0].Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE &&
      barriers[0].Transition.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES &&
      barriers[0].Transition.pResource != nullptr) {
    const auto& tr = barriers[0].Transition;
    if (IsPosedVbReadState(tr.StateBefore) && tr.StateAfter == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
      BufferRange range;
      if (GetBufferRange(tr.pResource, &range)) {
        const bool had_active_vb = (state->active_anim_vb.res != nullptr);
        const bool touches_pending = !state->pending_builds.empty() && TouchesPending(*state, range.start, range.end);
        if (!state->pending_builds.empty() && (had_active_vb || touches_pending)) {
          FlushState(*state, false, FlushReason::kHazard, orig_build_fn, orig_barrier_fn);
        }
        const bool can_hoist = !state->hoisting_disabled && !had_active_vb && !touches_pending &&
                               mode != Mode::kNative && !QueueHookFailed() && state->saw_known_anim_dispatch &&
                               !state->seen_intervals.overlaps(range.start, range.end);
        if (!state->hoisting_disabled) state->seen_intervals.add(range.start, range.end);

        state->active_anim_vb = range;
        state->active_anim_vb_dispatched = false;
        state->ready_vb = {};
        if (can_hoist && ReservePreBarrierCmd(*state)) {
          tr.pResource->AddRef();
          state->hoisted_read_to_uav.push_back(barriers[0]);
          read_to_uav_hoisted_.fetch_add(1, std::memory_order_relaxed);
          return;  // hoisted into a pre-command-list barrier emitted before this worker list executes
        }
        forward();
        return;
      }
    } else if (tr.StateBefore == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && IsPosedVbReadState(tr.StateAfter) &&
               state->active_anim_vb.res == tr.pResource) {
      // Reuse the BufferRange already captured at READ->UAV (zero redundant GetDesc()/GetGPUVirtualAddress() calls).
      const BufferRange range = state->active_anim_vb;
      if (!state->pending_builds.empty() && TouchesPending(*state, range.start, range.end)) {
        FlushState(*state, false, FlushReason::kHazard, orig_build_fn, orig_barrier_fn);
      }
      const bool had_recognized_anim = state->active_anim_vb_dispatched;
      state->active_anim_vb = {};
      state->active_anim_vb_dispatched = false;
      state->ready_vb = had_recognized_anim ? range : BufferRange{};
      if (had_recognized_anim && mode != Mode::kNative && !queue_hook_failed_.load(std::memory_order_acquire)) {
        state->has_held_uav_to_read = true;
        state->held_uav_to_read = barriers[0];
        return;  // held until the immediately following eligible BLAS refit (or emitted before any other command)
      }
      forward();
      return;
    }
  }

  // Any other barrier (mixed array, aliasing, split barrier, NULL UAV, unexpected state): flush conservatively.
  state->hoisting_disabled = true;
  state->active_anim_vb = {};
  state->active_anim_vb_dispatched = false;
  state->ready_vb = {};
  if (!state->pending_builds.empty()) {
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
  }
  forward();
}

void RtBlasBatch::HandleBuildAS(ID3D12GraphicsCommandList4* cmd,
                                const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT num_postbuild,
                                const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild,
                                void* orig_build_fn, void* orig_barrier_fn) {
  auto forward = [&](CmdState* st) {
    CloseOpenAnimSpan(cmd);
    RtTimer* const timer = timer_.load(std::memory_order_acquire);
    RtTimer::SpanToken tok;
    const RtStage stage =
        (desc != nullptr && desc->Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL)
            ? RtStage::kTlas
            : RtStage::kBlas;
    // Reach this point after flushing any deferred refits. Submit exactly one
    // build at ER's original command position, including its postbuild queries.
    const auto* submitted = desc;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC replacement;
    if (stage == RtStage::kTlas && st) {
      EmitPropOps(cmd, st->pre_tlas_prop_ops, timer);
      st->pre_tlas_prop_ops = {};
      replacement = std::exchange(st->next_tlas, {});
      if (orig_barrier_fn && replacement.DestAccelerationStructureData &&
          replacement.DestAccelerationStructureData == desc->DestAccelerationStructureData &&
          st->expected_tlas_count == desc->Inputs.NumDescs && desc->Inputs.Flags == replacement.Inputs.Flags &&
          desc->Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY && !desc->SourceAccelerationStructureData) {
        // Order reuse of our scratch and the previous frame's reads of ER's result.
        const auto barrier = UavBarrier(nullptr);
        CallOrigBarrier(orig_barrier_fn, cmd, 1, &barrier);
        submitted = &replacement;
        tlas_builds_.fetch_add(1, std::memory_order_relaxed);
      } else {
        tlas_passthrough_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    constexpr auto dynamic = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    if (desc && st && desc->Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL &&
        !(desc->Inputs.Flags & dynamic) && !desc->SourceAccelerationStructureData) {
      if (RtPlusEnabled() && !queue_hook_failed_.load(std::memory_order_acquire) &&
          PrepareRigidBuild(*st, *desc, replacement)) {
        submitted = &replacement;
        rigid_builds_.fetch_add(1, std::memory_order_relaxed);
      } else {
        rigid_passthrough_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (timer != nullptr && timer->Enabled()) tok = timer->BeginSpan(cmd);
    CallOrigBuildAS(orig_build_fn, cmd, submitted, num_postbuild, postbuild);
    if (tok.valid()) timer->EndSpan(cmd, tok, stage);
  };

  if (!ready_.load(std::memory_order_acquire)) {
    CallOrigBuildAS(orig_build_fn, cmd, desc, num_postbuild, postbuild);
    return;
  }

  // Strictly restrict interception to registered command lists belonging to this batcher's device.
  CmdState* const state = FindCmdState(cmd);
  if (state == nullptr) {
    CallOrigBuildAS(orig_build_fn, cmd, desc, num_postbuild, postbuild);
    return;
  }

  const Mode mode = ActiveMode();
  const bool hook_ok = !queue_hook_failed_.load(std::memory_order_acquire);
  if (mode == Mode::kNative || !hook_ok) {
    state->hoisting_disabled = true;
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
    forward(state);
    return;
  }

  // Previous build never saw its expected post-build barrier pair: flush it first.
  if (state->expect_scratch_va) {
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
  }
  state->skipped_dst_va = 0;

  auto& geoms = state->tmp_geoms;
  auto passthrough = [&]() {
    // An unfamiliar build may read arbitrary buffers. End this hoisting window.
    state->hoisting_disabled = true;
    FlushState(*state, false, FlushReason::kBoundary, orig_build_fn, orig_barrier_fn);
    state->ready_vb = {};
    forward(state);
  };
  if ((require_known_anim_pso_.load(std::memory_order_acquire) && !state->saw_known_anim_dispatch) ||
      !IsEligibleInPlaceTriangleUpdate(desc, num_postbuild, postbuild, &geoms)) return passthrough();

  uint64_t scratch_needed = 0;
  D3D12_GPU_VIRTUAL_ADDRESS private_scratch_va = 0;
  if (!QueryUpdateScratchBytes(desc->Inputs, geoms, &scratch_needed) ||
      !AllocateScratch(*state, scratch_needed, &private_scratch_va)) {
    fallbacks_.fetch_add(1, std::memory_order_relaxed);
    return passthrough();
  }

  const auto dst_va = desc->DestAccelerationStructureData;
  const auto game_scratch_va = desc->ScratchAccelerationStructureData;
  auto& read_ranges = state->tmp_read_ranges;
  read_ranges.clear();
  const auto& vb = state->ready_vb;
  bool all_vbs_in_held = state->has_held_uav_to_read;
  if (vb.res) read_ranges.push_back({vb.start, vb.end});
  for (const auto& g : geoms) {
    const auto& t = g.Triangles;
    const auto stride = (std::max)(t.VertexBuffer.StrideInBytes, FormatStrideBytes(t.VertexFormat));
    const auto start = t.VertexBuffer.StartAddress;
    const auto end = start + t.VertexCount * stride;
    if (!vb.res || start < vb.start || end > vb.end) {
      read_ranges.push_back({start, end});
      all_vbs_in_held = false;
    }
    if (t.IndexCount) read_ranges.push_back({t.IndexBuffer, t.IndexBuffer + t.IndexCount * FormatStrideBytes(t.IndexFormat)});
    if (t.Transform3x4) read_ranges.push_back({t.Transform3x4, t.Transform3x4 + 48});
  }

  // Every earlier build has a matched destination here. A missing pair already forced a flush above.
  auto conflict = [&](VaRange r) { return state->pending_dst_intervals.overlaps(r.start, r.end); };
  if (!state->pending_builds.empty() && (TouchesPending(*state, dst_va, dst_va + 1) ||
      std::any_of(read_ranges.begin(), read_ranges.end(), conflict))) {
    // Keep this build's transition with it while emitting the preceding group.
    if (all_vbs_in_held) state->has_held_uav_to_read = false;
    FlushState(*state, false, FlushReason::kHazard, orig_build_fn, orig_barrier_fn);
    state->has_held_uav_to_read = all_vbs_in_held;
  }

  refits_intercepted_.fetch_add(1, std::memory_order_relaxed);

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC patched = *desc;
  patched.ScratchAccelerationStructureData = private_scratch_va;
  patched.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  patched.Inputs.pGeometryDescs = geoms.data();

  // Defer this build and attach its posed-VB UAV->READ transition if eligible.
  if (state->has_held_uav_to_read) {
    if (all_vbs_in_held) {
      state->pending_uav_to_read_barriers.push_back(state->held_uav_to_read);
      state->has_held_uav_to_read = false;
      state->held_uav_to_read = {};
    } else {
      EmitHeldUavToRead(*state, orig_barrier_fn);
    }
  }

  PendingBuild pb;
  pb.desc = patched;
  pb.geom_offset = static_cast<uint32_t>(state->pending_geoms_pool.size());
  state->pending_geoms_pool.insert(state->pending_geoms_pool.end(), geoms.begin(), geoms.end());
  state->pending_builds.push_back(pb);
  for (const VaRange& rr : read_ranges) state->pending_read_intervals.add(rr.start, rr.end);
  state->ready_vb = {};
  state->expect_scratch_va = game_scratch_va;
}

HRESULT RtBlasBatch::HandleClose(ID3D12GraphicsCommandList* cmd, void* orig_build_fn, void* orig_barrier_fn) {
  CmdState* state = FindCmdState(cmd);
  if (!state || !Ready()) return S_OK;
  FlushState(*state, true, FlushReason::kClose, orig_build_fn, orig_barrier_fn);
  return ClosePreBarrierCmd(*state);
}

void RtBlasBatch::OnCommandListReset(ID3D12GraphicsCommandList* cmd) {
  if (cmd == nullptr) return;
  auto* state = FindCmdState(cmd);
  if (!state) return;
  // An abandoned worker can be destroyed without Close. Close its unused companion before recycling.
  if (state->pre && state->pre->open) {
    rt_blas_internal::ScopedSuppressCmdHooks suppress;
    state->pre->list->Close();
    state->pre->open = false;
  }
  if (!state->pages.empty() || state->pre) {
    std::lock_guard lock(pool_mutex_);
    for (auto* page : state->pages) --page->pins;
    state->pages.clear();
    if (state->pre) {
      --state->pre->pins;
      state->pre = nullptr;
    }
  }
  ClearCmdRecordingState(*state);
}

void RtBlasBatch::OnCommandListDestroyed(ID3D12GraphicsCommandList* cmd) {
  OnCommandListReset(cmd);
  std::unique_lock lock(cmd_states_mutex_);
  auto removed = cmd_states_.extract(cmd);
  if (removed) cmd_states_generation_.fetch_add(1, std::memory_order_acq_rel);
  lock.unlock();
}

RtBlasBatch::Stats RtBlasBatch::GetStats() const {
  Stats s;
  s.rigid_builds = rigid_builds_.load(std::memory_order_relaxed);
  s.tlas_passthrough = tlas_passthrough_.load(std::memory_order_relaxed);
  s.tlas_builds = tlas_builds_.load(std::memory_order_relaxed);
  s.rigid_passthrough = rigid_passthrough_.load(std::memory_order_relaxed);
  s.refits_intercepted = refits_intercepted_.load(std::memory_order_relaxed);
  s.refits_grouped = refits_grouped_.load(std::memory_order_relaxed);
  s.groups_flushed = groups_flushed_.load(std::memory_order_relaxed);
  s.flushes_cap = flushes_cap_.load(std::memory_order_relaxed);
  s.flushes_close = flushes_close_.load(std::memory_order_relaxed);
  s.flushes_hazard = flushes_hazard_.load(std::memory_order_relaxed);
  s.flushes_boundary = flushes_boundary_.load(std::memory_order_relaxed);
  s.early_flushes = s.flushes_hazard + s.flushes_boundary;
  s.read_to_uav_hoisted = read_to_uav_hoisted_.load(std::memory_order_relaxed);
  s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
  std::lock_guard lock(pool_mutex_);
  s.scratch_bytes_allocated = total_scratch_bytes_;
  s.scratch_page_count = static_cast<uint32_t>(scratch_pages_.size());
  return s;
}

void RtBlasBatch::ResetCounters() {
  rigid_builds_.store(0, std::memory_order_relaxed);
  tlas_passthrough_.store(0, std::memory_order_relaxed);
  tlas_builds_.store(0, std::memory_order_relaxed);
  rigid_passthrough_.store(0, std::memory_order_relaxed);
  refits_intercepted_.store(0, std::memory_order_relaxed);
  refits_grouped_.store(0, std::memory_order_relaxed);
  groups_flushed_.store(0, std::memory_order_relaxed);
  flushes_cap_.store(0, std::memory_order_relaxed);
  flushes_close_.store(0, std::memory_order_relaxed);
  flushes_hazard_.store(0, std::memory_order_relaxed);
  flushes_boundary_.store(0, std::memory_order_relaxed);
  read_to_uav_hoisted_.store(0, std::memory_order_relaxed);
  fallbacks_.store(0, std::memory_order_relaxed);
}

std::string RtBlasBatch::Status() const {
  if (!ready_.load(std::memory_order_acquire)) return init_status_;
  const Stats s = GetStats();
  char buf[320];
  std::snprintf(buf, sizeof(buf),
                "mode %s (cap %u%s): refits %llu (grouped %llu in %llu groups, hoisted %llu, early flushes %llu), "
                "fallbacks %llu, scratch %u pages (%.1f KiB)",
                ModeName(ActiveMode()), group_cap_.load(std::memory_order_acquire),
                queue_hook_failed_.load(std::memory_order_acquire) ? ", queue hook failed -> native" : "",
                static_cast<unsigned long long>(s.refits_intercepted),
                static_cast<unsigned long long>(s.refits_grouped), static_cast<unsigned long long>(s.groups_flushed),
                static_cast<unsigned long long>(s.read_to_uav_hoisted),
                static_cast<unsigned long long>(s.early_flushes), static_cast<unsigned long long>(s.fallbacks),
                s.scratch_page_count, static_cast<double>(s.scratch_bytes_allocated) / 1024.0);
  return buf;
}

}  // namespace erdlss
