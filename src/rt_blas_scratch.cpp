// Private scratch page pool, prebuild size cache, and per-queue fence retirement for RtBlasBatch.
// SPDX-License-Identifier: MIT

#include "rt_blas_internal.hpp"

#include <algorithm>
#include <mutex>
#include <shared_mutex>

namespace erdlss {

size_t RtBlasBatch::BuildShapeKeyHash::operator()(const BuildShapeKey& k) const noexcept {
  size_t h = static_cast<size_t>(k.flags) * 14695981039346656037ull;
  h ^= k.geoms.size() * 1099511628211ull;
  for (const GeomShape& g : k.geoms) {
    auto mix = [&](uint64_t v) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(g.flags));
    mix(static_cast<uint64_t>(g.vertex_format));
    mix(static_cast<uint64_t>(g.vertex_count));
    mix(static_cast<uint64_t>(g.vertex_stride));
    mix(static_cast<uint64_t>(g.index_format));
    mix(static_cast<uint64_t>(g.index_count));
    mix(g.has_transform ? 1ull : 0ull);
  }
  return h;
}

bool RtBlasBatch::QueryUpdateScratchBytes(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs,
                                          const std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>& geoms,
                                          uint64_t* out_bytes) {
  if (device5_ == nullptr || out_bytes == nullptr) return false;
  const auto compat_flags = static_cast<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS>(
      inputs.Flags & ~D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);

  // Use one exact key for both caches. The hot path reuses its geometry storage.
  static thread_local BuildShapeKey key;
  key.flags = compat_flags;
  key.geoms.clear();
  for (const auto& g : geoms) {
    const auto& t = g.Triangles;
    key.geoms.push_back({t.VertexBuffer.StrideInBytes, g.Flags, t.VertexFormat, t.VertexCount,
                         t.IndexFormat, t.IndexCount, t.Transform3x4 != 0});
  }

  struct Entry {
    const RtBlasBatch* owner = nullptr;
    uint64_t generation = 0, bytes = 0;
    BuildShapeKey shape;
  };
  static thread_local Entry cache[512];
  Entry& hit = cache[BuildShapeKeyHash{}(key) % std::size(cache)];
  const auto generation = prebuild_generation_.load(std::memory_order_acquire);
  auto remember = [&](uint64_t bytes) {
    hit.owner = this;
    hit.generation = generation;
    hit.shape = key;
    *out_bytes = hit.bytes = bytes;
    return true;
  };
  if (hit.owner == this && hit.generation == generation && hit.shape == key) {
    *out_bytes = hit.bytes;
    return true;
  }
  {
    std::shared_lock lock(prebuild_mutex_);
    auto it = prebuild_cache_.find(key);
    if (it != prebuild_cache_.end()) return remember(it->second);
  }

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS compat = {};
  compat.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  compat.Flags = compat_flags;
  compat.NumDescs = static_cast<UINT>(geoms.size());
  compat.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  compat.pGeometryDescs = geoms.data();

  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
  device5_->GetRaytracingAccelerationStructurePrebuildInfo(&compat, &info);
  if (info.ResultDataMaxSizeInBytes == 0) return false;
  const uint64_t needed =
      AlignUp64((std::max)(info.UpdateScratchDataSizeInBytes, uint64_t{kScratchAlignment}), kScratchAlignment);
  {
    std::unique_lock lock(prebuild_mutex_);
    if (prebuild_cache_.size() >= 8192) {
      prebuild_cache_.clear();
      prebuild_generation_.fetch_add(1, std::memory_order_acq_rel);
    }
    prebuild_cache_.emplace(key, needed);
  }
  return remember(needed);
}

bool RtBlasBatch::GpuUse::Available() const {
  if (pins) return false;
  for (const auto& [fence, value] : fences) {
    if (fence->GetCompletedValue() < value) return false;
  }
  return true;
}

// Acquire before suppressing the first transition. An allocation failure leaves the worker stream intact.
bool RtBlasBatch::ReservePreBarrierCmd(CmdState& state) {
  if (state.pre) return true;
  rt_blas_internal::ScopedSuppressCmdHooks suppress;
  {
    std::lock_guard lock(pool_mutex_);
    for (auto& pc : pre_barrier_cmds_) {
      if (!pc.Available()) continue;
      ++pc.pins;
      pc.fences.clear();
      state.pre = &pc;
      break;
    }
  }
  if (auto* pc = state.pre) {
    if (SUCCEEDED(pc->alloc->Reset()) && SUCCEEDED(pc->list->Reset(pc->alloc, nullptr))) {
      pc->open = true;
      return true;
    }
    std::lock_guard lock(pool_mutex_);
    --pc->pins;
    state.pre = nullptr;
    return false;
  }

  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  constexpr auto type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (FAILED(device_->CreateCommandAllocator(type, IID_PPV_ARGS(&alloc)))) return false;
  if (FAILED(device_->CreateCommandList(0, type, alloc, nullptr, IID_PPV_ARGS(&list)))) {
    Release(alloc);
    return false;
  }
  std::lock_guard lock(pool_mutex_);
  auto& pc = pre_barrier_cmds_.emplace_back();
  pc.alloc = alloc;
  pc.list = list;
  ++pc.pins;
  state.pre = &pc;
  return true;
}

HRESULT RtBlasBatch::ClosePreBarrierCmd(CmdState& state) {
  if (!state.pre) return S_OK;
  rt_blas_internal::ScopedSuppressCmdHooks suppress;
  auto* cmd = state.pre->list;
  auto* timer = Timer();
  RtTimer::SpanToken tok;
  if (timer && timer->Enabled()) tok = timer->BeginSpan(cmd);
  const auto& barriers = state.hoisted_read_to_uav;
  cmd->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
  if (tok.valid()) timer->EndSpan(cmd, tok, RtStage::kAnim);
  state.pre->open = false;
  return cmd->Close();
}

bool RtBlasBatch::AllocateScratch(CmdState& state, uint64_t bytes, D3D12_GPU_VIRTUAL_ADDRESS* out_gpu) {
  bytes = AlignUp64((std::max)(bytes, kScratchAlignment), kScratchAlignment);
  auto* page = state.pages.empty() ? nullptr : state.pages.back();
  if (!page || page->used + bytes > page->capacity) {
    std::lock_guard lock(pool_mutex_);
    auto it = std::find_if(scratch_pages_.begin(), scratch_pages_.end(),
                           [bytes](const auto& p) { return p.capacity >= bytes && p.Available(); });
    if (it != scratch_pages_.end()) {
      page = &*it;
    } else {
      const auto capacity = AlignUp64K((std::max)(bytes, kDefaultScratchPageBytes));
      const auto limit = max_scratch_bytes_.load(std::memory_order_acquire);
      if (limit && total_scratch_bytes_ + capacity > limit) return false;
      auto* res = CreateBuffer(device_, capacity, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      if (!res) return false;
      page = &scratch_pages_.emplace_back();
      page->resource = res;
      page->gpu = res->GetGPUVirtualAddress();
      page->capacity = capacity;
      total_scratch_bytes_ += capacity;
    }
    ++page->pins;
    page->used = 0;
    page->fences.clear();
    state.pages.push_back(page);
  }
  *out_gpu = page->gpu + page->used;
  page->used += bytes;
  return true;
}

bool RtBlasBatch::BeginBatchExecute(ID3D12CommandQueue* queue, ID3D12CommandList* const* lists, UINT count,
                                    Submission& batch) {
  batch.expanded.clear();
  batch.uses.clear();
  std::shared_lock states(cmd_states_mutex_);
  std::lock_guard lock(pool_mutex_);
  auto pin = [&](GpuUse* use) {
    ++use->pins;
    batch.uses.push_back(use);
  };
  for (UINT i = 0; lists && i < count; ++i) {
    auto it = cmd_states_.find(static_cast<ID3D12GraphicsCommandList*>(lists[i]));
    if (it != cmd_states_.end()) {
      const auto& state = it->second;
      for (auto* page : state.pages) pin(page);
      if (state.pre) {
        pin(state.pre);
        if (batch.expanded.empty()) batch.expanded.assign(lists, lists + i);
        batch.expanded.push_back(state.pre->list);
      }
    }
    if (!batch.expanded.empty()) batch.expanded.push_back(lists[i]);
  }
  auto it = queue_fences_.find(queue);
  return !batch.uses.empty() || (it != queue_fences_.end() && !it->second.retry.empty());
}

void RtBlasBatch::EndBatchExecute(ID3D12CommandQueue* queue, Submission& batch) {
  std::lock_guard lock(pool_mutex_);
  auto& q = queue_fences_[queue];
  if (!q.fence) device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&q.fence));
  if (!q.fence || FAILED(queue->Signal(q.fence, q.next_value + 1))) {
    // Keep a pin until a later signal covers this work. Queue destruction leaves that pin permanent.
    for (auto* use : batch.uses) {
      if (std::find(q.retry.begin(), q.retry.end(), use) == q.retry.end()) q.retry.push_back(use);
      else --use->pins;
    }
    return;
  }
  ++q.next_value;
  auto retire = [&](GpuUse* use) {
    --use->pins;
    for (auto& [fence, value] : use->fences) {
      if (fence == q.fence) {
        value = q.next_value;
        return;
      }
    }
    use->fences.emplace_back(q.fence, q.next_value);
  };
  for (auto* use : batch.uses) retire(use);
  for (auto* use : q.retry) retire(use);
  q.retry.clear();
}

void RtBlasBatch::OnQueueDestroyed(ID3D12CommandQueue* queue) {
  std::lock_guard lock(pool_mutex_);
  auto node = queue_fences_.extract(queue);
  if (node && node.mapped().fence) retired_fences_.push_back(node.mapped().fence);
}

size_t RtBlasBatch::ScratchPageCount() const {
  std::lock_guard lock(pool_mutex_);
  return scratch_pages_.size();
}

size_t RtBlasBatch::PreBarrierCmdCount() const {
  std::lock_guard lock(pool_mutex_);
  return pre_barrier_cmds_.size();
}

size_t RtBlasBatch::PrebuildCacheSize() const {
  std::shared_lock lock(prebuild_mutex_);
  return prebuild_cache_.size();
}

}  // namespace erdlss
