// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_prop_blas.hpp"
#include "rt_prop_blas_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "d3d12_util.hpp"

namespace erdlss {

using prop_blas_internal::AlignUp256;
using prop_blas_internal::AlignUp64K;
using prop_blas_internal::SameTransform3x3;
using prop_blas_internal::TransformValid;

namespace {

uint64_t NowQpc() {
  LARGE_INTEGER v = {};
  QueryPerformanceCounter(&v);
  return static_cast<uint64_t>(v.QuadPart);
}

double QpcTicksToMs(uint64_t ticks) {
  static const double kInvMs = []() {
    LARGE_INTEGER f = {};
    QueryPerformanceFrequency(&f);
    return f.QuadPart > 0 ? 1000.0 / static_cast<double>(f.QuadPart) : 0.0;
  }();
  return static_cast<double>(ticks) * kInvMs;
}

}  // namespace

void RtPropBlas::Shutdown() {
  DeferredReleaseList pending;
  std::lock_guard lock(mutex_);
  ResetCacheLocked(pending.items);
  retired_.DrainInto(&pending.items);
  {
    std::lock_guard ilock(dyn_ib_mutex_);
    dyn_ib_.store(std::make_shared<VaRangeSet>(), std::memory_order_release);
    dynamic_ib_count.store(0, std::memory_order_relaxed);
  }
  last_frame_ = 0;
  discard_draws_through_frame_.store(0, std::memory_order_release);
  view_ = {};
  compacted_saved_bytes.store(0, std::memory_order_relaxed);
  compacted_count.store(0, std::memory_order_relaxed);
}

void RtPropBlas::ReleaseWhenIdle(uint64_t frame) {
  DeferredReleaseList pending;
  std::lock_guard lock(mutex_);
  CollectRetiredLocked(frame, pending.items);
  // Keep the dynamic IB registry and camera settings across idle periods.
  if (last_frame_ != 0 && frame >= last_frame_ + kRetireFrames &&
      (!cache_.empty() || !baked_chunks_.empty() || build_scratch_ || postbuild_uav_ || xform_ring_ ||
       !known_placements_.empty() || transient_arena_.SlabCount() || steady_arena_.SlabCount())) {
    ResetCacheLocked(pending.items);
  }
}

void RtPropBlas::ResetCacheLocked(std::vector<IUnknown*>& pending) {
  {
    std::lock_guard dlock(draw_mutex_);
    for (auto& b : buckets_) {
      b.frame = 0;
      b.draws.clear();
    }
  }
  known_placements_.clear();
  scratch_native_draws_.clear();
  placement_count_ = 0;
  capture_ticks_accum_.store(0, std::memory_order_relaxed);
  cpu_timings_ = {};
  cpu_timings_init_ = false;
  prev_cam_valid_ = false;
  std::memset(origin_accum_, 0, sizeof(origin_accum_));
  ++origin_epoch_;
  pending_cam_snap_frame_ = 0;
  std::memset(pending_cam_snap_, 0, sizeof(pending_cam_snap_));
  prev_er_origins_.clear();
  scratch_cur_er_origins_.clear();
  scratch_cell_groups_.clear();
  {
    std::unique_lock rlock(ref_va_mutex_);
    ref_vas_.clear();
    for (auto& slot : ref_va_cache_) slot.store(0, std::memory_order_relaxed);
  }
  cache_.clear();
  geometry_by_va_.clear();
  baked_chunks_.clear();
  chunk_last_add_frame_.clear();
  retired_allocs_.clear();
  transient_arena_.DrainInto(pending);
  steady_arena_.DrainInto(pending);
  if (build_scratch_) pending.push_back(std::exchange(build_scratch_, nullptr));
  build_scratch_bytes_ = 0;
  if (xform_ring_ != nullptr && xform_ring_mapped_ != nullptr) {
    const D3D12_RANGE none = {0, 0};
    xform_ring_->Unmap(0, &none);
    xform_ring_mapped_ = nullptr;
  }
  if (xform_ring_) pending.push_back(std::exchange(xform_ring_, nullptr));
  xform_ring_va_ = 0;
  xform_ring_head_ = 0;
  if (postbuild_rb_ != nullptr && postbuild_mapped_ != nullptr) {
    const D3D12_RANGE none = {0, 0};
    postbuild_rb_->Unmap(0, &none);
    postbuild_mapped_ = nullptr;
  }
  if (postbuild_rb_) pending.push_back(std::exchange(postbuild_rb_, nullptr));
  if (postbuild_uav_) pending.push_back(std::exchange(postbuild_uav_, nullptr));
  std::memset(postbuild_slot_ready_frame_, 0, sizeof(postbuild_slot_ready_frame_));
  std::memset(postbuild_slot_in_use_, 0, sizeof(postbuild_slot_in_use_));
  next_postbuild_slot_ = 0;
  cached_blas_count.store(0, std::memory_order_relaxed);
  cached_blas_bytes.store(0, std::memory_order_relaxed);
  chunk_blas_count.store(0, std::memory_order_relaxed);
  chunk_blas_bytes.store(0, std::memory_order_relaxed);
  chunk_baked_members.store(0, std::memory_order_relaxed);
  last_chunk_emitted.store(0, std::memory_order_relaxed);
  last_near_chunk_emitted.store(0, std::memory_order_relaxed);
  last_mid_chunk_emitted.store(0, std::memory_order_relaxed);
  last_far_chunk_emitted.store(0, std::memory_order_relaxed);
  last_injected_count.store(0, std::memory_order_relaxed);
  last_offscreen_count.store(0, std::memory_order_relaxed);
}

void RtPropBlas::SetMaxDistance(float meters) {
  const float norm = (meters <= 0.0f || meters >= kMaxRangeMeters)
                         ? 0.0f
                         : std::clamp(meters, kMinRangeMeters, kMaxRangeMeters);
  max_dist_.store(norm, std::memory_order_release);
}

bool RtPropBlas::CameraView::NearCenter(float x, float y, float z) const {
  if (!has_vp) return false;
  auto clip = [&](int i) { return vp[i] * x + vp[i + 1] * y + vp[i + 2] * z + vp[i + 3]; };
  const float w = clip(12);
  return w > 0.25f && std::fabs(clip(0)) < 0.72f * w && std::fabs(clip(4)) < 0.72f * w;
}

bool RtPropBlas::CameraView::Facing(float x, float y, float z, float distance2, float cosine2) const {
  const float dot = x * forward[0] + y * forward[1] + z * forward[2];
  return has_forward && dot > 0.0f && dot * dot > cosine2 * distance2;
}

void RtPropBlas::UpdateCameraForward(const float fwd[3]) {
  if (fwd == nullptr) return;
  const float len = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
  if (len < 1e-4f) return;
  std::lock_guard lock(mutex_);
  view_.forward[0] = fwd[0] / len;
  view_.forward[1] = fwd[1] / len;
  view_.forward[2] = fwd[2] / len;
  view_.has_forward = true;
}

void RtPropBlas::UpdateCameraViewProj(const float view_proj[16]) {
  if (view_proj == nullptr) return;
  for (int i = 0; i < 16; ++i) {
    if (!std::isfinite(view_proj[i])) return;
  }
  std::lock_guard lock(mutex_);
  std::memcpy(view_.vp, view_proj, sizeof(view_.vp));
  view_.has_vp = true;
}

void RtPropBlas::AddCaptureTicks(uint64_t qpc_ticks) {
  capture_ticks_accum_.fetch_add(qpc_ticks, std::memory_order_relaxed);
}

RtPropBlas::CpuTimings RtPropBlas::GetCpuTimings() const {
  std::lock_guard lock(mutex_);
  return cpu_timings_;
}

void RtPropBlas::RegisterDynamicIbRange(uint64_t start, uint64_t end) {
  UpdateDynamicIbRange(start, end, true);
}

void RtPropBlas::UpdateDynamicIbRange(uint64_t start, uint64_t end, bool add) {
  if (!start || start >= end) return;
  auto unchanged = [&](const VaRangeSet& set) {
    return add ? set.contains(start, end) : !set.overlaps(start, end);
  };
  if (unchanged(*dyn_ib_.load(std::memory_order_acquire))) return;
  std::lock_guard lock(dyn_ib_mutex_);
  auto current = dyn_ib_.load(std::memory_order_relaxed);
  if (unchanged(*current)) return;
  auto next = std::make_shared<VaRangeSet>(*current);
  if (add) next->add(start, end);
  else next->remove(start, end);
  dynamic_ib_count.store(static_cast<uint32_t>(next->ranges.size()), std::memory_order_relaxed);
  dyn_ib_.store(std::move(next), std::memory_order_release);
}

bool RtPropBlas::IsDynamicIb(uint64_t va) const {
  return dyn_ib_.load(std::memory_order_acquire)->contains(va, va + 1);
}

void RtPropBlas::NoteRefVa(uint64_t va) {
  if (va == 0) return;
  const size_t slot = static_cast<size_t>((va * 0x9E3779B97F4A7C15ull) >> 52);
  if (ref_va_cache_[slot].load(std::memory_order_relaxed) == va) return;
  {
    std::unique_lock lock(ref_va_mutex_);
    ref_vas_.insert(va);
  }
  ref_va_cache_[slot].store(va, std::memory_order_relaxed);
}

void RtPropBlas::RecordDraw(uint64_t frame, PropDrawRecord rec) {
  RecordDraws(frame, {&rec, 1}, false);
}

void RtPropBlas::RecordDrawsMove(uint64_t frame, std::vector<PropDrawRecord>& recs, bool skip_dyn_ib_check) {
  RecordDraws(frame, recs, skip_dyn_ib_check);
  recs.clear();
}

void RtPropBlas::RecordDraws(uint64_t frame, std::span<PropDrawRecord> recs, bool skip_dyn_ib_check) {
  if (recs.empty() || frame <= discard_draws_through_frame_.load(std::memory_order_acquire)) return;
  // Compact in the submitting thread's storage before taking the shared draw lock.
  size_t valid_n = 0;
  uint64_t last_checked_ib = 0;
  bool last_ib_dyn = false;
  uint64_t last_noted_vb = 0;
  uint64_t last_noted_ib = 0;
  const size_t count = recs.size();
  for (size_t i = 0; i < count; ++i) {
    PropDrawRecord& rec = recs[i];
    if (rec.key.vb_va == 0 || rec.key.ib_va == 0 || rec.key.index_count < 3 || rec.key.index_count > kMaxPropIndices ||
        (rec.key.index_count % 3) != 0 || rec.key.vb_stride < 12 || (rec.key.ib_size != 2 && rec.key.ib_size != 4) ||
        !TransformValid(rec.transform))
      continue;
    if (!skip_dyn_ib_check) {
      if (rec.key.ib_va != last_checked_ib) {
        last_checked_ib = rec.key.ib_va;
        last_ib_dyn = IsDynamicIb(last_checked_ib);
      }
      if (last_ib_dyn) continue;
    }
    if (rec.key.vb_va != last_noted_vb) {
      last_noted_vb = rec.key.vb_va;
      NoteRefVa(last_noted_vb);
    }
    if (rec.key.ib_va != last_noted_ib) {
      last_noted_ib = rec.key.ib_va;
      NoteRefVa(last_noted_ib);
    }
    if (valid_n != i) recs[valid_n] = std::move(rec);
    ++valid_n;
  }
  if (valid_n == 0) return;

  std::lock_guard dlock(draw_mutex_);
  if (frame <= discard_draws_through_frame_.load(std::memory_order_acquire)) return;
  FrameBucket& bucket = buckets_[frame & 1u];
  if (bucket.frame != frame) {
    bucket.frame = frame;
    bucket.draws.clear();
  }
  const size_t avail = bucket.draws.size() < 16384u ? (16384u - bucket.draws.size()) : 0u;
  const size_t n = (std::min)(valid_n, avail);
  if (n == 0) return;
  auto valid = recs.first(n);
  bucket.draws.insert(bucket.draws.end(), std::make_move_iterator(valid.begin()), std::make_move_iterator(valid.end()));
}

void RtPropBlas::OnBufferDestroyed(uint64_t va_start, uint64_t va_end) {
  if (va_start == 0 || va_end <= va_start) return;

  UpdateDynamicIbRange(va_start, va_end, false);

  // Unrelated buffers need no placement or cache scan.
  {
    std::shared_lock rlock(ref_va_mutex_);
    const auto it = ref_vas_.lower_bound(va_start);
    if (it == ref_vas_.end() || *it >= va_end) return;
  }
  {
    std::unique_lock wlock(ref_va_mutex_);
    auto it = ref_vas_.lower_bound(va_start);
    while (it != ref_vas_.end() && *it < va_end) {
      const uint64_t va = *it;
      const size_t slot = static_cast<size_t>((va * 0x9E3779B97F4A7C15ull) >> 52);
      uint64_t expected = va;
      ref_va_cache_[slot].compare_exchange_strong(expected, 0, std::memory_order_relaxed);
      it = ref_vas_.erase(it);
    }
  }

  auto overlaps = [va_start, va_end](const PropMeshKey& k) {
    return (k.vb_va >= va_start && k.vb_va < va_end) || (k.ib_va >= va_start && k.ib_va < va_end);
  };
  std::lock_guard lock(mutex_);
  {
    std::lock_guard dlock(draw_mutex_);
    for (auto& b : buckets_) {
      std::erase_if(b.draws, [&](const PropDrawRecord& r) { return overlaps(r.key); });
    }
  }
  Cells affected;
  std::erase_if(known_placements_, [&](const auto& pair) {
    if (!overlaps(pair.first)) return false;
    const auto& items = pair.second.items;
    for (const auto& kp : items) {
      if (kp.baked_geom) affected.insert(kp.baked_cell);
    }
    placement_count_ -= items.size();
    return true;
  });
  uint64_t bytes = cached_blas_bytes.load(std::memory_order_relaxed);
  std::erase_if(cache_, [&](const auto& pair) {
    if (!overlaps(pair.first)) return false;
    RetireBlasLocked(pair.second, last_frame_, bytes);
    ++evictions;
    return true;
  });
  cached_blas_count.store(static_cast<uint32_t>(cache_.size()), std::memory_order_relaxed);
  cached_blas_bytes.store(bytes, std::memory_order_relaxed);
  RetireChunksLocked(last_frame_, &affected);
}

void RtPropBlas::RetireBlasLocked(const CacheEntry& entry, uint64_t frame, uint64_t& bytes) {
  if (!entry.alloc.valid()) return;
  if (entry.compact_slot < kPostbuildSlots) postbuild_slot_in_use_[entry.compact_slot] = false;
  geometry_by_va_.erase(entry.alloc.va);
  bytes -= entry.alloc.size;
  retired_allocs_.push_back({frame, entry.alloc_transient, entry.alloc});
}

bool RtPropBlas::BuildGeomDesc(const PropDrawRecord& rec, D3D12_RAYTRACING_GEOMETRY_DESC* out_geom) {
  const uint64_t idx_start_bytes = static_cast<uint64_t>(rec.key.first_index) * rec.key.ib_size;
  const uint64_t idx_span_bytes = static_cast<uint64_t>(rec.key.index_count) * rec.key.ib_size;
  if (idx_start_bytes + idx_span_bytes > rec.ib_avail) return false;

  const int64_t voff_bytes = static_cast<int64_t>(rec.key.pos_offset) +
                             static_cast<int64_t>(rec.key.vertex_offset) * static_cast<int64_t>(rec.key.vb_stride);
  if (voff_bytes < 0 || static_cast<uint64_t>(voff_bytes) >= rec.vb_avail) return false;
  const uint64_t rem_vb = rec.vb_avail - static_cast<uint64_t>(voff_bytes);
  // Last vertex only needs 12 bytes (R32G32B32_FLOAT) at pos_offset, not a full trailing stride.
  uint64_t vcount = rem_vb >= 12ull ? (1ull + (rem_vb - 12ull) / rec.key.vb_stride) : 0ull;
  if (rec.key.ib_size == 2 && vcount > 65536ull) vcount = 65536ull;
  if (vcount > UINT32_MAX) vcount = UINT32_MAX;
  if (vcount < 3) return false;

  D3D12_RAYTRACING_GEOMETRY_DESC g = {};
  g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
  g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
  g.Triangles.Transform3x4 = 0;
  g.Triangles.IndexFormat = rec.key.ib_size == 4 ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT;
  g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
  g.Triangles.IndexCount = rec.key.index_count;
  g.Triangles.VertexCount = static_cast<UINT>(vcount);
  g.Triangles.IndexBuffer = rec.key.ib_va + idx_start_bytes;
  g.Triangles.VertexBuffer.StartAddress = rec.key.vb_va + static_cast<uint64_t>(voff_bytes);
  g.Triangles.VertexBuffer.StrideInBytes = rec.key.vb_stride;
  *out_geom = g;
  return true;
}

bool RtPropBlas::EnsureScratchLocked(ID3D12Device* dev, uint64_t needed_bytes, uint64_t frame) {
  needed_bytes = AlignUp256((std::max)(needed_bytes, uint64_t{2 * 1024 * 1024}));
  if (build_scratch_ != nullptr && build_scratch_bytes_ >= needed_bytes) return true;
  const uint64_t alloc_bytes = AlignUp64K(needed_bytes * 3 / 2);
  ID3D12Resource* res = CreateBuffer(dev, alloc_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  if (res == nullptr) return false;
  retired_.Push(frame, std::exchange(build_scratch_, res));
  build_scratch_bytes_ = alloc_bytes;
  return true;
}

bool RtPropBlas::EnsureXformRingLocked(ID3D12Device* dev) {
  if (xform_ring_ != nullptr && xform_ring_mapped_ != nullptr) return true;
  if (xform_ring_ == nullptr) {
    xform_ring_ = CreateBuffer(dev, kXformRingBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (xform_ring_ == nullptr) return false;
    xform_ring_va_ = xform_ring_->GetGPUVirtualAddress();
    xform_ring_head_ = 0;
  }
  if (xform_ring_mapped_ == nullptr) {
    void* p = nullptr;
    const D3D12_RANGE none = {0, 0};
    if (FAILED(xform_ring_->Map(0, &none, &p)) || p == nullptr) return false;
    xform_ring_mapped_ = static_cast<uint8_t*>(p);
  }
  return true;
}

bool RtPropBlas::EnsurePostbuildLocked(ID3D12Device* dev) {
  if (postbuild_uav_ != nullptr && postbuild_rb_ != nullptr && postbuild_mapped_ != nullptr) return true;
  const uint64_t bytes = static_cast<uint64_t>(kPostbuildSlots) * sizeof(uint64_t);
  if (postbuild_uav_ == nullptr) {
    postbuild_uav_ = CreateBuffer(dev, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (postbuild_uav_ == nullptr) return false;
  }
  if (postbuild_rb_ == nullptr) {
    postbuild_rb_ = CreateBuffer(dev, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    if (postbuild_rb_ == nullptr) return false;
  }
  if (postbuild_mapped_ == nullptr) {
    void* p = nullptr;
    const D3D12_RANGE full = {0, static_cast<SIZE_T>(bytes)};
    if (FAILED(postbuild_rb_->Map(0, &full, &p)) || p == nullptr) return false;
    postbuild_mapped_ = static_cast<const uint64_t*>(p);
  }
  return true;
}

bool RtPropBlas::AllocPostbuildSlotLocked(uint64_t frame, uint32_t* out_slot) {
  for (uint32_t i = 0; i < kPostbuildSlots; ++i) {
    const uint32_t s = (next_postbuild_slot_ + i) % kPostbuildSlots;
    // Require BOTH explicit ownership release (the previous BLAS read/dropped its size) AND GPU frame completion.
    if (!postbuild_slot_in_use_[s] && frame >= postbuild_slot_ready_frame_[s]) {
      next_postbuild_slot_ = (s + 1u) % kPostbuildSlots;
      postbuild_slot_in_use_[s] = true;
      postbuild_slot_ready_frame_[s] = frame + kCompactDelayFrames + 2u;
      *out_slot = s;
      return true;
    }
  }
  return false;
}

void RtPropBlas::EvictIfOverBudgetLocked(uint64_t frame) {
  uint64_t bytes = cached_blas_bytes.load(std::memory_order_relaxed);
  while (cache_.size() > kMaxCachedBlas || bytes > kMaxCachedBytes) {
    auto oldest = cache_.end();
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
      if (it->second.last_used_frame + 2 >= frame) continue;  // never evict actively visible meshes
      if (oldest == cache_.end() || it->second.last_used_frame < oldest->second.last_used_frame) oldest = it;
    }
    if (oldest == cache_.end()) break;
    RetireBlasLocked(oldest->second, frame, bytes);
    cache_.erase(oldest);
    ++evictions;
  }
  cached_blas_count.store(static_cast<uint32_t>(cache_.size()), std::memory_order_relaxed);
  cached_blas_bytes.store(bytes, std::memory_order_relaxed);
}

void RtPropBlas::CollectRetiredLocked(uint64_t frame, std::vector<IUnknown*>& pending) {
  retired_.CollectInto(frame, kRetireFrames, &pending);
  std::erase_if(retired_allocs_, [&](const RetiredAlloc& item) {
    if (frame < item.frame + kRetireFrames) return false;
    (item.transient ? transient_arena_ : steady_arena_).Free(item.alloc, pending);
    return true;
  });
}

void RtPropBlas::ScheduleCompactionsLocked(ID3D12Device* native_dev, uint64_t frame, PreTlasPropOps* out_ops) {
  if (postbuild_mapped_ == nullptr) return;
  uint64_t total_bytes = cached_blas_bytes.load(std::memory_order_relaxed);
  uint32_t compacts_this_frame = 0;
  uint64_t compact_bytes_this_frame = 0;
  auto compact = [&](CacheEntry& e, bool active, uint64_t& bytes) {
    if (e.compact_slot == kPostbuildSlots) return;
    if (frame < e.build_frame + kCompactDelayFrames) return;

    const uint32_t slot = e.compact_slot;
    const uint64_t raw_size = postbuild_mapped_[slot];
    const uint64_t compacted_bytes = raw_size > 0 ? AlignUp256(raw_size) : 0;
    const bool worth_compacting = active && compacted_bytes > 0 && compacted_bytes + 512ull < e.alloc.size;
    // Defer large compactions to the next frame before consuming their postbuild slot so per-frame GPU copy stays flat.
    if (worth_compacting && compacts_this_frame > 0 &&
        compact_bytes_this_frame + compacted_bytes > kMaxCompactBytesPerFrame) {
      return;
    }

    e.compact_slot = kPostbuildSlots;
    postbuild_slot_in_use_[slot] = false;
    postbuild_slot_ready_frame_[slot] = frame + 1u;
    if (!worth_compacting) return;

    // Allocate compacted BLAS in steady_arena_ (distinct ID3D12Resource from transient_arena_, zero kernel syscalls).
    const BlasAlloc compacted = steady_arena_.Alloc(native_dev, compacted_bytes);
    if (!compacted.valid()) return;

    out_ops->compacts.push_back({compacted.va, e.alloc.va});
    retired_allocs_.push_back({frame, e.alloc_transient, e.alloc});
    const uint64_t saved = e.alloc.size - compacted.size;
    bytes -= saved;
    auto geometry = geometry_by_va_.extract(e.alloc.va);
    geometry.key() = compacted.va;
    geometry_by_va_.insert(std::move(geometry));
    e.alloc = compacted;
    e.alloc_transient = false;
    compacted_saved_bytes.fetch_add(saved, std::memory_order_relaxed);
    compacted_count.fetch_add(1u, std::memory_order_relaxed);
    ++compacts_this_frame;
    compact_bytes_this_frame += compacted_bytes;
  };

  for (auto& [key, e] : cache_) {
    if (compacts_this_frame >= kMaxCompactsPerFrame) break;
    compact(e, frame <= e.last_used_frame + 16u, total_bytes);
  }
  cached_blas_bytes.store(total_bytes, std::memory_order_relaxed);

  uint64_t chunk_bytes = chunk_blas_bytes.load(std::memory_order_relaxed);
  for (auto& chunk : baked_chunks_) {
    if (compacts_this_frame >= kMaxCompactsPerFrame) break;
    compact(chunk, true, chunk_bytes);
  }
  chunk_blas_bytes.store(chunk_bytes, std::memory_order_relaxed);
}

// Single meshes and cells share the allocation, geometry registration and postbuild path.
// An empty members span denotes a single mesh with material supplied per TLAS instance.
bool RtPropBlas::QueueBuildLocked(ID3D12Device5* dev, uint64_t frame,
                                  std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geoms,
                                  std::span<KnownPlacement*> members, CacheEntry& entry, uint64_t& scratch,
                                  PreTlasPropOps& ops) {
  PreTlasBlasBuild build;
  auto& inputs = build.desc.Inputs;
  inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                 D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
  inputs.NumDescs = static_cast<UINT>(geoms.size());
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  inputs.pGeometryDescs = geoms.data();
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
  dev->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);
  const uint64_t end = scratch + AlignUp256(info.ScratchDataSizeInBytes);
  if (!info.ResultDataMaxSizeInBytes || !info.ScratchDataSizeInBytes || !EnsureScratchLocked(dev, end, frame))
    return false;

  entry.alloc_transient = EnsurePostbuildLocked(dev) && AllocPostbuildSlotLocked(frame, &entry.compact_slot);
  auto& arena = entry.alloc_transient ? transient_arena_ : steady_arena_;
  entry.alloc = arena.Alloc(dev, AlignUp256(info.ResultDataMaxSizeInBytes));
  if (!entry.alloc.valid()) {
    if (entry.alloc_transient) postbuild_slot_in_use_[entry.compact_slot] = false;
    entry.compact_slot = kPostbuildSlots;
    return false;
  }
  entry.last_used_frame = entry.build_frame = frame;
  if (entry.alloc_transient) {
    const uint64_t offset = entry.compact_slot * sizeof(uint64_t);
    ops.postbuild_uav = postbuild_uav_;
    ops.postbuild_rb = postbuild_rb_;
    build.postbuild_offset = offset;
  }

  auto& geometry = geometry_by_va_[entry.alloc.va];
  geometry.uid = next_geom_uid_++;
  geometry.sources.resize(geoms.size());
  for (size_t i = 0; i < geoms.size(); ++i) {
    auto& src = geometry.sources[i];
    const auto& tri = geoms[i].Triangles;
    src.vb_va = tri.VertexBuffer.StartAddress;
    src.vb_stride = static_cast<uint32_t>(tri.VertexBuffer.StrideInBytes);
    src.ib_va = tri.IndexBuffer;
    src.ib_is_32bit = tri.IndexFormat == DXGI_FORMAT_R32_UINT;
    src.index_count = tri.IndexCount;
    src.is_static = true;
    if (members.empty()) continue;
    auto& kp = *members[i];
    kp.baked_geom = &src;
    src.material = kp.rec.material;
    src.has_rot = true;
    for (int r = 0; r < 3; ++r) std::copy_n(kp.rec.transform[r], 3, src.rot3x3 + r * 3);
  }

  // Growth retires the previous buffer with its submitted slices still live.
  build.desc.DestAccelerationStructureData = entry.alloc.va;
  build.desc.ScratchAccelerationStructureData = build_scratch_->GetGPUVirtualAddress() + scratch;
  scratch = end;
  inputs.pGeometryDescs = nullptr;
  build.geom_offset = ops.geoms.size();
  ops.geoms.insert(ops.geoms.end(), geoms.begin(), geoms.end());
  ops.builds.push_back(build);
  return true;
}

RtPropBlas::WorldFrame RtPropBlas::PrepareForTlas(
    ID3D12Device5* native_dev, const D3D12_RAYTRACING_INSTANCE_DESC* er_instances, uint32_t er_count,
    uint64_t frame, const float camera[3], bool camera_valid, PreTlasPropOps* out_ops,
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC>* out_instances, std::vector<RtMaterialBinding>* out_materials) {
  if (out_materials) out_materials->clear();
  if (out_ops != nullptr) *out_ops = {};
  if (out_instances != nullptr) out_instances->clear();
  if (native_dev == nullptr || out_ops == nullptr || out_instances == nullptr) return {};

  DeferredReleaseList pending;
  std::lock_guard lock(mutex_);
  const uint64_t t0 = NowQpc();
  CollectRetiredLocked(frame, pending.items);

  const bool keep_offscreen = keep_offscreen_.load(std::memory_order_acquire);
  const bool chunks_enabled = keep_offscreen && merge_chunks_.load(std::memory_order_acquire);
  if (!chunks_enabled && !baked_chunks_.empty()) RetireChunksLocked(frame);

  float eff_cam[3] = {};
  const bool have_cam = camera_valid && camera != nullptr;
  SyncWorldOriginLocked(er_instances, er_count, frame, camera, have_cam, eff_cam);
  WorldFrame world;
  world.epoch = origin_epoch_;
  world.view = view_;
  for (int i = 0; i < 3; ++i) {
    world.origin[i] = origin_accum_[i];
    world.stable_camera[i] = eff_cam[i] - origin_accum_[i];
  }
  const uint64_t t1 = NowQpc();
  MergeAndPrunePlacementsLocked(frame, eff_cam, have_cam);
  const uint64_t t2 = NowQpc();

  // Retire baked clusters whose cell (or parent cell) crossed tier hysteresis or left max_d BEFORE compactions/emission.
  const float max_d = max_dist_.load(std::memory_order_acquire);
  const bool unlimited = (max_d <= 0.0f);
  if (chunks_enabled && have_cam && !baked_chunks_.empty()) {
    Cells retire_cells;
    for (const BakedChunkBlas& c : baked_chunks_) {
      const float box_d = ChunkBoxDistXzLocked(c.cell, eff_cam);
      bool should_retire = false;
      if (c.cell.tier == 0) {
        const float parent_mid_d = ChunkBoxDistXzLocked(ParentCell(c.cell), eff_cam);
        should_retire = (parent_mid_d >= kNearChunkRetireFarDist || (!unlimited && box_d > max_d + kNearChunkSize));
      } else if (c.cell.tier == 1) {
        const float parent_far_d = ChunkBoxDistXzLocked(ParentCell(c.cell), eff_cam);
        should_retire = (parent_far_d >= kMidChunkRetireFarDist || box_d <= kMidChunkRetireNearDist ||
                         (!unlimited && box_d > max_d + kMidChunkSize));
      } else {
        should_retire = (box_d <= kChunkRetireNearDist || (!unlimited && box_d > max_d + kChunkSize));
      }
      if (should_retire) {
        retire_cells.insert(c.cell);
      }
    }
    RetireChunksLocked(frame, &retire_cells);
  }

  // Run async BLAS compactions first so cached single-prop & chunk VAs are final before emitting instances.
  ScheduleCompactionsLocked(native_dev, frame, out_ops);

  // Deduplicate unbaked confirmed placements against ER's live TLAS in O(E log E + K log E) via X-sorted ER anchors,
  // skipping any placement already baked into a live distant chunk BLAS.
  const float max_d2 = max_d * max_d;
  const float match_d2 = kErTlasMatchDist * kErTlasMatchDist;
  auto& er_anchors = scratch_er_anchors_;
  er_anchors.clear();
  float er_min_x = 1e30f, er_max_x = -1e30f;
  float er_min_z = 1e30f, er_max_z = -1e30f;
  if (er_instances != nullptr && er_count > 0) {
    er_anchors.reserve(er_count);
    for (uint32_t i = 0; i < er_count; ++i) {
      if (er_instances[i].AccelerationStructure == 0 || (er_instances[i].InstanceMask & 0x03u) == 0) continue;
      const float tx = er_instances[i].Transform[0][3];
      const float ty = er_instances[i].Transform[1][3];
      const float tz = er_instances[i].Transform[2][3];
      if (tx < er_min_x) er_min_x = tx;
      if (tx > er_max_x) er_max_x = tx;
      if (tz < er_min_z) er_min_z = tz;
      if (tz > er_max_z) er_max_z = tz;
      er_anchors.push_back({tx, ty, tz, i});
    }
    er_min_x -= kErTlasMatchDist;
    er_max_x += kErTlasMatchDist;
    er_min_z -= kErTlasMatchDist;
    er_max_z += kErTlasMatchDist;
    std::sort(er_anchors.begin(), er_anchors.end(),
              [](const ErAnchorScratch& a, const ErAnchorScratch& b) { return a.tx < b.tx; });
  }

  // Active terrain-blend poses were already collected & sorted during MergeAndPrunePlacementsLocked.
  auto& terrain_poses = scratch_terrain_poses_;
  auto shared_with_other_terrain_ib = [&](const KnownPlacement& kp) -> bool {
    if (kp.rec.is_terrain_blend || terrain_poses.empty()) return false;
    const float px = kp.rec.transform[0][3];
    auto it = std::lower_bound(terrain_poses.begin(), terrain_poses.end(), px - 0.05f,
                               [](const TerrainPoseScratch& t, float x) { return t.tx < x; });
    for (; it != terrain_poses.end() && it->tx <= px + 0.05f; ++it) {
      if (it->ib_va == kp.rec.key.ib_va) continue;
      const float dx = px - it->transform[0][3];
      const float dy = kp.rec.transform[1][3] - it->transform[1][3];
      const float dz = kp.rec.transform[2][3] - it->transform[2][3];
      if (dx * dx + dy * dy + dz * dz < (0.05f * 0.05f) && SameTransform3x3(kp.rec.transform, it->transform)) {
        return true;
      }
    }
    return false;
  };
  auto is_covered_by_er = [&](const KnownPlacement& kp) -> bool {
    if (er_anchors.empty()) return false;
    const float px = kp.rec.transform[0][3];
    const float pz = kp.rec.transform[2][3];
    if (px < er_min_x || px > er_max_x || pz < er_min_z || pz > er_max_z) return false;
    const float lo_x = px - kErTlasMatchDist;
    const float hi_x = px + kErTlasMatchDist;
    uint32_t matches = 0;
    auto it = std::lower_bound(er_anchors.begin(), er_anchors.end(), lo_x,
                               [](const ErAnchorScratch& a, float x) { return a.tx < x; });
    const float py = kp.rec.transform[1][3];
    for (; it != er_anchors.end() && it->tx <= hi_x; ++it) {
      const float ex = px - it->tx;
      const float ey = py - it->ty;
      const float ez = pz - it->tz;
      if (ex * ex + ey * ey + ez * ez >= match_d2) continue;
      if (!SameTransform3x3(kp.rec.transform, er_instances[it->idx].Transform)) continue;
      if (++matches >= 2u) return true;
    }
    if (matches == 0u) return false;
    return !shared_with_other_terrain_ib(kp);
  };

  // Live ER handoff for near 32 m & mid 128 m clusters: iterate ONLY the visible near/mid baked members collected
  // during MergeAndPrunePlacementsLocked instead of rescanning all 20k+ known_placements_.
  if (chunks_enabled && !baked_chunks_.empty() && !er_anchors.empty() && !scratch_visible_near_mid_baked_.empty()) {
    Cells er_covered_cells;
    for (KnownPlacement* kpp : scratch_visible_near_mid_baked_) {
      KnownPlacement& kp = *kpp;
      if (!kp.baked_geom || kp.baked_cell.tier == 2 || kp.last_seen_frame + 1 < frame) continue;
      if (is_covered_by_er(kp)) {
        kp.er_covered = true;
        er_covered_cells.insert(kp.baked_cell);
      }
    }
    RetireChunksLocked(frame, &er_covered_cells);
  }

  auto& ready_onscreen = scratch_ready_onscreen_;
  auto& ready_offscreen = scratch_ready_offscreen_;
  auto& unbuilt_onscreen = scratch_unbuilt_onscreen_;
  auto& chunk_cands = scratch_chunk_cands_;
  ready_onscreen.clear();
  ready_offscreen.clear();
  unbuilt_onscreen.clear();
  chunk_cands.clear();
  uint32_t max_bucket = 0;

  for (auto& [key, bucket] : known_placements_) {
    if (bucket.items.size() > max_bucket) max_bucket = static_cast<uint32_t>(bucket.items.size());
    if (bucket.unbaked_count == 0) continue;  // O(1) skip for completely baked prop buckets
    const auto it = cache_.find(key);
    CacheEntry* ce = it == cache_.end() ? nullptr : &it->second;
    const bool ready = ce && ce->alloc.valid();
    const bool unbuilt = ce == nullptr;
    if (!ready && !unbuilt) {
      if (!er_anchors.empty()) {
        for (KnownPlacement& kp : bucket.items) {
          if (kp.baked_geom || kp.last_seen_frame + 1 < frame) continue;
          kp.er_covered = is_covered_by_er(kp);
        }
      }
      continue;
    }

    for (KnownPlacement& kp : bucket.items) {
      if (kp.baked_geom || kp.seen_frames < kMinStaticFrames) continue;
      if (kp.er_covered && kp.native_material && frame > kp.last_seen_frame + 1) continue;
      float dx = 0.0f, dy = 0.0f, dz = 0.0f, dist2 = 0.0f;
      if (have_cam) {
        dx = kp.rec.transform[0][3] - eff_cam[0];
        dy = kp.rec.transform[1][3] - eff_cam[1];
        dz = kp.rec.transform[2][3] - eff_cam[2];
        dist2 = dx * dx + dy * dy + dz * dz;
        if (!unlimited && dist2 > max_d2) continue;
      }
      const bool covered_by_er = is_covered_by_er(kp);
      if (kp.last_seen_frame + 1 >= frame) kp.er_covered = covered_by_er;
      if (covered_by_er) continue;
      if (chunks_enabled) chunk_cands.push_back(&kp);
      const bool offscreen = kp.last_seen_frame + 2 < frame;
      if (ready) {
        if (offscreen) {
          if (keep_offscreen) ready_offscreen.push_back({&kp.rec, ce, &kp, dist2});
        } else {
          ready_onscreen.push_back({&kp.rec, ce, &kp, dist2});
        }
      } else if (!offscreen) {
        unbuilt_onscreen.push_back({kp.rec, dist2});
      }
    }
  }

  if (!unbuilt_onscreen.empty()) {
    if (unbuilt_onscreen.size() > kMaxBuildsPerFrame) {
      std::sort(unbuilt_onscreen.begin(), unbuilt_onscreen.end(),
                [](const UnbuiltCandidate& a, const UnbuiltCandidate& b) { return a.dist2 < b.dist2; });
    }
    uint64_t scratch = 0, indices = 0;
    for (const auto& u : unbuilt_onscreen) {
      const auto& key = u.rec.key;
      auto it = cache_.find(key);
      if (it == cache_.end()) {
        if (out_ops->builds.size() >= kMaxBuildsPerFrame ||
            (indices && indices + key.index_count > kMaxBuildIndicesPerFrame)) continue;
        it = cache_.try_emplace(key).first;
        auto& entry = it->second;
        entry.last_used_frame = frame;
        D3D12_RAYTRACING_GEOMETRY_DESC geom{};
        if (!BuildGeomDesc(u.rec, &geom) || !QueueBuildLocked(native_dev, frame, {&geom, 1}, {}, entry, scratch, *out_ops)) {
          ++build_failures;
          continue;
        }
        indices += key.index_count;
        cached_blas_bytes.fetch_add(entry.alloc.size, std::memory_order_relaxed);
      }
      if (it->second.alloc.valid()) ready_onscreen.push_back({&u.rec, &it->second, nullptr, u.dist2});
    }
  } else if (chunks_enabled && !chunk_cands.empty()) {
    ScheduleChunkBuildsLocked(native_dev, frame, eff_cam, have_cam, out_ops);
  }

  // Emit on-screen instances ahead of chunks and unbaked off-screen instances.
  const size_t cap = static_cast<size_t>(kMaxInjectedPerFrame);
  out_instances->reserve((std::min)(ready_onscreen.size() + ready_offscreen.size() + baked_chunks_.size(), cap));
  if (out_materials) out_materials->reserve(out_instances->capacity());
  auto emit_item = [&](const ReadyItemScratch& r) {
    if (r.kp != nullptr && r.kp->baked_geom) return false;
    if (out_instances->size() >= cap) return false;
    r.entry->last_used_frame = frame;
    D3D12_RAYTRACING_INSTANCE_DESC inst = {};
    std::memcpy(inst.Transform, r.rec->transform, sizeof(inst.Transform));
    inst.InstanceID = 0;
    inst.InstanceMask = 0x03u;  // visible to both AO (0x01) and sun shadow (0x02) rays
    // Match ER's native static opaque TLAS instances (Flags = 2 = TRIANGLE_FRONT_COUNTERCLOCKWISE) so ER's
    // RAY_FLAG_CULL_BACK_FACING_TRIANGLES works identically instead of disabling culling and causing cliff acne.
    // Flip winding for negative-determinant (mirrored) transforms so mirrored rocks/walls never turn inside-out.
    inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE |
                 (prop_blas_internal::PropTransformDet(r.rec->transform) < 0.0f
                      ? D3D12_RAYTRACING_INSTANCE_FLAG_NONE
                      : D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE);
    inst.AccelerationStructure = r.entry->alloc.va;
    out_instances->push_back(inst);
    if (out_materials) out_materials->push_back(r.rec->material);
    return true;
  };
  if (ready_onscreen.size() > cap) {
    std::nth_element(ready_onscreen.begin(), ready_onscreen.begin() + cap, ready_onscreen.end(),
                     [](const ReadyItemScratch& a, const ReadyItemScratch& b) { return a.dist2 < b.dist2; });
    ready_onscreen.resize(cap);
  }
  for (const ReadyItemScratch& r : ready_onscreen) emit_item(r);

  // Emit settled multi-geometry spatial clusters (32 m near, 128 m mid, 256 m far; up to 256 props = 1 TLAS inst).
  uint32_t chunk_emitted = 0;
  uint32_t near_chunk_emitted = 0;
  uint32_t mid_chunk_emitted = 0;
  uint32_t far_chunk_emitted = 0;
  for (BakedChunkBlas& c : baked_chunks_) {
    if (out_instances->size() >= cap) break;
    float origin[3] = {};
    ChunkOriginLocked(c.cell, origin);
    c.last_used_frame = frame;
    D3D12_RAYTRACING_INSTANCE_DESC inst = {};
    inst.Transform[0][0] = 1.0f;
    inst.Transform[1][1] = 1.0f;
    inst.Transform[2][2] = 1.0f;
    inst.Transform[0][3] = origin[0];
    inst.Transform[1][3] = origin[1];
    inst.Transform[2][3] = origin[2];
    inst.InstanceID = 0;
    inst.InstanceMask = 0x03u;
    inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE |
                 D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE;
    inst.AccelerationStructure = c.alloc.va;
    out_instances->push_back(inst);
    if (out_materials) out_materials->emplace_back();
    ++chunk_emitted;
    if (c.cell.tier == 0)
      ++near_chunk_emitted;
    else if (c.cell.tier == 1)
      ++mid_chunk_emitted;
    else
      ++far_chunk_emitted;
  }

  const size_t off_budget = cap > out_instances->size() ? (cap - out_instances->size()) : 0u;
  if (ready_offscreen.size() > off_budget) {
    if (off_budget > 0) {
      std::nth_element(ready_offscreen.begin(), ready_offscreen.begin() + off_budget, ready_offscreen.end(),
                       [](const ReadyItemScratch& a, const ReadyItemScratch& b) { return a.dist2 < b.dist2; });
    }
    ready_offscreen.resize(off_budget);
  }
  uint32_t offscreen_count = chunk_emitted;
  for (const ReadyItemScratch& r : ready_offscreen) {
    if (emit_item(r)) ++offscreen_count;
  }

  EvictIfOverBudgetLocked(frame);
  EvictChunksIfOverBudgetLocked(frame);

  const uint64_t t3 = NowQpc();
  const uint64_t cap_ticks = capture_ticks_accum_.exchange(0, std::memory_order_relaxed);
  const double sync_ms = QpcTicksToMs(t1 - t0);
  const double merge_ms = QpcTicksToMs(t2 - t1);
  const double emit_ms = QpcTicksToMs(t3 - t2);
  const double cap_ms = QpcTicksToMs(cap_ticks);
  const double total_ms = sync_ms + merge_ms + emit_ms + cap_ms;
  if (!cpu_timings_init_) {
    cpu_timings_ = {total_ms, sync_ms, merge_ms, emit_ms, cap_ms, max_bucket};
    cpu_timings_init_ = true;
  } else {
    constexpr double kAlpha = 0.05;
    cpu_timings_.total_ms = cpu_timings_.total_ms * (1.0 - kAlpha) + total_ms * kAlpha;
    cpu_timings_.sync_ms = cpu_timings_.sync_ms * (1.0 - kAlpha) + sync_ms * kAlpha;
    cpu_timings_.merge_ms = cpu_timings_.merge_ms * (1.0 - kAlpha) + merge_ms * kAlpha;
    cpu_timings_.emit_ms = cpu_timings_.emit_ms * (1.0 - kAlpha) + emit_ms * kAlpha;
    cpu_timings_.capture_ms = cpu_timings_.capture_ms * (1.0 - kAlpha) + cap_ms * kAlpha;
    cpu_timings_.max_bucket = max_bucket;
  }

  last_injected_count.store(static_cast<uint32_t>(out_instances->size()), std::memory_order_relaxed);
  last_offscreen_count.store(offscreen_count, std::memory_order_relaxed);
  last_chunk_emitted.store(chunk_emitted, std::memory_order_relaxed);
  last_near_chunk_emitted.store(near_chunk_emitted, std::memory_order_relaxed);
  last_mid_chunk_emitted.store(mid_chunk_emitted, std::memory_order_relaxed);
  last_far_chunk_emitted.store(far_chunk_emitted, std::memory_order_relaxed);
  return world;
}

size_t RtPropBlas::ArenaSlabCount() const {
  std::lock_guard lock(mutex_);
  return transient_arena_.SlabCount() + steady_arena_.SlabCount();
}

bool RtPropBlas::GetOriginAccum(uint64_t frame, float out_origin[3], uint64_t* out_epoch) const {
  std::lock_guard lock(mutex_);
  if (last_frame_ == 0 || last_frame_ + 2 < frame) return false;
  if (out_origin != nullptr) std::memcpy(out_origin, origin_accum_, sizeof(origin_accum_));
  if (out_epoch != nullptr) *out_epoch = origin_epoch_;
  return true;
}

std::string RtPropBlas::Status() const {
  const float max_d = max_dist_.load(std::memory_order_relaxed);
  char range_str[32];
  if (max_d <= 0.0f) {
    std::snprintf(range_str, sizeof(range_str), "all");
  } else {
    std::snprintf(range_str, sizeof(range_str), "<=%.0fm", max_d);
  }
  char buf[224];
  std::snprintf(buf, sizeof(buf),
                "Props: +%u inst (%u off-screen; %u BLAS, %.2f MB, %u compacted saving %.2f MB, %llu fails, %s)",
                last_injected_count.load(std::memory_order_relaxed),
                last_offscreen_count.load(std::memory_order_relaxed),
                cached_blas_count.load(std::memory_order_relaxed),
                static_cast<double>(cached_blas_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                compacted_count.load(std::memory_order_relaxed),
                static_cast<double>(compacted_saved_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(build_failures.load(std::memory_order_relaxed)), range_str);
  return buf;
}

std::vector<std::string> RtPropBlas::DumpDebugPlacements(const float camera[3], bool camera_valid, size_t max_entries,
                                                         size_t far_entries) const {
  std::lock_guard lock(mutex_);
  struct Row {
    float dist = 0.0f;
    KnownPlacement kp;
    bool cached = false;
  };
  std::vector<Row> rows;
  rows.reserve(placement_count_);
  for (const auto& [key, bucket] : known_placements_) {
    const auto it = cache_.find(key);
    const bool cached = it != cache_.end() && it->second.alloc.valid();
    for (const KnownPlacement& kp : bucket.items) {
      if (kp.seen_frames < kMinStaticFrames) continue;
      float d = 0.0f;
      if (camera_valid && camera != nullptr) {
        const float dx = kp.rec.transform[0][3] - camera[0];
        const float dy = kp.rec.transform[1][3] - camera[1];
        const float dz = kp.rec.transform[2][3] - camera[2];
        d = std::sqrt(dx * dx + dy * dy + dz * dz);
      }
      rows.push_back({d, kp, cached});
    }
  }
  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.dist < b.dist; });
  auto format_row = [&](const Row& r) {
    const auto& m = r.kp.rec.transform;
    const float sx = std::sqrt(m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]);
    const uint64_t age = last_frame_ >= r.kp.last_seen_frame ? (last_frame_ - r.kp.last_seen_frame) : 0;
    char line[256];
    std::snprintf(line, sizeof(line),
                  "d=%.1fm pos=(%.2f,%.2f,%.2f) s=%.2f idx=%u/%u vb=%llx ib=%llx age=%lluf seen=%u blas=%d er=%d "
                  "chunk=%d terr=%d",
                  r.dist, m[0][3], m[1][3], m[2][3], sx, r.kp.rec.key.first_index, r.kp.rec.key.index_count,
                  static_cast<unsigned long long>(r.kp.rec.key.vb_va),
                  static_cast<unsigned long long>(r.kp.rec.key.ib_va), static_cast<unsigned long long>(age),
                  r.kp.seen_frames, r.cached ? 1 : 0, r.kp.er_covered ? 1 : 0, r.kp.baked_geom ? 1 : 0,
                  r.kp.rec.is_terrain_blend ? 1 : 0);
    return std::string(line);
  };
  std::vector<std::string> out;
  const size_t n = (std::min)(rows.size(), max_entries);
  const size_t far_start = (far_entries > 0 && rows.size() > n) ? (std::max)(n, rows.size() - far_entries) : rows.size();
  out.reserve(n + (rows.size() - far_start) + 1);
  for (size_t i = 0; i < n; ++i) out.emplace_back(format_row(rows[i]));
  if (far_start < rows.size()) {
    char sep[96];
    std::snprintf(sep, sizeof(sep), "--- farthest %zu of %zu confirmed placements ---", rows.size() - far_start,
                  rows.size());
    out.emplace_back(sep);
    for (size_t i = far_start; i < rows.size(); ++i) out.emplace_back(format_row(rows[i]));
  }
  return out;
}

const RtMaterialBinding* RtPropBlas::ScopedGeomLookup::NativeMaterial(
    uint64_t vertex_va, uint32_t stride, const float transform[3][4]) {
  if (!owner_) return nullptr;
  auto& draws = owner_->scratch_native_draws_;
  if (!indexed_) {
    draws.clear();
    for (const auto& [key, bucket] : owner_->known_placements_) {
      if (key.pos_offset || key.vertex_offset < 0) continue;
      const uint64_t offset = static_cast<uint64_t>(key.vertex_offset) * key.vb_stride;
      draws.push_back({key.vb_va + offset, &bucket});
    }
    std::sort(draws.begin(), draws.end(), [](const NativeDraw& a, const NativeDraw& b) { return a.va < b.va; });
    indexed_ = true;
  }
  // Raster and DXR index buffers differ even on the same LOD. Require the exact
  // authored stream and placement, and reject ambiguous multi-material draws.
  const KnownPlacement* match = nullptr;
  auto it = std::lower_bound(draws.begin(), draws.end(), vertex_va,
                             [](const NativeDraw& draw, uint64_t va) { return draw.va < va; });
  for (; it != draws.end() && it->va == vertex_va; ++it) {
    const bool unique = prop_blas_internal::VisitMatching(*it->bucket, transform, [&](const KnownPlacement& kp) {
      if (kp.seen_frames < kMinStaticFrames || kp.rec.key.vb_stride != stride) return true;
      if (!kp.rec.material.color || (match && match->rec.material != kp.rec.material)) return false;
      match = &kp;
      return true;
    });
    if (!unique) return nullptr;
  }
  if (!match) return nullptr;
  match->native_material = true;
  return &match->rec.material;
}

bool RtPropBlas::ScopedGeomLookup::Lookup(uint64_t blas_va, const BlasGeomSrc** out_ptr, uint32_t* out_count,
                                          uint64_t* out_uid) const {
  if (owner_ == nullptr || blas_va == 0 || out_ptr == nullptr || out_count == nullptr) return false;
  auto it = owner_->geometry_by_va_.find(blas_va);
  if (it == owner_->geometry_by_va_.end()) return false;
  *out_ptr = it->second.sources.data();
  *out_count = static_cast<uint32_t>(it->second.sources.size());
  if (out_uid) *out_uid = it->second.uid;
  return true;
}

}  // namespace erdlss
