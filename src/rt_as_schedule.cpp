// Ray tracing animation dispatch and BLAS refit distance scheduler (ER's own RT pipeline).
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_as_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace erdlss {

void RtAsSchedule::Reset() {
  std::unique_lock lock(blas_mutex_);
  blas_distance_.clear();
  group_interval_.clear();
  for (int i = 0; i < 3; ++i) buckets[i].store(0, std::memory_order_relaxed);
  last_tlas_instances.store(0, std::memory_order_relaxed);
  last_tlas_unique_blas.store(0, std::memory_order_relaxed);
}

uint32_t RtAsSchedule::RefitInterval(const RtSettings& cfg, uint64_t blas_address) {
  const uint32_t every = cfg.refit_every.load();
  const float near_m = cfg.dist_near.load(), far_m = cfg.dist_far.load();
  if (near_m <= 0.0f || blas_address == 0) return every;
  float distance = 0;
  {
    std::shared_lock lock(blas_mutex_);
    const auto it = blas_distance_.find(blas_address);
    if (it == blas_distance_.end()) {
      ++dist_misses;
      return every;
    }
    distance = it->second;
  }
  ++dist_hits;
  if (distance < near_m) return 1;
  if (distance < far_m) return every;
  return (std::min)(every * 2, 8u);
}

uint32_t RtAsSchedule::PredictedInterval(uint64_t signature, uint32_t group) {
  std::shared_lock lock(blas_mutex_);
  const auto it = group_interval_.find(GroupKey(signature, group));
  return it == group_interval_.end() ? 1u : it->second;
}

bool RtAsSchedule::SkipThisFrame(uint32_t interval, uint32_t group, uint64_t frame) {
  return interval > 1 && (group + frame) % interval != 0;
}

void RtAsSchedule::UpdateBlasDistances(std::span<const D3D12_RAYTRACING_INSTANCE_DESC> instances,
                                       const RtSettings& cfg, const float camera[3]) {
  ++instance_reads;
  std::unordered_map<uint64_t, float> next;
  next.reserve(instances.size());
  uint32_t next_buckets[3] = {};
  const float near_m = cfg.dist_near.load(), far_m = cfg.dist_far.load();
  for (const auto& inst : instances) {
    const auto address = inst.AccelerationStructure;
    if (!address) continue;
    const float dx = inst.Transform[0][3] - camera[0];
    const float dy = inst.Transform[1][3] - camera[1];
    const float dz = inst.Transform[2][3] - camera[2];
    const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    const auto [it, inserted] = next.try_emplace(address, distance);
    if (!inserted) it->second = (std::min)(it->second, distance);
  }
  for (const auto& [address, distance] : next) ++next_buckets[distance < near_m ? 0 : distance < far_m ? 1 : 2];
  for (int i = 0; i < 3; ++i) buckets[i] = next_buckets[i];
  last_tlas_unique_blas.store(static_cast<uint32_t>(next.size()), std::memory_order_relaxed);
  std::unique_lock lock(blas_mutex_);
  blas_distance_.swap(next);
}

bool RtAsSchedule::HandleAnimationDispatch(bool is_skin, uint64_t list_signature, uint64_t frame,
                                           const RtSettings& cfg, GroupState& gs) {
  anim_dispatches.fetch_add(1, std::memory_order_relaxed);
  // Skinned characters (C[...]_Animation_Skin, P[ChrCustomize]..._Skin) are refit every frame: a stale copy of the
  // player shadows the real one when they move. Vegetation can wait.
  if (is_skin) gs.keep = true;
  const uint32_t skip_mask = cfg.skip_mask.load(std::memory_order_relaxed);
  if (skip_mask & 1u) return true;
  // Lock-free fast path when refit throttling is disabled: skip PredictedInterval's shared_lock(blas_mutex_).
  if (!Throttling(cfg)) {
    gs.animated = true;
    return false;
  }
  if (!gs.keep && SkipThisFrame(PredictedInterval(list_signature, gs.group), gs.group, frame)) {
    gs.anim_skipped = true;
    return true;
  }
  gs.animated = true;
  return false;
}

bool RtAsSchedule::SkipBlas(uint64_t dest, bool update, uint64_t list_signature, uint64_t frame,
                             const RtSettings& cfg, GroupState& gs) {
  const uint32_t group = gs.group++;
  const bool keep = gs.keep;
  const bool animated = gs.animated, anim_skipped = gs.anim_skipped;
  gs.keep = gs.animated = gs.anim_skipped = false;
  if (!update) return false;
  refits.fetch_add(1, std::memory_order_relaxed);
  const uint32_t skip_mask = cfg.skip_mask.load(std::memory_order_relaxed);
  // Lock-free fast path when refit throttling is disabled: avoid 8-thread contention on unique_lock(blas_mutex_).
  if ((skip_mask & 2u) == 0u && !anim_skipped && !Throttling(cfg)) {
    return false;
  }
  // D3D12: an acceleration structure's view is its GPU address (reshade_api_resource.hpp).
  const uint32_t interval = keep ? 1u : RefitInterval(cfg, dest);
  {
    std::unique_lock lock(blas_mutex_);
    if (group_interval_.size() >= 8192) group_interval_.clear();
    group_interval_[GroupKey(list_signature, group)] = interval;
  }
  bool skip = SkipThisFrame(interval, group, frame);
  // The animation dispatches decided with last frame's interval; when this one differs, the refit still follows them.
  if (animated || anim_skipped) {
    const bool follow = anim_skipped && !animated;
    if (follow != skip) ++mismatches;
    skip = follow;
  }
  if ((skip_mask & 2u) || skip) {
    ++skipped;
    return true;
  }
  return false;
}

}  // namespace erdlss
