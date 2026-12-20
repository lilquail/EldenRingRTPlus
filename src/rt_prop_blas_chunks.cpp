// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_prop_blas.hpp"
#include "rt_prop_blas_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace erdlss {

using prop_blas_internal::AlignUp256;

RtPropBlas::ChunkKey RtPropBlas::CellForWorldPosLocked(float wx, float wz, uint8_t tier) const {
  const float sz = ChunkSizeForTier(tier);
  const float ix = wx - origin_accum_[0];
  const float iz = wz - origin_accum_[2];
  return {static_cast<int32_t>(std::floor(ix / sz)), static_cast<int32_t>(std::floor(iz / sz)), tier};
}

void RtPropBlas::ChunkOriginLocked(const ChunkKey& cell, float out_origin[3]) const {
  const float sz = ChunkSizeForTier(cell.tier);
  out_origin[0] = (static_cast<float>(cell.cx) + 0.5f) * sz + origin_accum_[0];
  out_origin[1] = origin_accum_[1];
  out_origin[2] = (static_cast<float>(cell.cz) + 0.5f) * sz + origin_accum_[2];
}

float RtPropBlas::ChunkBoxDistXzLocked(const ChunkKey& cell, const float cam[3]) const {
  const float sz = ChunkSizeForTier(cell.tier);
  const float x0 = static_cast<float>(cell.cx) * sz + origin_accum_[0];
  const float x1 = x0 + sz;
  const float z0 = static_cast<float>(cell.cz) * sz + origin_accum_[2];
  const float z1 = z0 + sz;
  const float dx = cam[0] < x0 ? (x0 - cam[0]) : (cam[0] > x1 ? (cam[0] - x1) : 0.0f);
  const float dz = cam[2] < z0 ? (z0 - cam[2]) : (cam[2] > z1 ? (cam[2] - z1) : 0.0f);
  return std::sqrt(dx * dx + dz * dz);
}

// Retire an entire set in one pass, including all split BLASes belonging to each cell.
void RtPropBlas::RetireChunksLocked(uint64_t frame, const Cells* cells) {
  if (cells && cells->empty()) return;
  if (!cells) chunk_last_add_frame_.clear();
  for (auto& [key, bucket] : known_placements_) {
    for (auto& kp : bucket.items) {
      if (kp.baked_geom && (!cells || cells->contains(kp.baked_cell))) {
        kp.baked_geom = nullptr;
        kp.baked_cell = {};
        ++bucket.unbaked_count;
      }
    }
  }
  uint64_t bytes = chunk_blas_bytes.load(std::memory_order_relaxed);
  uint32_t members = chunk_baked_members.load(std::memory_order_relaxed);
  const auto removed = std::erase_if(baked_chunks_, [&](const BakedChunkBlas& chunk) {
    if (cells && !cells->contains(chunk.cell)) return false;
    if (cells) chunk_last_add_frame_[chunk.cell] = frame;
    members -= static_cast<uint32_t>(geometry_by_va_.at(chunk.alloc.va).sources.size());
    RetireBlasLocked(chunk, frame, bytes);
    return true;
  });
  if (!removed) return;
  chunk_blas_count.store(static_cast<uint32_t>(baked_chunks_.size()), std::memory_order_relaxed);
  chunk_blas_bytes.store(bytes, std::memory_order_relaxed);
  chunk_baked_members.store(members, std::memory_order_relaxed);
}

void RtPropBlas::ScheduleChunkBuildsLocked(ID3D12Device5* dev5, uint64_t frame,
                                           const float eff_cam[3], bool have_cam, PreTlasPropOps* out_ops) {
  // Exclusive build_scratch_ use on frames with 0 single builds, and avoid stacking chunk builds with heavy compactions.
  if (!have_cam || !out_ops->builds.empty() || out_ops->compacts.size() >= 4u) return;
  const float max_d = max_dist_.load(std::memory_order_acquire);
  const bool unlimited = (max_d <= 0.0f);

  auto& cell_groups = scratch_cell_groups_;
  if (cell_groups.size() > 512u) {
    cell_groups.clear();
  } else {
    for (auto& [ck, list] : cell_groups) list.clear();
  }
  bool any_grouped = false;
  for (KnownPlacement* kp : scratch_chunk_cands_) {
    if (kp->baked_geom || kp->er_covered || kp->seen_frames < kMinStaticFrames) continue;
    // Keep mirrored (det < 0) props out of CCW baked chunks so their individual instance can flip winding.
    if (prop_blas_internal::PropTransformDet(kp->rec.transform) < 0.0f) continue;
    const float wx = kp->rec.transform[0][3];
    const float wz = kp->rec.transform[2][3];

    const ChunkKey far_cell = CellForWorldPosLocked(wx, wz, 2);
    const float far_box_d = ChunkBoxDistXzLocked(far_cell, eff_cam);
    if (far_box_d >= kChunkBakeMinDist) {
      if (kp->rec.key.index_count < kFarOffscreenMinIndices || (!unlimited && far_box_d > max_d)) continue;
      cell_groups[far_cell].push_back(kp);
      any_grouped = true;
    } else {
      // Near/mid dynamic cluster tiers (zero dead zone across 0..max_d): require >= 4 observed stationary frames.
      if (kp->seen_frames < kNearChunkMinStaticFrames) continue;
      const ChunkKey mid_cell = CellForWorldPosLocked(wx, wz, 1);
      const float mid_box_d = ChunkBoxDistXzLocked(mid_cell, eff_cam);
      if (mid_box_d >= kMidChunkBakeMinDist) {
        if (unlimited || mid_box_d <= max_d) {
          cell_groups[mid_cell].push_back(kp);
          any_grouped = true;
        }
      } else {
        const ChunkKey near_cell = CellForWorldPosLocked(wx, wz, 0);
        const float near_box_d = ChunkBoxDistXzLocked(near_cell, eff_cam);
        if (unlimited || near_box_d <= max_d) {
          cell_groups[near_cell].push_back(kp);
          any_grouped = true;
        }
      }
    }
  }
  if (!any_grouped) return;

  auto min_members_for_tier = [](uint8_t tier) {
    return tier == 0 ? kNearChunkMinMembers : (tier == 1 ? kMidChunkMinMembers : kChunkMinMembers);
  };
  auto imm_batch_for_tier = [](uint8_t tier) {
    return tier == 0 ? kNearChunkImmediateBatch : (tier == 1 ? kMidChunkImmediateBatch : kChunkImmediateBatch);
  };
  struct ReadyCell {
    ChunkKey cell;
    std::vector<KnownPlacement*> members;
  };
  std::vector<ReadyCell> ready_cells;
  for (auto& [cell, list] : cell_groups) {
    const size_t min_m = min_members_for_tier(cell.tier);
    if (list.size() < min_m) continue;
    const size_t imm_m = imm_batch_for_tier(cell.tier);
    const auto it = chunk_last_add_frame_.find(cell);
    const uint64_t last_add = it != chunk_last_add_frame_.end() ? it->second : 0;
    if ((list.size() >= imm_m && frame >= last_add + 4u) || frame >= last_add + kChunkSettleFrames) {
      ready_cells.push_back({cell, std::move(list)});
    }
  }
  if (ready_cells.empty()) return;
  std::sort(ready_cells.begin(), ready_cells.end(),
            [](const ReadyCell& a, const ReadyCell& b) { return a.members.size() > b.members.size(); });
  if (!EnsureXformRingLocked(dev5)) return;

  uint64_t scratch = 0, frame_indices = 0;
  std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geoms;
  for (auto& [cell, members] : ready_cells) {
    if (out_ops->builds.size() >= kMaxChunkBuildsPerFrame) break;
    const auto minimum = min_members_for_tier(cell.tier);
    geoms.clear();
    uint64_t indices = 0;
    for (auto* kp : members) {
      if (geoms.size() >= kChunkMaxGeomsPerBuild) break;
      const auto count = kp->rec.key.index_count;
      if (geoms.size() >= minimum && indices + count > kChunkMaxIndicesPerBuild) continue;
      D3D12_RAYTRACING_GEOMETRY_DESC g{};
      if (!BuildGeomDesc(kp->rec, &g)) continue;
      members[geoms.size()] = kp;
      geoms.push_back(g);
      indices += count;
    }
    if (geoms.size() < minimum || (frame_indices && frame_indices + indices > kChunkMaxIndicesPerFrame)) continue;
    members.resize(geoms.size());

    float origin[3]{};
    ChunkOriginLocked(cell, origin);
    constexpr size_t stride = sizeof(D3D12_RAYTRACING_INSTANCE_DESC::Transform);
    const auto bytes = AlignUp256(members.size() * stride);
    if (bytes > kXformRingBytes) continue;
    if (xform_ring_head_ + bytes > kXformRingBytes) xform_ring_head_ = 0;
    for (size_t i = 0; i < members.size(); ++i) {
      const auto offset = xform_ring_head_ + i * stride;
      float transform[3][4];
      std::memcpy(transform, members[i]->rec.transform, stride);
      for (int r = 0; r < 3; ++r) transform[r][3] -= origin[r];
      std::memcpy(xform_ring_mapped_ + offset, transform, stride);
      geoms[i].Triangles.Transform3x4 = xform_ring_va_ + offset;
    }

    BakedChunkBlas chunk;
    chunk.cell = cell;
    if (!QueueBuildLocked(dev5, frame, geoms, members, chunk, scratch, *out_ops)) {
      ++build_failures;
      continue;
    }
    xform_ring_head_ += bytes;
    frame_indices += indices;
    for (auto* kp : members) kp->baked_cell = cell;
    baked_chunks_.push_back(chunk);
    chunk_blas_bytes.fetch_add(chunk.alloc.size, std::memory_order_relaxed);
    chunk_baked_members.fetch_add(static_cast<uint32_t>(members.size()), std::memory_order_relaxed);
  }
  chunk_blas_count.store(static_cast<uint32_t>(baked_chunks_.size()), std::memory_order_relaxed);

}

void RtPropBlas::EvictChunksIfOverBudgetLocked(uint64_t frame) {
  while (baked_chunks_.size() > kMaxChunkBlas ||
         chunk_blas_bytes.load(std::memory_order_relaxed) > kMaxChunkBytes) {
    const BakedChunkBlas* oldest = nullptr;
    for (const BakedChunkBlas& c : baked_chunks_) {
      if (c.last_used_frame + 2 >= frame) continue;
      if (oldest == nullptr || c.last_used_frame < oldest->last_used_frame) oldest = &c;
    }
    if (oldest == nullptr) break;
    const Cells cells{oldest->cell};
    RetireChunksLocked(frame, &cells);
    ++evictions;
  }
}

}  // namespace erdlss
