// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_prop_blas.hpp"
#include "rt_prop_blas_internal.hpp"
#include "rt_category_map.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace erdlss {

using prop_blas_internal::AlignUp256;
using prop_blas_internal::SameTransform;

bool RtPropBlas::IsEligibleMaterial(const std::string& name, bool include_terrain, RtPropShader pixel_shader) {
  // ER shares a rigid _Fwd vertex shader with opaque G-buffer passes. A verified
  // G-buffer pixel shader identifies the pass even when the VS name does not.
  const bool rigid_gbuf = pixel_shader != RtPropShader::kUnknown && name.starts_with("M[AMSN_V]");
  if (!rigid_gbuf && name.find("_Gbuf") == std::string::npos) return false;
  // Keep the debug categories and static capture in agreement, even for rigid grass cards.
  const auto category = RtCategoryMap::ClassifyMaterial(name);
  if (category == RtDrawCategory::kGrass || category == RtDrawCategory::kSpeedTree ||
      category == RtDrawCategory::kCharacter) return false;
  // Also exclude the Erdtree (pops in/out past the off-screen retention distance) and non-solid draws.
  // Opaque [cheap_A]/[cheap_B] without _Edge_/_Alpha are distant rock/cliff LODs and stay eligible; opaque [Snow] /
  // [Snow_VtxMask] are also kept (used on castle roofs/spires, Stormgate walls, and Mountaintops cliffs).
  static constexpr const char* kExclude[] = {
      "WorldTree", "BillBoard", "_Edge_", "_Alpha", "[Flag]", "Terrain", "Ground", "Land", "_Field", "Water",
      "Road",      "Sky",       "Clouds", "Decal",  "Particle", "Sfx",   "Leaf",   "Petal", "Birds",
  };
  for (const char* key : kExclude) {
    if (name.find(key) != std::string::npos) return false;
  }
  // Multi-mask terrain/masonry blends (Stormgate/Stormveil towers, distant m60 cliffs) are opt-in via include_terrain.
  if (!include_terrain) {
    static constexpr const char* kTerrainBlends[] = {
        "[Mb4", "[3Mask", "Far_AN", "AlbedoMask_MetallicMask",
    };
    for (const char* key : kTerrainBlends) {
      if (name.find(key) != std::string::npos) return false;
    }
  }
  return true;
}

uint64_t RtPropBlas::MaxSingleBoneCbSize(uint32_t max_instances) {
  uint32_t cap = 4u;
  while (cap < max_instances && cap < (1u << 20)) cap <<= 1;
  const uint64_t bytes = static_cast<uint64_t>(cap) * 48ull;
  return AlignUp256(bytes);
}

bool RtPropBlas::IsSingleBoneObjMatrixLayout(uint32_t instance_count, uint64_t b4_size, uint64_t b5_size,
                                             const int32_t* obj_bases, uint32_t obj_base_count) {
  if (instance_count == 0 || b5_size == 0) return true;
  if (obj_bases != nullptr && obj_base_count >= 2) {
    bool all_step_gt1 = true;
    for (uint32_t k = 0; k < obj_base_count; ++k) {
      if (obj_bases[k] < 0) return false;
      if (k > 0 && obj_bases[k] - obj_bases[k - 1] < 2) all_step_gt1 = false;
    }
    if (all_step_gt1) return false;
  }
  const uint32_t b4_cap = static_cast<uint32_t>((std::min)(b4_size / 208ull, uint64_t{4096}));
  const uint32_t max_insts = (std::max)(instance_count, b4_cap);
  return b5_size <= MaxSingleBoneCbSize(max_insts);
}

bool RtPropBlas::HasMultiBoneSingleInstanceLayout(const float* b5_slots, uint32_t b5_slot_count, const float* b4_next,
                                                  int32_t b4_next_obj_base) {
  if (b5_slots == nullptr || b5_slot_count < 2u) return false;
  auto valid_rigid_bone = [](const float m[12], float* out_scale) -> bool {
    for (int i = 0; i < 12; ++i) {
      if (!std::isfinite(m[i])) return false;
    }
    float s[3] = {};
    for (int r = 0; r < 3; ++r) {
      const float rsq = m[r * 4] * m[r * 4] + m[r * 4 + 1] * m[r * 4 + 1] + m[r * 4 + 2] * m[r * 4 + 2];
      if (rsq < 0.01f || rsq > 100.0f) return false;
      s[r] = std::sqrt(rsq);
    }
    auto row_dot = [&](int a, int b) {
      return m[a * 4] * m[b * 4] + m[a * 4 + 1] * m[b * 4 + 1] + m[a * 4 + 2] * m[b * 4 + 2];
    };
    if (std::fabs(row_dot(0, 1)) > 0.08f * s[0] * s[1] || std::fabs(row_dot(0, 2)) > 0.08f * s[0] * s[2] ||
        std::fabs(row_dot(1, 2)) > 0.08f * s[1] * s[2]) {
      return false;
    }
    *out_scale = (s[0] + s[1] + s[2]) * (1.0f / 3.0f);
    return true;
  };

  float s0 = 0.0f;
  const float* const m0 = b5_slots;
  if (!valid_rigid_bone(m0, &s0)) return false;

  const uint32_t max_slots = (std::min)(b5_slot_count, 5u);
  for (uint32_t k = 1; k < max_slots; ++k) {
    const float* const mk = b5_slots + static_cast<size_t>(k) * 12u;
    float sk = 0.0f;
    if (!valid_rigid_bone(mk, &sk)) break;
    if (sk < s0 * 0.25f || sk > s0 * 4.0f) break;
    const float dx = mk[3] - m0[3], dy = mk[7] - m0[7], dz = mk[11] - m0[11];
    const float dist2 = dx * dx + dy * dy + dz * dz;
    if (dist2 > 10.0f * 10.0f) break;
    float max_d3 = 0.0f;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) max_d3 = (std::max)(max_d3, std::fabs(mk[r * 4 + c] - m0[r * 4 + c]));
    }
    if (dist2 < 0.01f * 0.01f && max_d3 < 0.05f) continue;  // identical helper bone; inspect next contiguous slot
    // A 2-instance single-bone CB drawn with instance_count == 1 stores instance 1 at b4[1] (obj_base == 1) and b5[1].
    if (k == 1u && b4_next != nullptr && b4_next_obj_base == 1) {
      const float ex = b4_next[3] - mk[3], ey = b4_next[7] - mk[7], ez = b4_next[11] - mk[11];
      if (ex * ex + ey * ey + ez * ez <= 0.01f) return false;
    }
    return true;
  }
  return false;
}

void RtPropBlas::SyncWorldOriginLocked(const D3D12_RAYTRACING_INSTANCE_DESC* er_instances, uint32_t er_count,
                                       uint64_t frame, const float camera[3], bool camera_valid, float eff_cam[3]) {
  bool scene_changed = last_frame_ != 0 && frame > last_frame_ && frame - last_frame_ >= kSceneGapFrames;
  last_frame_ = frame;

  // Detect Elden Ring's 16 m / 32 m floating world-origin snaps on the EXACT frame they happen by tracking unique
  // static BLAS origins inside ER's live TLAS. Uses reusable sorted flat vectors + linear merge (zero heap allocs).
  auto& cur_er_origins = scratch_cur_er_origins_;
  cur_er_origins.clear();
  if (er_instances != nullptr && er_count > 0) {
    cur_er_origins.reserve(er_count);
    for (uint32_t i = 0; i < er_count; ++i) {
      const uint64_t va = er_instances[i].AccelerationStructure;
      if (va == 0) continue;
      cur_er_origins.push_back(
          {va, {er_instances[i].Transform[0][3], er_instances[i].Transform[1][3], er_instances[i].Transform[2][3]},
           false});
    }
    std::sort(cur_er_origins.begin(), cur_er_origins.end(),
              [](const ErOriginEntry& a, const ErOriginEntry& b) { return a.va < b.va; });
    // Collapse duplicates in-place: any BLAS VA shared across >=2 instances is excluded from snap tracking.
    size_t write = 0;
    for (size_t i = 0; i < cur_er_origins.size();) {
      size_t j = i + 1;
      while (j < cur_er_origins.size() && cur_er_origins[j].va == cur_er_origins[i].va) ++j;
      if (j == i + 1) {
        if (write != i) cur_er_origins[write] = cur_er_origins[i];
        ++write;
      }
      i = j;
    }
    cur_er_origins.resize(write);
  }

  bool origin_snapped = false;
  float snap_delta[3] = {0.0f, 0.0f, 0.0f};
  if (!scene_changed && !prev_er_origins_.empty() && cur_er_origins.size() >= 3) {
    struct DeltaVote {
      float dx, dy, dz;
      uint32_t votes;
    };
    DeltaVote votes[16];
    size_t vote_count = 0;
    uint32_t stationary = 0;
    size_t ci = 0, pi = 0;
    while (ci < cur_er_origins.size() && pi < prev_er_origins_.size()) {
      const uint64_t cva = cur_er_origins[ci].va;
      const uint64_t pva = prev_er_origins_[pi].va;
      if (cva < pva) {
        ++ci;
        continue;
      }
      if (pva < cva) {
        ++pi;
        continue;
      }
      const float dx = cur_er_origins[ci].pos[0] - prev_er_origins_[pi].pos[0];
      const float dy = cur_er_origins[ci].pos[1] - prev_er_origins_[pi].pos[1];
      const float dz = cur_er_origins[ci].pos[2] - prev_er_origins_[pi].pos[2];
      ++ci;
      ++pi;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 0.05f * 0.05f) {
        ++stationary;
        continue;
      }
      if (d2 < 1.0f) continue;  // ignore small dynamic/animated movement (< 1 m)
      bool matched = false;
      for (size_t v = 0; v < vote_count; ++v) {
        const float ex = dx - votes[v].dx, ey = dy - votes[v].dy, ez = dz - votes[v].dz;
        if (ex * ex + ey * ey + ez * ez < 0.02f * 0.02f) {
          ++votes[v].votes;
          matched = true;
          break;
        }
      }
      if (!matched && vote_count < 16) votes[vote_count++] = {dx, dy, dz, 1u};
    }
    const DeltaVote* best = nullptr;
    for (size_t v = 0; v < vote_count; ++v) {
      if (best == nullptr || votes[v].votes > best->votes) best = &votes[v];
    }
    if (best != nullptr && best->votes >= 3u && best->votes > stationary) {
      origin_snapped = true;
      snap_delta[0] = best->dx;
      snap_delta[1] = best->dy;
      snap_delta[2] = best->dz;
      origin_accum_[0] += snap_delta[0];
      origin_accum_[1] += snap_delta[1];
      origin_accum_[2] += snap_delta[2];
      ++origin_snaps;
      for (auto& [key, bucket] : known_placements_) {
        for (KnownPlacement& kp : bucket.items) {
          kp.rec.transform[0][3] += snap_delta[0];
          kp.rec.transform[1][3] += snap_delta[1];
          kp.rec.transform[2][3] += snap_delta[2];
        }
      }
      // Drop any pre-snap draw bucket so old-origin draws cannot re-enter shifted known_placements_.
      {
        std::lock_guard dlock(draw_mutex_);
        for (auto& b : buckets_) {
          if (b.frame < frame) b.draws.clear();
        }
      }
    }
  }
  prev_er_origins_.swap(cur_er_origins);

  auto dist_sq3 = [](const float a[3], const float b[3]) {
    const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
  };
  if (scene_changed) {
    prev_cam_valid_ = false;
    pending_cam_snap_frame_ = 0;
  }
  if (camera_valid && camera != nullptr) {
    eff_cam[0] = camera[0];
    eff_cam[1] = camera[1];
    eff_cam[2] = camera[2];
    if (origin_snapped) {
      if (prev_cam_valid_) {
        // If a prior snap is still pending camera catch-up, accumulate both deltas cleanly.
        const bool had_pending = pending_cam_snap_frame_ != 0 && frame <= pending_cam_snap_frame_ + 2;
        const float total_snap[3] = {
            (had_pending ? pending_cam_snap_[0] : 0.0f) + snap_delta[0],
            (had_pending ? pending_cam_snap_[1] : 0.0f) + snap_delta[1],
            (had_pending ? pending_cam_snap_[2] : 0.0f) + snap_delta[2],
        };
        const float expected_snapped[3] = {prev_cam_[0] + snap_delta[0], prev_cam_[1] + snap_delta[1],
                                           prev_cam_[2] + snap_delta[2]};
        const float cam_if_pending[3] = {camera[0] + total_snap[0], camera[1] + total_snap[1],
                                         camera[2] + total_snap[2]};
        if (dist_sq3(cam_if_pending, expected_snapped) < dist_sq3(camera, expected_snapped)) {
          // g_camera_pos hasn't updated at TAA yet (still 1 frame behind in pre-snap space); compensate for this frame.
          eff_cam[0] = cam_if_pending[0];
          eff_cam[1] = cam_if_pending[1];
          eff_cam[2] = cam_if_pending[2];
          pending_cam_snap_[0] = total_snap[0];
          pending_cam_snap_[1] = total_snap[1];
          pending_cam_snap_[2] = total_snap[2];
          pending_cam_snap_frame_ = frame;
        } else {
          pending_cam_snap_frame_ = 0;
        }
      }
    } else if (prev_cam_valid_) {
      if (pending_cam_snap_frame_ != 0 && frame <= pending_cam_snap_frame_ + 2) {
        const float shifted_cam[3] = {camera[0] + pending_cam_snap_[0], camera[1] + pending_cam_snap_[1],
                                      camera[2] + pending_cam_snap_[2]};
        if (dist_sq3(shifted_cam, prev_cam_) < dist_sq3(camera, prev_cam_)) {
          eff_cam[0] = shifted_cam[0];
          eff_cam[1] = shifted_cam[1];
          eff_cam[2] = shifted_cam[2];
        } else {
          pending_cam_snap_frame_ = 0;  // camera caught up to the origin snap
        }
      } else {
        pending_cam_snap_frame_ = 0;
      }
      if (dist_sq3(eff_cam, prev_cam_) > kTeleportJumpDist * kTeleportJumpDist) {
        scene_changed = true;
      }
    }
    prev_cam_[0] = eff_cam[0];
    prev_cam_[1] = eff_cam[1];
    prev_cam_[2] = eff_cam[2];
    prev_cam_valid_ = true;
  }
  if (scene_changed) {
    // Draws recorded before this build may still use the old origin, including draws in this frame.
    known_placements_.clear();
    placement_count_ = 0;
    RetireChunksLocked(frame);
    std::memset(origin_accum_, 0, sizeof(origin_accum_));
    ++origin_epoch_;
    last_chunk_emitted.store(0, std::memory_order_relaxed);
    last_near_chunk_emitted.store(0, std::memory_order_relaxed);
    last_mid_chunk_emitted.store(0, std::memory_order_relaxed);
    last_far_chunk_emitted.store(0, std::memory_order_relaxed);
    prev_er_origins_.clear();
    pending_cam_snap_frame_ = 0;
    discard_draws_through_frame_.store(frame, std::memory_order_release);
    std::lock_guard dlock(draw_mutex_);
    for (auto& b : buckets_) {
      if (b.frame <= frame) b.draws.clear();
    }
  }
}

void RtPropBlas::MergeAndPrunePlacementsLocked(uint64_t frame, const float eff_cam[3], bool camera_valid) {
  // Move (swap) ready draw buckets out under draw_mutex_ in O(1) so each draw is merged once instead of twice.
  FrameBucket local_buckets[2];
  {
    std::lock_guard dlock(draw_mutex_);
    for (int i = 0; i < 2; ++i) {
      if (buckets_[i].frame != 0 && buckets_[i].frame <= frame) {
        local_buckets[i].frame = buckets_[i].frame;
        local_buckets[i].draws.swap(buckets_[i].draws);
      }
    }
  }
  // Merge draws from the most recent frame(s) in ascending frame order into the persistent placement list.
  // A placement must appear at the exact same world origin across >= kMinStaticFrames distinct frames before it is
  // treated as a genuine static prop (immediately rejects moving particles, falling leaves, petals, birds, debris).
  const int order[2] = {local_buckets[0].frame <= local_buckets[1].frame ? 0 : 1,
                        local_buckets[0].frame <= local_buckets[1].frame ? 1 : 0};
  constexpr size_t kUnsortedTailLimit = 64;
  auto tx_less = [](const KnownPlacement& a, const KnownPlacement& b) {
    return a.rec.transform[0][3] < b.rec.transform[0][3];
  };
  auto update = [&](KnownPlacement& kp, PropDrawRecord&& rec, uint64_t seen) {
    if (seen <= kp.last_seen_frame) return;
    kp.last_seen_frame = seen;
    if (kp.seen_frames < 1000u) ++kp.seen_frames;
    // A streamed replacement changes shading only. Preserve the chunk geometry, including
    // its original GeometryIndex ordering and the transform cached by RtHitScene.
    if (kp.baked_geom) kp.baked_geom->material = rec.material;
    kp.rec = std::move(rec);
  };
  for (int bi : order) {
    FrameBucket& b = local_buckets[bi];
    if (b.frame == 0 || b.frame + 2 < frame) continue;
    PropMeshKey last_key = {};
    PlacementBucket* last_bucket = nullptr;
    for (PropDrawRecord& rec : b.draws) {
      if (last_bucket == nullptr || !(rec.key == last_key)) {
        last_key = rec.key;
        last_bucket = &known_placements_[last_key];
      }
      PlacementBucket& bucket = *last_bucket;
      if (b.frame > bucket.last_seen_frame) bucket.last_seen_frame = b.frame;
      auto& vec = bucket.items;
      if (vec.size() - bucket.sorted_count >= kUnsortedTailLimit) {
        std::sort(vec.begin(), vec.end(), tx_less);
        bucket.sorted_count = vec.size();
      }
      const bool unmatched = prop_blas_internal::VisitMatching(bucket, rec.transform, [&](KnownPlacement& kp) {
        update(kp, std::move(rec), b.frame);
        return false;
      });
      if (!unmatched) continue;
      for (uint8_t tier = 0; tier < 3; ++tier) {
        const auto cell = CellForWorldPosLocked(rec.transform[0][3], rec.transform[2][3], tier);
        chunk_last_add_frame_[cell] = frame;
      }
      vec.push_back({std::move(rec), b.frame, b.frame, 1u});
      if (b.frame == frame) bucket.new_pos_frame = frame;
      ++placement_count_;
    }
  }

  const float max_d = max_dist_.load(std::memory_order_acquire);
  const bool unlimited = (max_d <= 0.0f);
  const float keep_d2 = (max_d + 25.0f) * (max_d + 25.0f);
  const float retain_d2 = kOffscreenRetainDist * kOffscreenRetainDist;
  const float in_front_max_d2 = (max_d * 0.90f) * (max_d * 0.90f);

  // Collect active poses drawn in the last 2 frames (all distances) sorted by (ib_va, tx) so true same-origin LOD
  // handoffs expire retired LODs (including baked chunk members) in O(log A) without killing sibling submeshes.
  // Skip buckets untouched in the last 2 frames in O(1) via bucket.last_seen_frame.
  auto& active_poses = scratch_active_poses_;
  active_poses.clear();
  if (camera_valid) {
    for (const auto& [key, bucket] : known_placements_) {
      if (bucket.last_seen_frame + 1 < frame) continue;
      for (const KnownPlacement& kp : bucket.items) {
        if (kp.last_seen_frame + 1 < frame) continue;
        ActivePoseScratch ap;
        ap.ib_va = key.ib_va;
        ap.first_seen_frame = kp.first_seen_frame;
        std::memcpy(ap.transform, kp.rec.transform, sizeof(ap.transform));
        active_poses.push_back(ap);
      }
    }
    std::sort(active_poses.begin(), active_poses.end(),
              [](const ActivePoseScratch& a, const ActivePoseScratch& b) {
                if (a.ib_va != b.ib_va) return a.ib_va < b.ib_va;
                return a.transform[0][3] < b.transform[0][3];
              });
  }

  // Prune stale placements and collect active terrain-blend poses, per-bucket unbaked/material flags, and visible
  // near/mid baked members in ONE fused in-place compaction pass per bucket.
  const bool keep_offscreen = keep_offscreen_.load(std::memory_order_acquire);
  const auto dynamic = dyn_ib_.load(std::memory_order_acquire);
  constexpr float kFwdDot2Thresh = 0.95f * 0.95f;
  size_t live_count = 0;
  auto& new_pos = scratch_new_pos_;
  auto& superseded_cells = scratch_superseded_cells_;
  auto& terrain_poses = scratch_terrain_poses_;
  auto& visible_near_mid_baked = scratch_visible_near_mid_baked_;
  superseded_cells.clear();
  terrain_poses.clear();
  visible_near_mid_baked.clear();
  auto mark_superseded = [&](const KnownPlacement& kp) {
    if (kp.baked_geom) superseded_cells.insert(kp.baked_cell);
  };
  for (auto mit = known_placements_.begin(); mit != known_placements_.end();) {
    if (dynamic->contains(mit->first.ib_va, mit->first.ib_va + 1)) {
      for (const KnownPlacement& kp : mit->second.items) mark_superseded(kp);
      mit = known_placements_.erase(mit);
      continue;
    }
    PlacementBucket& bucket = mit->second;
    auto& vec = bucket.items;
    const size_t old_size = vec.size();
    new_pos.clear();
    if (bucket.new_pos_frame == frame) {
      for (const KnownPlacement& kp : vec) {
        if (kp.seen_frames == 1u && kp.last_seen_frame == frame) {
          new_pos.push_back({kp.rec.transform[0][3], kp.rec.transform[1][3], kp.rec.transform[2][3]});
        }
      }
    }
    bool ap_resolved = false;
    auto ap_begin = active_poses.end();
    auto ap_end = active_poses.end();
    auto ensure_ap = [&]() {
      if (ap_resolved) return;
      ap_resolved = true;
      if (active_poses.empty()) return;
      ap_begin = std::lower_bound(active_poses.begin(), active_poses.end(), mit->first.ib_va,
                                  [](const ActivePoseScratch& a, uint64_t ib) { return a.ib_va < ib; });
      if (ap_begin != active_poses.end() && ap_begin->ib_va == mit->first.ib_va) {
        ap_end = std::upper_bound(ap_begin, active_poses.end(), mit->first.ib_va,
                                  [](uint64_t ib, const ActivePoseScratch& a) { return ib < a.ib_va; });
      } else {
        ap_begin = active_poses.end();
      }
    };

    auto should_erase = [&](const KnownPlacement& kp) -> bool {
      const bool stale2 = frame > kp.last_seen_frame + 2;
      if (kp.seen_frames < kMinStaticFrames && stale2) return true;
      if (kp.er_covered && !kp.native_material && stale2) return true;
      if (!new_pos.empty() && kp.last_seen_frame < frame && kp.last_seen_frame + 2 >= frame) {
        for (const auto& np : new_pos) {
          const float mx = np[0] - kp.rec.transform[0][3];
          const float my = np[1] - kp.rec.transform[1][3];
          const float mz = np[2] - kp.rec.transform[2][3];
          const float m2 = mx * mx + my * my + mz * mz;
          if (m2 >= (0.02f * 0.02f) && m2 <= (2.0f * 2.0f)) return true;
        }
      }
      if (!keep_offscreen || !camera_valid) return stale2;
      const float dx = kp.rec.transform[0][3] - eff_cam[0];
      const float dy = kp.rec.transform[1][3] - eff_cam[1];
      const float dz = kp.rec.transform[2][3] - eff_cam[2];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (!unlimited && d2 > keep_d2) return true;
      // Same-origin LOD handoff (all distances): if a newer submesh of the same FLVER IB is now drawing at the exact
      // same transform (first_seen >= old last_seen), retire the superseded LOD and invalidate its baked chunk cell.
      if (stale2 && !active_poses.empty()) {
        ensure_ap();
        if (ap_begin != ap_end) {
          const float px = kp.rec.transform[0][3];
          auto ait = std::lower_bound(ap_begin, ap_end, px - 0.02f,
                                      [](const ActivePoseScratch& a, float x) { return a.transform[0][3] < x; });
          for (; ait != ap_end && ait->transform[0][3] <= px + 0.02f; ++ait) {
            if (ait->first_seen_frame >= kp.last_seen_frame && SameTransform(ait->transform, kp.rec.transform)) {
              return true;
            }
          }
        }
      }
      if (kp.baked_geom && kp.baked_cell.tier == 2) return false;
      if (!kp.baked_geom && d2 > retain_d2 && kp.rec.key.index_count < kFarOffscreenMinIndices &&
          frame > kp.last_seen_frame + 3) {
        return true;
      }
      const uint64_t in_front_expire = (d2 <= retain_d2) ? kInFrontExpireFrames : kFarInFrontExpireFrames;
      if (frame > kp.last_seen_frame + in_front_expire && d2 > 0.25f && (unlimited || d2 < in_front_max_d2)) {
        return (d2 <= 30.0f * 30.0f && view_.NearCenter(dx, dy, dz)) ||
               view_.Facing(dx, dy, dz, d2, kFwdDot2Thresh);
      }
      return false;
    };

    size_t write = 0;
    size_t unbaked = 0;
    for (size_t read = 0; read < old_size; ++read) {
      if (should_erase(vec[read])) {
        mark_superseded(vec[read]);
        continue;
      }
      if (write != read) vec[write] = std::move(vec[read]);
      KnownPlacement& kp = vec[write++];
      if (!kp.baked_geom) {
        ++unbaked;
      } else if (kp.baked_cell.tier != 2 && kp.last_seen_frame + 1 >= frame) {
        visible_near_mid_baked.push_back(&kp);
      }
      if (kp.rec.is_terrain_blend && kp.last_seen_frame + 1 >= frame) {
        TerrainPoseScratch tp;
        tp.tx = kp.rec.transform[0][3];
        tp.ib_va = mit->first.ib_va;
        std::memcpy(tp.transform, kp.rec.transform, sizeof(tp.transform));
        terrain_poses.push_back(tp);
      }
    }
    if (write == 0) {
      mit = known_placements_.erase(mit);
    } else {
      if (write != old_size) {
        vec.resize(write);
        bucket.sorted_count = (bucket.sorted_count == old_size) ? write : 0;
      }
      bucket.unbaked_count = unbaked;
      live_count += write;
      ++mit;
    }
  }
  if (!terrain_poses.empty()) {
    std::sort(terrain_poses.begin(), terrain_poses.end(),
              [](const TerrainPoseScratch& a, const TerrainPoseScratch& b) { return a.tx < b.tx; });
  }
  placement_count_ = live_count;

  // Enforce global kMaxPlacements cap in O(K) by trimming the oldest unseen entries if exceeded.
  if (placement_count_ > kMaxPlacements) {
    visible_near_mid_baked.clear();
    std::vector<uint64_t> ages;
    ages.reserve(placement_count_);
    for (const auto& [key, bucket] : known_placements_) {
      for (const KnownPlacement& kp : bucket.items) ages.push_back(kp.last_seen_frame);
    }
    const size_t drop = placement_count_ - kMaxPlacements;
    std::nth_element(ages.begin(), ages.begin() + drop, ages.end());
    const uint64_t cutoff = ages[drop];
    // Retire all strictly older placements before spending the remaining budget on ties.
    size_t ties = drop - static_cast<size_t>(std::count_if(ages.begin(), ages.end(),
                                                          [cutoff](uint64_t t) { return t < cutoff; }));
    size_t new_count = 0;
    for (auto mit = known_placements_.begin(); mit != known_placements_.end();) {
      auto& vec = mit->second.items;
      const size_t before_sz = vec.size();
      std::erase_if(vec, [&](const KnownPlacement& kp) {
        if (kp.last_seen_frame > cutoff || (kp.last_seen_frame == cutoff && !ties)) return false;
        if (kp.last_seen_frame == cutoff) --ties;
        mark_superseded(kp);
        return true;
      });
      if (vec.empty()) {
        mit = known_placements_.erase(mit);
      } else {
        if (vec.size() != before_sz) {
          mit->second.sorted_count = (mit->second.sorted_count == before_sz) ? vec.size() : 0;
        }
        size_t unbaked = 0;
        for (KnownPlacement& kp : vec) {
          if (!kp.baked_geom) {
            ++unbaked;
          } else if (kp.baked_cell.tier != 2 && kp.last_seen_frame + 1 >= frame) {
            visible_near_mid_baked.push_back(&kp);
          }
        }
        mit->second.unbaked_count = unbaked;
        new_count += vec.size();
        ++mit;
      }
    }
    placement_count_ = new_count;
  }
  RetireChunksLocked(frame, &superseded_cells);
}

}  // namespace erdlss
