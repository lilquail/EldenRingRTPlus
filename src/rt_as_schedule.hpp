// Ray tracing animation dispatch and BLAS refit distance scheduler (ER's own RT pipeline).
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <span>
#include <shared_mutex>
#include <unordered_map>

#include "rt_settings.hpp"

namespace erdlss {

class RtAsSchedule {
 public:
  // Per-command-list refit group tracking (the animation dispatches before a BLAS refit belong to it).
  struct GroupState {
    uint32_t group = 0;
    bool keep = false;
    bool animated = false;
    bool anim_skipped = false;
  };

  void Reset();

  uint32_t RefitInterval(const RtSettings& cfg, uint64_t blas_address);
  uint32_t PredictedInterval(uint64_t signature, uint32_t group);
  static bool SkipThisFrame(uint32_t interval, uint32_t group, uint64_t frame);

  static bool Throttling(const RtSettings& cfg) {
    return cfg.refit_every.load(std::memory_order_relaxed) > 1u || cfg.dist_near.load(std::memory_order_relaxed) > 0;
  }
  void UpdateBlasDistances(std::span<const D3D12_RAYTRACING_INSTANCE_DESC> instances, const RtSettings& cfg,
                           const float camera[3]);

  // Handles "..._Animation" compute dispatches inside OnDispatch. Returns true if the dispatch should be skipped.
  bool HandleAnimationDispatch(bool is_skin, uint64_t list_signature, uint64_t frame, const RtSettings& cfg,
                               GroupState& gs);
  bool SkipBlas(uint64_t dest, bool update, uint64_t list_signature, uint64_t frame, const RtSettings& cfg,
                GroupState& group);

  std::atomic<uint64_t> anim_dispatches{0};
  std::atomic<uint64_t> refits{0};
  std::atomic<uint64_t> skipped{0};
  std::atomic<uint64_t> tlas_builds{0};
  std::atomic<uint64_t> mismatches{0};
  std::atomic<uint64_t> dist_hits{0};
  std::atomic<uint64_t> dist_misses{0};
  std::atomic<uint32_t> buckets[3]{};
  std::atomic<uint32_t> last_tlas_instances{0};
  std::atomic<uint32_t> last_tlas_unique_blas{0};
  std::atomic<uint64_t> instance_reads{0};
  std::atomic<uint64_t> instance_fails{0};

 private:
  static uint64_t GroupKey(uint64_t signature, uint32_t group) {
    return (signature * 0x9E3779B97F4A7C15ull) ^ group;
  }

  std::shared_mutex blas_mutex_;
  std::unordered_map<uint64_t, float> blas_distance_;     // bottom-level GPU address -> nearest instance distance
  std::unordered_map<uint64_t, uint32_t> group_interval_;  // (list kind, refit group) -> last interval
};

}  // namespace erdlss
