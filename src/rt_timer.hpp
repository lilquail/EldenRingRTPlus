// Always-available low-overhead GPU timestamp profiler for RT & add-on stages (toggled via overlay or remote "rttime").
// Zero GPU/CPU cost when disabled; uses a 5-slot ring buffer with per-slot fence retirement so Present never stalls.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace erdlss {

struct DeferredReleaseList;

enum class RtStageCategory : uint8_t {
  kAsGeom = 0,   // Acceleration structures & RT geometry
  kRays = 1,     // Native ER / RayGen shadow & AO rays
  kScene = 2, // Native scene capture
  kAddon = 3,    // DLSS / RR, Guides, Motion Vectors, Water SSR, Stretch
  kCount = 4,
};

enum class RtStage : uint32_t {
  // Acceleration Structures & Geometry
  kAnim,
  kBlas,
  kTlas,
  // Native ER & RayGen Rays + Physical Direct Sun & Local Lights
  kAoRaygen,
  kSunRaygen,
  kRtSun,
  kRtLocal,
  kDenoise,
  kExtra,
  // Scene capture & RT Reflections
  kPropBlas,
  kCustomTlas,
  kRtEnvMap,
  kRtHitScene,
  kRtIndirectCap,
  kRtSurfCache,
  kRtAo,
  kRtRefl,
  kRtReflShade,
  // DLSS, Upscaling & Add-on Passes
  kDlss,
  kRrGuides,
  kAoUpscale,
  kMotionVecs,
  kWaterSsr,
  kPostStretch,
  kCount,
};

class RtTimer {
 public:
  static constexpr uint32_t kStageCount = static_cast<uint32_t>(RtStage::kCount);
  static constexpr uint32_t kCategoryCount = static_cast<uint32_t>(RtStageCategory::kCount);
  static constexpr uint32_t kHistoryLen = 120;

  struct SpanToken {
    uint32_t slot = UINT32_MAX;
    uint32_t start_query = UINT32_MAX;
    bool valid() const { return slot != UINT32_MAX && start_query != UINT32_MAX; }
  };

  struct Timings {
    std::array<double, kStageCount> stage_ms{};       // rolling EMA (ms)
    std::array<double, kStageCount> stage_last_ms{};  // latest completed frame (ms)
    std::array<double, kStageCount> stage_p95_ms{};   // 95th percentile over recent kHistoryLen frames (ms)
    std::array<double, kStageCount> stage_max_ms{};   // peak over recent kHistoryLen frames (ms)
    std::array<float, kStageCount> stage_calls{};     // rolling EMA span count / frame
    std::array<double, kCategoryCount> category_ms{}; // rolling EMA per category (union within category)

    double total_ms = 0.0;           // sum of stage_ms (backward-compatible)
    double measured_union_ms = 0.0;  // GPU timeline union across all measured spans (no overlap double-count)
    double frame_gpu_ms = 0.0;       // Present-to-Present GPU frame time (rolling EMA)
    double frame_gpu_last_ms = 0.0;  // latest Present-to-Present GPU frame time
    double frame_gpu_p95_ms = 0.0;   // 95th percentile GPU frame time
    double frame_gpu_max_ms = 0.0;   // peak GPU frame time over recent kHistoryLen frames
    double other_gpu_ms = 0.0;       // max(0, frame_gpu_ms - measured_union_ms) (Game Raster / Fog / Post / UI)

    std::array<float, kHistoryLen> frame_history_ms{};  // chronological GPU frame-time sparkline
    uint32_t history_count = 0;
    uint32_t samples = 0;  // completed frames folded into the rolling stats
    uint32_t last_dropped = 0;
  };

  bool Init(ID3D12Device* device);
  void Shutdown();
  bool Ready() const { return ready_.load(std::memory_order_acquire); }

  void SetEnabled(bool enabled);
  bool Enabled() const { return enabled_.load(std::memory_order_acquire); }
  void ResetStats();

  // Floating HUD visibility (drawn on ImGui background draw list even when ReShade menu is closed).
  void SetHudEnabled(bool enabled) { hud_enabled_.store(enabled, std::memory_order_release); }
  bool HudEnabled() const { return hud_enabled_.load(std::memory_order_acquire); }

  // Brackets a GPU command on a direct/compute command list. No-op when disabled.
  SpanToken BeginSpan(ID3D12GraphicsCommandList* cmd);
  void EndSpan(ID3D12GraphicsCommandList* cmd, SpanToken token, RtStage stage);

  // Called once per frame on the direct queue (Present). Records a GPU frame marker, resolves the previous frame's
  // queries asynchronously (no wait_idle), and reads back any completed ring slot into rolling stats.
  void OnFrameEnd(ID3D12CommandQueue* queue);

  Timings GetTimings() const;
  std::string Status() const;
  std::string FormatReport(double cpu_frame_ms = 0.0) const;

  static const char* StageLabel(RtStage stage);
  static RtStageCategory StageCategory(RtStage stage);
  static const char* CategoryLabel(RtStageCategory cat);

 private:
  static constexpr uint32_t kSlots = 5;
  static constexpr uint32_t kQueriesPerSlot = 4096;
  static constexpr uint32_t kFrameMarkerSlotOffset = kQueriesPerSlot - 1;  // reserved per-slot Present timestamp
  static constexpr uint32_t kMaxSpanQueries = kQueriesPerSlot - 1;
  static constexpr uint32_t kTotalQueries = kSlots * kQueriesPerSlot;

  struct SpanRecord {
    uint16_t start_q = 0;
    uint16_t end_q = 0;
    uint8_t stage = 0;
  };

  struct Slot {
    enum class State : uint8_t { kFree, kRecording, kWaitingResolve, kResolved };
    State state = State::kFree;
    uint32_t used = 0;
    uint32_t dropped = 0;
    bool has_frame_marker = false;
    bool discard_sample = false;
    uint64_t fence_value = 0;
    std::vector<SpanRecord> spans;
  };

  void ShutdownLocked(DeferredReleaseList* to_release);
  void ResetStatsLocked();
  void ConsumeCompletedSlotLocked(uint32_t idx, double ms_per_tick);

  std::atomic<bool> ready_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> hud_enabled_{false};

  ID3D12Device* device_ = nullptr;
  ID3D12QueryHeap* heap_ = nullptr;
  ID3D12Resource* readback_ = nullptr;
  ID3D12Fence* fence_ = nullptr;
  uint64_t next_fence_ = 0;
  std::array<ID3D12CommandAllocator*, kSlots> resolve_allocs_{};
  ID3D12GraphicsCommandList* resolve_list_ = nullptr;

  mutable std::mutex mutex_;
  std::array<Slot, kSlots> slots_{};
  uint32_t active_slot_ = 0;
  uint64_t prev_frame_marker_tick_ = 0;

  // Rolling kHistoryLen circular buffers for P95 / Peak & sparkline.
  std::array<std::array<float, kHistoryLen>, kStageCount> stage_hist_{};
  std::array<float, kHistoryLen> frame_hist_{};
  uint32_t hist_write_ = 0;
  uint32_t hist_count_ = 0;
  uint32_t frame_hist_write_ = 0;
  uint32_t frame_hist_count_ = 0;

  Timings timings_{};
};

// Zero-overhead RAII wrapper for bracketing any GPU work on a D3D12 command list.
class ScopedRtSpan {
 public:
  ScopedRtSpan(RtTimer* timer, ID3D12GraphicsCommandList* cmd, RtStage stage)
      : timer_(timer), cmd_(cmd), stage_(stage) {
    if (timer_ != nullptr && cmd_ != nullptr) token_ = timer_->BeginSpan(cmd_);
  }
  ~ScopedRtSpan() { End(); }

  ScopedRtSpan(const ScopedRtSpan&) = delete;
  ScopedRtSpan& operator=(const ScopedRtSpan&) = delete;

  void End() {
    if (token_.valid() && timer_ != nullptr && cmd_ != nullptr) {
      timer_->EndSpan(cmd_, token_, stage_);
      token_ = {};
    }
  }

 private:
  RtTimer* timer_ = nullptr;
  ID3D12GraphicsCommandList* cmd_ = nullptr;
  RtStage stage_ = RtStage::kCount;
  RtTimer::SpanToken token_{};
};

}  // namespace erdlss
