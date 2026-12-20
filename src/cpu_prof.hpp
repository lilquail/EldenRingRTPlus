// Low-overhead, thread-local buffered CPU profiler for diagnosing add-on CPU hotspots and traversal hitches across
// parallel worker threads. Zero cost when disabled (single relaxed atomic load); uses RDTSC calibrated against QPC
// per frame with thread-local batching so worker threads never contend on shared atomic cache lines.
// SPDX-License-Identifier: MIT

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <intrin.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>

namespace erdlss {

enum class CpuBucket : uint32_t {
  // Top-level ReShade / hook callbacks (mutually non-nested except where noted)
  kDrawIndexed,
  kPropCap,      // sub-phase of kDrawIndexed: CapturePropForBlas total
  kWindSkin,     // sub-phase of kDrawIndexed: StreamWind/StreamSkin/ReplaceWind/PortWind
  kBindPipeline,
  kDescriptors,  // Native ID3D12Device descriptor vtable hooks (CopyDescriptors* + Create*View)
  kDispatch,
  kBuildAs,
  kBlasHook,    // RtBlasBatch native vtable hooks (Barrier/BuildAS/Dispatch/Close)
  kExecCl,      // OnExecuteCommandList + BlasHookedExecuteCommandLists
  kBarrier,     // Native CmdStateTracker ResourceBarrier watch callback
  kPresent,     // OnPresent
  // Sub-phases inside CapturePropForBlas (sum to ~kPropCap)
  kCapLookup,   // material/state/depth/dynIB + descriptors->Find/Buffer
  kCapMap,      // map_buffer_region + unmap_buffer_region (b10/b4/b5)
  kCapRead,     // upload-heap reads, matrix validation, camera lock
  kCapRecord,   // RtPropBlas::RecordDraws
  // Sub-phases inside Descriptors
  kDescCopy,
  kDescUpdate,
  // Sub-phases inside BlasHook (excluding driver calls)
  kBlasBar,
  kBlasBld,
  kBlasDsp,
  kBlasCls,
  // Sub-phase inside Wind/Skin (D3D12 draw/bind recording; prep = kWindSkin - kWindRec)
  kWindRec,
  // Traversal & frame-pacing buckets
  kResInit,       // Top-level: OnInitResource
  kResDestroy,    // Top-level: OnDestroyResource
  kInitPipeline,  // Top-level: OnInitPipeline (+ RememberWindPipeline)
  kDispatchRays,  // Top-level: OnDispatchRays
  kHitGeomTable,  // Sub-phase of kBuildAs: RtHitScene::BuildFrameGeometryTable
  kHitAlphaTable, // Sub-phase of kDispatchRays: RtHitScene::BuildAndUploadAlphaTable
  kPropBlasSync,  // Sub-phase of kBuildAs: RtPropBlas::PrepareAndEmit
  kCount,
};

class CpuProfiler {
 public:
  static constexpr size_t kBucketCount = static_cast<size_t>(CpuBucket::kCount);
  static constexpr size_t kMaxThreadSlots = 32;
  static constexpr uint32_t kHistoryLen = 120;

  struct Snapshot {
    std::array<double, kBucketCount> ms{};          // rolling EMA (ms)
    std::array<double, kBucketCount> p95_ms{};      // 95th percentile over last 120 frames (ms)
    std::array<double, kBucketCount> max_ms{};      // peak over last 120 frames (ms)
    std::array<double, kBucketCount> calls{};       // rolling EMA calls/frame
    std::array<double, kBucketCount> max_calls{};   // peak calls in a single frame (since reset)

    double wall_ms = 0.0;
    double wall_last_ms = 0.0;
    double wall_p95_ms = 0.0;
    double wall_max_ms = 0.0;

    double addon_total_ms = 0.0;
    double addon_max_ms = 0.0;
    double max_thread_ms = 0.0;
    double max_thread_p95_ms = 0.0;
    double max_thread_max_ms = 0.0;
    double active_threads = 0.0;

    // Worst single frame captured since last ResetStats() (for catching traversal hitches!).
    double worst_wall_ms = 0.0;
    double worst_addon_ms = 0.0;
    double worst_max_thr_ms = 0.0;
    std::array<double, kBucketCount> worst_ms{};
    std::array<uint32_t, kBucketCount> worst_calls{};
    uint32_t hitches_25ms = 0;
    uint32_t hitches_33ms = 0;

    std::array<float, kHistoryLen> wall_history_ms{};
    uint32_t history_count = 0;
    uint32_t samples = 0;
  };

  static bool IsTopLevel(CpuBucket b) {
    switch (b) {
      case CpuBucket::kDrawIndexed:
      case CpuBucket::kBindPipeline:
      case CpuBucket::kDescriptors:
      case CpuBucket::kDispatch:
      case CpuBucket::kBuildAs:
      case CpuBucket::kBlasHook:
      case CpuBucket::kExecCl:
      case CpuBucket::kBarrier:
      case CpuBucket::kPresent:
      case CpuBucket::kResInit:
      case CpuBucket::kResDestroy:
      case CpuBucket::kInitPipeline:
      case CpuBucket::kDispatchRays:
        return true;
      default:
        return false;
    }
  }

  static const char* BucketLabel(CpuBucket b) {
    switch (b) {
      case CpuBucket::kDrawIndexed: return "OnDrawIndexed";
      case CpuBucket::kPropCap: return "  PropCap (total)";
      case CpuBucket::kWindSkin: return "  Wind/Skin Draw";
      case CpuBucket::kBindPipeline: return "OnBindPipeline";
      case CpuBucket::kDescriptors: return "Descriptors Hook";
      case CpuBucket::kDispatch: return "OnDispatch";
      case CpuBucket::kBuildAs: return "OnBuildAS";
      case CpuBucket::kBlasHook: return "BlasBatch Hook";
      case CpuBucket::kExecCl: return "OnExecuteCmdList";
      case CpuBucket::kBarrier: return "ResourceBarriers";
      case CpuBucket::kPresent: return "OnPresent";
      case CpuBucket::kCapLookup: return "    PropCap Lookup";
      case CpuBucket::kCapMap: return "    PropCap Map";
      case CpuBucket::kCapRead: return "    PropCap Read";
      case CpuBucket::kCapRecord: return "    PropCap Record";
      case CpuBucket::kDescCopy: return "  Desc Copy (1/32x)";
      case CpuBucket::kDescUpdate: return "  Desc Update (1/32x)";
      case CpuBucket::kBlasBar: return "  BlasHook Barrier";
      case CpuBucket::kBlasBld: return "  BlasHook BuildAS";
      case CpuBucket::kBlasDsp: return "  BlasHook Dispatch";
      case CpuBucket::kBlasCls: return "  BlasHook Close";
      case CpuBucket::kWindRec: return "    Wind/Skin Record";
      case CpuBucket::kResInit: return "OnInitResource";
      case CpuBucket::kResDestroy: return "OnDestroyResource";
      case CpuBucket::kInitPipeline: return "OnInitPipeline";
      case CpuBucket::kDispatchRays: return "OnDispatchRays";
      case CpuBucket::kHitGeomTable: return "  HitScene GeomTable";
      case CpuBucket::kHitAlphaTable: return "  HitScene AlphaSBT";
      case CpuBucket::kPropBlasSync: return "  PropBlas Prepare";
      default: return "Other";
    }
  }

  void SetEnabled(bool enabled) {
    const bool prev = enabled_.exchange(enabled, std::memory_order_acq_rel);
    if (prev == enabled) return;
    ResetStats();
  }

  void ResetStats() {
    generation_.fetch_add(1, std::memory_order_acq_rel);
    for (size_t i = 0; i < kBucketCount; ++i) {
      ticks_[i].store(0, std::memory_order_relaxed);
      calls_[i].store(0, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < kMaxThreadSlots; ++i) {
      thread_top_ticks_[i].store(0, std::memory_order_relaxed);
    }
    std::lock_guard lock(snap_mutex_);
    snap_ = {};
    last_qpc_ = 0;
    last_tsc_ = 0;
    for (auto& h : bucket_hist_) h.fill(0.0f);
    wall_hist_.fill(0.0f);
    max_thr_hist_.fill(0.0f);
    hist_write_ = 0;
    hist_count_ = 0;
  }

  bool Enabled() const { return enabled_.load(std::memory_order_relaxed); }

  void SetHudEnabled(bool enabled) { hud_enabled_.store(enabled, std::memory_order_release); }
  bool HudEnabled() const { return hud_enabled_.load(std::memory_order_acquire); }

  static uint64_t NowTsc() { return __rdtsc(); }

  void Record(CpuBucket bucket, uint64_t delta_tsc, uint32_t call_inc = 1) {
    if (!Enabled()) return;
    TlsState& tls = GetTls();
    const size_t idx = static_cast<size_t>(bucket);
    tls.ticks[idx] += delta_tsc;
    tls.calls[idx] += call_inc;
    if (IsTopLevel(bucket)) tls.top_ticks += delta_tsc;
    if (++tls.pending >= 512u) FlushTls(tls);
  }

  void RecordPair(CpuBucket top, CpuBucket sub, uint64_t delta_tsc, uint32_t call_inc = 1) {
    if (!Enabled()) return;
    TlsState& tls = GetTls();
    const size_t t_idx = static_cast<size_t>(top);
    const size_t s_idx = static_cast<size_t>(sub);
    tls.ticks[t_idx] += delta_tsc;
    tls.calls[t_idx] += call_inc;
    tls.ticks[s_idx] += delta_tsc;
    tls.calls[s_idx] += call_inc;
    if (IsTopLevel(top)) tls.top_ticks += delta_tsc;
    if (++tls.pending >= 512u) FlushTls(tls);
  }

  void FlushCurrentThread() {
    TlsState& tls = GetTls();
    if (tls.pending != 0) FlushTls(tls);
  }

  // Called once per frame at OnPresent. Calibrates RDTSC against QPC over the frame interval and updates rolling stats.
  void OnFrameEnd() {
    if (!Enabled()) return;
    FlushCurrentThread();

    LARGE_INTEGER qpc_now_li = {};
    QueryPerformanceCounter(&qpc_now_li);
    const uint64_t qpc_now = static_cast<uint64_t>(qpc_now_li.QuadPart);
    const uint64_t tsc_now = NowTsc();

    std::array<uint64_t, kBucketCount> raw_ticks{};
    std::array<uint64_t, kBucketCount> raw_calls{};
    for (size_t i = 0; i < kBucketCount; ++i) {
      raw_ticks[i] = ticks_[i].exchange(0, std::memory_order_relaxed);
      raw_calls[i] = calls_[i].exchange(0, std::memory_order_relaxed);
    }
    uint64_t max_thr_ticks = 0;
    uint32_t active_thr = 0;
    for (size_t i = 0; i < kMaxThreadSlots; ++i) {
      const uint64_t t = thread_top_ticks_[i].exchange(0, std::memory_order_relaxed);
      if (t != 0) {
        ++active_thr;
        if (t > max_thr_ticks) max_thr_ticks = t;
      }
    }

    std::lock_guard lock(snap_mutex_);
    if (last_qpc_ == 0 || qpc_now <= last_qpc_ || tsc_now <= last_tsc_) {
      last_qpc_ = qpc_now;
      last_tsc_ = tsc_now;
      return;
    }

    static const double kQpcToMs = []() {
      LARGE_INTEGER f = {};
      QueryPerformanceFrequency(&f);
      return f.QuadPart > 0 ? 1000.0 / static_cast<double>(f.QuadPart) : 0.0;
    }();
    const double wall_ms = static_cast<double>(qpc_now - last_qpc_) * kQpcToMs;
    const double tsc_delta = static_cast<double>(tsc_now - last_tsc_);
    last_qpc_ = qpc_now;
    last_tsc_ = tsc_now;
    if (wall_ms <= 0.0 || wall_ms > 5000.0 || tsc_delta <= 0.0) return;

    const double ms_per_tsc = wall_ms / tsc_delta;
    std::array<double, kBucketCount> frame_ms{};
    double frame_total = 0.0;
    for (size_t i = 0; i < kBucketCount; ++i) {
      frame_ms[i] = static_cast<double>(raw_ticks[i]) * ms_per_tsc;
      if (IsTopLevel(static_cast<CpuBucket>(i))) frame_total += frame_ms[i];
      bucket_hist_[i][hist_write_] = static_cast<float>(frame_ms[i]);
    }
    const double max_thr_ms = static_cast<double>(max_thr_ticks) * ms_per_tsc;
    wall_hist_[hist_write_] = static_cast<float>(wall_ms);
    max_thr_hist_[hist_write_] = static_cast<float>(max_thr_ms);
    hist_write_ = (hist_write_ + 1u) % kHistoryLen;
    if (hist_count_ < kHistoryLen) ++hist_count_;

    const uint32_t n = snap_.samples + 1u;
    const double alpha = n < 12u ? (1.0 / static_cast<double>(n)) : 0.08;
    auto ema = [&](double& cur, double val) { cur = snap_.samples == 0 ? val : (cur * (1.0 - alpha) + val * alpha); };

    ema(snap_.wall_ms, wall_ms);
    snap_.wall_last_ms = wall_ms;
    ComputeP95AndMax(wall_hist_.data(), hist_count_, &snap_.wall_p95_ms, &snap_.wall_max_ms);

    for (size_t i = 0; i < kBucketCount; ++i) {
      ema(snap_.ms[i], frame_ms[i]);
      ema(snap_.calls[i], static_cast<double>(raw_calls[i]));
      if (static_cast<double>(raw_calls[i]) > snap_.max_calls[i]) {
        snap_.max_calls[i] = static_cast<double>(raw_calls[i]);
      }
      ComputeP95AndMax(bucket_hist_[i].data(), hist_count_, &snap_.p95_ms[i], &snap_.max_ms[i]);
    }
    ema(snap_.addon_total_ms, frame_total);
    if (frame_total > snap_.addon_max_ms) snap_.addon_max_ms = frame_total;
    ema(snap_.max_thread_ms, max_thr_ms);
    ComputeP95AndMax(max_thr_hist_.data(), hist_count_, &snap_.max_thread_p95_ms, &snap_.max_thread_max_ms);
    ema(snap_.active_threads, static_cast<double>(active_thr));

    if (wall_ms > 25.0) ++snap_.hitches_25ms;
    if (wall_ms > 33.3) ++snap_.hitches_33ms;
    // Capture the single worst hitch frame (ignore first 10 warm-up frames right after enabling).
    if (n > 10u && wall_ms > snap_.worst_wall_ms && wall_ms < 2000.0) {
      snap_.worst_wall_ms = wall_ms;
      snap_.worst_addon_ms = frame_total;
      snap_.worst_max_thr_ms = max_thr_ms;
      snap_.worst_ms = frame_ms;
      for (size_t i = 0; i < kBucketCount; ++i) snap_.worst_calls[i] = static_cast<uint32_t>(raw_calls[i]);
    }

    snap_.history_count = hist_count_;
    const uint32_t oldest = (hist_count_ < kHistoryLen) ? 0u : hist_write_;
    for (uint32_t i = 0; i < hist_count_; ++i) {
      snap_.wall_history_ms[i] = wall_hist_[(oldest + i) % kHistoryLen];
    }
    snap_.samples = n;
  }

  Snapshot GetSnapshot() const {
    std::lock_guard lock(snap_mutex_);
    return snap_;
  }

  std::string Status() const {
    if (!Enabled()) return "off";
    const Snapshot s = GetSnapshot();
    if (s.samples == 0) return "on (measuring...)";
    auto m = [&](CpuBucket b) { return s.ms[static_cast<size_t>(b)]; };
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "wall %.2fms (p95 %.2f, pk %.2f, hitches>25ms %u) | addon sum %.2fms / max-thr %.2fms (pk %.2f) | "
                  "Draw %.2f (Cap %.2f Wind %.2f) Desc %.2f BuildAS %.2f (Prop %.2f HitG %.2f) DispRays %.2f (HitA %.2f) "
                  "BlasHook %.2f ResInit %.2f ResDel %.2f InitPSO %.2f ExecCL %.2f Pres %.2f",
                  s.wall_ms, s.wall_p95_ms, s.wall_max_ms, s.hitches_25ms, s.addon_total_ms, s.max_thread_ms,
                  s.max_thread_max_ms, m(CpuBucket::kDrawIndexed), m(CpuBucket::kPropCap), m(CpuBucket::kWindSkin),
                  m(CpuBucket::kDescriptors), m(CpuBucket::kBuildAs), m(CpuBucket::kPropBlasSync),
                  m(CpuBucket::kHitGeomTable), m(CpuBucket::kDispatchRays), m(CpuBucket::kHitAlphaTable),
                  m(CpuBucket::kBlasHook), m(CpuBucket::kResInit), m(CpuBucket::kResDestroy),
                  m(CpuBucket::kInitPipeline), m(CpuBucket::kExecCl), m(CpuBucket::kPresent));
    return buf;
  }

  std::string FormatReport() const {
    const Snapshot s = GetSnapshot();
    std::ostringstream out;
    char line[512];
    const double fps = s.wall_ms > 0.05 ? (1000.0 / s.wall_ms) : 0.0;
    std::snprintf(line, sizeof(line),
                  "=== EldenRingDLSS CPU Profiler Snapshot (%u frames) ===\n"
                  "Wall Frame:      %6.2f ms (%.1f fps)  |  P95: %6.2f ms  |  Peak(120f): %6.2f ms\n"
                  "Add-on Max-Thr:  %6.2f ms             |  P95: %6.2f ms  |  Peak(120f): %6.2f ms\n"
                  "Add-on All-Thr:  %6.2f ms (%.1f thr)   |  Hitches >25ms: %u  |  >33.3ms: %u\n\n",
                  s.samples, s.wall_ms, fps, s.wall_p95_ms, s.wall_max_ms, s.max_thread_ms, s.max_thread_p95_ms,
                  s.max_thread_max_ms, s.addon_total_ms, s.active_threads, s.hitches_25ms, s.hitches_33ms);
    out << line;

    std::array<size_t, kBucketCount> order{};
    for (size_t i = 0; i < kBucketCount; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s.ms[a] > s.ms[b]; });

    out << "Per-Hook Breakdown (sorted by Avg ms; indented rows are sub-phases):\n"
        << "  Hook / Phase                Calls (Pk)    Avg ms    P95 ms   Peak ms\n"
        << "  ---------------------------------------------------------------------\n";
    for (size_t i : order) {
      if (s.ms[i] < 0.005 && s.max_ms[i] < 0.02) continue;
      std::snprintf(line, sizeof(line), "  %-24s %6.0f (%5.0f)    %6.2f    %6.2f    %6.2f\n",
                    BucketLabel(static_cast<CpuBucket>(i)), s.calls[i], s.max_calls[i], s.ms[i], s.p95_ms[i],
                    s.max_ms[i]);
      out << line;
    }

    if (s.worst_wall_ms > 0.0) {
      std::snprintf(line, sizeof(line),
                    "\nWorst Single Hitch Frame (since reset):\n"
                    "  Wall: %.2f ms  |  Add-on Max-Thr: %.2f ms  |  Add-on Sum: %.2f ms\n",
                    s.worst_wall_ms, s.worst_max_thr_ms, s.worst_addon_ms);
      out << line;
      std::array<size_t, kBucketCount> worder{};
      for (size_t i = 0; i < kBucketCount; ++i) worder[i] = i;
      std::sort(worder.begin(), worder.end(), [&](size_t a, size_t b) { return s.worst_ms[a] > s.worst_ms[b]; });
      for (size_t i : worder) {
        if (s.worst_ms[i] < 0.02) continue;
        std::snprintf(line, sizeof(line), "    %-24s %6u calls    %6.2f ms\n",
                      BucketLabel(static_cast<CpuBucket>(i)), s.worst_calls[i], s.worst_ms[i]);
        out << line;
      }
    }
    return out.str();
  }

 private:
  static void ComputeP95AndMax(const float* ring, uint32_t count, double* out_p95, double* out_max) {
    if (count == 0) {
      *out_p95 = 0.0;
      *out_max = 0.0;
      return;
    }
    float tmp[kHistoryLen];
    const uint32_t n = (std::min)(count, kHistoryLen);
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
      const float v = ring[i];
      tmp[i] = v;
      if (v > mx) mx = v;
    }
    const uint32_t idx = (n > 1) ? static_cast<uint32_t>((static_cast<uint64_t>(n - 1) * 95u) / 100u) : 0u;
    std::nth_element(tmp, tmp + idx, tmp + n);
    *out_p95 = static_cast<double>(tmp[idx]);
    *out_max = static_cast<double>(mx);
  }

  struct TlsState {
    CpuProfiler* owner = nullptr;
    uint64_t generation = 0;
    uint32_t pending = 0;
    uint32_t thread_slot = 0;
    uint64_t top_ticks = 0;
    std::array<uint64_t, kBucketCount> ticks{};
    std::array<uint64_t, kBucketCount> calls{};
  };

  TlsState& GetTls() {
    static thread_local TlsState tls;
    const uint64_t gen = generation_.load(std::memory_order_acquire);
    if (tls.owner != this || tls.generation != gen) {
      const uint32_t slot =
          tls.owner == this ? tls.thread_slot
                            : (next_thread_slot_.fetch_add(1, std::memory_order_relaxed) & (kMaxThreadSlots - 1u));
      tls = {};
      tls.owner = this;
      tls.generation = gen;
      tls.thread_slot = slot;
    }
    return tls;
  }

  void FlushTls(TlsState& tls) {
    if (tls.top_ticks != 0) {
      thread_top_ticks_[tls.thread_slot].fetch_add(tls.top_ticks, std::memory_order_relaxed);
      tls.top_ticks = 0;
    }
    for (size_t i = 0; i < kBucketCount; ++i) {
      if (tls.ticks[i] != 0) {
        ticks_[i].fetch_add(tls.ticks[i], std::memory_order_relaxed);
        tls.ticks[i] = 0;
      }
      if (tls.calls[i] != 0) {
        calls_[i].fetch_add(tls.calls[i], std::memory_order_relaxed);
        tls.calls[i] = 0;
      }
    }
    tls.pending = 0;
  }

  std::atomic<bool> enabled_{false};
  std::atomic<bool> hud_enabled_{false};
  std::atomic<uint64_t> generation_{1};
  std::atomic<uint32_t> next_thread_slot_{0};
  std::array<std::atomic<uint64_t>, kBucketCount> ticks_{};
  std::array<std::atomic<uint64_t>, kBucketCount> calls_{};
  std::array<std::atomic<uint64_t>, kMaxThreadSlots> thread_top_ticks_{};

  mutable std::mutex snap_mutex_;
  uint64_t last_qpc_ = 0;
  uint64_t last_tsc_ = 0;
  std::array<std::array<float, kHistoryLen>, kBucketCount> bucket_hist_{};
  std::array<float, kHistoryLen> wall_hist_{};
  std::array<float, kHistoryLen> max_thr_hist_{};
  uint32_t hist_write_ = 0;
  uint32_t hist_count_ = 0;
  Snapshot snap_{};
};

// Process-wide singleton used by addon.cpp, Descriptors, and RtBlasBatch hooks.
inline CpuProfiler& GlobalCpuProfiler() {
  static CpuProfiler instance;
  return instance;
}

struct ScopedCpuProf {
  CpuBucket bucket;
  uint64_t t0;
  bool active;

  explicit ScopedCpuProf(CpuBucket b) : bucket(b), t0(0), active(GlobalCpuProfiler().Enabled()) {
    if (active) t0 = CpuProfiler::NowTsc();
  }
  ~ScopedCpuProf() {
    if (active) {
      const uint64_t t1 = CpuProfiler::NowTsc();
      if (t1 > t0) GlobalCpuProfiler().Record(bucket, t1 - t0);
    }
  }
};

}  // namespace erdlss
