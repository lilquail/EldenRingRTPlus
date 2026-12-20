// Always-available low-overhead GPU timestamp profiler for RT & add-on stages.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_timer.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

#include "d3d12_util.hpp"

namespace erdlss {
namespace {

uint64_t UnionIntervalTicks(std::vector<std::pair<uint64_t, uint64_t>>& iv) {
  if (iv.empty()) return 0;
  std::sort(iv.begin(), iv.end());
  uint64_t cur0 = iv[0].first, cur1 = iv[0].second;
  uint64_t sum = 0;
  for (size_t i = 1; i < iv.size(); ++i) {
    if (iv[i].first <= cur1) {
      if (iv[i].second > cur1) cur1 = iv[i].second;
    } else {
      sum += (cur1 - cur0);
      cur0 = iv[i].first;
      cur1 = iv[i].second;
    }
  }
  return sum + (cur1 - cur0);
}

void ComputeP95AndMax(const float* ring, uint32_t count, double* out_p95, double* out_max) {
  if (count == 0) {
    *out_p95 = 0.0;
    *out_max = 0.0;
    return;
  }
  float tmp[RtTimer::kHistoryLen];
  const uint32_t n = (std::min)(count, RtTimer::kHistoryLen);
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

}  // namespace

const char* RtTimer::StageLabel(RtStage stage) {
  switch (stage) {
    case RtStage::kAnim: return "ER Anim / Skin CS";
    case RtStage::kBlas: return "ER BLAS Refit/Build";
    case RtStage::kPropBlas: return "Prop BLAS Builds";
    case RtStage::kTlas: return "ER Native TLAS";
    case RtStage::kCustomTlas: return "Standalone TLAS";
    case RtStage::kAoRaygen: return "AO RayGen";
    case RtStage::kSunRaygen: return "Sun Shadow RayGen";
    case RtStage::kRtSun: return "Physical Sun (BRDF)";
    case RtStage::kRtLocal: return "RT Local Lights";
    case RtStage::kDenoise: return "ER Shadow/AO Denoise";
    case RtStage::kExtra: return "Extra RayGen";
    case RtStage::kRtEnvMap: return "RT Sky EnvMap";
    case RtStage::kRtHitScene: return "RT HitScene Bake/Lights";
    case RtStage::kRtIndirectCap: return "Indirect HDR/Depth Cap";
    case RtStage::kRtSurfCache: return "RT SurfaceCache";
    case RtStage::kRtAo: return "RT Ambient Occlusion";
    case RtStage::kRtRefl: return "RT Refl Primary Trace";
    case RtStage::kRtReflShade: return "RT Refl Off-Screen Shade";
    case RtStage::kDlss: return "DLSS / Ray Reconstruct.";
    case RtStage::kRrGuides: return "RR G-Buffer Guides";
    case RtStage::kAoUpscale: return "Stochastic AO Upscale";
    case RtStage::kMotionVecs: return "Wind & NPC Motion Vecs";
    case RtStage::kWaterSsr: return "Native-Res Water SSR";
    case RtStage::kPostStretch: return "Post Stretch / Obj Blur";
    default: return "Other";
  }
}

RtStageCategory RtTimer::StageCategory(RtStage stage) {
  switch (stage) {
    case RtStage::kAnim:
    case RtStage::kBlas:
    case RtStage::kPropBlas:
    case RtStage::kTlas:
    case RtStage::kCustomTlas:
      return RtStageCategory::kAsGeom;
    case RtStage::kAoRaygen:
    case RtStage::kSunRaygen:
    case RtStage::kRtSun:
    case RtStage::kRtLocal:
    case RtStage::kDenoise:
    case RtStage::kExtra:
      return RtStageCategory::kRays;
    case RtStage::kRtEnvMap:
    case RtStage::kRtHitScene:
    case RtStage::kRtIndirectCap:
    case RtStage::kRtSurfCache:
    case RtStage::kRtAo:
    case RtStage::kRtRefl:
    case RtStage::kRtReflShade:
      return RtStageCategory::kScene;
    case RtStage::kDlss:
    case RtStage::kRrGuides:
    case RtStage::kAoUpscale:
    case RtStage::kMotionVecs:
    case RtStage::kWaterSsr:
    case RtStage::kPostStretch:
    default:
      return RtStageCategory::kAddon;
  }
}

const char* RtTimer::CategoryLabel(RtStageCategory cat) {
  switch (cat) {
    case RtStageCategory::kAsGeom: return "AS & RT Geometry";
    case RtStageCategory::kRays: return "Shadows & AO Rays";
    case RtStageCategory::kScene: return "Scene capture";
    case RtStageCategory::kAddon: return "DLSS & Add-on Passes";
    default: return "Other";
  }
}

bool RtTimer::Init(ID3D12Device* device) {
  DeferredReleaseList to_release;
  std::lock_guard lock(mutex_);
  if (ready_.load(std::memory_order_relaxed)) return true;
  if (device == nullptr) return false;

  const D3D12_QUERY_HEAP_DESC qd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kTotalQueries, 0};
  if (FAILED(device->CreateQueryHeap(&qd, IID_PPV_ARGS(&heap_))) || heap_ == nullptr) {
    ShutdownLocked(&to_release);
    return false;
  }
  readback_ = CreateBuffer(device, static_cast<UINT64>(kTotalQueries) * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  if (readback_ == nullptr) {
    ShutdownLocked(&to_release);
    return false;
  }
  if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))) || fence_ == nullptr) {
    ShutdownLocked(&to_release);
    return false;
  }
  for (uint32_t i = 0; i < kSlots; ++i) {
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&resolve_allocs_[i]))) ||
        resolve_allocs_[i] == nullptr) {
      ShutdownLocked(&to_release);
      return false;
    }
    slots_[i].spans.reserve(1024);
  }
  if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, resolve_allocs_[0], nullptr,
                                       IID_PPV_ARGS(&resolve_list_))) ||
      resolve_list_ == nullptr) {
    ShutdownLocked(&to_release);
    return false;
  }
  resolve_list_->Close();

  device_ = device;
  active_slot_ = 0;
  slots_[0].state = Slot::State::kRecording;
  ResetStatsLocked();
  ready_.store(true, std::memory_order_release);
  return true;
}

void RtTimer::Shutdown() {
  DeferredReleaseList to_release;
  std::lock_guard lock(mutex_);
  ShutdownLocked(&to_release);
}

void RtTimer::ShutdownLocked(DeferredReleaseList* to_release) {
  enabled_.store(false, std::memory_order_release);
  ready_.store(false, std::memory_order_release);
  to_release->Take(resolve_list_);
  for (auto*& alloc : resolve_allocs_) to_release->Take(alloc);
  to_release->Take(fence_);
  to_release->Take(readback_);
  to_release->Take(heap_);
  device_ = nullptr;
  next_fence_ = 0;
  active_slot_ = 0;
  for (Slot& s : slots_) {
    s.state = Slot::State::kFree;
    s.used = 0;
    s.dropped = 0;
    s.has_frame_marker = false;
    s.discard_sample = false;
    s.fence_value = 0;
    s.spans.clear();
  }
  ResetStatsLocked();
}

void RtTimer::ResetStats() {
  std::lock_guard lock(mutex_);
  ResetStatsLocked();
  // Let outstanding queries drain normally, without mixing pre-switch frames into the new sample.
  for (auto& slot : slots_) slot.discard_sample = slot.state != Slot::State::kFree;
}

void RtTimer::ResetStatsLocked() {
  timings_ = {};
  prev_frame_marker_tick_ = 0;
  for (auto& h : stage_hist_) h.fill(0.0f);
  frame_hist_.fill(0.0f);
  hist_write_ = 0;
  hist_count_ = 0;
  frame_hist_write_ = 0;
  frame_hist_count_ = 0;
}

void RtTimer::SetEnabled(bool enabled) {
  const bool prev = enabled_.exchange(enabled, std::memory_order_acq_rel);
  if (prev == enabled) return;
  std::lock_guard lock(mutex_);
  ResetStatsLocked();
  // Discard partial/unsubmitted query slots on toggle so stale timestamps never mix into fresh readings.
  for (uint32_t i = 0; i < kSlots; ++i) {
    slots_[i].discard_sample = slots_[i].state == Slot::State::kResolved;
    if (slots_[i].state != Slot::State::kResolved) {
      slots_[i].state = Slot::State::kFree;
      slots_[i].used = 0;
      slots_[i].dropped = 0;
      slots_[i].has_frame_marker = false;
      slots_[i].spans.clear();
    }
  }
  if (enabled) {
    for (uint32_t i = 0; i < kSlots; ++i) {
      if (slots_[i].state == Slot::State::kFree) {
        active_slot_ = i;
        slots_[i].state = Slot::State::kRecording;
        break;
      }
    }
  }
}

RtTimer::SpanToken RtTimer::BeginSpan(ID3D12GraphicsCommandList* cmd) {
  if (!enabled_.load(std::memory_order_relaxed) || !ready_.load(std::memory_order_acquire) || cmd == nullptr)
    return {};
  const D3D12_COMMAND_LIST_TYPE type = cmd->GetType();
  if (type == D3D12_COMMAND_LIST_TYPE_COPY || type == D3D12_COMMAND_LIST_TYPE_BUNDLE) return {};

  std::lock_guard lock(mutex_);
  if (!ready_.load(std::memory_order_relaxed) || heap_ == nullptr) return {};
  Slot& slot = slots_[active_slot_];
  if (slot.state != Slot::State::kRecording) return {};
  if (slot.used + 2 > kMaxSpanQueries) {
    ++slot.dropped;
    return {};
  }
  const uint32_t q = slot.used++;
  const uint32_t global_q = active_slot_ * kQueriesPerSlot + q;
  cmd->EndQuery(heap_, D3D12_QUERY_TYPE_TIMESTAMP, global_q);
  return {active_slot_, q};
}

void RtTimer::EndSpan(ID3D12GraphicsCommandList* cmd, SpanToken token, RtStage stage) {
  if (!token.valid() || cmd == nullptr || static_cast<uint32_t>(stage) >= kStageCount) return;

  std::lock_guard lock(mutex_);
  if (!ready_.load(std::memory_order_relaxed) || heap_ == nullptr || token.slot >= kSlots) return;
  Slot& slot = slots_[token.slot];
  // Allow a worker list that started before OnFrameEnd to finish its span while the slot is waiting to resolve.
  if (slot.state != Slot::State::kRecording && slot.state != Slot::State::kWaitingResolve) return;
  if (slot.used >= kMaxSpanQueries) {
    ++slot.dropped;
    return;
  }
  const uint32_t end_q = slot.used++;
  const uint32_t global_q = token.slot * kQueriesPerSlot + end_q;
  cmd->EndQuery(heap_, D3D12_QUERY_TYPE_TIMESTAMP, global_q);
  slot.spans.push_back({static_cast<uint16_t>(token.start_query), static_cast<uint16_t>(end_q),
                        static_cast<uint8_t>(stage)});
}

void RtTimer::ConsumeCompletedSlotLocked(uint32_t idx, double ms_per_tick) {
  Slot& slot = slots_[idx];
  const size_t base_bytes = static_cast<size_t>(idx) * kQueriesPerSlot * sizeof(uint64_t);
  const size_t slot_bytes = static_cast<size_t>(kQueriesPerSlot) * sizeof(uint64_t);
  const D3D12_RANGE read_range = {base_bytes, base_bytes + slot_bytes};
  void* mapped = nullptr;
  if (!slot.discard_sample && readback_ != nullptr && (slot.used > 0 || slot.has_frame_marker) &&
      SUCCEEDED(readback_->Map(0, &read_range, &mapped)) && mapped != nullptr) {
    const auto* const ticks = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(mapped) + base_bytes);
    std::array<std::vector<std::pair<uint64_t, uint64_t>>, kStageCount> intervals;
    std::array<std::vector<std::pair<uint64_t, uint64_t>>, kCategoryCount> cat_intervals;
    std::vector<std::pair<uint64_t, uint64_t>> all_intervals;
    all_intervals.reserve(slot.spans.size());
    std::array<uint32_t, kStageCount> call_counts{};

    for (const SpanRecord& sp : slot.spans) {
      if (sp.stage >= kStageCount || sp.start_q >= slot.used || sp.end_q >= slot.used) continue;
      ++call_counts[sp.stage];
      const uint64_t t0 = ticks[sp.start_q];
      const uint64_t t1 = ticks[sp.end_q];
      if (t0 == 0 || t1 <= t0) continue;
      intervals[sp.stage].emplace_back(t0, t1);
      const uint32_t cat = static_cast<uint32_t>(StageCategory(static_cast<RtStage>(sp.stage)));
      if (cat < kCategoryCount) cat_intervals[cat].emplace_back(t0, t1);
      all_intervals.emplace_back(t0, t1);
    }

    // Present-to-Present exact GPU frame time via reserved end-of-slot timestamp.
    double frame_gpu_sample = 0.0;
    if (slot.has_frame_marker) {
      const uint64_t marker_tick = ticks[kFrameMarkerSlotOffset];
      if (marker_tick != 0) {
        if (prev_frame_marker_tick_ != 0 && marker_tick > prev_frame_marker_tick_) {
          const double dt_ms = static_cast<double>(marker_tick - prev_frame_marker_tick_) * ms_per_tick;
          // Ignore huge multi-second pauses (alt-tab / loading stalls) so the sparkline stays readable.
          if (dt_ms > 0.05 && dt_ms < 500.0) frame_gpu_sample = dt_ms;
        }
        prev_frame_marker_tick_ = marker_tick;
      }
    }

    const D3D12_RANGE none = {0, 0};
    readback_->Unmap(0, &none);

    std::array<double, kStageCount> frame_ms{};
    double total_ms = 0.0;
    for (uint32_t s = 0; s < kStageCount; ++s) {
      frame_ms[s] = static_cast<double>(UnionIntervalTicks(intervals[s])) * ms_per_tick;
      total_ms += frame_ms[s];
      stage_hist_[s][hist_write_] = static_cast<float>(frame_ms[s]);
    }
    hist_write_ = (hist_write_ + 1u) % kHistoryLen;
    if (hist_count_ < kHistoryLen) ++hist_count_;

    std::array<double, kCategoryCount> cat_ms{};
    for (uint32_t c = 0; c < kCategoryCount; ++c) {
      cat_ms[c] = static_cast<double>(UnionIntervalTicks(cat_intervals[c])) * ms_per_tick;
    }
    const double measured_union_ms = static_cast<double>(UnionIntervalTicks(all_intervals)) * ms_per_tick;

    // Rolling EMA (~0.5 s smoothing at 60 fps: alpha = 0.08, faster ramp-up on the first few frames).
    const uint32_t n = timings_.samples + 1;
    const double alpha = n < 12 ? (1.0 / static_cast<double>(n)) : 0.08;
    for (uint32_t s = 0; s < kStageCount; ++s) {
      timings_.stage_last_ms[s] = frame_ms[s];
      timings_.stage_ms[s] =
          timings_.samples == 0 ? frame_ms[s] : (timings_.stage_ms[s] * (1.0 - alpha) + frame_ms[s] * alpha);
      const float cc = static_cast<float>(call_counts[s]);
      timings_.stage_calls[s] =
          timings_.samples == 0 ? cc : static_cast<float>(timings_.stage_calls[s] * (1.0 - alpha) + cc * alpha);
      ComputeP95AndMax(stage_hist_[s].data(), hist_count_, &timings_.stage_p95_ms[s], &timings_.stage_max_ms[s]);
    }
    for (uint32_t c = 0; c < kCategoryCount; ++c) {
      timings_.category_ms[c] =
          timings_.samples == 0 ? cat_ms[c] : (timings_.category_ms[c] * (1.0 - alpha) + cat_ms[c] * alpha);
    }
    timings_.total_ms = timings_.samples == 0 ? total_ms : (timings_.total_ms * (1.0 - alpha) + total_ms * alpha);
    timings_.measured_union_ms =
        timings_.samples == 0 ? measured_union_ms : (timings_.measured_union_ms * (1.0 - alpha) + measured_union_ms * alpha);

    if (frame_gpu_sample > 0.0) {
      frame_hist_[frame_hist_write_] = static_cast<float>(frame_gpu_sample);
      frame_hist_write_ = (frame_hist_write_ + 1u) % kHistoryLen;
      if (frame_hist_count_ < kHistoryLen) ++frame_hist_count_;
      const double falpha = frame_hist_count_ < 12 ? (1.0 / static_cast<double>(frame_hist_count_)) : 0.08;
      timings_.frame_gpu_last_ms = frame_gpu_sample;
      timings_.frame_gpu_ms =
          frame_hist_count_ == 1 ? frame_gpu_sample : (timings_.frame_gpu_ms * (1.0 - falpha) + frame_gpu_sample * falpha);
      ComputeP95AndMax(frame_hist_.data(), frame_hist_count_, &timings_.frame_gpu_p95_ms, &timings_.frame_gpu_max_ms);

      // Copy chronological sparkline into timings_.frame_history_ms.
      timings_.history_count = frame_hist_count_;
      const uint32_t oldest = (frame_hist_count_ < kHistoryLen) ? 0u : frame_hist_write_;
      for (uint32_t i = 0; i < frame_hist_count_; ++i) {
        timings_.frame_history_ms[i] = frame_hist_[(oldest + i) % kHistoryLen];
      }
    }
    timings_.other_gpu_ms =
        timings_.frame_gpu_ms > timings_.measured_union_ms ? (timings_.frame_gpu_ms - timings_.measured_union_ms) : 0.0;

    timings_.samples = n;
    timings_.last_dropped = slot.dropped;
  }

  slot.state = Slot::State::kFree;
  slot.used = 0;
  slot.dropped = 0;
  slot.has_frame_marker = false;
  slot.fence_value = 0;
  slot.spans.clear();
}

void RtTimer::OnFrameEnd(ID3D12CommandQueue* queue) {
  if (!enabled_.load(std::memory_order_acquire) || !ready_.load(std::memory_order_acquire) || queue == nullptr) return;

  UINT64 freq = 0;
  if (FAILED(queue->GetTimestampFrequency(&freq)) || freq == 0) return;
  const double ms_per_tick = 1000.0 / static_cast<double>(freq);

  std::lock_guard lock(mutex_);
  if (!ready_.load(std::memory_order_relaxed) || fence_ == nullptr || resolve_list_ == nullptr) return;

  // 1. Read back any resolved slots whose GPU fence has completed.
  const uint64_t completed = fence_->GetCompletedValue();
  for (uint32_t i = 0; i < kSlots; ++i) {
    if (slots_[i].state == Slot::State::kResolved && completed >= slots_[i].fence_value) {
      ConsumeCompletedSlotLocked(i, ms_per_tick);
    }
  }

  // 2. Resolve any slot that waited one frame to drain straggling worker lists, and record this Present's GPU marker
  //    in its reserved trailing query slot for exact Present-to-Present GPU frame time.
  for (uint32_t i = 0; i < kSlots; ++i) {
    if (slots_[i].state != Slot::State::kWaitingResolve) continue;
    bool submitted = false;
    if (SUCCEEDED(resolve_allocs_[i]->Reset()) && SUCCEEDED(resolve_list_->Reset(resolve_allocs_[i], nullptr))) {
      const uint32_t base_q = i * kQueriesPerSlot;
      const uint32_t marker_q = base_q + kFrameMarkerSlotOffset;
      resolve_list_->EndQuery(heap_, D3D12_QUERY_TYPE_TIMESTAMP, marker_q);
      if (slots_[i].used > 0) {
        resolve_list_->ResolveQueryData(heap_, D3D12_QUERY_TYPE_TIMESTAMP, base_q, slots_[i].used, readback_,
                                        static_cast<UINT64>(base_q) * sizeof(uint64_t));
      }
      resolve_list_->ResolveQueryData(heap_, D3D12_QUERY_TYPE_TIMESTAMP, marker_q, 1, readback_,
                                      static_cast<UINT64>(marker_q) * sizeof(uint64_t));
      if (SUCCEEDED(resolve_list_->Close())) {
        ID3D12CommandList* lists[] = {resolve_list_};
        queue->ExecuteCommandLists(1, lists);
        const uint64_t fv = ++next_fence_;
        if (SUCCEEDED(queue->Signal(fence_, fv))) {
          slots_[i].has_frame_marker = true;
          slots_[i].fence_value = fv;
          slots_[i].state = Slot::State::kResolved;
          submitted = true;
        }
      }
    }
    if (!submitted) {
      slots_[i].state = Slot::State::kFree;
      slots_[i].used = 0;
      slots_[i].dropped = 0;
      slots_[i].has_frame_marker = false;
      slots_[i].spans.clear();
    }
  }

  // 3. Move the currently recording slot to WaitingResolve and pick a Free slot for the next frame.
  uint32_t next_free = UINT32_MAX;
  for (uint32_t offset = 1; offset < kSlots; ++offset) {
    const uint32_t cand = (active_slot_ + offset) % kSlots;
    if (slots_[cand].state == Slot::State::kFree) {
      next_free = cand;
      break;
    }
  }
  if (next_free != UINT32_MAX) {
    slots_[active_slot_].state = Slot::State::kWaitingResolve;
    active_slot_ = next_free;
    slots_[active_slot_].state = Slot::State::kRecording;
    slots_[active_slot_].discard_sample = false;
    slots_[active_slot_].used = 0;
    slots_[active_slot_].dropped = 0;
    slots_[active_slot_].has_frame_marker = false;
    slots_[active_slot_].spans.clear();
  }
}

RtTimer::Timings RtTimer::GetTimings() const {
  std::lock_guard lock(mutex_);
  return timings_;
}

std::string RtTimer::Status() const {
  if (!ready_.load(std::memory_order_acquire)) return "unavailable";
  if (!enabled_.load(std::memory_order_acquire)) return "off";
  const Timings t = GetTimings();
  char buf[512];
  std::snprintf(
      buf, sizeof(buf),
      "on: gpu_frame %.2f ms (p95 %.2f, max %.2f) | measured %.2f ms | game/other %.2f ms | "
      "AS %.2f (anim %.2f blas %.2f prop %.2f tlas %.2f ctlas %.2f) | "
      "Rays %.2f (ao %.2f sun %.2f den %.2f) | "
      "Scene %.2f (env %.2f, hit %.2f) | "
      "Addon %.2f (dlss %.2f, guides %.2f, mv %.2f, ssr %.2f, post %.2f)",
      t.frame_gpu_ms, t.frame_gpu_p95_ms, t.frame_gpu_max_ms, t.measured_union_ms, t.other_gpu_ms,
      t.category_ms[0], t.stage_ms[static_cast<size_t>(RtStage::kAnim)],
      t.stage_ms[static_cast<size_t>(RtStage::kBlas)], t.stage_ms[static_cast<size_t>(RtStage::kPropBlas)],
      t.stage_ms[static_cast<size_t>(RtStage::kTlas)], t.stage_ms[static_cast<size_t>(RtStage::kCustomTlas)],
      t.category_ms[1], t.stage_ms[static_cast<size_t>(RtStage::kAoRaygen)],
      t.stage_ms[static_cast<size_t>(RtStage::kSunRaygen)], t.stage_ms[static_cast<size_t>(RtStage::kDenoise)],
      t.category_ms[2], t.stage_ms[static_cast<size_t>(RtStage::kRtEnvMap)],
      t.stage_ms[static_cast<size_t>(RtStage::kRtHitScene)],
      t.category_ms[3], t.stage_ms[static_cast<size_t>(RtStage::kDlss)],
      t.stage_ms[static_cast<size_t>(RtStage::kRrGuides)], t.stage_ms[static_cast<size_t>(RtStage::kMotionVecs)],
      t.stage_ms[static_cast<size_t>(RtStage::kWaterSsr)], t.stage_ms[static_cast<size_t>(RtStage::kPostStretch)]);
  return buf;
}

std::string RtTimer::FormatReport(double cpu_frame_ms) const {
  const Timings t = GetTimings();
  std::ostringstream out;
  char line[256];
  const double fps = t.frame_gpu_ms > 0.01 ? (1000.0 / t.frame_gpu_ms) : 0.0;
  std::snprintf(line, sizeof(line),
                "=== EldenRingDLSS GPU Profiler Snapshot (%u frames) ===\n"
                "GPU Frame:  %6.2f ms (%.1f fps)  |  P95: %6.2f ms  |  Peak: %6.2f ms\n"
                "CPU Frame:  %6.2f ms             |  Measured Union: %6.2f ms  |  Game/Other: %6.2f ms\n\n",
                t.samples, t.frame_gpu_ms, fps, t.frame_gpu_p95_ms, t.frame_gpu_max_ms, cpu_frame_ms,
                t.measured_union_ms, t.other_gpu_ms);
  out << line;

  const double denom = t.frame_gpu_ms > 0.01 ? t.frame_gpu_ms : (t.total_ms > 0.01 ? t.total_ms : 1.0);
  out << "Category Summary:\n";
  for (uint32_t c = 0; c < kCategoryCount; ++c) {
    const double ms = t.category_ms[c];
    std::snprintf(line, sizeof(line), "  %-24s %6.2f ms  (%5.1f%%)\n",
                  CategoryLabel(static_cast<RtStageCategory>(c)), ms, 100.0 * ms / denom);
    out << line;
  }
  if (t.frame_gpu_ms > 0.01) {
    std::snprintf(line, sizeof(line), "  %-24s %6.2f ms  (%5.1f%%)\n", "Game Raster / Other", t.other_gpu_ms,
                  100.0 * t.other_gpu_ms / denom);
    out << line;
  }

  // Sort stages hottest-first.
  std::array<uint32_t, kStageCount> order{};
  for (uint32_t i = 0; i < kStageCount; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return t.stage_ms[a] > t.stage_ms[b]; });

  out << "\nPer-Stage Breakdown (sorted by Avg ms):\n"
      << "  Stage                       Calls     Avg ms    P95 ms   Peak ms   Share\n"
      << "  ------------------------------------------------------------------------\n";
  for (uint32_t s : order) {
    if (t.stage_ms[s] < 0.001 && t.stage_max_ms[s] < 0.005) continue;
    std::snprintf(line, sizeof(line), "  %-26s %5.1fx    %6.2f    %6.2f    %6.2f   %5.1f%%\n",
                  StageLabel(static_cast<RtStage>(s)), t.stage_calls[s], t.stage_ms[s], t.stage_p95_ms[s],
                  t.stage_max_ms[s], 100.0 * t.stage_ms[s] / denom);
    out << line;
  }
  return out.str();
}

}  // namespace erdlss
