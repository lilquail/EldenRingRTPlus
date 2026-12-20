// Remote command handlers (`rt*` and `cpuprof`) for Ray Tracing tuning, diagnostics, and benchmarking.
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

#include "rt_debug_display.hpp"

namespace erdlss {

class RtAsSchedule;
class RtBlasBatch;
class RtExtraPass;
class RtLodHook;
class RtPropBlas;
class RtPropDump;
class RtRangeHook;
class RtRayGenRoute;
struct RtSettings;
class RtTimer;
class RtTlasAdd;

struct RtRemoteContext {
  RtSettings& settings;
  RtAsSchedule& as_schedule;
  RtBlasBatch& blas_batch;
  RtTimer& timer;
  RtExtraPass& extra_pass;
  RtTlasAdd& tlas_add;
  RtPropBlas& prop_blas;
  RtPropDump& prop_dump;
  RtRangeHook& range_hook;
  RtLodHook& lod_hook;
  RtRayGenRoute& raygen_route;
  std::atomic<RtDebugView>& debug_view;
  const std::atomic<uint64_t>& rt_edits;
  const std::atomic<uint64_t>& rt_denoise;
  const std::atomic<uint64_t>* rt_edit_fail;  // array of size >= 7 (indices 1..6)
  const std::atomic<uint64_t>& frame;
  std::function<void()> save_config;
};

// Returns true if `command` is an RT/profiler command handled into `*result`.
bool TryHandleRtRemoteCommand(const RtRemoteContext& ctx, const std::string& command,
                              const std::string& arg, const std::string& arg2, std::string* result);

}  // namespace erdlss
