// Ray tracing controls and live GPU statistics for the ReShade overlay.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>

namespace erdlss {

class RtAsSchedule;
class RtBlasBatch;
enum class RtDebugView : int;
class RtEnvMap;
class RtExtraPass;
class RtHitScene;
class RtIndirect;
class RtLocal;
class RtLodHook;
class RtPropBlas;
class RtRangeHook;
class RtRayGenRoute;
struct RtSettings;
class RtSun;
class RtTimer;
class RtTlasAdd;

// Player-facing Ray Tracing section: Quality preset (non-locking) + 5 plain-English feature toggles,
// each with expandable inline settings directly below its toggle.
// Returns true when the user has edited a persistent setting.
bool DrawRtBasicControls(RtSettings& settings, RtBlasBatch& batcher, RtPropBlas& prop_blas, RtIndirect& rt_indirect,
                         bool game_rt_active);

// Advanced RT tuning section (expanded world geometry and ray-tracing performance/refits).
// Returns true when the user has edited a persistent setting.
bool DrawRtAdvancedControls(RtSettings& settings, RtBlasBatch& batcher, RtTimer& timer, RtTlasAdd& tlas_add,
                            RtPropBlas& prop_blas, const RtRangeHook& range_hook);

// RT diagnostics section (GPU/CPU profilers, fullscreen debug views, scene capture, LOD debug, module statuses).
void DrawRtDiagnosticsControls(RtSettings& settings, RtTimer& timer, const RtEnvMap& rt_envmap,
                               const RtHitScene& rt_hit_scene, const RtIndirect& rt_indirect, const RtSun& rt_sun,
                               const RtLocal& rt_local, const RtExtraPass& extra_pass, const RtRangeHook& range_hook,
                               const RtLodHook& lod_hook, std::atomic<RtDebugView>& selected_view);

void DrawGpuProfilerPanel(RtTimer& timer, double cpu_frame_ms, const std::filesystem::path& dump_dir);
void DrawCpuProfilerPanel(const std::filesystem::path& dump_dir);
float DrawGpuProfilerHud(const RtTimer& timer, double cpu_frame_ms, bool rt_plus);
void DrawCpuProfilerHud(float y_offset = 14.0f);

void DrawRtStats(const RtSettings& settings, const RtAsSchedule& schedule, const RtBlasBatch& batcher,
                 const RtRayGenRoute& raygen, RtTimer& timer, uint64_t frame, bool rr_active, double cpu_frame_ms,
                 const std::filesystem::path& dump_dir);

}  // namespace erdlss
