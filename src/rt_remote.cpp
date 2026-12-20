// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_remote.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "cpu_prof.hpp"
#include "rt_as_schedule.hpp"
#include "rt_blas_batch.hpp"
#include "rt_extra_pass.hpp"
#include "rt_lod_hook.hpp"
#include "rt_prop_blas.hpp"
#include "rt_prop_dump.hpp"
#include "rt_range_hook.hpp"
#include "rt_raygen_route.hpp"
#include "rt_settings.hpp"
#include "rt_timer.hpp"
#include "rt_tlas_add.hpp"

namespace erdlss {

bool TryHandleRtRemoteCommand(const RtRemoteContext& ctx, const std::string& command,
                              const std::string& arg, const std::string& arg2, std::string* result) {
  if (result == nullptr) return false;
  auto save = [&]() {
    if (ctx.save_config) ctx.save_config();
  };

  if (command == "rtskip" || command == "rtrefit" || command == "rtfeedback" || command == "rtinfo" ||
      command == "rtdist" || command == "rtconstrain" || command == "rtraw") {
    if (command == "rtraw" && !arg.empty()) ctx.settings.raw = arg == "on";
    if (command == "rtconstrain" && !arg.empty()) ctx.settings.constrain = std::clamp(std::atoi(arg.c_str()), -1, 1);
    if (command == "rtskip" && !arg.empty()) ctx.settings.skip_mask = static_cast<uint32_t>(std::atoi(arg.c_str()));
    if (command == "rtrefit" && !arg.empty())
      ctx.settings.refit_every = static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 1, 8));
    if (command == "rtfeedback" && !arg.empty())
      ctx.settings.feedback = std::clamp(std::strtof(arg.c_str(), nullptr), 0.0f, 0.995f);
    if (command == "rtdist" && !arg.empty()) {
      ctx.settings.dist_near = (std::max)(0.0f, std::strtof(arg.c_str(), nullptr));
      if (!arg2.empty())
        ctx.settings.dist_far = (std::max)(ctx.settings.dist_near.load(), std::strtof(arg2.c_str(), nullptr));
    }
    static uint64_t last_frame = 0, last[6] = {};
    const uint64_t now[6] = {ctx.as_schedule.anim_dispatches.load(), ctx.as_schedule.refits.load(),
                             ctx.as_schedule.skipped.load(), ctx.as_schedule.tlas_builds.load(),
                             ctx.raygen_route.rays_dispatched.load(), ctx.rt_edits.load()};
    const uint64_t cur_frame = ctx.frame.load();
    const uint64_t frames = (std::max)(uint64_t{1}, cur_frame - last_frame);
    double per[6];
    for (int i = 0; i < 6; ++i) per[i] = double(now[i] - last[i]) / double(frames), last[i] = now[i];
    last_frame = cur_frame;
    char text[768];
    const uint64_t hits = ctx.as_schedule.dist_hits.exchange(0), misses = ctx.as_schedule.dist_misses.exchange(0);
    const uint64_t mismatches = ctx.as_schedule.mismatches.exchange(0);
    std::snprintf(
        text, sizeof(text),
        "distance schedule near %.0f m far %.0f m: structures %u / %u / %u, lookups %llu hit %llu missed, "
        "instance reads %llu ok %llu failed; "
        "raw %d, skip %u, refit every %u, feedback %.3f, constrain %d; per frame over %llu: %.1f animation dispatches, "
        "%.1f refits (%.1f skipped, %.2f following their animation against the schedule), %.2f top-level builds, %.2f "
        "DispatchRays, %.2f denoiser edits; totals: %llu denoiser dispatches, edit failures at steps 1-6: %llu %llu "
        "%llu %llu %llu %llu",
        ctx.settings.dist_near.load(), ctx.settings.dist_far.load(), ctx.as_schedule.buckets[0].load(),
        ctx.as_schedule.buckets[1].load(), ctx.as_schedule.buckets[2].load(), static_cast<unsigned long long>(hits),
        static_cast<unsigned long long>(misses), static_cast<unsigned long long>(ctx.as_schedule.instance_reads.load()),
        static_cast<unsigned long long>(ctx.as_schedule.instance_fails.load()), ctx.settings.raw.load() ? 1 : 0,
        ctx.settings.skip_mask.load(), ctx.settings.refit_every.load(), ctx.settings.feedback.load(),
        ctx.settings.constrain.load(), static_cast<unsigned long long>(frames), per[0], per[1], per[2],
        static_cast<double>(mismatches) / static_cast<double>(frames), per[3], per[4], per[5],
        static_cast<unsigned long long>(ctx.rt_denoise.load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[1].load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[2].load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[3].load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[4].load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[5].load()),
        static_cast<unsigned long long>(ctx.rt_edit_fail[6].load()));
    *result = text;
    return true;
  }

  if (command == "rtprop") {
    ctx.prop_dump.Arm(ctx.frame.load() + 1);
    *result = "capturing next frame's depth-writing Prop/Terr draws -> shots/rtprop.txt & ReShade.log";
    return true;
  }

  if (command == "rtblas") {
    using BlasMode = RtBlasBatch::Mode;
    bool changed = false;
    if (arg == "native" || arg == "off" || arg == "0") {
      ctx.blas_batch.SetMode(BlasMode::kNative);
      changed = true;
    } else if (arg == "on" || arg == "groupbarriers" || arg == "barriers" || arg == "group" || arg == "scratch" ||
               arg == "1" || arg == "2" || arg == "3") {
      ctx.blas_batch.SetMode(BlasMode::kGroupBarriers);
      changed = true;
    } else if (arg == "reset") {
      ctx.blas_batch.ResetCounters();
    }
    if (!arg2.empty()) {
      const int cap = std::atoi(arg2.c_str());
      if (cap > 0) {
        ctx.blas_batch.SetGroupCap(static_cast<uint32_t>(cap));
        changed = true;
      }
    }
    if (changed) save();
    *result = "rtblas " + ctx.blas_batch.Status();
    return true;
  }

  if (command == "rttime") {
    if (arg == "on" || arg == "1") {
      ctx.timer.SetEnabled(true);
    } else if (arg == "off" || arg == "0") {
      ctx.timer.SetEnabled(false);
    } else if (arg == "hud") {
      if (arg2 == "on" || arg2 == "1") {
        ctx.timer.SetEnabled(true);
        ctx.timer.SetHudEnabled(true);
      } else if (arg2 == "off" || arg2 == "0") {
        ctx.timer.SetHudEnabled(false);
      }
    } else if (arg == "reset") {
      ctx.timer.ResetStats();
    } else if (arg == "dump") {
      *result = ctx.timer.FormatReport();
      return true;
    }
    *result = "rttime " + ctx.timer.Status();
    return true;
  }

  if (command == "cpuprof") {
    if (arg == "on" || arg == "1") {
      GlobalCpuProfiler().SetEnabled(true);
    } else if (arg == "off" || arg == "0") {
      GlobalCpuProfiler().SetEnabled(false);
    } else if (arg == "hud") {
      if (arg2 == "on" || arg2 == "1") {
        GlobalCpuProfiler().SetEnabled(true);
        GlobalCpuProfiler().SetHudEnabled(true);
      } else if (arg2 == "off" || arg2 == "0") {
        GlobalCpuProfiler().SetHudEnabled(false);
      }
    } else if (arg == "reset") {
      GlobalCpuProfiler().ResetStats();
    } else if (arg == "dump") {
      *result = GlobalCpuProfiler().FormatReport();
      return true;
    }
    *result = "cpuprof " + GlobalCpuProfiler().Status();
    return true;
  }

  if (command == "rtview") {
    if (!arg.empty()) {
      RtDebugView parsed = RtDebugView::kOff;
      if (RtDebugDisplay::ParseView(arg, &parsed)) {
        ctx.debug_view.store(parsed, std::memory_order_relaxed);
      }
    }
    const auto cur_view = ctx.debug_view.load(std::memory_order_relaxed);
    std::string extra_note;
    if (cur_view == RtDebugView::kMissing) {
      uint32_t st[RtExtraPass::kStatsCount] = {};
      if (ctx.extra_pass.TryGetStats(st) && st[0] > 0) {
        char buf[256];
        const double inv_all = 100.0 / static_cast<double>(st[0]);
        const double inv_near = st[2] > 0 ? (100.0 / static_cast<double>(st[2])) : 0.0;
        std::snprintf(
            buf, sizeof(buf),
            ", missing %.1f%% (<=100m %.1f%%: Grass %.1f%% Tree %.1f%% Char %.1f%% Terr %.1f%% Prop %.1f%% Oth %.1f%%)",
            st[1] * inv_all, st[3] * inv_near, st[11] * inv_near, st[12] * inv_near, st[13] * inv_near,
            st[14] * inv_near, st[15] * inv_near, st[10] * inv_near);
        extra_note = buf;
      }
    }
    *result = std::string("rtview ") + RtDebugDisplay::ViewName(cur_view) +
              " (options: off, sun-raw, ao-raw, mask, instances, hitdist, alpha, missing; extra dispatches " +
              std::to_string(ctx.extra_pass.dispatches.load()) + ", fails " +
              std::to_string(ctx.extra_pass.failures.load()) + extra_note + ")";
    return true;
  }

  if (command == "rtadd") {
    if (arg == "off" || arg == "0") {
      ctx.settings.add_static_props = false;
      save();
    } else if (arg == "props") {
      ctx.settings.add_static_props = true;
      if (!arg2.empty()) {
        if (arg2 == "off" || arg2 == "0") {
          ctx.settings.add_static_props = false;
        } else if (arg2 == "all") {
          ctx.settings.static_props_range = 0.0f;
          ctx.prop_blas.SetMaxDistance(0.0f);
        } else {
          const float raw = std::strtof(arg2.c_str(), nullptr);
          const float d = (raw <= 0.0f || raw >= RtPropBlas::kMaxRangeMeters)
                              ? 0.0f
                              : std::clamp(raw, RtPropBlas::kMinRangeMeters, RtPropBlas::kMaxRangeMeters);
          ctx.settings.static_props_range = d;
          ctx.prop_blas.SetMaxDistance(d);
        }
      }
      save();
    }
    *result = "rtadd " + ctx.tlas_add.Status();
    if (ctx.settings.add_static_props.load()) *result += " | " + ctx.prop_blas.Status();
    return true;
  }

  if (command == "rtprops") {
    if (!arg.empty()) {
      if (arg == "off" || arg == "0") {
        ctx.settings.add_static_props = false;
      } else if (arg == "on") {
        ctx.settings.add_static_props = true;
      } else if (arg == "terrain") {
        if (arg2 == "on" || arg2 == "1")
          ctx.settings.props_include_terrain = true;
        else if (arg2 == "off" || arg2 == "0")
          ctx.settings.props_include_terrain = false;
      } else if (arg == "offscreen") {
        if (arg2 == "on" || arg2 == "1") {
          ctx.settings.props_keep_offscreen = true;
          ctx.prop_blas.SetKeepOffscreen(true);
        } else if (arg2 == "off" || arg2 == "0") {
          ctx.settings.props_keep_offscreen = false;
          ctx.prop_blas.SetKeepOffscreen(false);
        }
      } else if (arg == "chunks") {
        if (arg2 == "on" || arg2 == "1") {
          ctx.settings.props_merge_chunks = true;
          ctx.prop_blas.SetMergeChunks(true);
        } else if (arg2 == "off" || arg2 == "0") {
          ctx.settings.props_merge_chunks = false;
          ctx.prop_blas.SetMergeChunks(false);
        }
      } else if (arg == "all") {
        ctx.settings.add_static_props = true;
        ctx.settings.static_props_range = 0.0f;
        ctx.prop_blas.SetMaxDistance(0.0f);
      } else {
        const float raw = std::strtof(arg.c_str(), nullptr);
        const float d = (raw <= 0.0f || raw >= RtPropBlas::kMaxRangeMeters)
                            ? 0.0f
                            : std::clamp(raw, RtPropBlas::kMinRangeMeters, RtPropBlas::kMaxRangeMeters);
        ctx.settings.add_static_props = true;
        ctx.settings.static_props_range = d;
        ctx.prop_blas.SetMaxDistance(d);
      }
      save();
    }
    *result = std::string("rtprops ") + (ctx.settings.add_static_props.load() ? "on" : "off") +
              " terrain=" + (ctx.settings.props_include_terrain.load() ? "on" : "off") +
              " offscreen=" + (ctx.settings.props_keep_offscreen.load() ? "on" : "off") +
              " chunks=" + (ctx.settings.props_merge_chunks.load() ? "on" : "off") + " | " + ctx.prop_blas.Status();
    return true;
  }

  if (command == "rtrange") {
    if (!arg.empty()) {
      if (arg == "off" || arg == "0") {
        ctx.settings.range_mode = 0;
      } else if (arg == "all") {
        ctx.settings.range_mode = 2;
      } else {
        const float metres = std::strtof(arg.c_str(), nullptr);
        if (metres <= 0.0f) {
          ctx.settings.range_mode = 0;
        } else {
          ctx.settings.range_meters = std::clamp(metres, 1.0f, 10000.0f);
          ctx.settings.range_mode = 1;
        }
      }
    }
    const int mode = ctx.settings.range_mode.load();
    char mode_text[32];
    if (mode == 2)
      std::snprintf(mode_text, sizeof(mode_text), "all");
    else if (mode == 1)
      std::snprintf(mode_text, sizeof(mode_text), "%.0fm", ctx.settings.range_meters.load());
    else
      std::snprintf(mode_text, sizeof(mode_text), "off");
    const RtRangeHook::FrameStats s = ctx.range_hook.LastFrame();
    char text[384];
    std::snprintf(text, sizeof(text),
                  "rtrange %s (hook %s): calls %u (ready %u, not-ready %u); native %u (cam %u, sun %u, both %u), "
                  "culled %u, forced %u, act+%u -> admitted %u vs TLAS %u instances",
                  mode_text, ctx.range_hook.status().c_str(), s.total, s.Ready(), s.not_ready, s.NativeAdmitted(),
                  s.native_cam, s.native_sun, s.native_both, s.culled, s.forced, s.act_extended, s.TotalAdmitted(),
                  ctx.as_schedule.last_tlas_instances.load());
    *result = text;
    return true;
  }

  if (command == "rtactivate") {
    if (!arg.empty()) {
      if (arg == "off" || arg == "0") {
        ctx.settings.rt_activate_range = 0.0f;
      } else {
        ctx.settings.rt_activate_range = std::clamp(std::strtof(arg.c_str(), nullptr), 60.0f, 600.0f);
      }
      save();
    }
    const float cur = ctx.settings.rt_activate_range.load();
    const RtRangeHook::FrameStats s = ctx.range_hook.LastFrame();
    char text[256];
    if (cur <= 0.0f) {
      std::snprintf(text, sizeof(text), "rtactivate off (hook %s): ready %u, act+%u, TLAS %u",
                    ctx.range_hook.activate_installed() ? "ok" : "unavailable", s.Ready(), s.act_extended,
                    ctx.as_schedule.last_tlas_instances.load());
    } else {
      std::snprintf(text, sizeof(text), "rtactivate %.0fm (hook %s): ready %u, act+%u, forced %u, TLAS %u", cur,
                    ctx.range_hook.activate_installed() ? "ok" : "unavailable", s.Ready(), s.act_extended, s.forced,
                    ctx.as_schedule.last_tlas_instances.load());
    }
    *result = text;
    return true;
  }

  if (command == "rtbake") {
    if (!arg.empty()) {
      if (arg == "off" || arg == "0") {
        ctx.settings.rt_bake_trees_dist = 0.0f;
      } else {
        ctx.settings.rt_bake_trees_dist = std::clamp(std::strtof(arg.c_str(), nullptr), 30.0f, 300.0f);
      }
      save();
    }
    const float cur = ctx.settings.rt_bake_trees_dist.load();
    const RtRangeHook::FrameStats s = ctx.range_hook.LastFrame();
    char text[256];
    if (cur <= 0.0f) {
      std::snprintf(text, sizeof(text), "rtbake off (hook %s)",
                    ctx.range_hook.bake_installed() ? "ok" : "unavailable");
    } else {
      std::snprintf(text, sizeof(text), "rtbake %.0fm (hook %s): %u frozen, %u live (%u skinned)", cur,
                    ctx.range_hook.bake_installed() ? "ok" : "unavailable", s.trees_baked, s.trees_live,
                    s.skinned_live);
    }
    *result = text;
    return true;
  }

  if (command == "rtlod") {
    if (arg == "reset") {
      ctx.settings.lod_dist_scale = 1.0f;
      ctx.settings.lod_force = -1;
      ctx.settings.lod_disable_crossfade = false;
      ctx.settings.rt_blas_lod_step = 0;
      ctx.settings.rt_blas_lod0_on_load = false;
    } else if (arg == "scale" && !arg2.empty()) {
      ctx.settings.lod_dist_scale = std::clamp(std::strtof(arg2.c_str(), nullptr), 0.25f, 4.0f);
    } else if (arg == "force" && !arg2.empty()) {
      if (arg2 == "off" || arg2 == "-1")
        ctx.settings.lod_force = -1;
      else
        ctx.settings.lod_force = std::clamp(std::atoi(arg2.c_str()), 0, 3);
    } else if (arg == "fade" && !arg2.empty()) {
      if (arg2 == "off" || arg2 == "0")
        ctx.settings.lod_disable_crossfade = true;
      else if (arg2 == "on" || arg2 == "1")
        ctx.settings.lod_disable_crossfade = false;
    } else if (arg == "rtblas" && !arg2.empty()) {
      ctx.settings.rt_blas_lod_step = std::clamp(std::atoi(arg2.c_str()), 0, 2);
    } else if (arg == "rtlod0" && !arg2.empty()) {
      if (arg2 == "on" || arg2 == "1")
        ctx.settings.rt_blas_lod0_on_load = true;
      else if (arg2 == "off" || arg2 == "0")
        ctx.settings.rt_blas_lod0_on_load = false;
    }
    const RtLodHook::Stats ls = RtLodHook::GetStats();
    char text[384];
    std::snprintf(text, sizeof(text),
                  "rtlod (%s): scale=%.2fx force=%d fade=%s rtblas=%d rtlod0=%s | loaded=%llu (lod0=%llu) switches=%llu",
                  ctx.lod_hook.status().c_str(), ctx.settings.lod_dist_scale.load(), ctx.settings.lod_force.load(),
                  ctx.settings.lod_disable_crossfade.load() ? "off" : "on", ctx.settings.rt_blas_lod_step.load(),
                  ctx.settings.rt_blas_lod0_on_load.load() ? "on" : "off",
                  static_cast<unsigned long long>(ls.rt_models_loaded),
                  static_cast<unsigned long long>(ls.rt_models_lod0),
                  static_cast<unsigned long long>(ls.rt_blas_lod_switches));
    *result = text;
    return true;
  }

  if (command == "rtrefl") {
    bool changed = false;
    if (arg == "on" || arg == "1") {
      ctx.settings.rt_refl = true;
      changed = true;
    } else if (arg == "off" || arg == "0") {
      ctx.settings.rt_refl = false;
      changed = true;
    } else if (arg == "blend" && !arg2.empty()) {
      ctx.settings.rt_refl_blend = std::clamp(std::strtof(arg2.c_str(), nullptr), 0.0f, 1.0f);
      changed = true;
    } else if (arg == "rough" && !arg2.empty()) {
      ctx.settings.rt_refl_max_roughness = std::clamp(std::strtof(arg2.c_str(), nullptr), 0.05f, 1.0f);
      changed = true;
    } else if (arg == "dist" && !arg2.empty()) {
      ctx.settings.rt_refl_max_dist = std::clamp(std::strtof(arg2.c_str(), nullptr), 20.0f, 500.0f);
      changed = true;
    } else if (arg == "hist" && !arg2.empty()) {
      ctx.settings.rt_refl_screen_history = (arg2 == "on" || arg2 == "1");
      changed = true;
    } else if (arg == "surf" && !arg2.empty()) {
      ctx.settings.rt_refl_surface_cache = (arg2 == "on" || arg2 == "1");
      changed = true;
    } else if (arg == "debug" && !arg2.empty()) {
      ctx.settings.rt_refl_debug_mode = std::clamp(std::atoi(arg2.c_str()), 0, 3);
    }
    if (changed) save();
    char text[256];
    std::snprintf(text, sizeof(text), "rtrefl: %s blend=%.2f max_rough=%.2f dist=%.0f m hist=%s surf=%s debug=%d",
                  ctx.settings.rt_refl.load() ? "on" : "off", ctx.settings.rt_refl_blend.load(),
                  ctx.settings.rt_refl_max_roughness.load(), ctx.settings.rt_refl_max_dist.load(),
                  ctx.settings.rt_refl_screen_history.load() ? "on" : "off",
                  ctx.settings.rt_refl_surface_cache.load() ? "on" : "off",
                  ctx.settings.rt_refl_debug_mode.load());
    *result = text;
    return true;
  }

  if (command == "rtao") {
    bool changed = false;
    if (arg == "on" || arg == "1") {
      ctx.settings.rt_ao = true;
      changed = true;
    } else if (arg == "off" || arg == "0") {
      ctx.settings.rt_ao = false;
      changed = true;
    } else if (arg == "radius" && !arg2.empty()) {
      ctx.settings.rt_ao_radius = std::clamp(std::strtof(arg2.c_str(), nullptr), 1.0f, 30.0f);
      changed = true;
    } else if (arg == "strength" && !arg2.empty()) {
      ctx.settings.rt_ao_strength = std::clamp(std::strtof(arg2.c_str(), nullptr), 0.0f, 1.0f);
      changed = true;
    } else if ((arg == "view" || arg == "debug") && !arg2.empty()) {
      ctx.settings.rt_ao_debug_mode = std::clamp(std::atoi(arg2.c_str()), 0, 1);
    }
    if (changed) save();
    char text[256];
    std::snprintf(text, sizeof(text), "rtao: %s radius=%.1fm strength=%.2f debug=%d",
                  ctx.settings.rt_ao.load() ? "on" : "off", ctx.settings.rt_ao_radius.load(),
                  ctx.settings.rt_ao_strength.load(),
                  ctx.settings.rt_ao_debug_mode.load());
    *result = text;
    return true;
  }

  if (command == "rtsun") {
    bool changed = false;
    if (arg == "on" || arg == "1") {
      ctx.settings.rt_sun = true;
      if (ctx.settings.rt_sun_vis_mode.load() == 0) ctx.settings.rt_sun_vis_mode = 2;
      changed = true;
    } else if (arg == "off" || arg == "0") {
      ctx.settings.rt_sun = false;
      changed = true;
    } else if (arg == "vis" && !arg2.empty()) {
      if (arg2 == "er" || arg2 == "0") ctx.settings.rt_sun_vis_mode = 0;
      else if (arg2 == "native" || arg2 == "1") ctx.settings.rt_sun_vis_mode = 1;
      else if (arg2 == "expanded" || arg2 == "2") ctx.settings.rt_sun_vis_mode = 2;
      changed = true;
    } else if ((arg == "soft" || arg == "deg") && !arg2.empty()) {
      ctx.settings.rt_sun_angular_deg = std::clamp(std::strtof(arg2.c_str(), nullptr), 0.0f, 3.0f);
      changed = true;
    } else if (arg == "dist" && !arg2.empty()) {
      if (arg2 == "all") {
        ctx.settings.rt_sun_max_dist = 0.0f;
      } else {
        const float raw = std::strtof(arg2.c_str(), nullptr);
        ctx.settings.rt_sun_max_dist = (raw <= 0.0f || raw >= 6000.0f) ? 0.0f : std::clamp(raw, 80.0f, 6000.0f);
      }
      changed = true;
    } else if (arg == "fill" && !arg2.empty()) {
      ctx.settings.rt_sun_drop_fake_fill = (arg2 == "drop" || arg2 == "off" || arg2 == "0");
      changed = true;
    } else if (arg == "debug" && !arg2.empty()) {
      ctx.settings.rt_sun_debug_mode = std::clamp(std::atoi(arg2.c_str()), 0, 2);
    }
    if (changed) save();
    static const char* const kVisNames[] = {"er", "native", "expanded"};
    const int vm = std::clamp(ctx.settings.rt_sun_vis_mode.load(), 0, 2);
    const float sun_dist = ctx.settings.rt_sun_max_dist.load();
    char dist_str[32];
    if (sun_dist <= 0.0f) {
      std::snprintf(dist_str, sizeof(dist_str), "all");
    } else {
      std::snprintf(dist_str, sizeof(dist_str), "%.0f m", sun_dist);
    }
    char text[256];
    std::snprintf(text, sizeof(text), "rtsun: %s vis=%s soft=%.2f deg dist=%s fill=%s dbg=%d",
                  ctx.settings.rt_sun.load() ? "on" : "off", kVisNames[vm],
                  ctx.settings.rt_sun_angular_deg.load(), dist_str,
                  ctx.settings.rt_sun_drop_fake_fill.load() ? "drop" : "keep",
                  ctx.settings.rt_sun_debug_mode.load());
    *result = text;
    return true;
  }

  if (command == "rtlocal") {
    bool changed = false;
    if (arg == "on" || arg == "1") {
      ctx.settings.rt_local = true;
      changed = true;
    } else if (arg == "off" || arg == "0") {
      ctx.settings.rt_local = false;
      changed = true;
    } else if (arg == "rays" && !arg2.empty()) {
      ctx.settings.rt_local_rays = std::clamp(std::atoi(arg2.c_str()), 1, 2);
      changed = true;
    } else if (arg == "vis" && !arg2.empty()) {
      ctx.settings.rt_local_trace_shadows = (arg2 == "on" || arg2 == "1");
    } else if ((arg == "view" || arg == "debug") && !arg2.empty()) {
      ctx.settings.rt_local_debug_mode = std::clamp(std::atoi(arg2.c_str()), 0, 3);
    }
    if (changed) save();
    char text[256];
    std::snprintf(text, sizeof(text), "rtlocal: %s rays=%d vis=%s view=%d",
                  ctx.settings.rt_local.load() ? "on" : "off", ctx.settings.rt_local_rays.load(),
                  ctx.settings.rt_local_trace_shadows.load() ? "on" : "off",
                  ctx.settings.rt_local_debug_mode.load());
    *result = text;
    return true;
  }

  if (command == "rttrans") {
    if (arg == "on" || arg == "1") {
      ctx.settings.rt_transmittance = true;
      save();
    } else if (arg == "off" || arg == "0") {
      ctx.settings.rt_transmittance = false;
      save();
    }
    *result = std::string("rttrans: ") + (ctx.settings.rt_transmittance.load() ? "on" : "off");
    return true;
  }

  return false;
}

}  // namespace erdlss
