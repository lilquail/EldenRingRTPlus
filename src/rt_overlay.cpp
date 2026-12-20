// Ray tracing controls and live GPU statistics for the ReShade overlay.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>

#include "rt_overlay.hpp"

#include "addon_config.hpp"
#include "cpu_prof.hpp"
#include "rt_as_schedule.hpp"
#include "rt_blas_batch.hpp"
#include "rt_debug_display.hpp"
#include "rt_envmap.hpp"
#include "rt_extra_pass.hpp"
#include "rt_hit_scene.hpp"
#include "rt_indirect.hpp"
#include "rt_local.hpp"
#include "rt_lod_hook.hpp"
#include "rt_prop_blas.hpp"
#include "rt_range_hook.hpp"
#include "rt_raygen_route.hpp"
#include "rt_settings.hpp"
#include "rt_sun.hpp"
#include "rt_timer.hpp"
#include "rt_tlas_add.hpp"

namespace erdlss {

namespace {

bool DrawWorldGeometrySection(RtSettings& settings, RtTlasAdd& tlas_add, RtPropBlas& prop_blas,
                              const RtRangeHook& range_hook, const RtTimer& timer) {
  bool changed = false;
  const bool add_props_state = settings.add_static_props.load();
  if (ImGui::TreeNode("Expanded World Geometry")) {
    bool add_props = add_props_state;
    if (ImGui::Checkbox("Include missing structures & props", &add_props)) {
      settings.add_static_props = add_props;
      changed = true;
    }
    ImGui::SetItemTooltip("Adds rigid buildings, props, and distant structures that Elden Ring omits from ray tracing "
                          "so shadows and ambient occlusion stay complete.");
    if (add_props) {
      ImGui::Indent();
      const float raw_d = settings.static_props_range.load();
      float ui_d = (raw_d <= 0.0f || raw_d >= RtPropBlas::kMaxRangeMeters) ? RtPropBlas::kMaxRangeMeters : raw_d;
      if (ImGui::SliderFloat("Expanded geometry range", &ui_d, RtPropBlas::kMinRangeMeters, RtPropBlas::kMaxRangeMeters,
                             ui_d >= RtPropBlas::kMaxRangeMeters - 0.5f ? "All (>=%.0f m)" : "%.0f m",
                             ImGuiSliderFlags_Logarithmic)) {
        const float store_d = (ui_d <= 0.0f || ui_d >= RtPropBlas::kMaxRangeMeters - 0.5f)
                                  ? 0.0f
                                  : std::clamp(ui_d, RtPropBlas::kMinRangeMeters, RtPropBlas::kMaxRangeMeters);
        settings.static_props_range = store_d;
        prop_blas.SetMaxDistance(store_d);
        changed = true;
      }
      ImGui::SetItemTooltip("Maximum distance around the camera to include extra static structures and props. "
                            "At or beyond 6000 m, all loaded static geometry is added (Balanced: 1000 m, Quality: All).");
      bool include_terrain = settings.props_include_terrain.load();
      if (ImGui::Checkbox("Include distant cliffs & towers", &include_terrain)) {
        settings.props_include_terrain = include_terrain;
        changed = true;
      }
      ImGui::SetItemTooltip("Also adds distant cliff faces and large masonry towers omitted by the game's ray-tracing "
                            "scene. Nearby terrain already covered by the game is not duplicated.");
      bool keep_offscreen = settings.props_keep_offscreen.load();
      if (ImGui::Checkbox("Keep off-screen geometry", &keep_offscreen)) {
        settings.props_keep_offscreen = keep_offscreen;
        prop_blas.SetKeepOffscreen(keep_offscreen);
        changed = true;
      }
      ImGui::SetItemTooltip("Remembers static structures you've looked past so buildings behind the camera still "
                            "cast shadows and block ambient light.");
      if (keep_offscreen) {
        bool merge_chunks = settings.props_merge_chunks.load();
        if (ImGui::Checkbox("Cluster static geometry", &merge_chunks)) {
          settings.props_merge_chunks = merge_chunks;
          prop_blas.SetMergeChunks(merge_chunks);
          changed = true;
        }
        ImGui::SetItemTooltip("Groups settled static geometry into spatial clusters to reduce CPU and GPU ray-tracing "
                              "overhead.");
      }
      const double cur_mb = static_cast<double>(prop_blas.cached_blas_bytes.load()) / (1024.0 * 1024.0);
      const double saved_mb = static_cast<double>(prop_blas.compacted_saved_bytes.load()) / (1024.0 * 1024.0);
      ImGui::TextDisabled("Props: +%u inst (%u off-screen; %u BLAS, %.2f MB, %u compacted -%.2f MB)",
                          prop_blas.last_injected_count.load(), prop_blas.last_offscreen_count.load(),
                          prop_blas.cached_blas_count.load(), cur_mb, prop_blas.compacted_count.load(), saved_mb);
      const uint32_t chunk_total = prop_blas.chunk_blas_count.load();
      if (chunk_total > 0) {
        const double chunk_mb = static_cast<double>(prop_blas.chunk_blas_bytes.load()) / (1024.0 * 1024.0);
        ImGui::TextDisabled("Clusters: %u/%u active (%u near 32m, %u mid 128m, %u far 256m; %u baked props, %.2f MB)",
                            prop_blas.last_chunk_emitted.load(), chunk_total, prop_blas.last_near_chunk_emitted.load(),
                            prop_blas.last_mid_chunk_emitted.load(), prop_blas.last_far_chunk_emitted.load(),
                            prop_blas.chunk_baked_members.load(), chunk_mb);
      }
      if (timer.Enabled()) {
        const auto ct = prop_blas.GetCpuTimings();
        ImGui::TextDisabled("Props CPU (avg): %.2f ms (sync %.2f, merge %.2f, emit %.2f, cap %.2f; max mesh %u)",
                            ct.total_ms, ct.sync_ms, ct.merge_ms, ct.emit_ms, ct.capture_ms, ct.max_bucket);
      }
      ImGui::Unindent();
    }

    if (range_hook.installed()) {
      if (range_hook.activate_installed() || range_hook.bake_installed()) {
        bool extend_rt = settings.rt_activate_range.load() > 0.0f || settings.rt_bake_trees_dist.load() > 0.0f;
        if (ImGui::Checkbox("Extend tree shadow range", &extend_rt)) {
          if (extend_rt) {
            if (range_hook.activate_installed() && settings.rt_activate_range.load() <= 0.0f)
              settings.rt_activate_range = 180.0f;
            if (range_hook.bake_installed() && settings.rt_bake_trees_dist.load() <= 0.0f)
              settings.rt_bake_trees_dist = 60.0f;
          } else {
            settings.rt_activate_range = 0.0f;
            settings.rt_bake_trees_dist = 0.0f;
          }
          changed = true;
        }
        ImGui::SetItemTooltip("Extends the distance at which trees cast real leaf shadows beyond the game's ~100 m "
                              "limit, and freezes wind updates on distant trees to keep GPU cost low.");
        if (extend_rt) {
          ImGui::Indent();
          if (range_hook.activate_installed()) {
            float act_m = settings.rt_activate_range.load();
            if (ImGui::SliderFloat("Tree shadow range", &act_m, 0.0f, 600.0f,
                                   act_m <= 0.0f ? "%.0f m (default)" : "%.0f m")) {
              if (act_m > 0.0f && act_m < 60.0f) act_m = 60.0f;
              settings.rt_activate_range = act_m;
              changed = true;
            }
            ImGui::SetItemTooltip("How far out trees and authored ray-tracing assets stay active for shadows.");
          }
          if (range_hook.bake_installed()) {
            float bake_m = settings.rt_bake_trees_dist.load();
            if (ImGui::SliderFloat("Freeze distant tree wind beyond", &bake_m, 0.0f, 300.0f,
                                   bake_m <= 0.0f ? "%.0f m (live wind)" : "%.0f m")) {
              if (bake_m > 0.0f && bake_m < 30.0f) bake_m = 30.0f;
              settings.rt_bake_trees_dist = bake_m;
              changed = true;
            }
            ImGui::SetItemTooltip("Stops updating wind deformation on ray-traced trees beyond this distance to save "
                                  "GPU time while keeping their leaf shadows. Characters and enemies always stay live.");
          }
          ImGui::Unindent();
        }
      }
      static const char* const kRangeModes[] = {"Off (game default)", "Radius around camera", "All loaded objects"};
      int range_mode = std::clamp(settings.range_mode.load(), 0, 2);
      if (ImGui::Combo("Game ray-tracing cull override (not recommended)", &range_mode, kRangeModes, 3)) {
        settings.range_mode = range_mode;
      }
      ImGui::SetItemTooltip("Not recommended — heavy on the CPU. Overrides Elden Ring's camera and sun culling for "
                            "ray-traced objects so loaded objects behind the camera or further away stay included.");
      if (range_mode == 1) {
        float meters = settings.range_meters.load();
        if (ImGui::SliderFloat("Range radius", &meters, 20.0f, 4000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic)) {
          settings.range_meters = meters;
        }
      }
      const RtRangeHook::FrameStats rs = range_hook.LastFrame();
      if (rs.act_extended > 0) {
        ImGui::TextDisabled("Gather: %u ready (%u native: cam %u/sun %u/both %u, %u culled, %u forced, %u not-ready, +%u act)",
                            rs.Ready(), rs.NativeAdmitted(), rs.native_cam, rs.native_sun, rs.native_both, rs.culled,
                            rs.forced, rs.not_ready, rs.act_extended);
      } else {
        ImGui::TextDisabled("Gather: %u ready (%u native: cam %u/sun %u/both %u, %u culled, %u forced, %u not-ready)",
                            rs.Ready(), rs.NativeAdmitted(), rs.native_cam, rs.native_sun, rs.native_both, rs.culled,
                            rs.forced, rs.not_ready);
      }
      if (settings.rt_bake_trees_dist.load() > 0.0f || rs.trees_baked > 0) {
        if (rs.trees_deferred > 0) {
          ImGui::TextDisabled("Baked trees: %u frozen, %u live, %u queued (%u skinned)", rs.trees_baked, rs.trees_live,
                              rs.trees_deferred, rs.skinned_live);
        } else {
          ImGui::TextDisabled("Baked trees: %u frozen, %u live (%u skinned)", rs.trees_baked, rs.trees_live,
                              rs.skinned_live);
        }
      }
    }

    if (const auto capacity = RtTlasAdd::ReservedInstances())
      ImGui::TextDisabled("ER TLAS capacity   %u instances", capacity);
    if (tlas_add.builds.load(std::memory_order_relaxed)) {
      ImGui::TextDisabled("TLAS instances   ER %u   Added %u   Omitted for space %u",
                          tlas_add.last_er_count.load(), tlas_add.last_added_count.load(),
                          tlas_add.last_omitted_count.load());
    }
    ImGui::TreePop();
  }
  return changed;
}

bool DrawPerfSection(RtSettings& settings, RtBlasBatch& batcher) {
  bool changed = false;
  if (ImGui::TreeNode("Ray-Tracing Performance")) {
    bool batch_blas = batcher.GetMode() != RtBlasBatch::Mode::kNative;
    if (ImGui::Checkbox("Batch animated geometry updates", &batch_blas)) {
      batcher.SetMode(batch_blas ? RtBlasBatch::Mode::kGroupBarriers : RtBlasBatch::Mode::kNative);
      changed = true;
    }
    ImGui::SetItemTooltip("Batches Elden Ring's animated ray-tracing geometry updates to cut GPU synchronization "
                          "overhead and improve frame times (recommended).");
    if (batch_blas) {
      int cap = static_cast<int>(batcher.GetGroupCap());
      if (ImGui::SliderInt("Geometry update batch size", &cap, 1, 256)) {
        batcher.SetGroupCap(static_cast<uint32_t>(cap));
        changed = true;
      }
      ImGui::SetItemTooltip("Maximum animated objects grouped into one GPU synchronization batch (default: 128).");
    }
    bool throttle_refits = settings.refit_every.load() > 1 || settings.dist_near.load() > 0.0f;
    if (ImGui::Checkbox("Reduce distant foliage update rate", &throttle_refits)) {
      if (throttle_refits) {
        if (settings.refit_every.load() <= 1) settings.refit_every = 2;
        if (settings.dist_near.load() <= 0.0f) settings.dist_near = 20.0f;
        if (settings.dist_far.load() < settings.dist_near.load())
          settings.dist_far = std::max(50.0f, settings.dist_near.load());
      } else {
        settings.refit_every = 1;
        settings.dist_near = 0.0f;
      }
      changed = true;
    }
    ImGui::SetItemTooltip("Updates wind animation on distant ray-traced foliage less often to save GPU time. "
                          "Characters, enemies, and nearby plants always update every frame.");
    if (throttle_refits) {
      ImGui::Indent();
      float near_m = settings.dist_near.load();
      float far_m = settings.dist_far.load();
      int every = static_cast<int>(settings.refit_every.load());
      if (ImGui::SliderFloat("Full-rate foliage distance", &near_m, 0.0f, 80.0f, "%.0f m")) {
        settings.dist_near = near_m;
        if (far_m < near_m) {
          far_m = near_m;
          settings.dist_far = far_m;
        }
        changed = true;
      }
      if (ImGui::SliderFloat("Far foliage distance", &far_m, near_m, 150.0f, "%.0f m")) {
        settings.dist_far = far_m;
        changed = true;
      }
      if (ImGui::SliderInt("Distant update interval", &every, 1, 8, "every %d frames")) {
        settings.refit_every = static_cast<uint32_t>(every);
        changed = true;
      }
      ImGui::Unindent();
    }
    ImGui::TreePop();
  }
  return changed;
}

}  // namespace

void DrawRtDiagnosticsControls(RtSettings& settings, RtTimer& timer, const RtEnvMap& rt_envmap,
                               const RtHitScene& rt_hit_scene, const RtIndirect& rt_indirect, const RtSun& rt_sun,
                               const RtLocal& rt_local, const RtExtraPass& extra_pass, const RtRangeHook& range_hook,
                               const RtLodHook& lod_hook, std::atomic<RtDebugView>& selected_view) {
  bool rt_time = timer.Enabled();
  if (ImGui::Checkbox("Live GPU profiler", &rt_time)) timer.SetEnabled(rt_time);
  ImGui::SetItemTooltip("Measures native rays, scene capture, acceleration structures, DLSS and total GPU time.");
  if (rt_time) {
    ImGui::SameLine();
    bool hud = timer.HudEnabled();
    if (ImGui::Checkbox("Floating HUD", &hud)) timer.SetHudEnabled(hud);
    ImGui::SetItemTooltip("Shows a compact always-on GPU profiler HUD in the top-right corner even when the ReShade "
                          "overlay is closed (remote: rttime hud on|off).");
  }
  bool cpu_prof = GlobalCpuProfiler().Enabled();
  if (ImGui::Checkbox("Live add-on CPU profiler", &cpu_prof)) GlobalCpuProfiler().SetEnabled(cpu_prof);
  ImGui::SetItemTooltip("Measures per-frame add-on CPU time across all threads (Avg/P95/Peak + traversal hitch "
                        "capture; remote: cpuprof on|off|hud|reset|dump). Zero cost when off.");
  if (cpu_prof) {
    ImGui::SameLine();
    bool cpu_hud = GlobalCpuProfiler().HudEnabled();
    if (ImGui::Checkbox("Floating HUD##cpu", &cpu_hud)) GlobalCpuProfiler().SetHudEnabled(cpu_hud);
    ImGui::SetItemTooltip("Shows a compact always-on CPU profiler & hitch HUD in the top-right corner even when "
                          "the ReShade overlay is closed (remote: cpuprof hud on|off).");
  }

  // Unified, mutually-exclusive fullscreen debug view selector covering all RT effects, scene RayQuery, and game masks.
  struct DebugOption {
    const char* label;
    int group;  // 0 = Off, 1 = Ray-Traced Effects, 2 = Scene & Game Masks
    RtDebugView view;
    int ao;
    int sun;
    int local;
    int refl;
  };
  static constexpr DebugOption kDebugOptions[] = {
      {"Off", 0, RtDebugView::kOff, 0, 0, 0, 0},
      {"AO: Occlusion only", 1, RtDebugView::kOff, 1, 0, 0, 0},
      {"Sun: Shadow visibility", 1, RtDebugView::kOff, 0, 1, 0, 0},
      {"Sun: Diff vs game shadows", 1, RtDebugView::kOff, 0, 2, 0, 0},
      {"Local Lights: Lighting only", 1, RtDebugView::kOff, 0, 0, 1, 0},
      {"Local Lights: Shadow visibility", 1, RtDebugView::kOff, 0, 0, 2, 0},
      {"Local Lights: Light count heatmap", 1, RtDebugView::kOff, 0, 0, 3, 0},
      {"Reflections: Raw specular", 1, RtDebugView::kOff, 0, 0, 0, 1},
      {"Reflections: Hit source", 1, RtDebugView::kOff, 0, 0, 0, 2},
      {"Reflections: Perfect mirror", 1, RtDebugView::kOff, 0, 0, 0, 3},
      {"Scene: TLAS instances", 2, RtDebugView::kInstances, 0, 0, 0, 0},
      {"Scene: Hit distance", 2, RtDebugView::kHitDist, 0, 0, 0, 0},
      {"Scene: Non-opaque layers", 2, RtDebugView::kAlpha, 0, 0, 0, 0},
      {"Scene: Missing from TLAS", 2, RtDebugView::kMissing, 0, 0, 0, 0},
      {"Game: Raw sun mask", 2, RtDebugView::kSunRaw, 0, 0, 0, 0},
      {"Game: Raw AO mask", 2, RtDebugView::kAoRaw, 0, 0, 0, 0},
      {"Game: Shadow mask (R=AO, G=Sun)", 2, RtDebugView::kMask, 0, 0, 0, 0},
  };
  const RtDebugView cur_view = selected_view.load(std::memory_order_relaxed);
  const int cur_ao = std::clamp(settings.rt_ao_debug_mode.load(std::memory_order_relaxed), 0, 1);
  const int cur_sun = std::clamp(settings.rt_sun_debug_mode.load(std::memory_order_relaxed), 0, 2);
  const int cur_local = std::clamp(settings.rt_local_debug_mode.load(std::memory_order_relaxed), 0, 3);
  const int cur_refl = std::clamp(settings.rt_refl_debug_mode.load(std::memory_order_relaxed), 0, 3);
  int active_idx = 0;
  for (int i = 1; i < static_cast<int>(IM_ARRAYSIZE(kDebugOptions)); ++i) {
    const auto& o = kDebugOptions[i];
    if ((o.view != RtDebugView::kOff && cur_view == o.view) || (o.ao && cur_ao == o.ao) ||
        (o.sun && cur_sun == o.sun) || (o.local && cur_local == o.local) || (o.refl && cur_refl == o.refl)) {
      active_idx = i;
      break;
    }
  }
  auto apply_debug = [&](const DebugOption& o) {
    selected_view.store(o.view, std::memory_order_relaxed);
    settings.rt_ao_debug_mode = o.ao;
    settings.rt_sun_debug_mode = o.sun;
    settings.rt_local_debug_mode = o.local;
    settings.rt_refl_debug_mode = o.refl;
  };
  if (ImGui::BeginCombo("Debug view", kDebugOptions[active_idx].label)) {
    int last_group = 0;
    for (int i = 0; i < static_cast<int>(IM_ARRAYSIZE(kDebugOptions)); ++i) {
      const auto& o = kDebugOptions[i];
      if (o.group != last_group) {
        ImGui::Separator();
        ImGui::TextDisabled(o.group == 1 ? "Ray-Traced Effects" : "Scene & Game Masks");
        last_group = o.group;
      }
      const bool selected = (i == active_idx);
      if (ImGui::Selectable(o.label, selected)) {
        apply_debug(o);
        active_idx = i;
      }
      if (selected) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::SetItemTooltip("Fullscreen ray-tracing diagnostic view (session-only, not saved; zero cost when Off). "
                        "Selecting any view automatically turns off other debug views.");
  if (active_idx != 0) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Off##dbg")) {
      apply_debug(kDebugOptions[0]);
      active_idx = 0;
    }
  }
  const auto& active_opt = kDebugOptions[active_idx];
  if (active_opt.ao && !settings.rt_ao.load(std::memory_order_relaxed)) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "  Enable Enhanced Ambient Occlusion to display this view.");
  } else if (active_opt.sun && !settings.rt_sun.load(std::memory_order_relaxed)) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "  Enable Sun Shadows to display this view.");
  } else if (active_opt.local && !settings.rt_local.load(std::memory_order_relaxed)) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "  Enable Local Light Shadows to display this view.");
  } else if (active_opt.refl && !settings.rt_refl.load(std::memory_order_relaxed)) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                       "  Enable Hybrid Glossy Reflections (Opaque) to display this view.");
  }
  if (active_opt.sun == 2) {
    ImGui::TextDisabled("  Gray=Match  Green=RT lit/ER dark  Red=RT dark/ER lit  Yellow=Fallback");
  } else if (active_opt.refl == 2) {
    ImGui::TextDisabled("  Black=Skipped/Sky  Blue=Sky Hit  Green=Screen Hist  Cyan=Off-Screen Lit  Orange=Dark");
  } else if (active_opt.refl == 3) {
    ImGui::TextDisabled(
        "  Deterministic reflect(-V, N), F0=1 on all opaques. Turn off Reuse on-screen lighting to inspect off-screen.");
  } else if (active_opt.view == RtDebugView::kMissing) {
    uint32_t st[RtExtraPass::kStatsCount] = {};
    if (extra_pass.TryGetStats(st) && st[0] > 0) {
      const double inv_all = 100.0 / static_cast<double>(st[0]);
      const double inv_near = st[2] > 0 ? (100.0 / static_cast<double>(st[2])) : 0.0;
      ImGui::Text("  Missing from TLAS: %.1f%% of scene   <=100m: %.1f%%", st[1] * inv_all, st[3] * inv_near);
      if (st[2] > 0) {
        ImGui::TextUnformatted("   <=100m:");
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.15f, 0.95f, 0.30f, 1.0f), "Grass %.1f%%", st[11] * inv_near);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.00f, 0.30f, 0.12f, 1.0f), "Prop %.1f%%", st[15] * inv_near);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.00f, 0.90f, 0.12f, 1.0f), "Tree %.1f%%", st[12] * inv_near);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.10f, 0.85f, 1.00f, 1.0f), "Terr %.1f%%", st[14] * inv_near);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.00f, 0.20f, 0.95f, 1.0f), "Chr %.1f%%", st[13] * inv_near);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.85f, 0.78f, 1.00f, 1.0f), "Oth %.1f%%", st[10] * inv_near);
      }
      ImGui::Text("   All: Grass %.1f%%  Prop %.1f%%  Tree %.1f%%  Terr %.1f%%  Chr %.1f%%  Oth %.1f%%",
                  st[5] * inv_all, st[9] * inv_all, st[6] * inv_all, st[8] * inv_all, st[7] * inv_all,
                  st[4] * inv_all);
    } else {
      ImGui::TextUnformatted("  Missing from TLAS: measuring... (Grn=Grass Red=Prop Yel=Tree Cyn=Terr Mag=Chr)");
    }
  }

  bool capture = settings.capture_scene.load();
  if (ImGui::Checkbox("Capture RT scene for diagnostics", &capture)) settings.capture_scene = capture;
  ImGui::SetItemTooltip("Collect geometry, alpha cutouts, sun and sky for this session. Adds GPU work.");

  if (lod_hook.any_installed() && ImGui::TreeNode("LOD debug controls")) {
    if (lod_hook.raster_installed()) {
      float lod_scale = settings.lod_dist_scale.load();
      if (ImGui::SliderFloat("Raster LOD distance scale", &lod_scale, 0.25f, 4.0f,
                             lod_scale == 1.0f ? "%.2fx (game default)" : "%.2fx")) {
        settings.lod_dist_scale = lod_scale;
      }
      ImGui::SetItemTooltip("Scales ER's PartsDrawParam raster LOD & crossfade distance (>1 pushes switches further "
                            "out, <1 pulls them closer; remote: rtlod scale <f>). Debug-only, not saved to INI.");
      static const char* const kForceLodNames[] = {"Off (game default)", "Force LOD0", "Force LOD1", "Force LOD2",
                                                   "Force LOD3"};
      int force_idx = std::clamp(settings.lod_force.load() + 1, 0, 4);
      if (ImGui::Combo("Raster LOD override", &force_idx, kForceLodNames, 5)) {
        settings.lod_force = force_idx - 1;
      }
      ImGui::SetItemTooltip("Forces a fixed raster LOD level across PartsDrawParam draws and zeroes crossfade weight "
                            "(clamped to each model's available LODs; remote: rtlod force off|0|1|2|3).");
      bool disable_fade = settings.lod_disable_crossfade.load();
      if (ImGui::Checkbox("Disable LOD crossfade", &disable_fade)) {
        settings.lod_disable_crossfade = disable_fade;
      }
      ImGui::SetItemTooltip("Snaps ER's dithered LOD crossfade at its 0.5 midpoint instead of drawing two LODs "
                            "simultaneously during transitions (remote: rtlod fade on|off).");
    }
    if (lod_hook.rt_set_lod_available() && range_hook.installed()) {
      static const char* const kRtBlasLodNames[] = {"Default (slot 0)", "Coarser (+1)", "Coarsest (+2)"};
      int rt_step = std::clamp(settings.rt_blas_lod_step.load(), 0, 2);
      if (ImGui::Combo("Native RT BLAS LOD", &rt_step, kRtBlasLodNames, 3)) {
        settings.rt_blas_lod_step = rt_step;
      }
      ImGui::SetItemTooltip("Live-switches ready native RT BLAS models to a coarser BLAS slot via GXRtBLAS::SetLod "
                            "(remote: rtlod rtblas 0|1|2).");
    }
    if (lod_hook.rt_create_installed()) {
      bool rt_lod0 = settings.rt_blas_lod0_on_load.load();
      if (ImGui::Checkbox("Build native RT BLAS from LOD0 (on load)", &rt_lod0)) {
        settings.rt_blas_lod0_on_load = rt_lod0;
      }
      ImGui::SetItemTooltip("Overrides ER's start_lod=1 rule in GXRtModelRes::CreateFromFlver so newly loaded "
                            "multi-LOD models (e.g. after fast travel) build their RT BLAS from FLVER LOD0 "
                            "(remote: rtlod rtlod0 on|off).");
    }
    const RtLodHook::Stats ls = RtLodHook::GetStats();
    ImGui::TextDisabled("RT models loaded: %llu (%llu with LOD0)   live BLAS switches: %llu",
                        static_cast<unsigned long long>(ls.rt_models_loaded),
                        static_cast<unsigned long long>(ls.rt_models_lod0),
                        static_cast<unsigned long long>(ls.rt_blas_lod_switches));
    if (ImGui::Button("Reset LOD debug")) {
      settings.lod_dist_scale = 1.0f;
      settings.lod_force = -1;
      settings.lod_disable_crossfade = false;
      settings.rt_blas_lod_step = 0;
      settings.rt_blas_lod0_on_load = false;
    }
    ImGui::TreePop();
  }

  if (ImGui::TreeNode("RT Module Status")) {
    ImGui::TextDisabled("AO / Refl: %s", rt_indirect.Status().c_str());
    ImGui::TextDisabled("Sun: %s", rt_sun.Status().c_str());
    ImGui::TextDisabled("Local: %s", rt_local.Status().c_str());
    ImGui::TextDisabled("EnvMap: %s", rt_envmap.Status().c_str());
    ImGui::TextDisabled("HitScene: %s", rt_hit_scene.Status().c_str());
    ImGui::TreePop();
  }
}

bool DrawRtBasicControls(RtSettings& settings, RtBlasBatch& batcher, RtPropBlas& prop_blas, RtIndirect& rt_indirect,
                         bool game_rt_active) {
  bool changed = false;

  if (!game_rt_active) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                       "Game Ray Tracing is off — enable Ray Tracing Quality in graphics settings.");
  }

  // Non-locking RT Quality preset selector: applying a preset updates individual settings while leaving every
  // toggle and expandable setting freely editable (any manual edit switches the display to "Custom").
  static const char* const kPresetLabels[] = {"Performance", "Balanced", "Quality", "Custom"};
  const RtQualityPreset cur_preset = DetectRtQualityPreset(settings, batcher);
  const int cur_idx = static_cast<int>(cur_preset);
  if (ImGui::BeginCombo("Quality", kPresetLabels[cur_idx])) {
    for (int i = 0; i < 3; ++i) {
      const bool selected = (cur_idx == i);
      if (ImGui::Selectable(kPresetLabels[i], selected)) {
        ApplyRtQualityPreset(static_cast<RtQualityPreset>(i), settings, batcher, prop_blas);
        changed = true;
      }
      if (selected) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::SetItemTooltip("Quickly configures the Vanilla+ RT stack while leaving every individual toggle and setting "
                        "editable (independent of DLSS render scale):\n"
                        "  Performance: Enhanced AO + Soft Sun Shadows + 120 m trees + 250 m expanded geometry\n"
                        "  Balanced:    All effects on + 180 m trees + 1000 m expanded geometry (recommended)\n"
                        "  Quality:     Extended Reflections + 250 m trees + unlimited geometry + 2 local rays/px");

  auto expand_arrow = [](const char* id, bool& open) {
    if (ImGui::ArrowButton(id, open ? ImGuiDir_Down : ImGuiDir_Right)) open = !open;
    ImGui::SetItemTooltip(open ? "Hide settings" : "Expand settings");
    ImGui::SameLine();
  };
  auto section_divider = []() {
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
  };
  const float indent_w = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x;
  auto draw_expanded = [&](bool open, auto&& body) {
    if (!open) return;
    const float guide_x = ImGui::GetCursorScreenPos().x + ImGui::GetFrameHeight() * 0.5f;
    const float guide_y0 = ImGui::GetCursorScreenPos().y + 1.0f;
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    ImGui::Indent(indent_w);
    body();
    ImGui::Unindent(indent_w);
    const float guide_y1 = ImGui::GetCursorScreenPos().y - ImGui::GetStyle().ItemSpacing.y;
    if (guide_y1 > guide_y0) {
      ImGui::GetWindowDrawList()->AddLine(ImVec2(guide_x, guide_y0), ImVec2(guide_x, guide_y1),
                                          ImGui::GetColorU32(ImGuiCol_Separator), 1.5f);
    }
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
  };

  section_divider();

  // 1. Enhanced Ambient Occlusion
  static bool s_ao_open = false;
  expand_arrow("##ao_exp", s_ao_open);
  bool ao_on = settings.rt_ao.load();
  if (ImGui::Checkbox("Enhanced Ambient Occlusion", &ao_on)) {
    settings.rt_ao = ao_on;
    changed = true;
  }
  ImGui::SetItemTooltip("Full-resolution ray-traced ambient occlusion with alpha-tested foliage support. "
                        "Automatically disables the game's half-resolution RTAO pass and denoiser while active.");
  draw_expanded(s_ao_open, [&]() {
    float radius = settings.rt_ao_radius.load();
    if (ImGui::SliderFloat("Occlusion radius", &radius, 1.0f, 30.0f, "%.1f m", ImGuiSliderFlags_Logarithmic)) {
      settings.rt_ao_radius = std::clamp(radius, 1.0f, 30.0f);
      changed = true;
    }
    ImGui::SetItemTooltip("Base distance rays search for nearby geometry that blocks ambient light (automatically "
                          "scales up to 150 m on distant cliffs, castles, and mountains).");
    float strength_pct = settings.rt_ao_strength.load() * 100.0f;
    if (ImGui::SliderFloat("Occlusion strength", &strength_pct, 0.0f, 100.0f, "%.0f%%")) {
      settings.rt_ao_strength = std::clamp(strength_pct * 0.01f, 0.0f, 1.0f);
      changed = true;
    }
    ImGui::SetItemTooltip("Darkening depth in tight crevices and under foliage (100%% is full crevice darkening).");
  });

  section_divider();

  // 2. Sun Shadows
  static bool s_sun_open = false;
  expand_arrow("##sun_exp", s_sun_open);
  bool sun_on = settings.rt_sun.load();
  if (ImGui::Checkbox("Sun Shadows", &sun_on)) {
    settings.rt_sun = sun_on;
    if (sun_on && settings.rt_sun_vis_mode.load() == 0) settings.rt_sun_vis_mode = 2;
    changed = true;
  }
  ImGui::SetItemTooltip("Soft contact-hardening solar disk shadows and physical specular highlights using the game's "
                        "sun direction, color, and regional grading. Automatically disables the game's native sun "
                        "shadow pass and denoiser while ray-tracing shadows.");
  draw_expanded(s_sun_open, [&]() {
    static const char* const kSunVisModes[] = {
        "Game shadow mask",
        "RT (game geometry)",
        "RT (expanded geometry)",
    };
    int vis_mode = std::clamp(settings.rt_sun_vis_mode.load(), 0, 2);
    if (ImGui::Combo("Shadow source", &vis_mode, kSunVisModes, 3)) {
      settings.rt_sun_vis_mode = vis_mode;
      changed = true;
    }
    ImGui::SetItemTooltip("Choose Elden Ring's existing shadow mask, ray-traced shadows from game geometry only, "
                          "or ray-traced shadows including expanded structures and props.");
    if (vis_mode > 0) {
      float diam = settings.rt_sun_angular_deg.load();
      if (ImGui::SliderFloat("Shadow softness", &diam, 0.0f, 3.0f, diam <= 0.005f ? "%.2f deg (hard)" : "%.2f deg")) {
        settings.rt_sun_angular_deg = std::clamp(diam, 0.0f, 3.0f);
        changed = true;
      }
      ImGui::SetItemTooltip("Angular width of the sun disk (0.53 deg matches the real sun for natural contact-hardening "
                            "soft shadows; 0.00 deg produces razor-sharp shadows).");
      const float raw_sun_d = settings.rt_sun_max_dist.load();
      float ui_sun_d = (raw_sun_d <= 0.0f || raw_sun_d >= 6000.0f) ? 6000.0f : raw_sun_d;
      if (ImGui::SliderFloat("Sun shadow distance", &ui_sun_d, 80.0f, 6000.0f,
                             ui_sun_d >= 5999.5f ? "All (>=%.0f m)" : "%.0f m", ImGuiSliderFlags_Logarithmic)) {
        settings.rt_sun_max_dist = (ui_sun_d <= 0.0f || ui_sun_d >= 5999.5f) ? 0.0f : std::clamp(ui_sun_d, 80.0f, 6000.0f);
        changed = true;
      }
      ImGui::SetItemTooltip("Maximum distance sun shadow rays trace for occluding geometry. "
                            "At or beyond 6000 m, rays trace across the entire world (default: All).");
    }
    bool drop_fill = settings.rt_sun_drop_fake_fill.load();
    if (ImGui::Checkbox("Remove artificial shadow fill", &drop_fill)) {
      settings.rt_sun_drop_fake_fill = drop_fill;
      changed = true;
    }
    ImGui::SetItemTooltip("Removes Elden Ring's unshadowed directional fill lights and shadow tint for deeper, "
                          "more physically grounded shadows (on by default).");
  });

  section_divider();

  // 3. Local Light Shadows
  static bool s_local_open = false;
  expand_arrow("##local_exp", s_local_open);
  bool local_on = settings.rt_local.load();
  if (ImGui::Checkbox("Local Light Shadows", &local_on)) {
    settings.rt_local = local_on;
    changed = true;
  }
  ImGui::SetItemTooltip("Ray-traced shadows for torches, lanterns, braziers, and spell lights while preserving "
                        "Elden Ring's original light intensity and falloff.");
  draw_expanded(s_local_open, [&]() {
    int rays = std::clamp(settings.rt_local_rays.load(), 1, 2);
    if (ImGui::SliderInt("Shadow rays per pixel", &rays, 1, 2)) {
      settings.rt_local_rays = std::clamp(rays, 1, 2);
      changed = true;
    }
    ImGui::SetItemTooltip("1 ray is fastest and works well with DLSS Ray Reconstruction; 2 rays reduce noise where "
                          "several torches, braziers, or spells overlap.");
  });

  section_divider();

  // 4. Hybrid Glossy Reflections (Opaque)
  static bool s_refl_open = false;
  expand_arrow("##refl_exp", s_refl_open);
  bool refl_on = settings.rt_refl.load();
  if (ImGui::Checkbox("Hybrid Glossy Reflections (Opaque)", &refl_on)) {
    settings.rt_refl = refl_on;
    changed = true;
  }
  ImGui::SetItemTooltip("Hybrid screen-space + ray-traced glossy specular lighting on opaque surfaces (wet stone, "
                        "armor, metal, marble; does not affect water).\n"
                        "Uses previous-frame screen lighting for on-screen detail and simplified cached/lit geometry "
                        "off-screen — not full 1:1 mirror RT reflections.");
  draw_expanded(s_refl_open, [&]() {
    float blend_pct = settings.rt_refl_blend.load() * 100.0f;
    if (ImGui::SliderFloat("Reflection strength", &blend_pct, 0.0f, 100.0f, "%.0f%%")) {
      settings.rt_refl_blend = std::clamp(blend_pct * 0.01f, 0.0f, 1.0f);
      changed = true;
    }
    ImGui::SetItemTooltip("Blends hybrid glossy reflections over Elden Ring's default environment reflections.");
    float max_rough = settings.rt_refl_max_roughness.load();
    if (ImGui::SliderFloat("Maximum surface roughness", &max_rough, 0.05f, 1.0f,
                           max_rough >= 0.995f ? "%.2f (all)" : "%.2f")) {
      settings.rt_refl_max_roughness = std::clamp(max_rough, 0.05f, 1.0f);
      changed = true;
    }
    ImGui::SetItemTooltip("Only traces reflections on surfaces smoother than this cutoff. Lower values save GPU time "
                          "on rough stone and dirt; 1.00 traces every opaque surface.");
    float max_d = settings.rt_refl_max_dist.load();
    if (ImGui::SliderFloat("Reflection distance", &max_d, 20.0f, 500.0f, "%.0f m", ImGuiSliderFlags_Logarithmic)) {
      settings.rt_refl_max_dist = std::clamp(max_d, 20.0f, 500.0f);
      changed = true;
    }
    ImGui::SetItemTooltip("Maximum distance reflection rays travel before falling back to the sky.");
    bool hist = settings.rt_refl_screen_history.load();
    if (ImGui::Checkbox("Reuse on-screen lighting", &hist)) {
      settings.rt_refl_screen_history = hist;
      changed = true;
    }
    ImGui::SetItemTooltip("Reuses the previous frame's rendered image when a reflection ray hits a surface currently "
                          "visible on screen (provides full detail for characters, torches, effects, and textures).");
    bool surf = settings.rt_refl_surface_cache.load();
    if (ImGui::Checkbox("Off-screen surface cache", &surf)) {
      settings.rt_refl_surface_cache = surf;
      changed = true;
    }
    ImGui::SetItemTooltip("Caches simplified surface colors and glowing details from geometry you've looked at so "
                          "off-screen glossy hits keep approximate bounce color and glow.");
    if (ImGui::SmallButton("Clear reflection caches")) rt_indirect.RequestClearCaches();
  });

  section_divider();

  // 5. Foliage & Cloth Translucency (aligned with the checkboxes above)
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + indent_w);
  bool trans_on = settings.rt_transmittance.load();
  if (ImGui::Checkbox("Foliage & Cloth Translucency", &trans_on)) {
    settings.rt_transmittance = trans_on;
    changed = true;
  }
  ImGui::SetItemTooltip("Ray-traced backlit sunlight and torch light transmission through leaves, grass, banners, "
                        "and thin surfaces (requires Sun Shadows or Local Light Shadows).");
  ImGui::Dummy(ImVec2(0.0f, 2.0f));

  return changed;
}

bool DrawRtAdvancedControls(RtSettings& settings, RtBlasBatch& batcher, RtTimer& timer, RtTlasAdd& tlas_add,
                            RtPropBlas& prop_blas, const RtRangeHook& range_hook) {
  bool changed = false;
  changed |= DrawWorldGeometrySection(settings, tlas_add, prop_blas, range_hook, timer);
  changed |= DrawPerfSection(settings, batcher);
  return changed;
}

namespace {

ImU32 HeatColorU32(double ms) {
  if (ms >= 3.0) return IM_COL32(235, 80, 70, 235);
  if (ms >= 1.5) return IM_COL32(240, 155, 60, 235);
  if (ms >= 0.5) return IM_COL32(225, 210, 75, 235);
  return IM_COL32(95, 205, 125, 235);
}

ImVec4 HeatColorVec4(double ms) {
  if (ms >= 3.0) return ImVec4(0.95f, 0.36f, 0.32f, 1.0f);
  if (ms >= 1.5) return ImVec4(0.96f, 0.65f, 0.28f, 1.0f);
  if (ms >= 0.5) return ImVec4(0.92f, 0.85f, 0.35f, 1.0f);
  return ImVec4(0.55f, 0.86f, 0.62f, 1.0f);
}

ImU32 CategoryColorU32(RtStageCategory cat) {
  switch (cat) {
    case RtStageCategory::kAsGeom: return IM_COL32(85, 165, 245, 230);    // blue
    case RtStageCategory::kRays: return IM_COL32(70, 210, 210, 230);      // cyan
    case RtStageCategory::kScene: return IM_COL32(245, 165, 65, 230);  // gold/orange
    case RtStageCategory::kAddon: return IM_COL32(180, 125, 245, 230);    // violet
    default: return IM_COL32(130, 130, 130, 230);
  }
}

void DrawStackedBar(ImDrawList* dl, ImVec2 pos, float width, float height, const RtTimer::Timings& t) {
  dl->AddRectFilled(pos, ImVec2(pos.x + width, pos.y + height), IM_COL32(32, 34, 40, 220), 3.0f);
  const double total =
      t.frame_gpu_ms > 0.05 ? t.frame_gpu_ms : (t.measured_union_ms > 0.05 ? t.measured_union_ms : 1.0);
  double cat_sum = 0.0;
  for (uint32_t c = 0; c < RtTimer::kCategoryCount; ++c) cat_sum += t.category_ms[c];
  const double scale =
      (cat_sum > t.measured_union_ms && cat_sum > 1e-6) ? (t.measured_union_ms / cat_sum) : 1.0;

  float x = pos.x;
  for (uint32_t c = 0; c < RtTimer::kCategoryCount; ++c) {
    const float w = static_cast<float>((t.category_ms[c] * scale / total) * width);
    if (w >= 0.5f) {
      const float x1 = (std::min)(pos.x + width, x + w);
      dl->AddRectFilled(ImVec2(x, pos.y), ImVec2(x1, pos.y + height),
                        CategoryColorU32(static_cast<RtStageCategory>(c)), 0.0f);
      x = x1;
    }
  }
  if (t.other_gpu_ms > 0.01 && x < pos.x + width) {
    dl->AddRectFilled(ImVec2(x, pos.y), ImVec2(pos.x + width, pos.y + height), IM_COL32(85, 90, 102, 200), 0.0f);
  }
  dl->AddRect(pos, ImVec2(pos.x + width, pos.y + height), IM_COL32(110, 115, 130, 160), 3.0f);
}

}  // namespace

void DrawGpuProfilerPanel(RtTimer& timer, double cpu_frame_ms, const std::filesystem::path& dump_dir) {
  if (!timer.Enabled()) return;
  const RtTimer::Timings t = timer.GetTimings();
  if (t.samples == 0) {
    ImGui::TextUnformatted("  GPU Profiler: measuring...");
    return;
  }

  static bool sort_hottest = true;
  static bool hide_idle = true;
  static std::string last_dump_msg;

  const double fps = t.frame_gpu_ms > 0.05 ? (1000.0 / t.frame_gpu_ms) : 0.0;
  const double denom = t.frame_gpu_ms > 0.05 ? t.frame_gpu_ms : (t.total_ms > 0.05 ? t.total_ms : 1.0);
  const double measured_pct = 100.0 * t.measured_union_ms / denom;

  ImGui::Separator();
  ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f),
                     "GPU Profiler  (%u frames)%s", t.samples,
                     t.last_dropped != 0 ? "  [queries full]" : "");

  if (t.frame_gpu_ms > 0.05) {
    ImGui::Text("  GPU Frame: %.2f ms (%.1f fps)   P95: %.2f ms   Peak: %.2f ms",
                t.frame_gpu_ms, fps, t.frame_gpu_p95_ms, t.frame_gpu_max_ms);
    ImGui::Text("  Measured: %.2f ms (%.0f%%)   Game/Other: %.2f ms   CPU: %.2f ms",
                t.measured_union_ms, measured_pct, t.other_gpu_ms, cpu_frame_ms);
  } else {
    ImGui::Text("  Measured GPU: %.2f ms (union %.2f ms)   CPU: %.2f ms",
                t.total_ms, t.measured_union_ms, cpu_frame_ms);
  }

  // Stacked category composition bar + legend.
  {
    const float bar_w = (std::max)(180.0f, ImGui::GetContentRegionAvail().x - 8.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    DrawStackedBar(ImGui::GetWindowDrawList(), p, bar_w, 12.0f, t);
    ImGui::Dummy(ImVec2(bar_w, 14.0f));
    ImGui::TextDisabled("  AS %.2f  |  Rays %.2f  |  Scene %.2f  |  DLSS+AddOn %.2f  |  Game %.2f ms",
                        t.category_ms[0], t.category_ms[1], t.category_ms[2], t.category_ms[3], t.other_gpu_ms);
  }

  // Live 120-frame GPU frame-time sparkline.
  if (t.history_count >= 2) {
    const float ceil_ms = (std::max)(20.0f, static_cast<float>(t.frame_gpu_max_ms * 1.15));
    char overlay_txt[64];
    std::snprintf(overlay_txt, sizeof(overlay_txt), "last %.2f ms  (scale 0..%.0f ms)",
                  t.frame_gpu_last_ms, ceil_ms);
    ImGui::PlotLines("##gpu_frame_graph", t.frame_history_ms.data(), static_cast<int>(t.history_count), 0,
                     overlay_txt, 0.0f, ceil_ms, ImVec2(-1.0f, 44.0f));
  }

  // Controls row.
  if (ImGui::RadioButton("Hottest", sort_hottest)) sort_hottest = true;
  ImGui::SameLine();
  if (ImGui::RadioButton("Grouped", !sort_hottest)) sort_hottest = false;
  ImGui::SameLine();
  ImGui::Checkbox("Hide idle", &hide_idle);
  ImGui::SameLine();
  bool hud = timer.HudEnabled();
  if (ImGui::Checkbox("HUD", &hud)) timer.SetHudEnabled(hud);
  ImGui::SameLine();
  if (ImGui::SmallButton("Reset")) {
    timer.ResetStats();
    last_dump_msg.clear();
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Dump")) {
    std::error_code ec;
    std::filesystem::create_directories(dump_dir, ec);
    const std::filesystem::path out_path = dump_dir / L"gpu_timings.txt";
    std::ofstream f(out_path, std::ios::trunc);
    if (f) {
      f << timer.FormatReport(cpu_frame_ms);
      last_dump_msg = "Saved shots/gpu_timings.txt";
    } else {
      last_dump_msg = "Dump failed";
    }
  }
  if (!last_dump_msg.empty()) {
    ImGui::SameLine();
    ImGui::TextDisabled("%s", last_dump_msg.c_str());
  }

  const double bar_scale_ms = (std::max)(4.0, t.frame_gpu_ms > 0.05 ? t.frame_gpu_ms * 0.5 : t.total_ms * 0.5);

  auto draw_stage_row = [&](const char* label, double avg_ms, double p95_ms, double max_ms, float calls, ImU32 bar_col,
                            bool is_other) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (is_other)
      ImGui::TextDisabled("%s", label);
    else
      ImGui::TextUnformatted(label);

    ImGui::TableNextColumn();
    if (calls >= 0.05f)
      ImGui::TextDisabled("%.0fx", calls);
    else
      ImGui::TextDisabled("-");

    ImGui::TableNextColumn();
    const ImVec2 bp = ImGui::GetCursorScreenPos();
    const float max_bw = 64.0f;
    const float bh = 10.0f;
    ImDrawList* const dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(bp.x, bp.y + 3.0f), ImVec2(bp.x + max_bw, bp.y + 3.0f + bh),
                      IM_COL32(36, 38, 44, 180), 2.0f);
    const float fill = static_cast<float>(std::clamp(avg_ms / bar_scale_ms, 0.0, 1.0)) * max_bw;
    if (fill >= 1.0f) {
      dl->AddRectFilled(ImVec2(bp.x, bp.y + 3.0f), ImVec2(bp.x + fill, bp.y + 3.0f + bh), bar_col, 2.0f);
    }
    ImGui::Dummy(ImVec2(max_bw, bh + 4.0f));

    ImGui::TableNextColumn();
    if (is_other)
      ImGui::TextDisabled("%5.2f", avg_ms);
    else
      ImGui::TextColored(HeatColorVec4(avg_ms), "%5.2f", avg_ms);

    ImGui::TableNextColumn();
    if (p95_ms > 0.0)
      ImGui::TextDisabled("%5.2f", p95_ms);
    else
      ImGui::TextDisabled("  -  ");

    ImGui::TableNextColumn();
    if (max_ms > 0.0)
      ImGui::TextDisabled("%5.2f", max_ms);
    else
      ImGui::TextDisabled("  -  ");

    ImGui::TableNextColumn();
    ImGui::TextDisabled("%4.1f%%", 100.0 * avg_ms / denom);
  };

  if (ImGui::BeginTable("##gpu_prof_table", 7,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit)) {
    ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("N", ImGuiTableColumnFlags_WidthFixed, 28.0f);
    ImGui::TableSetupColumn("Load", ImGuiTableColumnFlags_WidthFixed, 68.0f);
    ImGui::TableSetupColumn("Avg", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("P95", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("Peak", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("%", ImGuiTableColumnFlags_WidthFixed, 40.0f);
    ImGui::TableHeadersRow();

    if (sort_hottest) {
      std::array<uint32_t, RtTimer::kStageCount> order{};
      for (uint32_t i = 0; i < RtTimer::kStageCount; ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return t.stage_ms[a] > t.stage_ms[b]; });
      for (uint32_t s : order) {
        if (hide_idle && t.stage_ms[s] < 0.01 && t.stage_max_ms[s] < 0.05) continue;
        draw_stage_row(RtTimer::StageLabel(static_cast<RtStage>(s)), t.stage_ms[s], t.stage_p95_ms[s],
                       t.stage_max_ms[s], t.stage_calls[s], HeatColorU32(t.stage_ms[s]), false);
      }
      if (t.frame_gpu_ms > 0.05 && (!hide_idle || t.other_gpu_ms >= 0.01)) {
        draw_stage_row("Game Raster / Fog / Post", t.other_gpu_ms, 0.0, 0.0, 0.0f, IM_COL32(100, 108, 125, 220), true);
      }
    } else {
      for (uint32_t c = 0; c < RtTimer::kCategoryCount; ++c) {
        const auto cat = static_cast<RtStageCategory>(c);
        bool any = false;
        for (uint32_t s = 0; s < RtTimer::kStageCount; ++s) {
          if (RtTimer::StageCategory(static_cast<RtStage>(s)) != cat) continue;
          if (!hide_idle || t.stage_ms[s] >= 0.01 || t.stage_max_ms[s] >= 0.05) {
            any = true;
            break;
          }
        }
        if (!any) continue;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.75f, 0.85f, 1.0f, 1.0f), "[%s]", RtTimer::CategoryLabel(cat));
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.75f, 0.85f, 1.0f, 1.0f), "%5.2f", t.category_ms[c]);
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TextDisabled("%4.1f%%", 100.0 * t.category_ms[c] / denom);

        for (uint32_t s = 0; s < RtTimer::kStageCount; ++s) {
          if (RtTimer::StageCategory(static_cast<RtStage>(s)) != cat) continue;
          if (hide_idle && t.stage_ms[s] < 0.01 && t.stage_max_ms[s] < 0.05) continue;
          draw_stage_row(RtTimer::StageLabel(static_cast<RtStage>(s)), t.stage_ms[s], t.stage_p95_ms[s],
                         t.stage_max_ms[s], t.stage_calls[s], CategoryColorU32(cat), false);
        }
      }
      if (t.frame_gpu_ms > 0.05) {
        draw_stage_row("Game Raster / Fog / Post", t.other_gpu_ms, 0.0, 0.0, 0.0f, IM_COL32(100, 108, 125, 220), true);
      }
    }
    ImGui::EndTable();
  }
}

float DrawGpuProfilerHud(const RtTimer& timer, double cpu_frame_ms, bool rt_plus) {
  if (!timer.Enabled() || !timer.HudEnabled()) return 0.0f;
  ImDrawList* const dl = ImGui::GetBackgroundDrawList();
  if (dl == nullptr) return 0.0f;
  const ImVec2 disp = ImGui::GetIO().DisplaySize;
  if (disp.x < 360.0f || disp.y < 240.0f) return 0.0f;

  const RtTimer::Timings t = timer.GetTimings();
  if (t.samples == 0) return 0.0f;

  // Collect top active passes sorted by avg ms.
  std::array<uint32_t, RtTimer::kStageCount> order{};
  for (uint32_t i = 0; i < RtTimer::kStageCount; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return t.stage_ms[a] > t.stage_ms[b]; });
  std::vector<uint32_t> shown;
  shown.reserve(12);
  for (uint32_t s : order) {
    if (t.stage_ms[s] < 0.01 && t.stage_max_ms[s] < 0.05) continue;
    shown.push_back(s);
    if (shown.size() >= 10) break;
  }

  const float line_h = ImGui::GetTextLineHeightWithSpacing();
  const float pad = 10.0f;
  const float panel_w = 340.0f;
  const float header_h = line_h * 2.2f + 18.0f;
  const float rows_h = static_cast<float>(shown.size() + (t.frame_gpu_ms > 0.05 ? 1 : 0)) * line_h;
  const float panel_h = pad * 2.0f + header_h + rows_h + 6.0f;
  const ImVec2 p0(disp.x - panel_w - 14.0f, 14.0f);
  const ImVec2 p1(p0.x + panel_w, p0.y + panel_h);

  dl->AddRectFilled(p0, p1, IM_COL32(14, 16, 22, 210), 6.0f);
  dl->AddRect(p0, p1, IM_COL32(95, 110, 140, 180), 6.0f, 0, 1.0f);

  float y = p0.y + pad;
  char buf[160];
  const double fps = t.frame_gpu_ms > 0.05 ? (1000.0 / t.frame_gpu_ms) : 0.0;
  if (t.frame_gpu_ms > 0.05) {
    std::snprintf(buf, sizeof(buf), "GPU %.2f ms (%.0f fps)  P95 %.2f  Pk %.2f",
                  t.frame_gpu_ms, fps, t.frame_gpu_p95_ms, t.frame_gpu_max_ms);
  } else {
    std::snprintf(buf, sizeof(buf), "GPU Measured %.2f ms  (CPU %.2f ms)", t.measured_union_ms, cpu_frame_ms);
  }
  dl->AddText(ImVec2(p0.x + pad, y), IM_COL32(250, 225, 130, 255), buf);
  y += line_h;

  std::snprintf(buf, sizeof(buf), "RT+ %s | Timed %.2f | Other %.2f | CPU %.2f ms",
                rt_plus ? "ON" : "OFF", t.measured_union_ms, t.other_gpu_ms, cpu_frame_ms);
  dl->AddText(ImVec2(p0.x + pad, y), IM_COL32(195, 205, 220, 235), buf);
  y += line_h + 2.0f;

  DrawStackedBar(dl, ImVec2(p0.x + pad, y), panel_w - pad * 2.0f, 8.0f, t);
  y += 14.0f;

  const double denom = t.frame_gpu_ms > 0.05 ? t.frame_gpu_ms : (t.total_ms > 0.05 ? t.total_ms : 1.0);
  const double bar_scale = (std::max)(3.0, denom * 0.45);
  const float bar_x = p0.x + 174.0f;
  const float bar_w = 54.0f;
  const float val_x = bar_x + bar_w + 8.0f;

  auto draw_hud_row = [&](const char* label, double avg_ms, double max_ms, ImU32 bar_col, ImU32 txt_col) {
    dl->AddText(ImVec2(p0.x + pad, y), txt_col, label);
    dl->AddRectFilled(ImVec2(bar_x, y + 3.0f), ImVec2(bar_x + bar_w, y + 11.0f), IM_COL32(36, 38, 46, 190), 2.0f);
    const float fill = static_cast<float>(std::clamp(avg_ms / bar_scale, 0.0, 1.0)) * bar_w;
    if (fill >= 1.0f) {
      dl->AddRectFilled(ImVec2(bar_x, y + 3.0f), ImVec2(bar_x + fill, y + 11.0f), bar_col, 2.0f);
    }
    if (max_ms > 0.0)
      std::snprintf(buf, sizeof(buf), "%5.2f /%5.2f", avg_ms, max_ms);
    else
      std::snprintf(buf, sizeof(buf), "%5.2f ms", avg_ms);
    dl->AddText(ImVec2(val_x, y), txt_col, buf);
    y += line_h;
  };

  for (uint32_t s : shown) {
    draw_hud_row(RtTimer::StageLabel(static_cast<RtStage>(s)), t.stage_ms[s], t.stage_max_ms[s],
                 HeatColorU32(t.stage_ms[s]), IM_COL32(232, 236, 244, 245));
  }
  if (t.frame_gpu_ms > 0.05) {
    draw_hud_row("Game Raster / Other", t.other_gpu_ms, 0.0, IM_COL32(105, 112, 130, 220),
                 IM_COL32(170, 178, 195, 225));
  }
  return panel_h;
}

void DrawCpuProfilerPanel(const std::filesystem::path& dump_dir) {
  auto& prof = GlobalCpuProfiler();
  if (!prof.Enabled()) return;
  const CpuProfiler::Snapshot cs = prof.GetSnapshot();
  if (cs.samples == 0) {
    ImGui::TextUnformatted("  CPU Profiler: measuring...");
    return;
  }

  static bool top_level_only = false;
  static bool hide_idle = true;
  static std::string last_cpu_dump;

  const double fps = cs.wall_ms > 0.05 ? (1000.0 / cs.wall_ms) : 0.0;
  ImGui::Separator();
  ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f),
                     "Add-on CPU Profiler  (%u frames)  |  Hitches >25ms: %u  (>33ms: %u)",
                     cs.samples, cs.hitches_25ms, cs.hitches_33ms);
  ImGui::Text("  Wall Frame: %.2f ms (%.1f fps)   P95: %.2f ms   Peak: %.2f ms",
              cs.wall_ms, fps, cs.wall_p95_ms, cs.wall_max_ms);
  ImGui::Text("  Add-on Max-Thr: %.2f ms (P95 %.2f, Pk %.2f)   All-Thr Sum: %.2f ms (%.0f thr)",
              cs.max_thread_ms, cs.max_thread_p95_ms, cs.max_thread_max_ms, cs.addon_total_ms, cs.active_threads);

  if (cs.history_count >= 2) {
    const float ceil_ms = (std::max)(25.0f, static_cast<float>(cs.wall_max_ms * 1.15));
    char overlay_txt[64];
    std::snprintf(overlay_txt, sizeof(overlay_txt), "wall last %.2f ms  (scale 0..%.0f ms)",
                  cs.wall_last_ms, ceil_ms);
    ImGui::PlotLines("##cpu_wall_graph", cs.wall_history_ms.data(), static_cast<int>(cs.history_count), 0,
                     overlay_txt, 0.0f, ceil_ms, ImVec2(-1.0f, 44.0f));
  }

  if (ImGui::RadioButton("All##cpu", !top_level_only)) top_level_only = false;
  ImGui::SameLine();
  if (ImGui::RadioButton("Top-level##cpu", top_level_only)) top_level_only = true;
  ImGui::SameLine();
  ImGui::Checkbox("Hide idle##cpu", &hide_idle);
  ImGui::SameLine();
  bool hud = prof.HudEnabled();
  if (ImGui::Checkbox("HUD##cpu", &hud)) prof.SetHudEnabled(hud);
  ImGui::SameLine();
  if (ImGui::SmallButton("Reset##cpu")) {
    prof.ResetStats();
    last_cpu_dump.clear();
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Dump##cpu")) {
    std::error_code ec;
    std::filesystem::create_directories(dump_dir, ec);
    const std::filesystem::path out_path = dump_dir / L"cpu_timings.txt";
    std::ofstream f(out_path, std::ios::trunc);
    if (f) {
      f << prof.FormatReport();
      last_cpu_dump = "Saved shots/cpu_timings.txt";
    } else {
      last_cpu_dump = "Dump failed";
    }
  }
  if (!last_cpu_dump.empty()) {
    ImGui::SameLine();
    ImGui::TextDisabled("%s", last_cpu_dump.c_str());
  }

  if (cs.worst_wall_ms > 0.0) {
    std::array<size_t, CpuProfiler::kBucketCount> worder{};
    for (size_t i = 0; i < CpuProfiler::kBucketCount; ++i) worder[i] = i;
    std::sort(worder.begin(), worder.end(), [&](size_t a, size_t b) { return cs.worst_ms[a] > cs.worst_ms[b]; });
    char hitch_txt[256];
    int pos = std::snprintf(hitch_txt, sizeof(hitch_txt), "  Worst hitch: %.1f ms wall (add-on %.2f max-thr / %.2f sum):",
                            cs.worst_wall_ms, cs.worst_max_thr_ms, cs.worst_addon_ms);
    int shown = 0;
    for (size_t i : worder) {
      if (!CpuProfiler::IsTopLevel(static_cast<CpuBucket>(i))) continue;
      if (cs.worst_ms[i] < 0.05 || shown >= 3) break;
      const char* lbl = CpuProfiler::BucketLabel(static_cast<CpuBucket>(i));
      pos += std::snprintf(hitch_txt + pos, sizeof(hitch_txt) - static_cast<size_t>(pos), " %s %.2f(%u)",
                           lbl, cs.worst_ms[i], cs.worst_calls[i]);
      ++shown;
    }
    ImGui::TextColored(cs.worst_wall_ms >= 33.0 ? ImVec4(0.95f, 0.42f, 0.36f, 1.0f) : ImVec4(0.92f, 0.82f, 0.42f, 1.0f),
                       "%s", hitch_txt);
  }

  std::array<size_t, CpuProfiler::kBucketCount> order{};
  for (size_t i = 0; i < CpuProfiler::kBucketCount; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cs.ms[a] > cs.ms[b]; });

  const double bar_scale_ms = (std::max)(2.0, cs.addon_total_ms * 0.5);
  if (ImGui::BeginTable("##cpu_prof_table", 6,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit)) {
    ImGui::TableSetupColumn("Hook / Phase", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Calls(Pk)", ImGuiTableColumnFlags_WidthFixed, 66.0f);
    ImGui::TableSetupColumn("Load", ImGuiTableColumnFlags_WidthFixed, 64.0f);
    ImGui::TableSetupColumn("Avg", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("P95", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableSetupColumn("Peak", ImGuiTableColumnFlags_WidthFixed, 42.0f);
    ImGui::TableHeadersRow();

    for (size_t i : order) {
      const auto b = static_cast<CpuBucket>(i);
      const bool is_top = CpuProfiler::IsTopLevel(b);
      if (top_level_only && !is_top) continue;
      if (hide_idle && cs.ms[i] < 0.005 && cs.max_ms[i] < 0.05) continue;

      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (is_top)
        ImGui::TextUnformatted(CpuProfiler::BucketLabel(b));
      else
        ImGui::TextDisabled("%s", CpuProfiler::BucketLabel(b));

      ImGui::TableNextColumn();
      ImGui::TextDisabled("%.0f(%.0f)", cs.calls[i], cs.max_calls[i]);

      ImGui::TableNextColumn();
      const ImVec2 bp = ImGui::GetCursorScreenPos();
      const float max_bw = 60.0f;
      const float bh = 10.0f;
      ImDrawList* const dl = ImGui::GetWindowDrawList();
      dl->AddRectFilled(ImVec2(bp.x, bp.y + 3.0f), ImVec2(bp.x + max_bw, bp.y + 3.0f + bh),
                        IM_COL32(36, 38, 44, 180), 2.0f);
      const float fill = static_cast<float>(std::clamp(cs.ms[i] / bar_scale_ms, 0.0, 1.0)) * max_bw;
      if (fill >= 1.0f) {
        const ImU32 col = is_top ? HeatColorU32(cs.ms[i] * 2.0) : IM_COL32(115, 165, 225, 200);
        dl->AddRectFilled(ImVec2(bp.x, bp.y + 3.0f), ImVec2(bp.x + fill, bp.y + 3.0f + bh), col, 2.0f);
      }
      ImGui::Dummy(ImVec2(max_bw, bh + 4.0f));

      ImGui::TableNextColumn();
      if (is_top)
        ImGui::TextColored(HeatColorVec4(cs.ms[i] * 2.0), "%5.2f", cs.ms[i]);
      else
        ImGui::TextDisabled("%5.2f", cs.ms[i]);

      ImGui::TableNextColumn();
      ImGui::TextDisabled("%5.2f", cs.p95_ms[i]);

      ImGui::TableNextColumn();
      if (cs.max_ms[i] >= 1.5)
        ImGui::TextColored(HeatColorVec4(cs.max_ms[i]), "%5.2f", cs.max_ms[i]);
      else
        ImGui::TextDisabled("%5.2f", cs.max_ms[i]);
    }
    ImGui::EndTable();
  }
}

void DrawCpuProfilerHud(float y_offset) {
  const auto& prof = GlobalCpuProfiler();
  if (!prof.Enabled() || !prof.HudEnabled()) return;
  ImDrawList* const dl = ImGui::GetBackgroundDrawList();
  if (dl == nullptr) return;
  const ImVec2 disp = ImGui::GetIO().DisplaySize;
  if (disp.x < 360.0f || disp.y < 240.0f) return;

  const CpuProfiler::Snapshot cs = prof.GetSnapshot();
  if (cs.samples == 0) return;

  std::array<size_t, CpuProfiler::kBucketCount> order{};
  for (size_t i = 0; i < CpuProfiler::kBucketCount; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cs.ms[a] > cs.ms[b]; });
  std::vector<size_t> shown;
  shown.reserve(10);
  for (size_t i : order) {
    if (cs.ms[i] < 0.01 && cs.max_ms[i] < 0.15) continue;
    shown.push_back(i);
    if (shown.size() >= 8) break;
  }

  const float line_h = ImGui::GetTextLineHeightWithSpacing();
  const float pad = 10.0f;
  const float panel_w = 340.0f;
  const bool has_worst = cs.worst_wall_ms > 0.0;
  const float panel_h = pad * 2.0f + line_h * static_cast<float>(2 + shown.size() + (has_worst ? 1 : 0)) + 4.0f;
  const ImVec2 p0(disp.x - panel_w - 14.0f, y_offset);
  const ImVec2 p1(p0.x + panel_w, p0.y + panel_h);

  dl->AddRectFilled(p0, p1, IM_COL32(14, 18, 24, 210), 6.0f);
  dl->AddRect(p0, p1, IM_COL32(85, 130, 175, 180), 6.0f, 0, 1.0f);

  float y = p0.y + pad;
  char buf[160];
  std::snprintf(buf, sizeof(buf), "CPU Wall %.2f ms  P95 %.2f  Pk %.2f  Hitch %u",
                cs.wall_ms, cs.wall_p95_ms, cs.wall_max_ms, cs.hitches_25ms);
  dl->AddText(ImVec2(p0.x + pad, y), IM_COL32(145, 215, 255, 255), buf);
  y += line_h;

  std::snprintf(buf, sizeof(buf), "AddOn MaxThr %.2f (Pk %.2f) | Sum %.2f (%.0f thr)",
                cs.max_thread_ms, cs.max_thread_max_ms, cs.addon_total_ms, cs.active_threads);
  dl->AddText(ImVec2(p0.x + pad, y), IM_COL32(195, 210, 228, 235), buf);
  y += line_h;

  const double bar_scale = (std::max)(2.0, cs.addon_total_ms * 0.5);
  const float bar_x = p0.x + 174.0f;
  const float bar_w = 54.0f;
  const float val_x = bar_x + bar_w + 8.0f;

  for (size_t i : shown) {
    const auto b = static_cast<CpuBucket>(i);
    const bool is_top = CpuProfiler::IsTopLevel(b);
    const ImU32 txt_col = is_top ? IM_COL32(232, 236, 244, 245) : IM_COL32(175, 185, 202, 220);
    dl->AddText(ImVec2(p0.x + pad, y), txt_col, CpuProfiler::BucketLabel(b));
    dl->AddRectFilled(ImVec2(bar_x, y + 3.0f), ImVec2(bar_x + bar_w, y + 11.0f), IM_COL32(36, 38, 46, 190), 2.0f);
    const float fill = static_cast<float>(std::clamp(cs.ms[i] / bar_scale, 0.0, 1.0)) * bar_w;
    if (fill >= 1.0f) {
      dl->AddRectFilled(ImVec2(bar_x, y + 3.0f), ImVec2(bar_x + fill, y + 11.0f),
                        is_top ? HeatColorU32(cs.ms[i] * 2.0) : IM_COL32(115, 165, 225, 200), 2.0f);
    }
    std::snprintf(buf, sizeof(buf), "%5.2f /%5.2f", cs.ms[i], cs.max_ms[i]);
    dl->AddText(ImVec2(val_x, y), cs.max_ms[i] >= 2.0 ? IM_COL32(245, 150, 80, 255) : txt_col, buf);
    y += line_h;
  }

  if (has_worst) {
    size_t best_top = 0;
    double best_ms = 0.0;
    for (size_t i = 0; i < CpuProfiler::kBucketCount; ++i) {
      if (CpuProfiler::IsTopLevel(static_cast<CpuBucket>(i)) && cs.worst_ms[i] > best_ms) {
        best_ms = cs.worst_ms[i];
        best_top = i;
      }
    }
    std::snprintf(buf, sizeof(buf), "Worst %.1fms (AddOn %.2f: %s %.2f)",
                  cs.worst_wall_ms, cs.worst_max_thr_ms,
                  CpuProfiler::BucketLabel(static_cast<CpuBucket>(best_top)), best_ms);
    dl->AddText(ImVec2(p0.x + pad, y), IM_COL32(250, 180, 95, 245), buf);
  }
}

void DrawRtStats(const RtSettings& settings, const RtAsSchedule& schedule, const RtBlasBatch& batcher,
                 const RtRayGenRoute& raygen, RtTimer& timer, uint64_t frame, bool rr_active, double cpu_frame_ms,
                 const std::filesystem::path& dump_dir) {
  // Always keep active GPU/CPU profiler readouts visible right below the sections while enabled.
  DrawGpuProfilerPanel(timer, cpu_frame_ms, dump_dir);
  DrawCpuProfilerPanel(dump_dir);

  // Per-frame averages updated every ~0.5 s (kept fresh even when collapsed).
  static uint64_t sample_ms = 0, sample_frame = 0;
  static uint64_t prev[11] = {};
  static double per[11] = {};
  const RtBlasBatch::Stats bs = batcher.GetStats();
  const uint64_t now_ms = GetTickCount64();
  if (sample_ms == 0 || now_ms - sample_ms >= 500) {
    const uint64_t cur[11] = {
        schedule.tlas_builds.load(), schedule.anim_dispatches.load(),
        schedule.refits.load(),      schedule.skipped.load(),
        bs.refits_grouped,           bs.groups_flushed,
        bs.flushes_cap,              bs.flushes_close,
        bs.flushes_hazard,           bs.flushes_boundary,
        bs.read_to_uav_hoisted,
    };
    if (sample_ms != 0 && frame > sample_frame) {
      const double frames = static_cast<double>(frame - sample_frame);
      for (int i = 0; i < 11; ++i)
        per[i] = cur[i] >= prev[i] ? static_cast<double>(cur[i] - prev[i]) / frames : 0.0;
    }
    for (int i = 0; i < 11; ++i) prev[i] = cur[i];
    sample_ms = now_ms;
    sample_frame = frame;
  }

  if (ImGui::TreeNode("Live RT telemetry")) {
    ImGui::TextDisabled("Rigid BLAS builds   Add-on %llu   ER %llu",
                        static_cast<unsigned long long>(bs.rigid_builds),
                        static_cast<unsigned long long>(bs.rigid_passthrough));
    ImGui::TextDisabled("TLAS builds         Add-on %llu   ER %llu",
                        static_cast<unsigned long long>(bs.tlas_builds),
                        static_cast<unsigned long long>(bs.tlas_passthrough));
    const float dist_near = settings.dist_near.load();
    if (dist_near > 0.0f) {
      ImGui::TextDisabled("Scene: %u TLAS inst (%u unique BLAS)   %.2f TLAS/f   near/mid/far (<%.0fm/<%.0fm): %u/%u/%u",
                          schedule.last_tlas_instances.load(), schedule.last_tlas_unique_blas.load(), per[0],
                          dist_near, settings.dist_far.load(), schedule.buckets[0].load(),
                          schedule.buckets[1].load(), schedule.buckets[2].load());
    } else {
      const uint32_t uniq = schedule.last_tlas_unique_blas.load();
      if (uniq > 0) {
        ImGui::TextDisabled("Scene: %u TLAS inst (%u unique BLAS)   %.2f TLAS/f",
                            schedule.last_tlas_instances.load(), uniq, per[0]);
      } else {
        ImGui::TextDisabled("Scene: %u TLAS inst   %.2f TLAS/f",
                            schedule.last_tlas_instances.load(), per[0]);
      }
    }

    const double avg_group = per[5] > 0.001 ? (per[4] / per[5]) : 0.0;
    if (per[10] > 0.05) {
      ImGui::TextDisabled("Anim: %.1f/f (%.1f hoisted)   Refits/f: %.1f req, %.1f batched, %.1f skipped   Groups: %.1f/f (avg %.1f)",
                          per[1], per[10], per[2], per[4], per[3], per[5], avg_group);
    } else {
      ImGui::TextDisabled("Anim: %.1f/f   Refits/f: %.1f req, %.1f batched, %.1f skipped   Groups: %.1f/f (avg %.1f)",
                          per[1], per[2], per[4], per[3], per[5], avg_group);
    }
    ImGui::TextDisabled("Flushes/f: %.1f cap, %.1f close, %.1f hazard, %.1f unknown   fallbacks: %llu   scratch: %.2f MB",
                        per[6], per[7], per[8], per[9], static_cast<unsigned long long>(bs.fallbacks),
                        static_cast<double>(bs.scratch_bytes_allocated) / (1024.0 * 1024.0));

    const uint32_t ao_w = raygen.last_ao_width.load();
    const uint32_t ao_h = raygen.last_ao_height.load();
    const uint32_t sun_w = raygen.last_sun_width.load();
    const uint32_t sun_h = raygen.last_sun_height.load();
    ImGui::TextDisabled("Native rays   RR %s   AO %ux%u   Sun %ux%u",
                        rr_active ? "on" : "off", ao_w, ao_h, sun_w, sun_h);
    ImGui::TreePop();
  }
}

}  // namespace erdlss
