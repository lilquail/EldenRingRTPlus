// ReShade overlay UI, hotkeys, screenshots, and remote command dispatcher.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "rt_overlay.hpp"
#include "rt_pipeline.hpp"
#include "rt_remote.hpp"
#include "rt_tile_overlay.hpp"

namespace erdlss::addon {

bool KeyPressed(int vk) {
  static bool was_down[256] = {};
  if (vk <= 0 || vk >= 256) return false;
  const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
  const bool pressed = down && !was_down[vk];
  was_down[vk] = down;
  return pressed;
}

std::string FormatVirtualKey(int vk) {
  if (vk <= 0 || vk >= 256) return "None";
  const UINT scan = MapVirtualKeyW(static_cast<UINT>(vk), MAPVK_VK_TO_VSC);
  if (scan != 0) {
    LONG lparam = static_cast<LONG>(scan << 16);
    switch (vk) {
      case VK_INSERT:
      case VK_DELETE:
      case VK_HOME:
      case VK_END:
      case VK_PRIOR:
      case VK_NEXT:
      case VK_LEFT:
      case VK_UP:
      case VK_RIGHT:
      case VK_DOWN:
      case VK_DIVIDE:
      case VK_RCONTROL:
      case VK_RMENU:
      case VK_NUMLOCK:
        lparam |= (1 << 24);
        break;
      default:
        break;
    }
    char name[64] = {};
    if (GetKeyNameTextA(lparam, name, static_cast<int>(sizeof(name))) > 0) return name;
  }
  char fallback[16];
  std::snprintf(fallback, sizeof(fallback), "VK 0x%02X", vk);
  return fallback;
}

// Saves the back buffer (game image without the ReShade overlay) as raw pixels plus a size/format line.
std::string CaptureScreenshot(effect_runtime* runtime, const std::string& name) {
  uint32_t width = 0, height = 0;
  runtime->get_screenshot_width_and_height(&width, &height);
  const resource back_buffer = runtime->get_current_back_buffer();
  const format fmt = runtime->get_device()->get_resource_desc(back_buffer).texture.format;
  const uint32_t bytes = fmt == format::r16g16b16a16_float ? 8 : 4;
  std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * bytes);
  if (width == 0 || !runtime->capture_screenshot(pixels.data())) return "capture failed";
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / (name + ".bin"), std::ios::binary).write(reinterpret_cast<const char*>(pixels.data()),
                                                               static_cast<std::streamsize>(pixels.size()));
  std::ofstream(dir / (name + ".txt")) << width << " " << height << " " << static_cast<int>(fmt) << " "
                                       << static_cast<int>(g_output_space.load()) << "\n";
  return "saved shots/" + name + ".bin";
}

void FinishRemote(const std::string& request, const std::string& result) {
  std::ofstream(g_addon_dir / L"remote.done") << request << ": " << result << "\n";
  Log(reshade::log::level::info, "Remote: " + request + " -> " + result);
}

// Development remote control: commands written to remote.txt next to the add-on, e.g. "capture taa",
// "dlss off", "sharpen on", "strength 0.1", "preset 10", "ca off", "mv 8 grass", "vmask 1", "vmaskall on". The
// result goes to remote.done.
// Remote "drs": the render context and the fields around its screen percentages, as floats and hex.
std::string DescribeEngineResolution() {
  if (g_engine_res.global() == 0 && !g_engine_res.Find()) return "view setup pattern not found";
  const uintptr_t context = g_engine_res.Context();
  char text[2048];
  int n = std::snprintf(text, sizeof(text), "global 0x%llx, context 0x%llx",
                        static_cast<unsigned long long>(g_engine_res.global()),
                        static_cast<unsigned long long>(context));
  uint32_t words[28];
  if (context != 0 && g_engine_res.Read(0x960, words, sizeof(words))) {
    for (int i = 0; i < 28 && n < static_cast<int>(sizeof(text)) - 48; ++i) {
      float f;
      std::memcpy(&f, &words[i], 4);
      n += std::snprintf(text + n, sizeof(text) - n, "%s+%03x %g (%08x)", i % 4 == 0 ? "; " : " ", 0x960 + i * 4, f,
                         words[i]);
    }
  }
  return text;
}

void OnReshadePresent(effect_runtime* runtime) {
  {
    const uint64_t f = g_frame.load();
    if (g_diag_capture.WantChannel(erdlss::kChanFinal, f)) {
      uint32_t w = 0, h = 0;
      runtime->get_screenshot_width_and_height(&w, &h);
      const resource bb = runtime->get_current_back_buffer();
      const format rfmt = runtime->get_device()->get_resource_desc(bb).texture.format;
      const uint32_t bpp = rfmt == format::r16g16b16a16_float ? 8u : 4u;
      if (w > 0 && h > 0) {
        std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * bpp);
        if (runtime->capture_screenshot(pixels.data())) {
          const DXGI_FORMAT dfmt = static_cast<DXGI_FORMAT>(rfmt);
          const auto mode = (g_output_space.load() == color_space::hdr10_st2084 && dfmt == DXGI_FORMAT_R10G10B10A2_UNORM)
                                ? erdlss::DiagDecodeMode::kHdr10Pq
                                : erdlss::DiagDecodeMode::kUnormDirect;
          g_diag_capture.CaptureCpuPixels(erdlss::kChanFinal, "final", f, pixels.data(), w, h, dfmt, mode);
        }
      }
    }
  }
  // The ported grass path (mode 1) or the stream-output path for everything (mode 0); then the stream-output path for
  // trees (mode 1) or characters, if the full one is not running.
  if (g_config.wind_motion && !(g_config.wind_mode == 1 ? g_port_ready.load() : g_wind_ready.load()) &&
      !g_wind_failed.load())
    StartWind(runtime);
  const bool trees = g_config.wind_motion && g_config.wind_mode == 1 && g_config.wind_trees && g_port_ready.load();
  if ((trees || g_config.npc_motion) && !(g_config.wind_motion && g_config.wind_mode == 0) && !g_wind_ready.load() &&
      !g_trees_failed.load())
    StartTrees(runtime);
  if (g_config.npc_motion && g_wind_ready.load() && !g_skin.ready() && !g_skin_failed.load()) StartSkin();
  static std::string wind_debug_request;  // the pending "winddebug" command
  static uint64_t wind_debug_frame = 0;
  static std::string profile_request;  // the pending "gpuprofile" command
  if (!profile_request.empty()) {
    if (g_frame.load() > g_profiler.end() + 3) {
      command_queue* const queue = runtime->get_command_queue();
      queue->wait_idle();
      erdlss::g_marker_hook = nullptr;
      // Through ReShade's API: the immediate list is only submitted when ReShade recorded something into it.
      if (const uint32_t used = g_profiler.used(); used != 0)
        queue->get_immediate_command_list()->copy_query_heap_results(
            {reinterpret_cast<uint64_t>(g_profiler.heap())}, query_type::timestamp, 0, used,
            {reinterpret_cast<uint64_t>(g_profiler.readback())}, 0, sizeof(uint64_t));
      queue->flush_immediate_command_list();
      queue->wait_idle();
      FinishRemote(profile_request, g_profiler.Write(g_addon_dir / L"shots"));
      profile_request.clear();
    }
    return;
  }
  if (!wind_debug_request.empty()) {
    if (g_wind.debug_captured() || g_frame.load() > wind_debug_frame + 300) {
      runtime->get_command_queue()->wait_idle();
      std::string text = g_wind.DebugText();
      const fs::path dir = g_addon_dir / L"shots";
      std::error_code dir_ec;
      fs::create_directories(dir, dir_ec);
      std::ofstream(dir / L"winddebug.txt", std::ios::app) << "== frame " << g_frame.load() << "\n" << text;
      FinishRemote(wind_debug_request, "appended to shots/winddebug.txt");
      wind_debug_request.clear();
    }
    return;
  }
  static uint64_t counter = 0;
  if (++counter % 10 != 0) return;
  const fs::path request = g_addon_dir / L"remote.txt";
  std::error_code ec;
  if (!fs::exists(request, ec)) return;
  std::string line, command, arg, arg2;
  {
    std::ifstream in(request);
    std::getline(in, line);
    std::istringstream(line) >> command >> arg >> arg2;
  }
  fs::remove(request, ec);
  std::string result = "ok";
  if (command == "gpuprofile") {  // "gpuprofile <frames> <name>"
    if (!g_profiler.ready() &&
        (g_device == nullptr || !g_profiler.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native())))) {
      FinishRemote(command + " " + arg, "could not create the timestamp heap");
      return;
    }
    const int frames = std::clamp(std::atoi(arg.c_str()), 1, 240);
    g_profiler.Arm(g_frame.load() + 2, static_cast<uint32_t>(frames), arg2.empty() ? "frame" : arg2);
    erdlss::g_marker_hook = &ProfileMarker;
    profile_request = command + " " + arg + " " + arg2;
    return;
  }
  if (command == "capture") {
    result = CaptureScreenshot(runtime, arg.empty() ? "shot" : arg);
  } else if (command == "dlss") {
    SetDlssEnabled(arg == "on");
  } else if (command == "sharpen") {
    g_config.game_sharpening = arg == "on";
  } else if (command == "strength") {
    g_config.sharpen_strength = std::clamp(std::strtof(arg.c_str(), nullptr), 0.0f, 0.5f);
  } else if (command == "preset") {
    g_config.preset = std::atoi(arg.c_str());
    g_recreate = true;
  } else if (command == "wind") {
    g_config.wind_motion = arg == "on";
  } else if (command == "windstats") {
    result = WindStats();
  } else if (command == "windtime") {
    g_wind.set_time_step(std::strtof(arg.c_str(), nullptr));
  } else if (command == "windresolve") {
    g_wind.set_resolve_draw(arg != "off");
  } else if (command == "winddepth") {
    g_wind.set_depth_tolerance(std::strtof(arg.c_str(), nullptr));
    g_wind_port.set_depth_tolerance(std::strtof(arg.c_str(), nullptr));
  } else if (command == "drs") {
    result = DescribeEngineResolution();
  } else if (command == "npc") {  // "npc" alone reports; "npc on|off" switches (and saves)
    if (!arg.empty()) {
      g_config.npc_motion = arg == "on";
      SaveConfig();
    }
    runtime->get_command_queue()->wait_idle();
    result = std::string(g_config.npc_motion ? "on" : "off") + ", " +
             (g_skin.ready() ? g_skin.Stats(g_frame.load()) : "not running: " + g_skin.status()) + "; " +
             std::to_string(g_wind.skin_pipeline_count()) + " character pipelines, " +
             std::to_string(g_wind.skin_draws()) + " streamed draws so far; " + NpcDrawStats();
  } else if (command == "reflex") {  // "reflex" alone reports; "reflex on|off" switches (and saves)
    if (!arg.empty()) {
      g_config.reflex = arg == "on";
      if (g_fg.loaded())
        g_fg.SetReflex(g_config.reflex);
      else if (g_nvidia_ready)
        g_reflex.SetEnabled(g_config.reflex);
      SaveConfig();
    }
    result = g_fg.loaded()    ? "through Streamline: " + g_fg.status()
             : g_nvidia_ready ? g_reflex.SleepStatus()
                              : DlssStatus();
  } else if (command == "fg") {  // "fg" alone reports; "fg 0|2-6|dynamic" switches (and saves)
    if (!arg.empty()) {
      const int mode = arg == "dynamic" ? -1 : std::atoi(arg.c_str());
      SetFrameGeneration(mode);
      SaveConfig();
    }
    result = "FrameGeneration=" + std::to_string(g_config.frame_generation) + ", " +
             (g_fg.loaded() ? g_fg.status() : "Streamline not loaded: " + g_fg.status());
  } else if (command == "ssr") {  // "ssr" alone reports; "ssr on|off" switches (and saves)
    if (!arg.empty()) {
      g_config.water_reflections = arg == "on";
      SaveConfig();
    }
    std::lock_guard lock(g_ssr_mutex);
    char text[400];
    std::snprintf(text, sizeof(text),
                  "%s, %s; textures %ux%u, share %.1fx%.1f, %.0f MB; chains %llu, water draws %llu, mip draws %llu, "
                  "lit draws %llu (%llu in lists decided at submission), misses %llu; previous frame whole: %s",
                  g_config.water_reflections ? "on" : "off",
                  g_ssr_failed ? g_water_ssr.status().c_str() : g_ssr_chain.load() ? "running" : "not running",
                  g_water_ssr.width(), g_water_ssr.height(), g_water_ssr.share_width(), g_water_ssr.share_height(),
                  static_cast<double>(g_water_ssr.bytes()) / 1048576.0,
                  static_cast<unsigned long long>(g_ssr_chains.load()),
                  static_cast<unsigned long long>(g_ssr_water.load()),
                  static_cast<unsigned long long>(g_ssr_steps.load()), static_cast<unsigned long long>(g_ssr_lit.load()),
                  static_cast<unsigned long long>(g_ssr_lit_dual.load()),
                  static_cast<unsigned long long>(g_ssr_misses.load()),
                  g_ssr_prev_full.load() + 2 >= g_frame.load() && g_ssr_prev_full.load() != 0 ? "yes" : "no");
    result = text;
  } else if (command == "reflexlat") {  // the frame timeline; "reflexlat markers on|off" also marks with Reflex off
    if (arg == "markers") g_reflex.set_markers(arg2 == "on");
    result = g_nvidia_ready ? g_reflex.Timeline() : DlssStatus();
  } else if (command == "objblur") {  // "objblur" alone reports; "objblur on|off" switches (and saves)
    if (!arg.empty()) {
      SetObjectBlur(arg == "on");
      SaveConfig();
    }
    result = std::string(g_config.object_blur ? "on" : "off") + ", " + g_object_blur.status() + ", " +
             std::to_string(g_object_blur.copies()) + " camera copies, " + std::to_string(g_object_blur.transforms()) +
             " transforms";
  } else if (command == "npcstage") {
    if (!arg.empty()) g_npc_stage = std::clamp(std::atoi(arg.c_str()), 1, 3);
    result = "stage " + std::to_string(g_npc_stage.load());
  } else if (command == "npctest") {  // "npctest <m>": shift every previous pose (0 = off)
    g_skin.set_test_offset(std::strtof(arg.c_str(), nullptr));
  } else if (command == "npcdist") {
    g_skin.set_max_distance(std::strtof(arg.c_str(), nullptr));
  } else if (command == "npcbones") {
    g_skin.set_max_bones(static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 1, 1365)));
  } else if (command == "windtrees") {
    g_config.wind_trees = arg != "off";
  } else if (command == "treebatch") {  // "on", "off" (inline, as before), "verify", "alternate": see g_tree_mode
    if (!arg.empty()) {
      g_tree_mode = arg == "off" ? 0 : arg == "verify" ? 2 : arg == "alternate" ? 3 : 1;
      g_wind.set_tree_verify(g_tree_mode.load() == 2);
    }
    static const char* const kResults[] = {"tree wind patches inline", "tree wind patches run before their lists",
                                           "tree wind patches run before their lists, checked at each draw",
                                           "tree wind patches before their lists in odd frames, inline in even ones"};
    result = kResults[std::clamp(g_tree_mode.load(), 0, 3)];
  } else if (command == "windprepass") {
    g_config.wind_prepass = arg != "off";
  } else if (command == "windcost") {
    g_wind_port.set_cost_mode(std::atoi(arg.c_str()));
  } else if (command == "windmerge") {
    g_wind_port.set_merge(arg != "off");
    g_wind_port.set_merge_debug(arg == "drawn" ? 2 : arg == "merged" ? 1 : 0);
  } else if (command == "windfull") {
    g_wind.set_full_draw(arg != "off");
  } else if (command == "winddebug") {
    g_wind.RequestDebug();
    wind_debug_request = command;
    wind_debug_frame = g_frame.load();
    return;
  } else if (command == "vmask") {
    g_config.vegetation_mask = std::strtof(arg.c_str(), nullptr);
  } else if (command == "vmaskall") {
    g_config.mask_everything = arg == "on";
  } else if (command == "ca") {
    g_config.chromatic_aberration = arg == "on";
  } else if (command == "scale") {
    // scale <render scale>: not saved
    if (!arg.empty()) {
      g_rr_active = false;
      g_config.render_scale = std::clamp(std::strtof(arg.c_str(), nullptr), kMinRenderScale, 1.0f);
      if (g_config.render_scale < 1.0f) g_track_resource_states = true;
    }
    char text[160];
    std::snprintf(text, sizeof(text), "render scale %.3f, engine %.3f, rendering %ux%u of %ux%u",
                  g_config.render_scale.load(), g_render_scale.Get(), g_input_width.load(), g_input_height.load(),
                  g_render_width.load(), g_render_height.load());
    result = text;
  } else if (command == "stretch") {
    // stretch on|off: stretch the render-size inputs of the passes after the TAA (development)
    if (!arg.empty()) g_stretch_inputs = arg != "off";
    result = g_stretch_inputs ? "stretch on" : "stretch off";
  } else if (command == "jitter") {
    // jitter <phases>: the TAA's jitter cycle while upscaling, 8 = the game's, 0 = from the scale (development)
    if (!arg.empty()) g_jitter_phases = static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 0, 64));
    result = g_taa_jitter.status();
  } else if (command == "eropt") {
    if (!arg.empty()) {
      g_config.optimize_job_list = (arg != "off" && arg != "0");
      erdlss::ErCpuOpt::SetEnabled(g_config.optimize_job_list);
      SaveConfig();
    }
    const auto st = erdlss::ErCpuOpt::GetStats();
    char text[220];
    std::snprintf(text, sizeof(text), "eropt %s (%s): calls %llu, jobs %llu, list hops saved %.2fM",
                  erdlss::ErCpuOpt::Enabled() ? "on" : "off", g_er_cpu_opt.status().c_str(),
                  static_cast<unsigned long long>(st.calls), static_cast<unsigned long long>(st.jobs),
                  static_cast<double>(st.hops_saved) / 1e6);
    result = text;
  } else if (command == "passlog") {
    g_passlog_frame = g_frame.load() + 1;
    result = "logging the next frame's named draws to shots/passlog.txt";
  } else if (erdlss::TryHandleRtRemoteCommand(
                 {g_rt_settings, g_rt_as_schedule, g_rt_blas_batch, g_rt_timer, g_rt_extra_pass, g_rt_tlas_add,
                  g_rt_prop_blas, g_rt_prop_dump, g_rt_range_hook, g_rt_lod_hook, g_rt_raygen_route,
                  g_rt_debug_view, g_rt_edits, g_rt_denoise, g_rt_edit_fail, g_frame, []() { SaveConfig(); }},
                 command, arg, arg2, &result)) {
  } else if (command == "rrraw" || command == "rrpreset") {
    if (command == "rrraw" && !arg.empty()) g_rt_settings.rr_raw_mode = arg == "none" ? 0 : arg == "all" ? 2 : 1;
    if (command == "rrpreset" && !arg.empty()) {
      const int rrp = std::atoi(arg.c_str());
      g_rr_preset = (rrp == 4 || rrp == 5 || rrp == 6) ? rrp : 0;
      g_recreate = true;
      SaveConfig();
    }
    static const char* const kRaw[3] = {"none", "shadows", "all"};
    result = std::string("raw ") + kRaw[std::clamp(g_rt_settings.rr_raw_mode.load(), 0, 2)] +
             " (stochastic AO upscales " + std::to_string(g_ao_upscales.load()) + ")" + ", RR preset " +
             std::to_string(g_rr_preset.load()) + "; " + DlssStatus();
  } else if (command == "rr") {
    // rr on|off: Ray Reconstruction instead of super resolution (saved)
    if (!arg.empty()) {
      SetRayReconstruction(arg == "on");
      SaveConfig();
    }
    result = std::string("Ray Reconstruction ") + (g_config.ray_reconstruction ? "on" : "off") +
             (g_nvidia_ready && g_dlss.rr_available() ? "" : " (not available)") + ", ray tracing " +
             (RayTracingActive() ? "on" : "off") + ", feature " +
             (g_nvidia_ready && g_dlss.has_feature() ? (g_dlss.feature_rr() ? "RR" : "SR") : "none") +
             ", guides drawn " +
             std::to_string(g_guides_runs.load()) + " times (last frame " + std::to_string(g_guides_frame.load()) +
             ", now " + std::to_string(g_frame.load()) + ")" + (g_rr_guides_failed ? ", guides failed" : "") +
             "; " + DlssStatus();
  } else if (command == "jitterinfo" || command == "jittersrc") {
    if (command == "jittersrc" && !arg.empty()) g_jitter_source = arg == "counter" ? 1 : 0;
    std::lock_guard lock(g_jitter_stats_mutex);
    std::string text = std::string("source ") + (g_jitter_source.load() == 1 ? "counter" : "scene") + "; matches";
    static const char* const kNames[12] = {"next", "next-y", "next-x", "next-xy", "cur", "cur-y",
                                           "cur-x", "cur-xy", "prev", "prev-y", "prev-x", "prev-xy"};
    for (int i = 0; i < 12; ++i)
      if (g_jitter_matches[i] != 0) text += std::string(" ") + kNames[i] + "=" + std::to_string(g_jitter_matches[i]);
    text += "; mismatches " + std::to_string(g_jitter_mismatches) + ", counter unread " +
            std::to_string(g_jitter_unread);
    for (const std::string& sample : g_jitter_samples) Log(reshade::log::level::info, "Jitter mismatch " + sample);
    result = text;
  } else if (command == "sceneinfo") {
    result = "scene constants from other cameras rejected: " + std::to_string(g_scene_rejected.load());
  } else if (command == "prect") {
    // prect on|off: the screen copy's rectangle of particle effects after the TAA
    if (!arg.empty()) g_screen_rect_fix = arg != "off";
    result = std::string("screen copy rectangles ") + (g_screen_rect_fix.load() ? "on" : "off");
  } else if (command == "psizes") {
    // psizes on|off: the scanned render-size constants of particles after the TAA (FixParticleSizes)
    if (!arg.empty()) g_particle_sizes = arg != "off";
    size_t pipelines = 0, places = 0;
    {
      std::lock_guard lock(g_particle_slots_mutex);
      pipelines = g_particle_slots.size();
      for (const auto& [pipeline, p] : g_particle_slots) places += p.slots.size();
    }
    result = std::string("particle sizes ") + (g_particle_sizes.load() ? "on" : "off") + ": " +
             std::to_string(pipelines) + " pipelines scanned, " + std::to_string(places) + " places, " +
             std::to_string(g_particle_size_fixes.load()) + " draws corrected";
  } else if (command == "dualrule") {
    if (!arg.empty()) g_dual_rule = std::clamp(std::atoi(arg.c_str()), 0, 3);
    result = "dual rule " + std::to_string(g_dual_rule.load());
  } else if (command == "surprises") {
    // surprises [reset]: the kinds drawn on the unexpected side of the TAA, most often first
    std::lock_guard lock(g_kinds_mutex);
    if (arg == "reset") {
      g_surprises.clear();
      g_surprise_lines = 0;
      result = "reset";
    } else {
      std::vector<std::pair<uint64_t, Surprise>> top(g_surprises.begin(), g_surprises.end());
      std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
        return a.second.after + a.second.before > b.second.after + b.second.before;
      });
      result = std::to_string(top.size()) + " kinds";
      for (size_t i = 0; i < top.size() && i < 12; ++i)
        result += "; " + KindName(top[i].first) + ": " + std::to_string(top[i].second.after) + " after, " +
                  std::to_string(top[i].second.before) + " before (state " + std::to_string(top[i].second.state) +
                  ")";
    }
  } else if (command == "dualinfo" || command == "dual") {
    if (command == "dual" && !arg.empty()) g_dual_enabled = arg != "off";
    result = std::string(g_dual_enabled.load() ? "on" : "off") + ", rule " + std::to_string(g_dual_rule.load()) +
             "; lists decided at submission: " +
             std::to_string(g_dual_lists.load()) + " (" +
             std::to_string(g_dual_after.load()) + " landed after the TAA), draws recorded twice: " +
             std::to_string(g_dual_draws.load()) + "; lists on the unexpected side: " +
             std::to_string(g_unhandled_after.load()) + " uncorrected after the TAA, " +
             std::to_string(g_unhandled_before.load()) + " corrected before it";
  } else if (command == "postinfo" || command == "postfix") {
    // postfix on|off: correct the passes after the TAA to full size (development)
    if (command == "postfix") g_post_fix = arg != "off";
    char text[256];
    std::snprintf(text, sizeof(text), "post fixes %s, %llu passes corrected; stretch %s (%llu runs); motion %s, "
                  "emissive %s, half depth %s",
                  g_post_fix ? "on" : "off", static_cast<unsigned long long>(g_post_fixes.load()),
                  g_stretch_failed ? "failed" : g_stretch.ready() ? "ready" : "not started",
                  static_cast<unsigned long long>(g_stretch.runs()), g_motion_src.load() ? "known" : "unknown",
                  g_emissive.load() ? "known" : "unknown", g_half_depth.load() ? "known" : "unknown");
    result = std::string(text) + "; " + g_taa_jitter.status();
  } else if (command == "upscaleat") {
    g_upscale_at_composite = arg == "composite";
    g_recreate = true;
    result = g_upscale_at_composite ? "upscaling at the composite (tonemapped input)" : "upscaling at the TAA";
  } else if (command == "diag") {
    if (arg == "trace" || arg == "timeline") {
      result = g_diag_capture.DumpTimelineNow(g_addon_dir / L"shots");
    } else if (arg == "burst") {
      const uint32_t n = !arg2.empty() ? static_cast<uint32_t>(std::clamp(std::atoi(arg2.c_str()), 1, 16))
                                       : g_diag_capture.ui_burst_frames.load(std::memory_order_relaxed);
      const uint32_t mask = erdlss::DiagCapture::kDefaultChannels;
      const bool full = g_diag_capture.ui_full_res.load(std::memory_order_relaxed);
      result = g_diag_capture.StartBurst(g_addon_dir / L"shots", g_frame.load() + 1, n, mask, full)
                   ? ("burst armed for " + std::to_string(n) + " frames")
                   : "burst already running";
    } else if (arg == "grid") {
      const bool on = arg2.empty() ? !g_diag_capture.ui_show_tile_grid.load(std::memory_order_relaxed) : (arg2 != "off");
      g_diag_capture.ui_show_tile_grid.store(on, std::memory_order_relaxed);
      result = std::string("world tile border grid ") + (on ? "on" : "off");
    } else {
      result = g_diag_capture.Status();
    }
  } else if (command == "rtplus") {
    if (arg == "on" || arg == "off") SetRtPlusEnabled(arg == "on");
    result = RtPlusEnabled() ? "rtplus on" : "rtplus off";
  } else if (command == "rtpreset") {
    // rtpreset [performance|balanced|quality]: apply or query the Vanilla+ RT quality preset (saved)
    if (arg == "performance" || arg == "perf") {
      erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kPerformance, g_rt_settings, g_rt_blas_batch, g_rt_prop_blas);
      SaveConfig();
    } else if (arg == "balanced" || arg == "bal") {
      erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kBalanced, g_rt_settings, g_rt_blas_batch, g_rt_prop_blas);
      SaveConfig();
    } else if (arg == "quality" || arg == "qual") {
      erdlss::ApplyRtQualityPreset(erdlss::RtQualityPreset::kQuality, g_rt_settings, g_rt_blas_batch, g_rt_prop_blas);
      SaveConfig();
    }
    static const char* const kNames[] = {"performance", "balanced", "quality", "custom"};
    result = std::string("rt preset ") +
             kNames[static_cast<int>(erdlss::DetectRtQualityPreset(g_rt_settings, g_rt_blas_batch))];
  } else if (command == "mvbasis") {
    g_mv_full_basis = arg == "full";
    g_reset = true;
    result = g_mv_full_basis ? "motion vectors in output heights" : "motion vectors in render heights";
  } else {
    result = "unknown command";
  }
  FinishRemote(command + " " + arg, result);
}

// DLSS Frame Generation (FrameGeneration in the ini). Streamline loads with the game, so switching it on from off
// takes a restart; while it runs, the multiplier changes live.
void FrameGenerationOverlay() {
  const bool loaded = g_fg.loaded();
  // Off, 2x up to the GPU's maximum (4x until Streamline has said), and dynamic where supported.
  const int max = loaded ? std::clamp(g_fg.max_multiplier(), 2, 6) : 4;
  const bool dynamic = loaded && g_fg.dynamic_supported();
  const char* const names[] = {"Off", "2x", "3x", "4x", "5x", "6x", "Dynamic (up to the refresh rate)"};
  const int values[] = {0, 2, 3, 4, 5, 6, -1};
  int index = 0;
  for (int i = 0; i < 7; ++i)
    if (values[i] == g_config.frame_generation) index = i;
  const char* const preview = names[index];
  const char* const fg_label = loaded ? "Frame Generation" : "Frame Generation (restart to enable)";
  if (ImGui::BeginCombo(fg_label, preview)) {
    for (int i = 0; i < 7; ++i) {
      if ((i >= 1 && i <= 5 && values[i] > max) || (i == 6 && !dynamic && g_config.frame_generation != -1)) continue;
      if (ImGui::Selectable(names[i], i == index)) {
        SetFrameGeneration(values[i]);
        SaveConfig();
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SetItemTooltip("NVIDIA DLSS Frame Generation inserts generated frames between rendered frames while keeping "
                        "the HUD sharp. Requires an RTX 40/50 card (3x+ needs RTX 50) and Hardware-Accelerated GPU "
                        "Scheduling, and automatically enables Reflex. Enabling from Off takes effect on restart.");
  if (loaded)
    ImGui::Text("  %s", g_fg.status().c_str());
  else if (g_config.frame_generation != 0)
    ImGui::Text("  %s", g_fg.status() == "off" ? "takes effect at the next start of the game"
                                                 : ("unavailable: " + g_fg.status()).c_str());
}

void OnOverlay(effect_runtime*) {
  const bool rt_active = RayTracingActive();
  const bool rr_running = RrProcessingActive();
  const uint32_t in_w = g_input_width.load(std::memory_order_relaxed);
  const uint32_t in_h = g_input_height.load(std::memory_order_relaxed);
  const uint32_t out_w = g_render_width.load(std::memory_order_relaxed);
  const uint32_t out_h = g_render_height.load(std::memory_order_relaxed);

  // Compact active status header at top of overlay: always reflects the actual running renderer, not just requested config.
  {
    static bool s_last_avail = false;
    static bool s_last_has_feat = false;
    static std::string s_last_status;
    if (g_nvidia_ready) {
      std::unique_lock lock(g_dlss_mutex, std::try_to_lock);
      if (lock.owns_lock()) {
        s_last_avail = g_dlss.available();
        s_last_has_feat = g_dlss.has_feature();
        s_last_status = g_dlss.status();
      }
    }
    const uint64_t cur_frame = g_frame.load(std::memory_order_relaxed);
    const uint64_t last_dlss = g_last_dlss_frame.load(std::memory_order_relaxed);
    const uint64_t taa_draws = g_taa_draws.load(std::memory_order_relaxed);
    const uint64_t failures = g_failures.load(std::memory_order_relaxed);
    const bool dlss_ran_recently = last_dlss != 0 && cur_frame <= last_dlss + 5u;

    const char* mode_label = "Game TAA";
    std::string fallback_reason;
    if (g_config.enabled) {
      if (!g_nvidia_ready) {
        mode_label = "Game TAA (DLSS starting...)";
      } else if (!s_last_avail) {
        mode_label = "Game TAA (DLSS unavailable)";
        fallback_reason = s_last_status;
      } else if (dlss_ran_recently || (s_last_has_feat && g_dlss_frames.load(std::memory_order_relaxed) > 0 && failures == 0)) {
        if (rr_running)
          mode_label = "DLSS Ray Reconstruction";
        else if (g_config.render_scale >= 0.995f)
          mode_label = "DLAA";
        else
          mode_label = "DLSS Upscaling";
      } else if (taa_draws == 0) {
        mode_label = "Game TAA (DLSS ready)";
      } else {
        mode_label = "Game TAA (DLSS fallback)";
        fallback_reason = s_last_status.empty() ? "DLSS did not run on the last TAA pass (see Diagnostics)" : s_last_status;
      }
    } else if (g_dlss_auto_disabled.load(std::memory_order_relaxed)) {
      mode_label = "Game TAA (DLSS failed)";
      fallback_reason = s_last_status;
    }

    if (out_w != 0 && in_w != 0 && (in_w != out_w || in_h != out_h)) {
      ImGui::Text("%s  (%ux%u -> %ux%u)   |   Game RT: %s", mode_label, in_w, in_h, out_w, out_h,
                  rt_active ? "On" : "Off");
    } else if (out_w != 0) {
      ImGui::Text("%s  (%ux%u)   |   Game RT: %s", mode_label, out_w, out_h, rt_active ? "On" : "Off");
    } else {
      ImGui::Text("%s   |   Game RT: %s", mode_label, rt_active ? "On" : "Off");
    }
    if (!fallback_reason.empty()) {
      ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "  DLSS fallback: %s", fallback_reason.c_str());
    }
    ImGui::Separator();
  }

  // === 1. Graphics ===
  if (ImGui::CollapsingHeader("Graphics", ImGuiTreeNodeFlags_DefaultOpen)) {
    bool enabled = g_config.enabled;
    const bool has_toggle_key = g_config.toggle_key > 0 && g_config.toggle_key < 256;
    const std::string key_name = has_toggle_key ? FormatVirtualKey(g_config.toggle_key) : std::string();
    std::string dlss_label = "Use DLSS instead of the game's TAA";
    if (has_toggle_key) dlss_label += " (" + key_name + ")";
    dlss_label += "##UseDlss";
    if (ImGui::Checkbox(dlss_label.c_str(), &enabled)) {
      SetDlssEnabled(enabled);
      SaveConfig();
    }
    if (has_toggle_key) {
      ImGui::SetItemTooltip("Toggle in game with %s (ToggleKey in EldenRingDLSS.ini).", key_name.c_str());
    } else {
      ImGui::SetItemTooltip("No in-game toggle shortcut bound (set ToggleKey in EldenRingDLSS.ini).");
    }

    // Non-locking Upscaling preset selector + free Render scale slider right underneath.
    const int cur_pct = static_cast<int>(std::lround(g_config.render_scale.load() * 100.0f));
    static const char* const kScalePresetNames[] = {
        "DLAA (100%)", "Quality (67%)", "Balanced (58%)", "Performance (50%)", "Custom"};
    static const int kScalePresetPcts[] = {100, 67, 58, 50};
    int scale_preset_idx = 4;
    for (int i = 0; i < 4; ++i) {
      if (cur_pct == kScalePresetPcts[i]) {
        scale_preset_idx = i;
        break;
      }
    }
    if (ImGui::BeginCombo("Upscaling", kScalePresetNames[scale_preset_idx])) {
      for (int i = 0; i < 4; ++i) {
        const bool selected = (scale_preset_idx == i);
        if (ImGui::Selectable(kScalePresetNames[i], selected)) {
          g_rr_active = false;
          g_config.render_scale = std::clamp(kScalePresetPcts[i] / 100.0f, kMinRenderScale, 1.0f);
          if (g_config.render_scale < 1.0f) g_track_resource_states = true;
          SaveConfig();
        }
        if (selected) ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Independent of the Ray Tracing quality preset. Sets render resolution share per axis "
                          "(texture mip bias updates on restart).");

    static int scale_percent = 100;
    if (!ImGui::IsAnyItemActive()) scale_percent = cur_pct;
    ImGui::SliderInt("Render scale", &scale_percent, static_cast<int>(kMinRenderScale * 100.0f), 100, "%d%%");
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      g_rr_active = false;
      g_config.render_scale = std::clamp(scale_percent / 100.0f, kMinRenderScale, 1.0f);
      if (g_config.render_scale < 1.0f) g_track_resource_states = true;
      SaveConfig();
    }
    ImGui::SetItemTooltip("Fine-tune render scale freely (33%%..100%%). Switching from 100%% to upscaling updates "
                          "texture mip bias at the next game start.");
    if (g_render_scale_missing) ImGui::TextDisabled("  Scale control not found; rendering at full size");

    if (ImGui::Checkbox("Apply game sharpening filter", &g_config.game_sharpening)) SaveConfig();
    ImGui::SetItemTooltip("Applies Elden Ring's built-in TAA sharpening filter on top of DLSS (default off).");
    if (g_config.game_sharpening) {
      ImGui::Indent();
      if (ImGui::SliderFloat("Sharpening strength", &g_config.sharpen_strength, 0.0f, 0.5f, "%.2f")) SaveConfig();
      ImGui::SetItemTooltip("Strength of the game's sharpening pass (vanilla TAA uses 0.25).");
      ImGui::Unindent();
    }

    bool rr = g_config.ray_reconstruction;
    if (ImGui::Checkbox("Ray Reconstruction", &rr)) {
      SetRayReconstruction(rr);
      SaveConfig();
    }
    ImGui::SameLine();
    if (g_config.ray_reconstruction) {
      const char* rr_state = "running";
      if (!g_config.enabled)
        rr_state = "needs DLSS on";
      else if (!g_nvidia_ready)
        rr_state = "starting";
      else if (!g_dlss.rr_available())
        rr_state = "unavailable (missing nvngx_dlssd.dll or old driver)";
      else if (g_rr_guides_failed)
        rr_state = "unavailable (guide buffers failed; see ReShade.log)";
      else if (!rt_active)
        rr_state = "waiting for Game Ray Tracing";
      else if (!rr_running)
        rr_state = "starting";
      ImGui::TextDisabled("(%s)", rr_state);
    } else if (g_config.enabled && g_nvidia_ready && g_dlss.rr_available() && rt_active) {
      ImGui::TextDisabled("(recommended with Game RT)");
    } else {
      ImGui::TextDisabled("(off)");
    }
    ImGui::SetItemTooltip("DLSS Ray Reconstruction denoises ray-traced lighting, shadows, and reflections using "
                          "G-buffer guides. Automatically activates when Game Ray Tracing is on.");

    FrameGenerationOverlay();

    if (ImGui::Checkbox("NVIDIA Reflex low latency", &g_config.reflex)) {
      if (g_fg.loaded())
        g_fg.SetReflex(g_config.reflex);
      else if (g_nvidia_ready)
        g_reflex.SetEnabled(g_config.reflex);
      SaveConfig();
    }
    ImGui::SetItemTooltip("Lowers input latency when GPU-bound by limiting queued frames (%s).",
                          g_fg.loaded()        ? "managed by Streamline; always active with Frame Generation"
                          : g_nvidia_ready ? g_reflex.status().c_str()
                                           : "starting");
  }

  // === 2. Ray Tracing ===
  if (ImGui::CollapsingHeader("Ray Tracing", ImGuiTreeNodeFlags_DefaultOpen)) {
    bool rt_plus = RtPlusEnabled();
    const std::string label = "Enable RT+ (" + FormatVirtualKey(RtPlusToggleKey()) + ")###EnableRtPlus";
    if (ImGui::Checkbox(label.c_str(), &rt_plus)) SetRtPlusEnabled(rt_plus);
    ImGui::SetItemTooltip("Compare RT+ with the game's own ray tracing, geometry and refits. Keeps DLSS, Ray "
                          "Reconstruction and render scale unchanged. Resets GPU timing averages. Session only.");
    if (!rt_plus) ImGui::TextDisabled("RT+ off for comparison. Your preset is preserved.");
    ImGui::BeginDisabled(!rt_plus);
    if (erdlss::DrawRtBasicControls(g_rt_settings, g_rt_blas_batch, g_rt_prop_blas, g_rt_indirect, rt_active))
      SaveConfig();
    ImGui::EndDisabled();
  }

  // === 3. Image Quality ===
  if (ImGui::CollapsingHeader("Image Quality", ImGuiTreeNodeFlags_DefaultOpen)) {
    if (ImGui::Checkbox("Vegetation Motion Vectors", &g_config.wind_motion)) SaveConfig();
    ImGui::SetItemTooltip("Generates motion vectors for swaying grass and bushes so DLSS does not smear them.");
    if (g_config.wind_motion && g_config.wind_mode == 1) {
      ImGui::Indent();
      if (ImGui::Checkbox("Tree Motion Vectors", &g_config.wind_trees)) SaveConfig();
      ImGui::SetItemTooltip("Also generates motion vectors for swaying SpeedTree trees and shrubs (~%d MB VRAM).",
                            g_config.wind_tree_capacity * 32 + 13);
      ImGui::Unindent();
    }
    if (ImGui::Checkbox("Character & Enemy Motion Vectors", &g_config.npc_motion)) SaveConfig();
    ImGui::SetItemTooltip("Generates motion vectors for moving enemies, NPCs, and animals (the game only writes "
                          "them for the player).");
    if (g_config.npc_motion && g_skin_failed.load()) ImGui::TextDisabled("  unavailable: %s", g_skin.status().c_str());

    if (ImGui::Checkbox("Native-Resolution Water Reflections", &g_config.water_reflections)) SaveConfig();
    ImGui::SetItemTooltip("Keeps water screen-space reflections at native detail while DLSS upscaling is active.");
    if (g_config.water_reflections && SsrWanted()) {
      std::unique_lock lock(g_ssr_mutex, std::try_to_lock);
      if (lock.owns_lock() && g_ssr_failed) {
        ImGui::TextDisabled("  unavailable: %s", g_water_ssr.status().c_str());
      }
    }

    if (ImGui::Checkbox("Chromatic Aberration (game default)", &g_config.chromatic_aberration)) SaveConfig();
    ImGui::SetItemTooltip("Uncheck to remove Elden Ring's edge color fringing (works with DLSS on or off).");

    bool object_blur = g_config.object_blur;
    if (ImGui::Checkbox("Object-Only Motion Blur", &object_blur)) {
      SetObjectBlur(object_blur);
      SaveConfig();
    }
    ImGui::SetItemTooltip("With the game's Motion Blur on, blurs moving enemies/swings without blurring camera turns.");
  }

  // === 4. Advanced Settings (collapsed by default) ===
  if (ImGui::CollapsingHeader("Advanced Settings")) {
    if (ImGui::TreeNode("DLSS & Post-Processing")) {
      char default_name[24];
      std::snprintf(default_name, sizeof(default_name), "Default (%s)",
                    erdlss::DefaultPresetLetter(g_config.render_scale));
      const char* const preset_names[] = {default_name, "E (CNN, lightest)", "J", "K", "L", "M"};
      static const int kPresetValues[] = {0, 5, 10, 11, 12, 13};
      int index = 0;
      for (int i = 0; i < 6; ++i)
        if (kPresetValues[i] == g_config.preset) index = i;
      if (ImGui::Combo("DLSS model preset", &index, preset_names, 6)) {
        g_config.preset = kPresetValues[index];
        g_recreate = true;
        SaveConfig();
      }
      ImGui::SetItemTooltip("K: transformer default for DLAA/Quality/Balanced. M/L: newer transformer models (heavier "
                            "on RTX 20/30). E: lighter CNN model. Ignored while Ray Reconstruction is active.");
      if (rr_running) ImGui::TextDisabled("  Using Ray Reconstruction model while RR is running.");

      static const char* const kRrPresetNames[] = {
          "Default (NVIDIA F / RR2)", "D (Transformer)", "E (Transformer)", "F (RR2)"};
      static const int kRrPresetValues[] = {0, 4, 5, 6};
      int rr_idx = 0;
      const int cur_rrp = g_rr_preset.load();
      for (int i = 0; i < 4; ++i)
        if (kRrPresetValues[i] == cur_rrp) rr_idx = i;
      if (ImGui::Combo("Ray Reconstruction model", &rr_idx, kRrPresetNames, 4)) {
        g_rr_preset = kRrPresetValues[rr_idx];
        g_recreate = true;
        SaveConfig();
      }
      ImGui::SetItemTooltip("Selects the DLSS Ray Reconstruction model preset (RrPreset in EldenRingDLSS.ini).");

      if (ImGui::Checkbox("Use game exposure for DLSS", &g_config.game_exposure)) {
        g_reset = true;
        SaveConfig();
      }
      ImGui::SetItemTooltip("Passes Elden Ring's camera exposure to DLSS instead of auto-exposure (recommended).");

      if (g_er_cpu_opt.installed()) {
        if (ImGui::Checkbox("Optimize engine CPU job scheduler", &g_config.optimize_job_list)) {
          erdlss::ErCpuOpt::SetEnabled(g_config.optimize_job_list);
          SaveConfig();
        }
        const auto st = erdlss::ErCpuOpt::GetStats();
        ImGui::SetItemTooltip("Fixes a CPU bottleneck in Elden Ring's worker threads to improve frame pacing in dense "
                              "areas (saved %.1fM list hops across %llu jobs).",
                              static_cast<double>(st.hops_saved) / 1e6, static_cast<unsigned long long>(st.jobs));
      }
      ImGui::TreePop();
    }

    ImGui::BeginDisabled(!RtPlusEnabled());
    if (erdlss::DrawRtAdvancedControls(g_rt_settings, g_rt_blas_batch, g_rt_timer, g_rt_tlas_add, g_rt_prop_blas,
                                       g_rt_range_hook)) {
      SaveConfig();
    }
    ImGui::EndDisabled();
  }

  // === 5. Diagnostics (collapsed by default) ===
  if (ImGui::CollapsingHeader("Diagnostics")) {
    erdlss::DrawRtDiagnosticsControls(g_rt_settings, g_rt_timer, g_rt_envmap, g_rt_hit_scene, g_rt_indirect, g_rt_sun,
                                      g_rt_local, g_rt_extra_pass, g_rt_range_hook, g_rt_lod_hook, g_rt_debug_view);
    if (rt_active) {
      erdlss::DrawRtStats(g_rt_settings, g_rt_as_schedule, g_rt_blas_batch, g_rt_raygen_route, g_rt_timer,
                          g_frame.load(), rr_running, static_cast<double>(g_frame_time_ms.load()),
                          g_addon_dir / L"shots");
    } else {
      erdlss::DrawGpuProfilerPanel(g_rt_timer, static_cast<double>(g_frame_time_ms.load()), g_addon_dir / L"shots");
      erdlss::DrawCpuProfilerPanel(g_addon_dir / L"shots");
    }

    if (ImGui::TreeNode("DLSS & Pipeline Counters")) {
      if (!g_nvidia_ready) {
        ImGui::TextUnformatted("DLSS: starting NVIDIA's libraries");
      } else {
        std::unique_lock lock(g_dlss_mutex, std::try_to_lock);
        if (lock.owns_lock()) ImGui::Text("DLSS: %s", g_dlss.status().c_str());
      }
      ImGui::Text("TAA draws: %llu   DLSS frames: %llu   failures: %llu",
                  static_cast<unsigned long long>(g_taa_draws.load()),
                  static_cast<unsigned long long>(g_dlss_frames.load()),
                  static_cast<unsigned long long>(g_failures.load()));
      {
        std::lock_guard lock(g_info_mutex);
        ImGui::TextWrapped("%s", g_taa_info.c_str());
      }
      {
        std::lock_guard lock(g_scene_mutex);
        ImGui::Text("Jitter (NDC): %+.6f %+.6f   exposure %.3g", g_scene.jitter_ndc_x, g_scene.jitter_ndc_y,
                    g_scene.exposure);
      }
      ImGui::Text("Texture mip bias: %+.2f on %llu samplers (set at startup)", g_applied_mip_bias,
                  static_cast<unsigned long long>(g_biased_samplers.load()));
      if (g_config.wind_motion) {
        std::unique_lock lock(g_wind_mutex, std::try_to_lock);
        if (lock.owns_lock()) {
          if (g_config.wind_mode == 1)
            ImGui::Text("Wind: grass %s (%zu), trees %s (%zu), %llu errors%s%s",
                        g_port_ready.load() ? "running" : g_wind_port.status().c_str(), g_wind_port.pipeline_count(),
                        g_wind_ready.load() ? (g_config.wind_trees ? "running" : "paused")
                        : g_config.wind_trees ? g_wind.status().c_str()
                                              : "off",
                        g_wind.pipeline_count(), static_cast<unsigned long long>(g_wind_errors.load()),
                        g_wind_error.empty() ? "" : ": ", g_wind_error.c_str());
          else
            ImGui::Text("Wind: %s (%zu pipelines, %llu errors)%s%s",
                        g_wind_ready.load() ? "running (stream output)" : g_wind.status().c_str(),
                        g_wind.pipeline_count(), static_cast<unsigned long long>(g_wind_errors.load()),
                        g_wind_error.empty() ? "" : ": ", g_wind_error.c_str());
        }
      }
      if (g_config.water_reflections && SsrWanted()) {
        std::unique_lock lock(g_ssr_mutex, std::try_to_lock);
        if (lock.owns_lock() && g_water_ssr.sized() && g_ssr_chain.load()) {
          ImGui::Text("Water SSR: tracing %ldx%ld (%.0f MB)", std::lround(g_water_ssr.share_width()),
                      std::lround(g_water_ssr.share_height()),
                      static_cast<double>(g_water_ssr.bytes()) / 1048576.0);
        }
      }
      ImGui::TreePop();
    }

    if (ImGui::TreeNode("Multi-Frame Capture & Overlays")) {
      if (ImGui::Button("Dump timeline now")) {
        const std::string msg = g_diag_capture.DumpTimelineNow(g_addon_dir / L"shots");
        Log(reshade::log::level::info, "Diagnostics: " + msg);
      }
      ImGui::SameLine();
      if (ImGui::Button("Capture burst (F10)")) {
        const uint32_t n = g_diag_capture.ui_burst_frames.load(std::memory_order_relaxed);
        const uint32_t mask = erdlss::DiagCapture::kDefaultChannels;
        const bool full = g_diag_capture.ui_full_res.load(std::memory_order_relaxed);
        if (g_diag_capture.StartBurst(g_addon_dir / L"shots", g_frame.load() + 1, n, mask, full)) {
          Log(reshade::log::level::info, "Diagnostics burst started: " + std::to_string(n) + " frames.");
        }
      }
      int frames = static_cast<int>(g_diag_capture.ui_burst_frames.load(std::memory_order_relaxed));
      if (ImGui::SliderInt("Burst frames", &frames, 2, 16)) {
        g_diag_capture.ui_burst_frames.store(static_cast<uint32_t>(frames), std::memory_order_relaxed);
      }
      bool full_res = g_diag_capture.ui_full_res.load(std::memory_order_relaxed);
      if (ImGui::Checkbox("Full-res PNGs (off = fast half-res)", &full_res)) {
        g_diag_capture.ui_full_res.store(full_res, std::memory_order_relaxed);
      }
      bool hotkey = g_diag_capture.ui_hotkey_enabled.load(std::memory_order_relaxed);
      if (ImGui::Checkbox("Enable F10 burst capture hotkey", &hotkey)) {
        g_diag_capture.ui_hotkey_enabled.store(hotkey, std::memory_order_relaxed);
      }
      bool show_grid = g_diag_capture.ui_show_tile_grid.load(std::memory_order_relaxed);
      if (ImGui::Checkbox("Show world tile & origin borders (3D HUD)", &show_grid)) {
        g_diag_capture.ui_show_tile_grid.store(show_grid, std::memory_order_relaxed);
      }
      ImGui::SetItemTooltip("Projects world borders over the game (Gold = 256 m tile edges, Cyan = 256 m grid, "
                            "Green = 32 m origin/chunk grid) plus live coordinates.");
      ImGui::TextWrapped("  Status: %s", g_diag_capture.Status().c_str());
      ImGui::TreePop();
    }

    if (ImGui::TreeNode("Developer")) {
      bool changed = ImGui::Checkbox("Flip jitter X", &g_config.flip_jitter_x);
      changed |= ImGui::Checkbox("Flip jitter Y", &g_config.flip_jitter_y);
      changed |= ImGui::Checkbox("Flip motion vectors", &g_config.flip_motion);
      changed |= ImGui::Checkbox("Use the depth copy", &g_config.use_depth_copy);
      if (changed) {
        g_reset = true;
        SaveConfig();
      }
      if (ImGui::Button("Dump nearby static props (1 frame)")) {
        g_rt_prop_dump.Arm(g_frame.load() + 1, "Capturing next frame...");
      }
      ImGui::SetItemTooltip("Logs depth-writing static Prop/Terrain draws for 1 frame to shots/rtprop.txt and "
                            "ReShade.log.");
      if (const std::string dump_status = g_rt_prop_dump.StatusText(); !dump_status.empty()) {
        ImGui::TextWrapped("  %s", dump_status.c_str());
      }
      ImGui::TreePop();
    }
  }

  // === Restore Defaults ===
  ImGui::Separator();
  static uint64_t s_restored_at_frame = 0;
  if (ImGui::Button("Restore Defaults")) {
    erdlss::RestoreAddonDefaults(g_config, g_rt_settings, g_rt_blas_batch, g_rt_prop_blas, g_rr_preset);
    SetRtPlusEnabled(true);
    SetDlssEnabled(g_config.enabled.load());
    SetRayReconstruction(g_config.ray_reconstruction.load());
    SetObjectBlur(g_config.object_blur);
    SetFrameGeneration(g_config.frame_generation);
    if (g_fg.loaded())
      g_fg.SetReflex(g_config.reflex);
    else if (g_nvidia_ready)
      g_reflex.SetEnabled(g_config.reflex);
    g_rt_debug_view.store(erdlss::RtDebugView::kOff, std::memory_order_relaxed);
    g_recreate = true;
    g_reset = true;
    SaveConfig();
    s_restored_at_frame = g_frame.load(std::memory_order_relaxed);
  }
  ImGui::SetItemTooltip("Restores the shipped Balanced RT preset and default DLSS/motion-vector settings.");
  if (s_restored_at_frame != 0 && g_frame.load(std::memory_order_relaxed) <= s_restored_at_frame + 240u) {
    ImGui::SameLine();
    ImGui::TextDisabled("Restored Balanced defaults");
  }
}

// 3D world-space tile & floating-origin border HUD (drawn on ImGui's background draw list every frame while enabled,
// after post-processing).
void DrawWorldTileBordersOverlay(effect_runtime*) {
  // Always-on compact GPU & CPU profiler HUDs (drawn on background draw list even when ReShade menu is closed).
  const float gpu_hud_h = erdlss::DrawGpuProfilerHud(g_rt_timer, static_cast<double>(g_frame_time_ms.load()), RtPlusEnabled());
  erdlss::DrawCpuProfilerHud(gpu_hud_h > 0.0f ? (14.0f + gpu_hud_h + 10.0f) : 14.0f);

  if (!g_diag_capture.ui_show_tile_grid.load(std::memory_order_relaxed)) return;

  const uint64_t frame = g_frame.load(std::memory_order_relaxed);
  float vp[16] = {};
  float cam[3] = {};
  bool have_cam = false;
  {
    std::lock_guard lock(g_last_light_cam_mutex);
    if (g_last_light_cam_frame != 0 && frame <= g_last_light_cam_frame + 4 &&
        (g_last_light_cam.view_proj[0] != 0.0f || g_last_light_cam.view_proj[5] != 0.0f)) {
      std::memcpy(vp, g_last_light_cam.view_proj, sizeof(vp));
      std::memcpy(cam, g_last_light_cam.camera, sizeof(cam));
      have_cam = true;
    }
  }
  if (!have_cam) {
    std::lock_guard lock(g_scene_mutex);
    if (g_scene.width > 0 && (g_scene.fg.view_proj[0] != 0.0f || g_scene.fg.view_proj[5] != 0.0f)) {
      std::memcpy(vp, g_scene.fg.view_proj, sizeof(vp));
      std::memcpy(cam, g_scene.camera, sizeof(cam));
      have_cam = true;
    }
  }
  if (!have_cam) return;

  float orig[3] = {};
  uint64_t orig_epoch = 0;
  g_rt_prop_blas.GetOriginAccum(frame, orig, &orig_epoch);
  erdlss::DrawWorldTileBordersHud(vp, cam, orig, orig_epoch,
                                  g_rt_prop_blas.origin_snaps.load(std::memory_order_relaxed));
}

}  // namespace erdlss::addon
