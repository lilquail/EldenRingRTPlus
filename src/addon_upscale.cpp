// Dynamic-resolution upscaling, post-TAA fixups, dual predication, and list-kind learning.
// SPDX-License-Identifier: MIT

#include "addon_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_set>

namespace erdlss::addon {

uint32_t EngineRenderSize(uint32_t size, float scale) {
  return std::min(size, 4 * static_cast<uint32_t>(std::floor(size * scale / 4.0f + 0.5f)));
}

bool AtRequestedRenderSize(uint32_t size, uint32_t input, float scale) {
  const uint32_t want = EngineRenderSize(size, scale);
  return input <= want + kRenderSizeSlack && want <= input + kRenderSizeSlack;
}

uint32_t FeatureRenderSize(uint32_t size, uint32_t input, float scale) {
  const uint32_t want = EngineRenderSize(size, scale);
  // Honor the game's rounding near the requested size. A transitional frame at the old scale must not cap the
  // new feature there, or ApplyRenderScale can never reach a larger requested scale.
  return AtRequestedRenderSize(size, input, scale) ? std::max(want, input) : want;
}

// The jitter in the scene constants comes from the latest scene draw, recorded in another command list, and was the
// previous frame's in 2-3% of frames at a busy spot (a site of grace): presets M and L showed it as the whole world
// jumping, K smoothed over it. The game computes the jitter from the TAA filter's counter, Halton(counter + 1, 2 and
// 3) - 0.5 render pixels (0x141AD7470), and the counter has already advanced when the TAA draw is recorded, so this
// frame's jitter is the "previous" position. CheckJitter compares the two every frame and gives DLSS the counter's
// value (the combination that matched most often, once it matched 60 times; remote "jittersrc scene" switches back).
float Halton(uint32_t index, uint32_t base) {
  float f = 1.0f, r = 0.0f;
  while (index > 0) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(index % base);
    index /= base;
  }
  return r;
}

void CheckJitter(float scene_x, float scene_y, float* out_x, float* out_y) {
  uint32_t counter = 0, phases = 0;
  bool doubled = false;
  if (!g_taa_jitter.ReadCounter(&counter, &phases, &doubled) || phases == 0 || phases > 256) {
    std::lock_guard lock(g_jitter_stats_mutex);
    ++g_jitter_unread;
    return;
  }
  const uint32_t wrap = doubled ? phases * 2 : phases;
  float cand[12][2];
  for (int k = 0; k < 3; ++k) {  // 0 next (counter + 1), 1 current, 2 previous (counter - 1)
    const uint32_t c = (counter % wrap + wrap + 1 - static_cast<uint32_t>(k)) % wrap;
    const uint32_t index = (doubled ? c >> 1 : c) + 1;
    const float hx = Halton(index, 2) - 0.5f, hy = Halton(index, 3) - 0.5f;
    for (int fx = 0; fx < 2; ++fx)
      for (int fy = 0; fy < 2; ++fy) {
        const int i = k * 4 + fx * 2 + fy;
        cand[i][0] = fx ? -hx : hx;
        cand[i][1] = fy ? -hy : hy;
      }
  }
  std::lock_guard lock(g_jitter_stats_mutex);
  int matched = -1;
  for (int i = 0; i < 12 && matched < 0; ++i)
    if (std::fabs(cand[i][0] - scene_x) < 0.002f && std::fabs(cand[i][1] - scene_y) < 0.002f) matched = i;
  if (matched >= 0) {
    ++g_jitter_matches[matched];
  } else {
    ++g_jitter_mismatches;
    if (g_jitter_samples.size() < 8) {
      char text[200];
      std::snprintf(text, sizeof(text), "frame %llu: scene %+.4f %+.4f, counter %u of %u%s: current %+.4f %+.4f, "
                    "previous %+.4f %+.4f", static_cast<unsigned long long>(g_frame.load()), scene_x, scene_y,
                    counter, phases, doubled ? " (doubled)" : "", cand[4][0], cand[4][1], cand[8][0], cand[8][1]);
      g_jitter_samples.push_back(text);
    }
  }
  if (g_jitter_source.load() != 1) return;
  // The counter's value with the combination that matched most often.
  int best = 0;
  for (int i = 1; i < 12; ++i)
    if (g_jitter_matches[i] > g_jitter_matches[best]) best = i;
  if (g_jitter_matches[best] < 60) return;
  *out_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * cand[best][0];
  *out_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * cand[best][1];
}

// Upscaling: replaces the TAA draw by a copy of its input into its target (the next frame's history, and whatever
// else reads it, gets the current image) and records the DLSS inputs for FinishUpscale. Under g_dlss_mutex.
bool PassThroughTaa(command_list* cmd_list, CmdData& data, resource color, resource target, resource motion,
                    const SceneParams& scene, uint32_t width, uint32_t height, uint32_t in_width, uint32_t in_height) {
  device* const dev = cmd_list->get_device();
  // The depth copy the post-processing samples; the depth buffer itself is bound again while the UI is drawn.
  const resource depth = data.depth_copy != 0 ? data.depth_copy : resource{g_depth_copy.load()};
  if (depth == 0) return false;
  const resource_desc dd = dev->get_resource_desc(depth);
  if (dd.texture.width != width || dd.texture.height != height) return false;

  cmd_list->barrier(color, resource_usage::shader_resource, resource_usage::copy_source);
  cmd_list->barrier(target, resource_usage::render_target, resource_usage::copy_dest);
  cmd_list->copy_resource(color, target);
  cmd_list->barrier(target, resource_usage::copy_dest, resource_usage::render_target);
  cmd_list->barrier(color, resource_usage::copy_source, resource_usage::shader_resource);

  g_upscale.depth = depth;
  g_upscale.motion = motion;
  g_upscale.width = in_width;
  g_upscale.height = in_height;
  g_upscale.jitter_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  g_upscale.jitter_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  g_upscale.mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  g_upscale.reset = g_reset.exchange(false);
  g_upscale.frame = g_frame.load();
  data.taa_passthrough = true;
  return true;
}

// Upscaling at the TAA, after DLSS wrote the full image: stretches the buffers the passes after the TAA read that the
// scene rendered at the render size (depth buffer and its copy for the particles and light shafts, the scene's motion
// for the bloom, the emissive buffer for the glow, the half-size depth for the depth of field).
void StretchPostInputs(command_list* cmd_list, CmdData& data, uint32_t width, uint32_t height, uint32_t in_width,
                       uint32_t in_height) {
  std::lock_guard resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!g_stretch.ready() && !g_stretch_failed &&
      !g_stretch.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()))) {
    g_stretch_failed = true;
    Log(reshade::log::level::error, "Stretch passes unavailable: " + g_stretch.status());
  }
  erdlss::Marker(native, L"ERDLSS stretch");
  erdlss::ScopedRtSpan stretch_span(&g_rt_timer, native, erdlss::RtStage::kPostStretch);
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  const resource depth_copy = data.depth_copy != 0 ? data.depth_copy : resource{g_depth_copy.load()};
  const uint64_t inputs[] = {depth.handle, depth_copy.handle, g_motion_src.load(), g_emissive.load(),
                             g_half_depth.load()};
  uint32_t stretched = 0, skipped = 0;
  for (const uint64_t res : inputs) {
    if (res == 0) continue;
    Watch(res);
    const resource_usage usage = WatchedUsage(res);
    const resource_desc d = dev->get_resource_desc(resource{res});
    // The share of this texture the scene used (the half-size depth is half the output size).
    const auto w = static_cast<uint32_t>(std::lround(double(d.texture.width) * in_width / width));
    const auto h = static_cast<uint32_t>(std::lround(double(d.texture.height) * in_height / height));
    if (g_stretch_failed || usage == resource_usage::undefined ||
        !g_stretch.Run(native, reinterpret_cast<ID3D12Resource*>(res), ToD3D12(usage), w, h))
      ++skipped;
    else
      ++stretched;
  }
  RestoreTaaState(cmd_list, data);
  static uint32_t last_stretched = ~0u;
  if (stretched != last_stretched) {
    last_stretched = stretched;
    Log(reshade::log::level::info, "Upscaling: " + std::to_string(stretched) + " buffers stretched to full size, " +
                                       std::to_string(skipped) + " skipped (unknown yet).");
  }
}

// Logs each particle pipeline name the first time its screen-copy rectangle is scaled (40 names at most).
void NoteScreenRect(const std::string& name, const float* before, float sx, float sy) {
  static std::mutex mutex;
  static std::unordered_set<std::string> seen;
  {
    std::lock_guard lock(mutex);
    if (seen.size() >= 40 || !seen.insert(name).second) return;
  }
  char text[256];
  std::snprintf(text, sizeof(text), "Screen copy rectangle: %s (%g, %g)-(%g, %g) -> (%g, %g)-(%g, %g)", name.c_str(),
                before[0], before[1], before[2], before[3], before[0] / sx, before[1] / sy, before[2] / sx,
                before[3] / sy);
  Log(reshade::log::level::info, text);
}

bool FixParticleSizes(command_list* cmd_list, uint64_t pipeline, const std::string& name, bool compute, float rw,
                      float rh, float ow, float oh) {
  if (!g_particle_sizes.load()) return false;
  const auto near_pair = [](const float* v, float w, float h) {
    return std::fabs(v[0] - w) <= 1.0f && std::fabs(v[1] - h) <= 1.0f;
  };
  const auto reciprocal_pair = [](const float* v, float w, float h) {
    return v[0] > 0.0f && v[1] > 0.0f && std::fabs(v[0] * w - 1.0f) < 2e-3f && std::fabs(v[1] * h - 1.0f) < 2e-3f;
  };
  std::vector<SizeSlot> slots;
  bool scan = false;
  {
    std::lock_guard lock(g_particle_slots_mutex);
    ParticleSlots& p = g_particle_slots[pipeline];
    scan = p.scans < 4;
    if (scan) ++p.scans;
    slots = p.slots;
  }
  if (scan) {
    const std::vector<shader_stage> stages =
        compute ? std::vector<shader_stage>{shader_stage::compute}
                : std::vector<shader_stage>{shader_stage::vertex, shader_stage::pixel};
    std::vector<float> v;
    for (const shader_stage stage : stages)
      for (uint32_t reg = 0; reg < 4; ++reg) {
        if (!ReadBoundConstants(cmd_list, stage, reg, &v)) continue;
        for (size_t i = 0; i + 1 < v.size(); ++i) {
          if (i % 4 == 3) continue;  // a pair within one float4
          const bool size = near_pair(&v[i], rw, rh), reciprocal = !size && reciprocal_pair(&v[i], rw, rh);
          const bool half = !size && !reciprocal && near_pair(&v[i], rw * 0.5f, rh * 0.5f);
          if (!size && !reciprocal && !half) continue;
          const SizeSlot s = {stage, reg, static_cast<uint32_t>(i * 4), reciprocal};
          const auto same = [&s](const SizeSlot& o) {
            return o.stage == s.stage && o.reg == s.reg && o.offset == s.offset;
          };
          bool known = std::any_of(slots.begin(), slots.end(), same);
          if (!known && !half) {
            slots.push_back(s);
            std::lock_guard lock(g_particle_slots_mutex);
            std::vector<SizeSlot>& kept = g_particle_slots[pipeline].slots;
            if (std::none_of(kept.begin(), kept.end(), same)) kept.push_back(s);
          }
          if (!known && g_particle_size_lines.fetch_add(1) < 40) {
            char text[256];
            std::snprintf(text, sizeof(text), "Particle constants: %s %s b%u +%u holds %s (%g, %g)%s", name.c_str(),
                          stage == shader_stage::vertex ? "VS" : stage == shader_stage::pixel ? "PS" : "CS", reg,
                          static_cast<unsigned>(i * 4),
                          size ? "the render size" : reciprocal ? "the render size's reciprocal" : "half the render size",
                          v[i], v[i + 1], half ? "; left as it is" : "; set to the output size");
            Log(reshade::log::level::info, text);
          }
          ++i;  // the pair's second float
        }
      }
  }
  bool fixed = false;
  for (const SizeSlot& s : slots)
    fixed |= EditBoundConstants(cmd_list, s.stage, s.reg, s.offset, 2, [&](float* v) {
      if (s.reciprocal ? !reciprocal_pair(v, rw, rh) : !near_pair(v, rw, rh)) return false;
      v[0] = s.reciprocal ? 1.0f / ow : ow;
      v[1] = s.reciprocal ? 1.0f / oh : oh;
      return true;
    });
  if (fixed) ++g_particle_size_fixes;
  return fixed;
}

bool Predicates::Ready(ID3D12Device* device) {
    erdlss::DeferredReleaseList to_release;
    std::lock_guard lock(mutex);
    if (buffer != nullptr) return true;
    if (failed || device == nullptr) return false;
    buffer = erdlss::CreateBuffer(device, kSlots * sizeof(uint64_t), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ);
    void* data = nullptr;
    const D3D12_RANGE none = {0, 0};
    if (buffer == nullptr || FAILED(buffer->Map(0, &none, &data))) {
      to_release.Take(buffer);
      failed = true;
      return false;
    }
    buffer->SetName(L"EldenRingDLSS predicates");
    mapped = static_cast<uint64_t*>(data);
    std::memset(mapped, 0, kSlots * sizeof(uint64_t));
    return true;
  }

// Upscaling at the TAA: corrects a pass recorded after the TAA in the same command list. The engine sized it for the
// scene's share of the targets; DLSS made the frame full size. Every correction checks the values it replaces, so a
// pass that is already full size stays as it is. The values (docs/recon.md, round 4; tools/rdc_cbdump.py on the 67%
// and 100% captures): full-size viewports, cbPostProcessCommon's four screen-percentage pairs, the particles'
// g_dynamicResolution_UVScale and screen sizes, the particle simulation's dynamicResolutionX/Y, and the glow blur's
// viewport-derived scales.
// CB_BOKEH_PARAM (pixel b0, byte 144): float4 dynamicScreenPercentage[4], each holding
// (scaleX, scaleY, texelSizeRecipX, texelSizeRecipY) for the sampled bokeh pyramid levels.
bool PatchSceneBokehPercentages(float* dynamic_screen_percentages) {
  bool changed = false;
  for (int level = 0; level < 4; ++level) {
    float* const entry = dynamic_screen_percentages + level * 4;
    if (IsShare(entry[0]) && IsShare(entry[1])) {
      entry[0] = entry[1] = 1.0f;
      changed = true;
    }
  }
  return changed;
}

void CorrectPostPassImpl(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix);

// For a list decided at submission (`data.dual`), the constant edits wait for the submission and the viewport and
// scissor go to `fix` for a draw recorded twice; otherwise everything is applied now.
void CorrectPostPass(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix) {
  if (!data.dual) return CorrectPostPassImpl(cmd_list, data, compute, nullptr);
  t_defer = &data.edits;
  CorrectPostPassImpl(cmd_list, data, compute, fix);
  t_defer = nullptr;
}

void CorrectPostPassImpl(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix) {
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  if (state == nullptr) return;
  const std::string name = PipelineName(data.current.handle);
  bool fixed = false;
  const float sx = data.post_scale[0], sy = data.post_scale[1];
  const float out_w = static_cast<float>(data.out_width), out_h = static_cast<float>(data.out_height);
  if (compute) {
    if (name == "CS_VFX_StandardParticleForce")  // ccbSceneParam (b0): dynamicResolutionX/Y at byte 568
      fixed = EditBoundConstants(cmd_list, shader_stage::compute, 0, 568, 2, [](float* v) {
        if (!IsShare(v[0]) || !IsShare(v[1])) return false;
        v[0] = v[1] = 1.0f;
        return true;
      });
    if (name.find("_VFX_") != std::string::npos)
      fixed |= FixParticleSizes(cmd_list, data.current.handle, name, true, std::round(out_w * sx),
                                std::round(out_h * sy), out_w, out_h);
    if (fixed) ++g_post_fixes;
    return;
  }
  device* const dev = cmd_list->get_device();

  // The viewport: the scene's share of the target becomes the whole target. Except for the water's screen-space
  // reflection source (SampleColor1 after the depth of field: a half-size copy of the frame that the next frame's
  // M[Water]*_FwdSsr draws read as g_PrevFrameTexture before the TAA, in the scene's share like everything there):
  // it keeps the share and only reads the whole full-size frame (cbPostProcessCommon below). Filled whole, the water
  // reflected the top-left part of the screen (a lit pillar, the stars) at render scales below 1, unless the water
  // draws are told to read all of it too: with the native-size water reflections (SsrWaterDraw), which want a
  // native-size image to reflect.
  float old_vp[2] = {0, 0}, new_vp[2] = {0, 0};
  const bool reflection_source = name == "SampleColor1";
  if (state->viewport_count > 0 && (!reflection_source || g_config.water_reflections)) {
    const viewport vp = state->viewports[0];
    resource target = {0};
    if (state->rt_count > 0 && state->render_targets[0] != 0)
      target = dev->get_resource_from_view(state->render_targets[0]);
    else if (state->depth_stencil != 0)
      target = dev->get_resource_from_view(state->depth_stencil);
    if (target != 0 && vp.x == 0 && vp.y == 0) {
      const resource_desc td = dev->get_resource_desc(target);
      const auto tw = static_cast<float>(td.texture.width), th = static_cast<float>(td.texture.height);
      if (vp.width < tw && std::fabs(vp.width - std::round(tw * sx)) <= 1.0f &&
          std::fabs(vp.height - std::round(th * sy)) <= 1.0f) {
        viewport full = vp;
        full.width = tw;
        full.height = th;
        const rect scissor = {0, 0, static_cast<int32_t>(tw), static_cast<int32_t>(th)};
        if (fix != nullptr) {
          fix->viewport = fix->scissor = true;
          fix->vp = full;
          fix->sc = scissor;
        } else {
          cmd_list->bind_viewports(0, 1, &full);
          cmd_list->bind_scissor_rects(0, 1, &scissor);
          state->viewports[0] = full;
          state->scissor_rects[0] = scissor;
          if (state->scissor_count == 0) state->scissor_count = 1;
        }
        old_vp[0] = vp.width, old_vp[1] = vp.height, new_vp[0] = tw, new_vp[1] = th;
        fixed = true;
        if (reflection_source) g_ssr_prev_full = g_frame.load();
      }
    }
  }
  const bool particles = name.rfind("GXFfx", 0) == 0 || name.rfind("PS_VFX_", 0) == 0;
  // cbPostProcessCommon (b4, vertex or pixel shader): g_dynamicScreenPercentage, _Primary, _Prev, _PrevPrimary
  // (bytes 0, 16, 32, 48), each followed by a texel size. Particles (often hundreds of draws) have none.
  if (!particles)
    for (const shader_stage stage : {shader_stage::vertex, shader_stage::pixel})
      fixed |= EditBoundConstants(cmd_list, stage, 4, 0, 14, [](float* v) {
        if (!IsShare(v[0]) || !IsShare(v[1]) || std::fabs(v[0] - v[4]) > 0.01f) return false;
        for (const int i : {0, 1, 4, 5, 8, 9, 12, 13})
          if (IsShare(v[i])) v[i] = 1.0f;
        return true;
      });
  if (particles) {
    // Effects that read a copy of the screen (the heat distortion GXFfxdistortion*, the radial blur of a breaking jar
    // GXFfxradialBlur) sample it inside g_resolveRectUV (PSCommonBuffer byte 16: min u, v, max u, v), which the engine
    // gives in the scene's share; the copy is full size after DLSS. Scaled for every particle pipeline while
    // g_dynamicResolution_UVScale still shows the share (it is set to 1 just below), if the rectangle lies inside the
    // share (unused, it holds 1s or zeros). Only the distortion was corrected until 2026-10-23, when the jar's radial
    // blur smeared a box of the wrong part of the screen at 50%.
    bool share = false;
    EditBoundConstants(cmd_list, shader_stage::pixel, 0, 816, 2, [&share](float* v) {
      share = IsShare(v[0]) && IsShare(v[1]);
      return false;
    });
    if (share && g_screen_rect_fix.load()) {
      float before[4] = {};
      const bool scaled = EditBoundConstants(cmd_list, shader_stage::pixel, 0, 16, 4, [&](float* v) {
        if (v[0] < 0.0f || v[1] < 0.0f || v[0] > v[2] || v[1] > v[3] || v[2] > sx + 1e-3f || v[3] > sy + 1e-3f ||
            (v[2] == 0.0f && v[3] == 0.0f))
          return false;
        std::memcpy(before, v, sizeof(before));
        v[0] /= sx, v[1] /= sy, v[2] /= sx, v[3] /= sy;
        return true;
      });
      fixed |= scaled;
      if (scaled) NoteScreenRect(name, before, sx, sy);
    }
    // PSCommonBuffer (pixel b0): g_dynamicResolution_UVScale (byte 816) = (share x, share y, 1, 1).
    fixed |= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 816, 4, [](float* v) {
      if (!IsShare(v[0]) || !IsShare(v[1]) || v[2] != 1.0f || v[3] != 1.0f) return false;
      v[0] = v[1] = 1.0f;
      return true;
    });
    // VSCommonBuffer (vertex b0) of the point sprites: g_screenSize and g_recScreenSize (bytes 208, 216) and the
    // tile lighting's screenSize (608: size and its reciprocal).
    const auto render_size = [&](const float* v) {
      return std::fabs(v[0] - std::round(out_w * sx)) <= 1.0f && std::fabs(v[1] - std::round(out_h * sy)) <= 1.0f;
    };
    // (The distortion's vertex constants have the same tile lighting screenSize at 608.)
    if (name.find("PointSprite") != std::string::npos || name.find("distortion") != std::string::npos)
      for (const uint32_t offset : name.find("PointSprite") != std::string::npos ? std::vector<uint32_t>{208u, 608u}
                                                                                    : std::vector<uint32_t>{608u})
        fixed |= EditBoundConstants(cmd_list, shader_stage::vertex, 0, offset, 4, [&](float* v) {
          if (!render_size(v)) return false;
          v[0] = out_w, v[1] = out_h, v[2] = 1.0f / out_w, v[3] = 1.0f / out_h;
          return true;
        });
    // The render size anywhere else in their constants.
    fixed |= FixParticleSizes(cmd_list, data.current.handle, name, false, std::round(out_w * sx),
                              std::round(out_h * sy), out_w, out_h);
  }
  // The heat distortion's screen copy (PointSampleColor1 before each GXFfxdistortion* draw) copies one particle's
  // rectangle: a full-size viewport with a scissor in the scene's share. Scaled with g_resolveRectUV.
  if (name == "PointSampleColor1" && new_vp[0] == 0 && state->scissor_count > 0 && state->viewport_count > 0 &&
      state->rt_count > 0 && state->render_targets[0] != 0) {
    const rect r = state->scissor_rects[0];
    const resource_desc td = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
    const auto tw = static_cast<int32_t>(td.texture.width), th = static_cast<int32_t>(td.texture.height);
    const auto share_w = static_cast<int32_t>(std::lround(tw * sx)), share_h = static_cast<int32_t>(std::lround(th * sy));
    if (state->viewports[0].width >= static_cast<float>(tw) && r.right <= share_w + 1 && r.bottom <= share_h + 1 &&
        (r.right - r.left < tw || r.bottom - r.top < th)) {
      const rect scaled = {static_cast<int32_t>(std::floor(r.left / sx)), static_cast<int32_t>(std::floor(r.top / sy)),
                           (std::min)(tw, static_cast<int32_t>(std::ceil(r.right / sx))),
                           (std::min)(th, static_cast<int32_t>(std::ceil(r.bottom / sy)))};
      if (fix != nullptr) {
        fix->scissor = true;
        fix->sc = scaled;
      } else {
        cmd_list->bind_scissor_rects(0, 1, &scaled);
        state->scissor_rects[0] = scaled;
      }
      fixed = true;
      static std::atomic<uint32_t> logged{0};
      if (logged++ < 2)
        Log(reshade::log::level::info, "Distortion copy scissor " + std::to_string(r.left) + "," +
                                           std::to_string(r.top) + "-" + std::to_string(r.right) + "," +
                                           std::to_string(r.bottom) + " -> " + std::to_string(scaled.left) + "," +
                                           std::to_string(scaled.top) + "-" + std::to_string(scaled.right) + "," +
                                           std::to_string(scaled.bottom) + " (target " + std::to_string(tw) + "x" +
                                           std::to_string(th) + ")");
    } else {
      static std::atomic<uint32_t> logged{0};
      if (logged++ < 2)
        Log(reshade::log::level::info, "PointSampleColor1 in a corrected list left as it is: scissor " +
                                           std::to_string(r.left) + "," + std::to_string(r.top) + "-" +
                                           std::to_string(r.right) + "," + std::to_string(r.bottom) + ", viewport " +
                                           std::to_string(static_cast<int>(state->viewports[0].width)) + ", target " +
                                           std::to_string(tw) + "x" + std::to_string(th));
    }
  }
  if (name == "Sample13Weight" && new_vp[0] != 0) {
    // cbFilterParam (pixel b0): g_vRandomRatationTexScale (byte 0) is the viewport over the 64-texel noise texture,
    // g_vScreenSpaceTexCoordScale (16) one over the viewport.
    fixed |= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 0, 6, [&](float* v) {
      v[0] *= new_vp[0] / old_vp[0], v[1] *= new_vp[1] / old_vp[1];
      v[4] = 1.0f / new_vp[0], v[5] = 1.0f / new_vp[1];
      return true;
    });
  }
  if (name.rfind("SceneBokeh_", 0) == 0) {
    // SceneBokeh_SimpleBlur* does not bind cbPostProcessCommon (b4); it reads dynamicScreenPercentage[4] from
    // CB_BOKEH_PARAM (pixel b0, byte 144). Leaving those at the render share zooms the top-left quadrant across
    // the full screen (e.g. during the Site of Grace rest blur).
    fixed |= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 144, 16, PatchSceneBokehPercentages);
  }
  if (fixed) ++g_post_fixes;
}

// The first draw or dispatch names the command list's kind: its pipeline and, for a draw, the texture it draws into.
// A kind only ever submitted after the TAA (learned in OnExecuteCommandList) is corrected throughout. The target is
// part of the kind because the particle lists start with the same few pipelines before and after the TAA, depending
// on which effects are on screen (scene particles before the TAA drew as flat squares when their list was mistaken
// for a post-processing one).
void SignList(command_list* cmd_list, CmdData& data, bool draw) {
  if (data.signed_) return;
  data.signed_ = true;
  uint64_t target = 0;
  if (draw) {
    if (erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list)) {
      device* const dev = cmd_list->get_device();
      if (state->rt_count > 0 && state->render_targets[0] != 0)
        target = dev->get_resource_from_view(state->render_targets[0]).handle;
      else if (state->depth_stencil != 0)
        target = dev->get_resource_from_view(state->depth_stencil).handle;
    }
  }
  data.signature = data.current.handle ^ (target * 0x9E3779B97F4A7C15ull);
  data.first_target = target;
  const bool need_post = g_post_fix && g_config.enabled && g_config.render_scale < 1.0f && g_last_out_width.load() != 0;
  if (!need_post && g_passlog_frame.load(std::memory_order_relaxed) == 0) return;
  const std::string first = PipelineName(data.current.handle);
  {
    std::lock_guard names_lock(g_kind_names_mutex);
    if (g_kind_names.size() < 4096) g_kind_names.try_emplace(data.signature, first);
  }
  if (!need_post) return;
  // Particle lists start with an effect's pipeline (GXFfx*, *_VFX_*), before the TAA as well as after it.
  const bool particles = first.rfind("GXFfx", 0) == 0 || first.find("_VFX_") != std::string::npos;
  {
    std::lock_guard lock(g_kinds_mutex);
    const int state = KindState(data.signature);
    data.kind_state = state;
    const int rule = g_dual_rule.load();
    const bool decide = state == 3 || state == 4 || (rule >= 1 && state == 0) || (rule >= 2 && state == 2) ||
                        (rule >= 3 && state == 1 && particles);
    if (decide && g_dual_enabled.load() &&
        g_predicates.Ready(reinterpret_cast<ID3D12Device*>(cmd_list->get_device()->get_native()))) {
      data.dual = true;
      data.pred_slot = g_predicates.next++ % Predicates::kSlots;
      ++g_dual_lists;
    } else if (state != 2 && state != 4) {
      return;  // before the TAA, or without predicates the old majority rule: corrected only if mostly after
    }
  }
  data.post_fix = true;
  data.post_scale[0] = g_last_post_scale_x.load();
  data.post_scale[1] = g_last_post_scale_y.load();
  data.out_width = g_last_out_width.load();
  data.out_height = g_last_out_height.load();
}

std::string KindName(uint64_t signature) {
  std::lock_guard lock(g_kind_names_mutex);
  const auto it = g_kind_names.find(signature);
  char id[24];
  std::snprintf(id, sizeof(id), " %04llx", static_cast<unsigned long long>(signature & 0xFFFF));
  return (it == g_kind_names.end() ? std::string("?") : it->second) + id;
}

// A list drawn on the unexpected side of the TAA (not decided at submission): logged per kind the first time and
// then at most every 600 frames, 400 lines in all.
void NoteSurpriseLocked(const CmdData& data, bool after) {
  Surprise& s = g_surprises[data.signature];
  ++(after ? s.after : s.before);
  s.state = data.kind_state;
  const uint64_t frame = g_frame.load();
  if (g_surprise_lines >= 400 || (s.last_log != 0 && frame - s.last_log < 600)) return;
  s.last_log = frame;
  ++g_surprise_lines;
  Log(reshade::log::level::info, "Unexpected side: " + KindName(data.signature) + " (state " +
                                     std::to_string(data.kind_state) + " when recorded) drawn " +
                                     (after ? "uncorrected after the TAA" : "corrected before the TAA") + ", frame " +
                                     std::to_string(frame) + " (" + std::to_string(s.after) + " after, " +
                                     std::to_string(s.before) + " before so far)");
}

// Learns the list kinds collected since the last frame end if they had a TAA; the caller holds g_kinds_mutex.
void LearnListKindsLocked() {
  if (g_frame_taa_submitted) {
    for (const auto& [signature, after] : g_frame_lists) {
      ListKind& kind = g_list_kinds[signature];
      kind.history = (kind.history << 1) | (after ? 1u : 0u);
      kind.count = (std::min)(kind.count + 1, 64u);
      const int state = KindState(signature);
      if (state == 3 || state == 4) kind.mixed = true;
      if ((state == 3 || state == 4) && g_frame.load() - kind.last_log > 3600) {
        kind.last_log = g_frame.load();
        Log(reshade::log::level::info, "A command list kind (" + KindName(signature) + ") came both before and after "
                                       "the TAA; " + (state == 4 ? "mostly after: corrected." : "mostly before: not "
                                       "corrected."));
      }
    }
  }
  g_frame_lists.clear();
  g_frame_taa_submitted = false;
}

// At present: frames that ended at their UI composite were learned there, and the lists collected since belong to the
// next frame; other frames (menus, no UI composite) are learned here.
void LearnListKinds() {
  std::lock_guard lock(g_kinds_mutex);
  if (!g_frame_closed_by_ui) {
    LearnListKindsLocked();
    return;
  }
  g_frame_closed_by_ui = false;
  if (!g_frame_lists.empty() && g_early_list_frames++ == 0)
    Log(reshade::log::level::info, std::to_string(g_frame_lists.size()) +
                                       " command lists of the next frame came before present; they count as before "
                                       "the TAA.");
}

// Every named draw (no materials) of the frame, with its command list and thread, whether it follows an upscaled TAA
// in its command list (corrected), and its viewport and targets as the game set them.
void LogPass(command_list* cmd_list, const CmdData& data) {
  if (g_passlog_frame.load() != g_frame.load()) return;
  const std::string name = data.pass == Pass::kTaa ? "TempAA" : PipelineName(data.current.handle);
  if (name.empty()) return;
  std::lock_guard lock(g_passlog_mutex);
  device* const dev = cmd_list->get_device();
  erdlss::CmdState* const state = erdlss::GetCmdState(cmd_list);
  char text[448];
  float vw = 0, vh = 0;
  uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
  if (state != nullptr) {
    if (state->viewport_count > 0) vw = state->viewports[0].width, vh = state->viewports[0].height;
    if (state->rt_count > 0 && state->render_targets[0] != 0) {
      const resource_desc d = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
      rw = d.texture.width, rh = d.texture.height;
    }
    if (state->depth_stencil != 0) {
      const resource_desc d = dev->get_resource_desc(dev->get_resource_from_view(state->depth_stencil));
      dw = d.texture.width, dh = d.texture.height;
    }
  }
  uint64_t target = 0, depth = 0;
  if (state != nullptr) {
    if (state->rt_count > 0 && state->render_targets[0] != 0)
      target = dev->get_resource_from_view(state->render_targets[0]).handle;
    if (state->depth_stencil != 0) depth = dev->get_resource_from_view(state->depth_stencil).handle;
  }
  int kind = 0;
  {
    std::lock_guard kinds_lock(g_kinds_mutex);
    kind = KindState(data.signature);
  }
  char ids[96];
  std::snprintf(ids, sizeof(ids), "  sig %04llx kind %d tgt %04llx%s dsv %04llx",
                static_cast<unsigned long long>(data.signature & 0xFFFF), kind,
                static_cast<unsigned long long>((target >> 4) & 0xFFFF), target == g_taa_source.load() ? "*" : " ",
                static_cast<unsigned long long>((depth >> 4) & 0xFFFF));
  std::snprintf(text, sizeof(text), "list %04llx thread %5lu %s %-44s viewport %.0fx%.0f  target %ux%u  depth %ux%u%s",
                static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cmd_list) & 0xFFFF), GetCurrentThreadId(),
                data.post_fix ? "fix" : "   ", name.c_str(), vw, vh, rw, rh, dw, dh, ids);
  g_passlog.push_back(text);
}

// Work at the draws after the TAA: learning the buffers the stretch needs, the pass log, and the composite.
void OnPostPass(command_list* cmd_list, CmdData& data) {
  if (g_passlog_frame.load() != 0) LogPass(cmd_list, data);
  if (g_config.render_scale >= 1.0f || !g_config.enabled) return;
  if (data.pass == Pass::kEmissiveGlow || data.pass == Pass::kDofCoc) {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    device* const dev = cmd_list->get_device();
    for (uint32_t reg = 0; reg < 4; ++reg) {
      const resource r = BoundResource(cmd_list, shader_stage::pixel, reg);
      if (r == 0) continue;
      const resource_desc d = dev->get_resource_desc(r);
      const format typeless = format_to_typeless(d.texture.format);
      if (data.pass == Pass::kEmissiveGlow && d.texture.format == format::r11g11b10_float &&
          d.texture.width == g_render_width.load()) {
        g_emissive = r.handle;
        Watch(r.handle);
        break;
      }
      if (data.pass == Pass::kDofCoc && (typeless == format::r32_g8_typeless || typeless == format::r32_typeless)) {
        g_half_depth = r.handle;
        Watch(r.handle);
        break;
      }
    }
  }
  if (data.pass == Pass::kBlendUi && g_upscale_at_composite) FinishUpscale(cmd_list, data);
}

uint32_t TargetJitterPhases(bool dlss_active, float scale, uint32_t override_phases) {
  if (!dlss_active) return 0u;
  if (override_phases != 0u) return override_phases;
  const float s = std::clamp(scale, kMinRenderScale, 1.0f);
  // NVIDIA DLSS / Ray Reconstruction recommends >= 32 Halton jitter phases (scaling as 8 / scale^2 below 50%).
  return std::clamp(static_cast<uint32_t>(std::ceil(8.0f / (s * s))), 32u, 64u);
}

// Holds the engine's dynamic-resolution scale at the render scale while DLSS upscales the frames, and at 1 otherwise
// (menus and loading screens without the composite included): nothing else upscales the scene. Applies from the
// next frame.
void ApplyRenderScale() {
  float scale = 1.0f;
  bool dlss_active = false;
  const uint64_t frame = g_frame.load();
  if (g_config.enabled && g_nvidia_ready) {
    std::lock_guard lock(g_dlss_mutex);
    dlss_active = g_dlss.has_feature();
    if (dlss_active && g_config.render_scale < 1.0f &&
        (frame <= g_last_upscale.load() + 4 || frame <= g_scale_requested.load() + 30) &&
        g_dlss.feature_hdr() != g_upscale_at_composite &&
        g_dlss.feature_scale() == g_config.render_scale) {
      scale = std::clamp(g_config.render_scale.load(), g_dlss.min_scale(), g_dlss.max_scale());
    }
  }
  // Apply >= 32 Halton jitter phases whenever DLSS runs (including 100% DLAA and Ray Reconstruction);
  // this also ensures TaaJitter locates the filter so CheckJitter reads the exact counter at DLAA too.
  g_taa_jitter.Apply(TargetJitterPhases(dlss_active, scale, g_jitter_phases.load()));
  if (scale == 1.0f && !g_render_scale_set) return;  // never touch the engine without a reason
  if (!g_render_scale.found()) {
    if (g_render_scale_missing) return;
    if (!g_render_scale.Find()) {
      g_render_scale_missing = true;
      Log(reshade::log::level::warning, "The engine's dynamic-resolution scale was not found (game version?); the "
                                        "scene keeps rendering at full size.");
      return;
    }
  }
  if (g_render_scale.Set(scale)) g_render_scale_set = scale < 1.0f;
}

}  // namespace erdlss::addon
