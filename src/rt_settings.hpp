// Ray tracing settings (INI + remote knobs) collected in one place.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>

namespace erdlss {

enum class RtQualityPreset : int {
  kPerformance = 0,
  kBalanced = 1,
  kQuality = 2,
  kCustom = 3,
};

struct RtSettings {
  // Session-only A/B switch. The overlay, preset detector and INI always use the configured values.
  std::atomic<bool> rt_plus_enabled{true};

  const RtSettings& ForRendering() const {
    if (rt_plus_enabled.load(std::memory_order_relaxed)) return *this;
    // Keep RR's guides and evaluation, but let ER run its own denoisers and geometry updates.
    static const RtSettings game{.rt_plus_enabled = false, .rr_raw_mode = 0, .rt_activate_range = 0.0f,
                                 .rt_bake_trees_dist = 0.0f, .add_static_props = false};
    return game;
  }

  static const RtSettings* ForHook(const std::atomic<const RtSettings*>& binding) {
    const RtSettings* cfg = binding.load(std::memory_order_acquire);
    return cfg ? &cfg->ForRendering() : nullptr;
  }

  // Remote "rtskip <mask>": 1 animation dispatches, 2 refits, 4 DispatchRays, 8 denoiser dispatches.
  std::atomic<uint32_t> skip_mask{0};
  // Remote "rtrefit <N>": refit vegetation every Nth frame (1 = every frame).
  std::atomic<uint32_t> refit_every{1};
  // Remote "rtfeedback <weight>": the denoiser's history weight, 0 = game's.
  std::atomic<float> feedback{0.0f};
  // Remote "rtconstrain 0|1|-1": denoiser neighborhood clamp, -1 = game's (1).
  std::atomic<int> constrain{-1};
  // Remote "rtraw on|off": override denoiser passes to pass raw input through.
  std::atomic<bool> raw{false};
  // Remote "rrraw none|shadows|all" (0|1|2): what the game's denoiser passes through while RR runs.
  std::atomic<int> rr_raw_mode{1};

  // Remote "rtdist <near> <far>" (near 0 = off): refit schedule distance thresholds in metres.
  std::atomic<float> dist_near{0.0f};
  std::atomic<float> dist_far{50.0f};

  // Remote "rtrange off|all|<metres>": scene-gather volume override (0 = off, 1 = radius, 2 = all).
  std::atomic<int> range_mode{0};
  std::atomic<float> range_meters{100.0f};
  // Ini RtActivateRange, overlay "Tree shadow range", remote "rtactivate off|<metres>":
  // extends ER's upstream CSLodItem RT activation (0x140B13FD0 + 0x140D45D50) and scene gather within this radius
  // so distant SpeedTree trees keep their real native alpha-tested leaf BLASes (0 = game default).
  std::atomic<float> rt_activate_range{180.0f};
  // Ini RtBakeTreesDist, overlay "Freeze distant tree wind beyond", remote "rtbake off|<metres>":
  // freezes non-skinned dynamic RT foliage (SpeedTrees/bushes) beyond this radius after their initial BLAS build
  // (rebuilding automatically on LOD/visibility changes), skipping per-frame wind compute + BLAS refits while keeping
  // real alpha-tested leaf shadows and live characters/cloth (0 = off / live wind).
  std::atomic<float> rt_bake_trees_dist{60.0f};

  // Ini RtAddStaticProps / RtStaticPropsRange / RtPropsIncludeTerrain / RtPropsKeepOffscreen / RtPropsMergeChunks,
  // overlay controls, remote "rtprops on|off|all|<metres>|terrain|offscreen|chunks on|off": inject missing rigid
  // static G-buffer props & distant structures into TLAS (static_props_range <= 0.0f means All / unlimited).
  std::atomic<bool> add_static_props{true};
  std::atomic<float> static_props_range{1000.0f};
  std::atomic<bool> props_include_terrain{true};
  std::atomic<bool> props_keep_offscreen{true};
  std::atomic<bool> props_merge_chunks{true};

  // Session-only diagnostics. Never enable GPU scene capture from a legacy lighting profile.
  std::atomic<bool> capture_scene{false};

  // Full-Res First-Hit Binary RTAO (1 cosine ray/px, modulates ER's unoccluded t6 diffuse IBL & fallback specular IBL).
  std::atomic<bool> rt_ao{false};
  std::atomic<float> rt_ao_radius{6.0f};      // base AO ray radius (1..30 m; expands up to 150 m on distant landmarks)
  std::atomic<float> rt_ao_strength{1.0f};    // occlusion depth (0 = unoccluded, 1 = full crevice occlusion; auto-skips ER half-res RTAO + denoiser)
  std::atomic<int> rt_ao_debug_mode{0};       // 0 = normal, 1 = AO only (fullscreen)

  // RT GGX Material Reflections (Layer 1 Screen History + shared RT materials + optional SurfaceCache + DLSS-RR SpecularHitDistance).
  std::atomic<bool> rt_refl{false};
  std::atomic<float> rt_refl_blend{1.0f};            // 0..1 blend over ER specular IBL in RT[1]
  std::atomic<float> rt_refl_max_roughness{0.65f};   // skip tracing matte surfaces above this perceptual roughness
  std::atomic<float> rt_refl_max_dist{200.0f};       // reflection ray tmax (m)
  std::atomic<bool> rt_refl_screen_history{true};    // Layer 1 previous-frame HDR reprojection
  std::atomic<bool> rt_refl_surface_cache{true};     // 5 cm static SurfaceCache (emission/material observation; benchmarkable)
  std::atomic<int> rt_refl_debug_mode{0};            // 0=normal, 1=raw reflections, 2=hit source, 3=perfect mirror (fullscreen)

  // RT Direct Sun Shadows & PBR Shading (replaces GXLightAcc_DDirLightShadowed1 in-place using ER's native cbLight).
  std::atomic<bool> rt_sun{false};
  std::atomic<int> rt_sun_vis_mode{2};           // 0 = ER shadow mask, 1 = ER instances only, 2 = all instances
  std::atomic<float> rt_sun_angular_deg{0.53f};  // full solar disk diameter (0 = hard, 0.53 = physical sun, up to 3.0)
  std::atomic<float> rt_sun_max_dist{0.0f};      // sun shadow ray tmax (m; 0 = All / unlimited; auto-skips ER sun RayGen + denoiser while tracing)
  std::atomic<bool> rt_sun_drop_fake_fill{true};
  std::atomic<int> rt_sun_debug_mode{0};         // 0 = normal, 1 = RT sun vis (fullscreen), 2 = Vis diff vs ER (fullscreen)

  // Local Lights (replaces GXRend_TileBasedLighting & hero point/spot lights in-place with native ER RT shadows).
  std::atomic<bool> rt_local{false};
  std::atomic<int> rt_local_rays{1};             // 1..2 shadow rays/px
  std::atomic<bool> rt_local_trace_shadows{true}; // session-only diagnostic (remote: rtlocal vis on|off for parity A/B)
  std::atomic<int> rt_local_debug_mode{0};       // 0 = normal, 1 = local lighting, 2 = shadow vis, 3 = light count

  // Physically based thin-surface & Beer-Lambert subsurface transmittance (foliage, cloth, skin) in Direct Sun & Local Lights.
  std::atomic<bool> rt_transmittance{false};

  bool WantSceneCapture() const {
    return capture_scene.load(std::memory_order_relaxed) || rt_ao.load(std::memory_order_relaxed) ||
           rt_refl.load(std::memory_order_relaxed) || rt_local.load(std::memory_order_relaxed) ||
           (rt_sun.load(std::memory_order_relaxed) && rt_sun_vis_mode.load(std::memory_order_relaxed) > 0);
  }

  // Engine-side LOD debug controls (debug-only, not persisted to INI; remote "rtlod").
  // All defaults preserve exact native Elden Ring behavior with zero modification.
  std::atomic<float> lod_dist_scale{1.0f};        // 0.25..4.0 (>1 pushes raster LOD transitions further out)
  std::atomic<int> lod_force{-1};                 // -1 = off (game default), 0..3 = force raster LOD level
  std::atomic<bool> lod_disable_crossfade{false}; // snap fractional dither crossfade at 0.5 midpoint
  std::atomic<int> rt_blas_lod_step{0};           // 0 = native default (slot 0), 1 = +1 coarser, 2 = +2 coarser
  std::atomic<bool> rt_blas_lod0_on_load{false};  // build newly loaded multi-LOD native RT BLAS from FLVER LOD0

  int RawMode(bool rr_processing_active) const {
    return raw.load() ? 2 : rr_processing_active ? rr_raw_mode.load() : 0;
  }
};

}  // namespace erdlss
