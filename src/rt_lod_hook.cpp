// Engine-side LOD debug hooks for Elden Ring (raster LOD evaluation + native RT BLAS LOD controls).
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_lod_hook.hpp"

#include <MinHook.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "pe_pattern.hpp"
#include "rt_hit_scene.hpp"

namespace erdlss {
namespace {

using EvalCrossFadeFn = int(__fastcall*)(const void* wrapper, float* out_fade_weight, float eff_dist);
using EvalHysteresisFn = int(__fastcall*)(const void* wrapper, int prev_lod, float eff_dist);
using CreateFromFlverFn = uint8_t(__fastcall*)(void* model_res, void* rdx, void* flver_model,
                                               const RtLodHook::CreateFromFlverDesc* desc);
using SetLodFn = void(__fastcall*)(void* blas_item, const RtLodHook::RtBlasLodState* state);

// Unique byte pattern for PartsDrawParam::EvalLodCrossFade (0x140d459c0 in eldenring.exe 2.7.2.0):
//   sub rsp, 0x18; xor r8d, r8d; mov [rdx], r8d; mov r9, [rcx]; test r9, r9; jne +7
//   xor eax, eax; add rsp, 0x18; ret
//   movzx eax, byte ptr [r9+0x50]; lea rcx, [rip+disp32]; movss xmm5, [r9+0x24]; movaps xmm0, xmm5
constexpr uint8_t kEvalCrossFadePattern[] = {
    0x48, 0x83, 0xEC, 0x18, 0x45, 0x33, 0xC0, 0x44, 0x89, 0x02,
    0x4C, 0x8B, 0x09, 0x4D, 0x85, 0xC9, 0x75, 0x07, 0x33, 0xC0,
    0x48, 0x83, 0xC4, 0x18, 0xC3, 0x41, 0x0F, 0xB6, 0x41, 0x50,
    0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00,
    0xF3, 0x41, 0x0F, 0x10, 0x69, 0x24, 0x0F, 0x28, 0xC5,
};
constexpr bool kEvalCrossFadeWildcard[] = {
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, true,  true,  true,  true,
    false, false, false, false, false, false, false, false, false,
};
static_assert(sizeof(kEvalCrossFadePattern) == sizeof(kEvalCrossFadeWildcard));

// Unique byte pattern for PartsDrawParam::EvalLodHysteresis (0x140d45b30 in eldenring.exe 2.7.2.0):
//   mov r8, [rcx]; test r8, r8; je rel32; movzx eax, byte ptr [r8+0x50]
//   lea rcx, [rip+disp32]; movss xmm1, [rcx+rax*4]
//   test edx, edx; je rel32; sub edx, 1; je rel32
constexpr uint8_t kEvalHysteresisPattern[] = {
    0x4C, 0x8B, 0x01, 0x4D, 0x85, 0xC0,
    0x0F, 0x84, 0x00, 0x00, 0x00, 0x00,
    0x41, 0x0F, 0xB6, 0x40, 0x50,
    0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00,
    0xF3, 0x0F, 0x10, 0x0C, 0x81,
    0x85, 0xD2, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00,
    0x83, 0xEA, 0x01, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00,
};
constexpr bool kEvalHysteresisWildcard[] = {
    false, false, false, false, false, false,
    false, false, true,  true,  true,  true,
    false, false, false, false, false,
    false, false, false, true,  true,  true,  true,
    false, false, false, false, false,
    false, false, false, false, true,  true,  true,  true,
    false, false, false, false, false, true,  true,  true,  true,
};
static_assert(sizeof(kEvalHysteresisPattern) == sizeof(kEvalHysteresisWildcard));

// Unique byte pattern for GXRtModelRes::CreateFromFlver (0x141aa1410 in eldenring.exe 2.7.2.0):
//   mov [rsp+8], rbx; mov [rsp+0x10], rbp; mov [rsp+0x18], rsi; push rdi; sub rsp, 0x40
//   mov rdi, r9; mov rsi, r8; mov rbp, rdx; mov rbx, rcx; call rel32
//   mov eax, [rdi+4]; mov rcx, rsi; mov [rbx+0x18], eax; call rel32; mov ecx, [rbx+0x18]; test al, al
constexpr uint8_t kCreateFromFlverPattern[] = {
    0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x10,
    0x48, 0x89, 0x74, 0x24, 0x18, 0x57, 0x48, 0x83, 0xEC, 0x40,
    0x49, 0x8B, 0xF9, 0x49, 0x8B, 0xF0, 0x48, 0x8B, 0xEA, 0x48, 0x8B, 0xD9,
    0xE8, 0x00, 0x00, 0x00, 0x00,
    0x8B, 0x47, 0x04, 0x48, 0x8B, 0xCE, 0x89, 0x43, 0x18,
    0xE8, 0x00, 0x00, 0x00, 0x00,
    0x8B, 0x4B, 0x18, 0x84, 0xC0,
};
constexpr bool kCreateFromFlverWildcard[] = {
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false,
    false, true,  true,  true,  true,
    false, false, false, false, false, false, false, false, false,
    false, true,  true,  true,  true,
    false, false, false, false, false,
};
static_assert(sizeof(kCreateFromFlverPattern) == sizeof(kCreateFromFlverWildcard));

// Unique byte pattern for GXRtBLAS::SetLod (0x141ac2c70 in eldenring.exe 2.7.2.0):
//   mov rax, [rcx+0x1c0]; mov r9, rdx; sub rax, [rcx+0x1b8]; mov r8, rcx
//   movzx r10d, byte ptr [rdx]; cmp r10, rax; jae rel32
//   cmp byte ptr [rcx+0x1a1], 0; jne +0x20; mov rdx, [rcx+0x1b8]
constexpr uint8_t kSetLodPattern[] = {
    0x48, 0x8B, 0x81, 0xC0, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0xCA,
    0x48, 0x2B, 0x81, 0xB8, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0xC1,
    0x44, 0x0F, 0xB6, 0x12, 0x4C, 0x3B, 0xD0,
    0x0F, 0x83, 0x00, 0x00, 0x00, 0x00,
    0x80, 0xB9, 0xA1, 0x01, 0x00, 0x00, 0x00, 0x75, 0x20,
    0x48, 0x8B, 0x91, 0xB8, 0x01, 0x00, 0x00,
};
constexpr bool kSetLodWildcard[] = {
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false,
    false, false, true,  true,  true,  true,
    false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false,
};
static_assert(sizeof(kSetLodPattern) == sizeof(kSetLodWildcard));

// Singleton detour state (MinHook detours carry no user-data pointer).
std::atomic<const RtSettings*> g_lod_settings{nullptr};
std::atomic<RtHitScene*> g_model_scene{nullptr};
std::atomic<EvalCrossFadeFn> g_orig_eval_crossfade{nullptr};
std::atomic<EvalHysteresisFn> g_orig_eval_hysteresis{nullptr};
std::atomic<CreateFromFlverFn> g_orig_create_from_flver{nullptr};
std::atomic<SetLodFn> g_set_lod_fn{nullptr};
std::atomic<bool> g_rt_blas_ever_overridden{false};

std::atomic<uint64_t> g_rt_models_loaded{0};
std::atomic<uint64_t> g_rt_models_lod0{0};
std::atomic<uint64_t> g_rt_blas_lod_switches{0};

void RemoveOneHook(void*& target) {
  if (target == nullptr) return;
  MH_DisableHook(target);
  MH_RemoveHook(target);
  target = nullptr;
}

}  // namespace

RtLodHook::Targets RtLodHook::FindTargets(const uint8_t* module) {
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  Targets t;
  if (base == nullptr) return t;
  t.eval_crossfade = FindUniqueExecPattern(base, kEvalCrossFadePattern, kEvalCrossFadeWildcard, sizeof(kEvalCrossFadePattern));
  t.eval_hysteresis =
      FindUniqueExecPattern(base, kEvalHysteresisPattern, kEvalHysteresisWildcard, sizeof(kEvalHysteresisPattern));
  t.create_from_flver =
      FindUniqueExecPattern(base, kCreateFromFlverPattern, kCreateFromFlverWildcard, sizeof(kCreateFromFlverPattern));
  t.set_lod = FindUniqueExecPattern(base, kSetLodPattern, kSetLodWildcard, sizeof(kSetLodPattern));
  return t;
}

int __fastcall RtLodHook::DetourEvalCrossFade(const void* wrapper, float* out_fade_weight, float eff_dist) {
  const EvalCrossFadeFn orig = g_orig_eval_crossfade.load(std::memory_order_acquire);
  if (orig == nullptr) return 0;

  const RtSettings* const cfg = RtSettings::ForHook(g_lod_settings);
  if (cfg == nullptr) return orig(wrapper, out_fade_weight, eff_dist);

  const int force_lod = cfg->lod_force.load(std::memory_order_relaxed);
  const float scale = cfg->lod_dist_scale.load(std::memory_order_relaxed);
  const bool disable_fade = cfg->lod_disable_crossfade.load(std::memory_order_relaxed);

  // Fast path: exact native behavior when all debug controls are at defaults.
  if (force_lod < 0 && scale == 1.0f && !disable_fade) return orig(wrapper, out_fade_weight, eff_dist);

  if (force_lod >= 0) {
    if (wrapper == nullptr || *reinterpret_cast<void* const*>(wrapper) == nullptr)
      return orig(wrapper, out_fade_weight, eff_dist);
    if (out_fade_weight != nullptr) *out_fade_weight = 0.0f;
    return std::clamp(force_lod, 0, 3);
  }

  float scaled_dist = eff_dist;
  if (scale > 0.0f && std::isfinite(scale) && scale != 1.0f) scaled_dist = eff_dist / scale;

  int lod = orig(wrapper, out_fade_weight, scaled_dist);
  if (disable_fade && out_fade_weight != nullptr) {
    const float w = *out_fade_weight;
    if (w > 0.0f) {
      if (w >= 0.5f && lod < 5) ++lod;
      *out_fade_weight = 0.0f;
    }
  }
  return lod;
}

int __fastcall RtLodHook::DetourEvalHysteresis(const void* wrapper, int prev_lod, float eff_dist) {
  const EvalHysteresisFn orig = g_orig_eval_hysteresis.load(std::memory_order_acquire);
  if (orig == nullptr) return 0;

  const RtSettings* const cfg = RtSettings::ForHook(g_lod_settings);
  if (cfg == nullptr) return orig(wrapper, prev_lod, eff_dist);

  const int force_lod = cfg->lod_force.load(std::memory_order_relaxed);
  const float scale = cfg->lod_dist_scale.load(std::memory_order_relaxed);

  if (force_lod < 0 && scale == 1.0f) return orig(wrapper, prev_lod, eff_dist);

  if (force_lod >= 0) {
    if (wrapper == nullptr || *reinterpret_cast<void* const*>(wrapper) == nullptr)
      return orig(wrapper, prev_lod, eff_dist);
    return std::clamp(force_lod, 0, 3);
  }

  float scaled_dist = eff_dist;
  if (scale > 0.0f && std::isfinite(scale) && scale != 1.0f) scaled_dist = eff_dist / scale;
  return orig(wrapper, prev_lod, scaled_dist);
}

uint8_t __fastcall RtLodHook::DetourCreateFromFlver(void* model_res, void* rdx, void* flver_model,
                                                    const CreateFromFlverDesc* desc) {
  const CreateFromFlverFn orig = g_orig_create_from_flver.load(std::memory_order_acquire);
  if (orig == nullptr) return 0;

  const RtSettings* const cfg = RtSettings::ForHook(g_lod_settings);
  const bool want_lod0 = cfg != nullptr && cfg->rt_blas_lod0_on_load.load(std::memory_order_relaxed);

  CreateFromFlverDesc local;
  const bool override_lod = want_lod0 && desc && desc->start_lod > 0 && desc->total_lods > 1;
  if (override_lod) {
    local = *desc;
    local.start_lod = 0;
    desc = &local;
  }
  const uint8_t ok = orig(model_res, rdx, flver_model, desc);
  if (ok && desc) {
    g_rt_models_loaded.fetch_add(1, std::memory_order_relaxed);
    if (override_lod) g_rt_models_lod0.fetch_add(1, std::memory_order_relaxed);
    if (auto* scene = g_model_scene.load(std::memory_order_acquire))
      scene->RegisterNativeModel(model_res, rdx, flver_model);
  }
  return ok;
}

bool RtLodHook::NeedsRtBlasLodSync() {
  if (g_set_lod_fn.load(std::memory_order_relaxed) == nullptr) return false;
  const RtSettings* const cfg = RtSettings::ForHook(g_lod_settings);
  if (cfg == nullptr) return false;
  if (cfg->rt_blas_lod_step.load(std::memory_order_relaxed) > 0) return true;
  return g_rt_blas_ever_overridden.load(std::memory_order_relaxed);
}

void RtLodHook::ApplyRtBlasLod(void* blas_item) {
  const SetLodFn set_lod = g_set_lod_fn.load(std::memory_order_acquire);
  const RtSettings* const cfg = RtSettings::ForHook(g_lod_settings);
  if (set_lod == nullptr || cfg == nullptr || blas_item == nullptr) return;

  const int raw_step = cfg->rt_blas_lod_step.load(std::memory_order_relaxed);
  const uint32_t step = static_cast<uint32_t>(std::clamp(raw_step, 0, 2));
  if (step > 0) {
    g_rt_blas_ever_overridden.store(true, std::memory_order_relaxed);
  } else if (!g_rt_blas_ever_overridden.load(std::memory_order_relaxed)) {
    return;
  }

  const auto* const b = reinterpret_cast<const uint8_t*>(blas_item);
  const auto* const table_begin = *reinterpret_cast<const uint8_t* const*>(b + 0x1b8);
  const auto* const table_end = *reinterpret_cast<const uint8_t* const*>(b + 0x1c0);
  if (table_begin == nullptr || table_end <= table_begin) return;
  const ptrdiff_t table_len = table_end - table_begin;
  if (table_len <= 0 || table_len > 16) return;

  const uint8_t desired = static_cast<uint8_t>((std::min<ptrdiff_t>)(step, table_len - 1));
  if (b[0x160] == desired) return;

  // Defensive check before invoking ER's SetLod (0x141ac2cc9..0x141ac2cd5 dereferences arr[slot] without null check).
  const uint8_t slot = table_begin[desired];
  const auto* const blas_arr = *reinterpret_cast<void* const* const*>(b + 0x40);
  if (blas_arr == nullptr || blas_arr[slot] == nullptr) return;

  RtBlasLodState state;
  state.lod = desired;
  state.mask_lo = *reinterpret_cast<const uint64_t*>(b + 0x168);
  state.mask_hi = *reinterpret_cast<const uint64_t*>(b + 0x170);
  state.flag = b[0x178];
  set_lod(blas_item, &state);
  g_rt_blas_lod_switches.fetch_add(1, std::memory_order_relaxed);
}

bool RtLodHook::Install(const RtSettings* settings, const uint8_t* module, RtHitScene* scene) {
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  const Targets targets = FindTargets(base);
  if (!targets.Any()) {
    status_ = "no LOD hook patterns matched";
    return false;
  }
  return InstallAt(targets, settings, scene);
}

bool RtLodHook::InstallAt(const Targets& targets, const RtSettings* settings, RtHitScene* scene) {
  if (any_installed()) return true;
  if (settings == nullptr) {
    status_ = "null settings";
    return false;
  }

  const bool need_mh = targets.HasRaster() || targets.HasRtCreate();
  if (need_mh) {
    const MH_STATUS init = MH_Initialize();
    if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) {
      status_ = std::string("MH_Initialize failed: ") + MH_StatusToString(init);
      return false;
    }
  }

  g_model_scene.store(scene, std::memory_order_release);
  g_lod_settings.store(settings, std::memory_order_release);
  g_rt_blas_ever_overridden.store(false, std::memory_order_relaxed);

  bool raster_ok = false;
  if (targets.HasRaster()) {
    void* orig_cf = nullptr;
    void* orig_hy = nullptr;
    auto* const cf_target = reinterpret_cast<void*>(targets.eval_crossfade);
    auto* const hy_target = reinterpret_cast<void*>(targets.eval_hysteresis);
    // Publish orig pointers before enabling hooks isn't possible with InstallOneHook, so create first, store orig,
    // then enable both.
    if (MH_CreateHook(cf_target, reinterpret_cast<void*>(&RtLodHook::DetourEvalCrossFade), &orig_cf) == MH_OK) {
      if (MH_CreateHook(hy_target, reinterpret_cast<void*>(&RtLodHook::DetourEvalHysteresis), &orig_hy) == MH_OK) {
        g_orig_eval_crossfade.store(reinterpret_cast<EvalCrossFadeFn>(orig_cf), std::memory_order_release);
        g_orig_eval_hysteresis.store(reinterpret_cast<EvalHysteresisFn>(orig_hy), std::memory_order_release);
        if (MH_EnableHook(cf_target) == MH_OK && MH_EnableHook(hy_target) == MH_OK) {
          crossfade_target_ = cf_target;
          hysteresis_target_ = hy_target;
          raster_installed_.store(true, std::memory_order_release);
          raster_ok = true;
        } else {
          MH_DisableHook(cf_target);
          MH_DisableHook(hy_target);
          MH_RemoveHook(cf_target);
          MH_RemoveHook(hy_target);
          g_orig_eval_crossfade.store(nullptr, std::memory_order_release);
          g_orig_eval_hysteresis.store(nullptr, std::memory_order_release);
        }
      } else {
        MH_RemoveHook(cf_target);
      }
    }
  }

  bool create_ok = false;
  if (targets.HasRtCreate()) {
    void* orig_create = nullptr;
    auto* const cr_target = reinterpret_cast<void*>(targets.create_from_flver);
    if (MH_CreateHook(cr_target, reinterpret_cast<void*>(&RtLodHook::DetourCreateFromFlver), &orig_create) == MH_OK) {
      g_orig_create_from_flver.store(reinterpret_cast<CreateFromFlverFn>(orig_create), std::memory_order_release);
      if (MH_EnableHook(cr_target) == MH_OK) {
        create_target_ = cr_target;
        rt_create_installed_.store(true, std::memory_order_release);
        create_ok = true;
      } else {
        MH_RemoveHook(cr_target);
        g_orig_create_from_flver.store(nullptr, std::memory_order_release);
      }
    }
  }

  bool setlod_ok = false;
  if (targets.HasRtSetLod()) {
    g_set_lod_fn.store(reinterpret_cast<SetLodFn>(targets.set_lod), std::memory_order_release);
    rt_set_lod_available_.store(true, std::memory_order_release);
    setlod_ok = true;
  }

  char buf[160];
  std::snprintf(buf, sizeof(buf), "raster=%s, rt_create=%s, rt_setlod=%s", raster_ok ? "ok" : "off",
                create_ok ? "ok" : "off", setlod_ok ? "ok" : "off");
  status_ = buf;
  if (!raster_ok && !create_ok && !setlod_ok) {
    g_model_scene.store(nullptr, std::memory_order_release);
    g_lod_settings.store(nullptr, std::memory_order_release);
    return false;
  }
  return true;
}

void RtLodHook::Remove() {
  const bool had_raster = raster_installed_.exchange(false, std::memory_order_acq_rel);
  const bool had_create = rt_create_installed_.exchange(false, std::memory_order_acq_rel);
  const bool had_setlod = rt_set_lod_available_.exchange(false, std::memory_order_acq_rel);
  if (!had_raster && !had_create && !had_setlod) return;

  RemoveOneHook(crossfade_target_);
  RemoveOneHook(hysteresis_target_);
  RemoveOneHook(create_target_);

  g_orig_eval_crossfade.store(nullptr, std::memory_order_release);
  g_orig_eval_hysteresis.store(nullptr, std::memory_order_release);
  g_orig_create_from_flver.store(nullptr, std::memory_order_release);
  g_set_lod_fn.store(nullptr, std::memory_order_release);
  g_model_scene.store(nullptr, std::memory_order_release);
  g_lod_settings.store(nullptr, std::memory_order_release);
  g_rt_blas_ever_overridden.store(false, std::memory_order_relaxed);
  status_ = "removed";
}

RtLodHook::Stats RtLodHook::GetStats() {
  return {
      g_rt_models_loaded.load(std::memory_order_relaxed),
      g_rt_models_lod0.load(std::memory_order_relaxed),
      g_rt_blas_lod_switches.load(std::memory_order_relaxed),
  };
}

void RtLodHook::ResetStats() {
  g_rt_models_loaded.store(0, std::memory_order_relaxed);
  g_rt_models_lod0.store(0, std::memory_order_relaxed);
  g_rt_blas_lod_switches.store(0, std::memory_order_relaxed);
}

}  // namespace erdlss
