// Hooks Elden Ring's per-object RT scene-gather admission predicate (GXRtBLASModelInstance vtable +0x08).
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_range_hook.hpp"

#include "rt_lod_hook.hpp"
#include "pe_pattern.hpp"

#include <MinHook.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace erdlss {
namespace {

using AdmitFn = uint8_t(__fastcall*)(void* inst, void* view_ctx, void* cam_vol, void* sun_vol);
using VolumeTestFn = int(__fastcall*)(void* vol, const float* aabb_min_max);
using EvalRtDistFn = uint8_t(__fastcall*)(void* eval, float* out_scaled_dist, const void* obb);
using EvalRtStateFn = uint32_t(__fastcall*)(const void* wrapper, uint32_t prev_state, float scaled_dist,
                                            float limit_override);
using DidSettingsChangeFn = uint8_t(__fastcall*)(void* self);
using CalcBucketDistFn = float(__fastcall*)(const void* item, const float* cam_pos, float lod_scale);
using UpdateDynamicBlasFn = uint8_t(__fastcall*)(void* model, void* cmd_ctx);

// Byte pattern for GXRtBLASModelInstance::Admit (0x141ac21b0 in eldenring.exe 2.7.2.0):
//   mov [rsp+0x20], rbx; push rsi; push r14; push r15; sub rsp, 0x20
//   mov rsi, rcx; mov r14, r9; mov rcx, [rcx+0xb0]; mov r15, r8; mov rbx, rdx
//   test rcx, rcx; jne +0x11
//   xor al, al; mov rbx, [rsp+0x58]; add rsp, 0x20; pop r15; pop r14; pop rsi; ret
//   call <readiness_rel32>; test al, al; je -0x1a
//   cmp byte ptr [rsi+0x10], 0; je -0x20
//   mov rcx, [rsi+0xa0]
constexpr uint8_t kAdmitPattern[] = {
    0x48, 0x89, 0x5C, 0x24, 0x20, 0x56, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 0x20,
    0x48, 0x8B, 0xF1, 0x4D, 0x8B, 0xF1, 0x48, 0x8B, 0x89, 0xB0, 0x00, 0x00, 0x00, 0x4D, 0x8B, 0xF8, 0x48, 0x8B, 0xDA,
    0x48, 0x85, 0xC9, 0x75, 0x11,
    0x32, 0xC0, 0x48, 0x8B, 0x5C, 0x24, 0x58, 0x48, 0x83, 0xC4, 0x20, 0x41, 0x5F, 0x41, 0x5E, 0x5E, 0xC3,
    0xE8, 0x00, 0x00, 0x00, 0x00, 0x84, 0xC0, 0x74, 0xE6,
    0x80, 0x7E, 0x10, 0x00, 0x74, 0xE0, 0x48, 0x8B, 0x8E, 0xA0, 0x00, 0x00, 0x00,
};
constexpr bool kAdmitWildcard[] = {
    false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, true,  true,  true,  true,  false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
};
static_assert(sizeof(kAdmitPattern) == sizeof(kAdmitWildcard));

// Unique byte pattern for CSLodRtEvaluator::EvalDistance (0x140B13FD0 in eldenring.exe 2.7.2.0):
//   mov [rsp+8], rbx; mov [rsp+0x10], rsi; push rdi; sub rsp, 0x40; mov rbx, r8; movaps [rsp+0x30], xmm6;
//   mov rdi, rdx; movaps [rsp+0x20], xmm7; mov rdx, rbx; xor r8d, r8d; mov rsi, rcx; call DistanceSqToObb;
//   lea rdx, [rbx+0x40]
constexpr uint8_t kEvalRtDistPattern[] = {
    0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x40, 0x49,
    0x8B, 0xD8, 0x0F, 0x29, 0x74, 0x24, 0x30, 0x48, 0x8B, 0xFA, 0x0F, 0x29, 0x7C, 0x24, 0x20, 0x48,
    0x8B, 0xD3, 0x45, 0x33, 0xC0, 0x48, 0x8B, 0xF1, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8D, 0x53,
    0x40,
};
constexpr bool kEvalRtDistWildcard[] = {
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, true,  true,  true,  true,  false, false, false,
    false,
};
static_assert(sizeof(kEvalRtDistPattern) == sizeof(kEvalRtDistWildcard));

// Unique byte pattern for PartsDrawParam::EvalRtState (0x140D45D50 in eldenring.exe 2.7.2.0):
//   push rbx; sub rsp, 0x50; mov rax, [rcx]; mov ebx, edx; movaps [rsp+0x40], xmm6; movaps xmm6, xmm3;
//   movaps [rsp+0x20], xmm8; movaps xmm8, xmm2; test rax, rax; je +0x62; movaps [rsp+0x30], xmm7;
//   xorps xmm7, xmm7; comiss xmm3, xmm7; ja +5; movss xmm6, [rax+0x3C]
constexpr uint8_t kEvalRtStatePattern[] = {
    0x40, 0x53, 0x48, 0x83, 0xEC, 0x50, 0x48, 0x8B, 0x01, 0x8B, 0xDA, 0x0F, 0x29, 0x74, 0x24, 0x40,
    0x0F, 0x28, 0xF3, 0x44, 0x0F, 0x29, 0x44, 0x24, 0x20, 0x44, 0x0F, 0x28, 0xC2, 0x48, 0x85, 0xC0,
    0x74, 0x62, 0x0F, 0x29, 0x7C, 0x24, 0x30, 0x0F, 0x57, 0xFF, 0x0F, 0x2F, 0xDF, 0x77, 0x05, 0xF3,
    0x0F, 0x10, 0x70, 0x3C,
};
constexpr bool kEvalRtStateWildcard[sizeof(kEvalRtStatePattern)] = {};

// Unique byte pattern for CSLod_DidSettingsChange (0x140CCA5F0 in eldenring.exe 2.7.2.0; sole caller CSLodImp::Update):
//   mov rdx, [rcx+0x10]; test rdx, rdx; je +0x25; movzx eax, byte ptr [rdx+0x6F0]; cmp [rdx+0x6F1], al; jne +0x13;
//   movss xmm0, [rdx+0x700]; ucomiss xmm0, [rdx+0x6FC]; jp +2; je +3; mov al, 1; ret; xor al, al; ret
constexpr uint8_t kDidSettingsChangePattern[] = {
    0x48, 0x8B, 0x51, 0x10, 0x48, 0x85, 0xD2, 0x74, 0x25, 0x0F, 0xB6, 0x82, 0xF0, 0x06, 0x00, 0x00,
    0x38, 0x82, 0xF1, 0x06, 0x00, 0x00, 0x75, 0x13, 0xF3, 0x0F, 0x10, 0x82, 0x00, 0x07, 0x00, 0x00,
    0x0F, 0x2E, 0x82, 0xFC, 0x06, 0x00, 0x00, 0x7A, 0x02, 0x74, 0x03, 0xB0, 0x01, 0xC3, 0x32, 0xC0,
    0xC3,
};
constexpr bool kDidSettingsChangeWildcard[sizeof(kDidSettingsChangePattern)] = {};

// Unique byte pattern for CSLodItem::CalcDistanceToNextTransition (0x140B54450 in eldenring.exe 2.7.2.0):
//   mov [rsp+8], rbx; mov [rsp+0x10], rsi; push rdi; sub rsp, 0x60; movaps [rsp+0x50], xmm6; mov rdi, rcx;
//   movaps [rsp+0x30], xmm8; add rcx, 0x50; movaps xmm8, xmm2; mov rbx, rdx; xorps xmm6, xmm6; call HasParam
constexpr uint8_t kCalcBucketDistPattern[] = {
    0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x60, 0x0F,
    0x29, 0x74, 0x24, 0x50, 0x48, 0x8B, 0xF9, 0x44, 0x0F, 0x29, 0x44, 0x24, 0x30, 0x48, 0x83, 0xC1,
    0x50, 0x44, 0x0F, 0x28, 0xC2, 0x48, 0x8B, 0xDA, 0x0F, 0x57, 0xF6, 0xE8, 0x00, 0x00, 0x00, 0x00,
};
constexpr bool kCalcBucketDistWildcard[] = {
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, true,  true,  true,  true,
};
static_assert(sizeof(kCalcBucketDistPattern) == sizeof(kCalcBucketDistWildcard));

// Unique byte pattern for GXRtBLASModel::UpdateDynamicBlas (0x141AC3030 in eldenring.exe 2.7.2.0):
//   push rbx; push r14; sub rsp, 0xA8; cmp byte ptr [rcx+0x144], 0; mov r14, rdx; mov rbx, rcx; jne +0x0D;
//   xor al, al; add rsp, 0xA8; pop r14; pop rbx; ret; cmp byte ptr [rbx+0x145], 0;
//   movzx ecx, byte ptr [rcx+0x160]; mov rax, [rbx+0x1B8]
constexpr uint8_t kUpdateDynamicBlasPattern[] = {
    0x40, 0x53, 0x41, 0x56, 0x48, 0x81, 0xEC, 0xA8, 0x00, 0x00, 0x00, 0x80, 0xB9, 0x44, 0x01, 0x00,
    0x00, 0x00, 0x4C, 0x8B, 0xF2, 0x48, 0x8B, 0xD9, 0x75, 0x0D, 0x32, 0xC0, 0x48, 0x81, 0xC4, 0xA8,
    0x00, 0x00, 0x00, 0x41, 0x5E, 0x5B, 0xC3, 0x80, 0xBB, 0x45, 0x01, 0x00, 0x00, 0x00, 0x0F, 0xB6,
    0x89, 0x60, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x83, 0xB8, 0x01, 0x00, 0x00,
};
constexpr bool kUpdateDynamicBlasWildcard[sizeof(kUpdateDynamicBlasPattern)] = {};

// Active singleton state accessed by the Detours (MinHook detours have no user-data pointer).
std::atomic<AdmitFn> g_orig_admit{nullptr};
std::atomic<EvalRtDistFn> g_orig_eval_dist{nullptr};
std::atomic<EvalRtStateFn> g_orig_eval_state{nullptr};
std::atomic<DidSettingsChangeFn> g_orig_did_settings_change{nullptr};
std::atomic<CalcBucketDistFn> g_orig_calc_bucket_dist{nullptr};
std::atomic<UpdateDynamicBlasFn> g_orig_update_dyn_blas{nullptr};
std::atomic<const RtSettings*> g_settings{nullptr};
std::atomic<float> g_last_act_range{0.0f};

// Lock-free seqlock for tear-free 3-float camera reads across ER's 16/32 m floating-origin snaps.
// Writers serialize on g_cam_write_mutex so concurrent worker-thread SetCamera calls can never corrupt parity.
std::mutex g_cam_write_mutex;
std::atomic<uint32_t> g_cam_seq{0};
float g_cam_pos[3] = {0.0f, 0.0f, 0.0f};
std::atomic<bool> g_cam_valid{false};

bool ReadCamera(float out_pos[3]) {
  if (!g_cam_valid.load(std::memory_order_acquire)) return false;
  for (int tries = 0; tries < 32; ++tries) {
    const uint32_t s0 = g_cam_seq.load(std::memory_order_acquire);
    if ((s0 & 1u) != 0) continue;
    const float x = g_cam_pos[0];
    const float y = g_cam_pos[1];
    const float z = g_cam_pos[2];
    std::atomic_thread_fence(std::memory_order_acquire);
    if (g_cam_seq.load(std::memory_order_relaxed) == s0) {
      out_pos[0] = x;
      out_pos[1] = y;
      out_pos[2] = z;
      return true;
    }
  }
  return false;
}

bool TryAabbDistanceSq(const float aabb[8], const float cam[3], float& out_dist_sq) {
  if (aabb == nullptr || cam == nullptr) return false;
  const float min_x = aabb[0], min_y = aabb[1], min_z = aabb[2];
  const float max_x = aabb[4], max_y = aabb[5], max_z = aabb[6];
  if (!std::isfinite(min_x) || !std::isfinite(min_y) || !std::isfinite(min_z) || !std::isfinite(max_x) ||
      !std::isfinite(max_y) || !std::isfinite(max_z))
    return false;
  const float lo_x = (std::min)(min_x, max_x), hi_x = (std::max)(min_x, max_x);
  const float lo_y = (std::min)(min_y, max_y), hi_y = (std::max)(min_y, max_y);
  const float lo_z = (std::min)(min_z, max_z), hi_z = (std::max)(min_z, max_z);
  const float dx = cam[0] < lo_x ? (lo_x - cam[0]) : (cam[0] > hi_x ? (cam[0] - hi_x) : 0.0f);
  const float dy = cam[1] < lo_y ? (lo_y - cam[1]) : (cam[1] > hi_y ? (cam[1] - hi_y) : 0.0f);
  const float dz = cam[2] < lo_z ? (lo_z - cam[2]) : (cam[2] > hi_z ? (cam[2] - hi_z) : 0.0f);
  out_dist_sq = dx * dx + dy * dy + dz * dz;
  return true;
}

// Live accumulating counters for the current frame (atomic for thread safety if ER gathers on workers).
struct LiveCounters {
  std::atomic<uint32_t> total{0};
  std::atomic<uint32_t> not_ready{0};
  std::atomic<uint32_t> native_cam{0};
  std::atomic<uint32_t> native_sun{0};
  std::atomic<uint32_t> native_both{0};
  std::atomic<uint32_t> culled{0};
  std::atomic<uint32_t> forced{0};
  std::atomic<uint32_t> act_extended{0};
  std::atomic<uint32_t> trees_baked{0};
  std::atomic<uint32_t> trees_live{0};
  std::atomic<uint32_t> trees_deferred{0};
  std::atomic<uint32_t> skinned_live{0};
  std::atomic<uint32_t> distant_init_builds{0};
  std::atomic<uint32_t> distant_rebuilds{0};
};
constexpr uint32_t kMaxDistantInitialBuildsPerFrame = 24;
constexpr uint32_t kMaxDistantRebuildsPerFrame = 8;
LiveCounters g_live;

std::mutex g_snapshot_mutex;
RtRangeHook::FrameStats g_last_frame;

// Per-call stack-allocated proxy state: wraps cam_vol (param_3) and sun_vol (param_4) on the single call to the
// original predicate. The game's predicate runs all readiness checks first and ONLY invokes vtable slot +0x30 (index 6)
// on the two volumes if every readiness check passed.
struct ProxyState {
  void* real_cam = nullptr;
  void* real_sun = nullptr;
  int mode = 0;  // 0 = off, 1 = radius, 2 = all
  float range_meters = 0.0f;
  float cam_pos[3] = {};
  bool cam_valid = false;

  bool reached_volumes = false;
  bool cam_done = false;
  bool sun_done = false;
  int native_cam = 0;
  int native_sun = 0;
  bool forced = false;
};

struct ProxyVol {
  const void* const* vtbl;
  ProxyState* state;
  bool is_sun;
};

int CallRealVolume(void* real_vol, const float* aabb) {
  if (real_vol == nullptr) return 0;
  const auto* const vtbl = *reinterpret_cast<void* const* const*>(real_vol);
  const auto fn = reinterpret_cast<VolumeTestFn>(vtbl[6]);
  return fn(real_vol, aabb);
}

bool ShouldForce(const ProxyState& st, const float* aabb) {
  if (st.mode == 2) return true;  // "all"
  if (st.mode == 1 && st.cam_valid && st.range_meters > 0.0f) {
    return RtRangeHook::AabbWithinRadius(aabb, st.cam_pos, st.range_meters);
  }
  return false;
}

int __fastcall ProxyTestBounds(void* vol_ptr, const float* aabb) {
  auto* const self = static_cast<ProxyVol*>(vol_ptr);
  ProxyState& st = *self->state;
  st.reached_volumes = true;
  const bool force_active = st.mode != 0;

  if (!self->is_sun) {
    st.native_cam = CallRealVolume(st.real_cam, aabb);
    st.cam_done = true;
    if (st.native_cam != 0) return st.native_cam;
    if (!force_active) return 0;
    // Check sun volume now so we only force admission if BOTH native volumes rejected this object.
    if (!st.sun_done) {
      st.native_sun = CallRealVolume(st.real_sun, aabb);
      st.sun_done = true;
    }
    if (st.native_sun != 0) return 0;  // natively admitted by sun: preserve native (inCam=0, inSun=1)
    if (ShouldForce(st, aabb)) {
      st.forced = true;
      return 2;  // matches GXDummyTestVolume::vfn[+0x30]
    }
    return 0;
  }

  // Sun volume callback (second volume check in FUN_141ac21b0).
  if (!st.sun_done) {
    st.native_sun = CallRealVolume(st.real_sun, aabb);
    st.sun_done = true;
  }
  if (st.forced) return 2;
  if (st.native_sun != 0) return st.native_sun;
  // Fallback if cam_vol was null and only sun_vol was passed.
  if (!st.cam_done && force_active && ShouldForce(st, aabb)) {
    st.forced = true;
    return 2;
  }
  return 0;
}

// Vtable with slot 6 (offset +0x30) populated; FUN_141ac21b0 never touches any other slot on cam_vol/sun_vol.
const void* const kProxyVtable[7] = {
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<const void*>(&ProxyTestBounds),
};

}  // namespace

bool RtRangeHook::AabbWithinRadius(const float aabb[8], const float cam[3], float radius_m) {
  if (!(radius_m > 0.0f) || !std::isfinite(radius_m)) return false;
  float dist_sq = 0.0f;
  return TryAabbDistanceSq(aabb, cam, dist_sq) && dist_sq <= (radius_m * radius_m);
}

uintptr_t RtRangeHook::FindTarget(const uint8_t* module) {
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  return FindUniqueExecPattern(base, kAdmitPattern, kAdmitWildcard, sizeof(kAdmitPattern));
}

RtRangeHook::ActivateTargets RtRangeHook::FindActivateTargets(const uint8_t* module) {
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  ActivateTargets t;
  t.eval_dist = FindUniqueExecPattern(base, kEvalRtDistPattern, kEvalRtDistWildcard, sizeof(kEvalRtDistPattern));
  t.eval_state = FindUniqueExecPattern(base, kEvalRtStatePattern, kEvalRtStateWildcard, sizeof(kEvalRtStatePattern));
  t.did_settings_change = FindUniqueExecPattern(base, kDidSettingsChangePattern, kDidSettingsChangeWildcard,
                                                sizeof(kDidSettingsChangePattern));
  t.calc_bucket_dist =
      FindUniqueExecPattern(base, kCalcBucketDistPattern, kCalcBucketDistWildcard, sizeof(kCalcBucketDistPattern));
  return t;
}

uintptr_t RtRangeHook::FindBakeTarget(const uint8_t* module) {
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  return FindUniqueExecPattern(base, kUpdateDynamicBlasPattern, kUpdateDynamicBlasWildcard,
                               sizeof(kUpdateDynamicBlasPattern));
}

uint8_t __fastcall RtRangeHook::EvalRtDistDetour(void* eval, float* out_scaled_dist, const void* obb) {
  const EvalRtDistFn orig = g_orig_eval_dist.load(std::memory_order_acquire);
  if (orig == nullptr) return 0;
  const uint8_t native = orig(eval, out_scaled_dist, obb);
  if (native != 0) return native;
  const RtSettings* const cfg = RtSettings::ForHook(g_settings);
  const float act_range = cfg != nullptr ? cfg->rt_activate_range.load(std::memory_order_relaxed) : 0.0f;
  if (act_range > 0.0f && out_scaled_dist != nullptr && std::isfinite(*out_scaled_dist) &&
      *out_scaled_dist <= act_range) {
    g_live.act_extended.fetch_add(1, std::memory_order_relaxed);
    return 1;
  }
  return 0;
}

uint32_t __fastcall RtRangeHook::EvalRtStateDetour(const void* wrapper, uint32_t prev_state, float scaled_dist,
                                                   float limit_override) {
  const EvalRtStateFn orig = g_orig_eval_state.load(std::memory_order_acquire);
  if (orig == nullptr) return prev_state;
  const RtSettings* const cfg = RtSettings::ForHook(g_settings);
  const float act_range = cfg != nullptr ? cfg->rt_activate_range.load(std::memory_order_relaxed) : 0.0f;
  if (act_range > 0.0f && wrapper != nullptr) {
    const auto* const param = *reinterpret_cast<const uint8_t* const*>(wrapper);
    if (param != nullptr) {
      float authored_limit = limit_override;
      if (!(authored_limit > 0.0f)) {
        authored_limit = *reinterpret_cast<const float*>(param + 0x3C);
      }
      // Only extend rows with a positive authored RT/shadow distance (never force non-RT assets like grass).
      if (std::isfinite(authored_limit) && authored_limit > 0.0f && authored_limit < act_range) {
        return orig(wrapper, prev_state, scaled_dist, act_range);
      }
    }
  }
  return orig(wrapper, prev_state, scaled_dist, limit_override);
}

uint8_t __fastcall RtRangeHook::DidSettingsChangeDetour(void* self) {
  const DidSettingsChangeFn orig = g_orig_did_settings_change.load(std::memory_order_acquire);
  const uint8_t native = orig != nullptr ? orig(self) : 0u;
  const RtSettings* const cfg = RtSettings::ForHook(g_settings);
  const float act_range = cfg != nullptr ? cfg->rt_activate_range.load(std::memory_order_relaxed) : 0.0f;
  const float prev = g_last_act_range.exchange(act_range, std::memory_order_relaxed);
  if (act_range != prev) return 1u;  // triggers ER's 1-frame full refresh of all 5 static CSLod movement buckets
  return native;
}

float __fastcall RtRangeHook::CalcBucketDistDetour(const void* item, const float* cam_pos, float lod_scale) {
  const CalcBucketDistFn orig = g_orig_calc_bucket_dist.load(std::memory_order_acquire);
  if (orig == nullptr) return 0.0f;
  const float native = orig(item, cam_pos, lod_scale);
  const RtSettings* const cfg = RtSettings::ForHook(g_settings);
  const float act_range = cfg != nullptr ? cfg->rt_activate_range.load(std::memory_order_relaxed) : 0.0f;
  if (!(act_range > 0.0f) || item == nullptr || cam_pos == nullptr || !std::isfinite(lod_scale) ||
      !(lod_scale > 0.0f)) {
    return native;
  }
  const auto* const bytes = reinterpret_cast<const uint8_t*>(item);
  // Only adjust INACTIVE (rt_state == 1) items waiting to LOAD so approaching trees move smoothly from the 50 m
  // bucket into the 16/8/3/1 m buckets at `act_range` instead of waiting for ER's raw ~100 m threshold.
  const uint16_t rt_state = *reinterpret_cast<const uint16_t*>(bytes + 0x8A);
  if (rt_state != 1u) return native;
  const uint32_t flags_8c = *reinterpret_cast<const uint32_t*>(bytes + 0x8C);
  float authored_limit = 0.0f;
  if ((flags_8c & 0x7FFE0000u) != 0u) {
    authored_limit = static_cast<float>((flags_8c >> 17) & 0x3FFFu);
  } else {
    const auto* const param = *reinterpret_cast<const uint8_t* const*>(bytes + 0x50);
    if (param != nullptr) authored_limit = *reinterpret_cast<const float*>(param + 0x3C);
  }
  if (!std::isfinite(authored_limit) || !(authored_limit > 0.0f) || !(authored_limit < act_range)) {
    return native;
  }
  const auto* const ext = reinterpret_cast<const float*>(bytes + 0x00);
  const auto* const center = reinterpret_cast<const float*>(bytes + 0x40);
  const float dx = cam_pos[0] - center[0];
  const float dy = cam_pos[1] - center[1];
  const float dz = cam_pos[2] - center[2];
  const float center_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
  float bound_r = std::sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);
  if (!std::isfinite(bound_r)) bound_r = 0.0f;
  bound_r = (std::clamp)(bound_r, 0.0f, 200.0f);
  if (!std::isfinite(center_dist)) return native;
  const float dist_lb = (std::max)(0.0f, center_dist - bound_r) * lod_scale;
  const float ext_margin = (std::max)(0.0f, dist_lb - act_range);
  return (std::min)(native, ext_margin);
}

uint8_t __fastcall RtRangeHook::UpdateDynamicBlasDetour(void* model, void* cmd_ctx) {
  const UpdateDynamicBlasFn orig = g_orig_update_dyn_blas.load(std::memory_order_acquire);
  if (orig == nullptr) return 0u;
  const RtSettings* const cfg = RtSettings::ForHook(g_settings);
  const float bake_dist = cfg != nullptr ? cfg->rt_bake_trees_dist.load(std::memory_order_relaxed) : 0.0f;
  if (!(bake_dist > 0.0f) || model == nullptr) {
    return orig(model, cmd_ctx);
  }
  const auto* const m = reinterpret_cast<const uint8_t*>(model);
  // Only consider deforming dynamic BLASes (is_dynamic == 1, is_rigid_instanced == 0).
  if (m[0x144] == 0u || m[0x145] != 0u) {
    return orig(model, cmd_ctx);
  }
  const void* const dyn_meshes = *reinterpret_cast<void* const*>(m + 0x150);
  const auto* const anim_data = *reinterpret_cast<const uint8_t* const*>(m + 0x158);
  if (dyn_meshes == nullptr || anim_data == nullptr) {
    return orig(model, cmd_ctx);
  }
  // Never freeze skinned characters/enemies/animals/bosses (bone_count > 1).
  // Note: m[0x1D8] is ER's vertex-wind evaluator (present on SpeedTrees), NOT a character/cloth guard.
  const uint32_t bone_count = *reinterpret_cast<const uint32_t*>(anim_data + 0x38);
  if (bone_count > 1u) {
    g_live.skinned_live.fetch_add(1, std::memory_order_relaxed);
    return orig(model, cmd_ctx);
  }
  float cam_pos[3] = {};
  float dist_sq = 0.0f;
  const bool is_distant =
      ReadCamera(cam_pos) && TryAabbDistanceSq(reinterpret_cast<const float*>(m + 0x120), cam_pos, dist_sq) &&
      dist_sq > (bake_dist * bake_dist);
  if (!is_distant) {
    g_live.trees_live.fetch_add(1, std::memory_order_relaxed);
    return orig(model, cmd_ctx);
  }
  // Distant non-skinned foliage (> bake_dist):
  // 1) Initial full BLAS build (+0x1A0 == 0): pace per-frame so fast travel / camera swings into freshly streamed
  //    forests never burst dozens of full BVH builds in a single frame.
  if (m[0x1A0] == 0u) {
    if (g_live.distant_init_builds.fetch_add(1, std::memory_order_relaxed) >= kMaxDistantInitialBuildsPerFrame) {
      g_live.trees_deferred.fetch_add(1, std::memory_order_relaxed);
      return 0u;  // stays unbuilt (+0x1A0 == 0); ER retries cleanly on the next frame
    }
    g_live.trees_live.fetch_add(1, std::memory_order_relaxed);
    return orig(model, cmd_ctx);
  }
  // 2) Already built (+0x1A0 != 0), needs full rebuild (+0x1A1 != 0) or LOD/visibility mask change:
  //    pace per-frame; excess returns 1u to keep the existing valid BLAS live until it gets its turn next frame.
  if (m[0x1A1] != 0u || m[0x160] != m[0x180] || std::memcmp(m + 0x168, m + 0x188, 17) != 0) {
    if (g_live.distant_rebuilds.fetch_add(1, std::memory_order_relaxed) >= kMaxDistantRebuildsPerFrame) {
      g_live.trees_baked.fetch_add(1, std::memory_order_relaxed);
      return 1u;
    }
    g_live.trees_live.fetch_add(1, std::memory_order_relaxed);
    return orig(model, cmd_ctx);
  }
  // 3) Already built and unchanged: freeze! Matches ER's native skip-update return (0x141AC321F -> 0x141AC33DD).
  g_live.trees_baked.fetch_add(1, std::memory_order_relaxed);
  return 1u;
}

uint8_t __fastcall RtRangeHook::Detour(void* inst, void* view_ctx, void* cam_vol, void* sun_vol) {
  const AdmitFn orig = g_orig_admit.load(std::memory_order_acquire);
  if (orig == nullptr) return 0;

  ProxyState st;
  st.real_cam = cam_vol;
  st.real_sun = sun_vol;
  if (const RtSettings* const cfg = RtSettings::ForHook(g_settings)) {
    // Let ER cull directly unless a previously forced BLAS LOD still needs restoring.
    if (!cfg->rt_plus_enabled.load(std::memory_order_relaxed) && !RtLodHook::NeedsRtBlasLodSync())
      return orig(inst, view_ctx, cam_vol, sun_vol);
    st.mode = cfg->range_mode.load(std::memory_order_relaxed);
    st.range_meters = cfg->range_meters.load(std::memory_order_relaxed);
  }
  st.cam_valid = ReadCamera(st.cam_pos);

  ProxyVol cam_proxy{kProxyVtable, &st, false};
  ProxyVol sun_proxy{kProxyVtable, &st, true};
  void* const passed_cam = cam_vol != nullptr ? static_cast<void*>(&cam_proxy) : nullptr;
  void* const passed_sun = sun_vol != nullptr ? static_cast<void*>(&sun_proxy) : nullptr;

  const uint8_t result = orig(inst, view_ctx, passed_cam, passed_sun);

  if (st.reached_volumes && inst != nullptr && RtLodHook::NeedsRtBlasLodSync()) {
    void* const blas_item = *reinterpret_cast<void* const*>(reinterpret_cast<const uint8_t*>(inst) + 0xb0);
    RtLodHook::ApplyRtBlasLod(blas_item);
  }

  g_live.total.fetch_add(1, std::memory_order_relaxed);
  if (!st.reached_volumes) {
    g_live.not_ready.fetch_add(1, std::memory_order_relaxed);
  } else if (st.forced) {
    g_live.forced.fetch_add(1, std::memory_order_relaxed);
  } else if (st.native_cam != 0 && st.native_sun != 0) {
    g_live.native_both.fetch_add(1, std::memory_order_relaxed);
  } else if (st.native_cam != 0) {
    g_live.native_cam.fetch_add(1, std::memory_order_relaxed);
  } else if (st.native_sun != 0) {
    g_live.native_sun.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_live.culled.fetch_add(1, std::memory_order_relaxed);
  }
  return result;
}

bool RtRangeHook::Install(const RtSettings* settings, const uint8_t* module) {
  if (installed_.load(std::memory_order_acquire)) return true;
  const auto* const base = module != nullptr ? module : reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  const uintptr_t addr = FindTarget(base);
  if (addr == 0) {
    status_ = "admit predicate pattern not found";
    return false;
  }
  target_rva_ = addr - reinterpret_cast<uintptr_t>(base);
  if (!InstallAt(reinterpret_cast<void*>(addr), settings)) return false;

  const ActivateTargets act = FindActivateTargets(base);
  if (act.Complete()) {
    eval_dist_rva_ = act.eval_dist - reinterpret_cast<uintptr_t>(base);
    eval_state_rva_ = act.eval_state - reinterpret_cast<uintptr_t>(base);
    did_settings_change_rva_ = act.did_settings_change - reinterpret_cast<uintptr_t>(base);
    calc_bucket_dist_rva_ = act.calc_bucket_dist - reinterpret_cast<uintptr_t>(base);
    if (InstallActivateAt(reinterpret_cast<void*>(act.eval_dist), reinterpret_cast<void*>(act.eval_state),
                          reinterpret_cast<void*>(act.did_settings_change),
                          reinterpret_cast<void*>(act.calc_bucket_dist), settings)) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "installed (+0x%llX; activate +0x%llX/+0x%llX/+0x%llX/+0x%llX)",
                    static_cast<unsigned long long>(target_rva_), static_cast<unsigned long long>(eval_dist_rva_),
                    static_cast<unsigned long long>(eval_state_rva_),
                    static_cast<unsigned long long>(did_settings_change_rva_),
                    static_cast<unsigned long long>(calc_bucket_dist_rva_));
      status_ = buf;
    }
  }
  const uintptr_t bake_addr = FindBakeTarget(base);
  if (bake_addr != 0) {
    bake_rva_ = bake_addr - reinterpret_cast<uintptr_t>(base);
    if (InstallBakeAt(reinterpret_cast<void*>(bake_addr), settings)) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "; bake +0x%llX", static_cast<unsigned long long>(bake_rva_));
      status_ += buf;
    }
  }
  return true;
}

bool RtRangeHook::InstallBakeAt(void* target, const RtSettings* settings) {
  if (bake_installed_.load(std::memory_order_acquire)) return true;
  if (target == nullptr) return false;
  const MH_STATUS init = MH_Initialize();
  if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) return false;
  g_settings.store(settings, std::memory_order_release);
  void* orig = nullptr;
  if (MH_CreateHook(target, reinterpret_cast<void*>(&RtRangeHook::UpdateDynamicBlasDetour), &orig) != MH_OK) {
    return false;
  }
  g_orig_update_dyn_blas.store(reinterpret_cast<UpdateDynamicBlasFn>(orig), std::memory_order_release);
  if (MH_EnableHook(target) != MH_OK) {
    MH_RemoveHook(target);
    g_orig_update_dyn_blas.store(nullptr, std::memory_order_release);
    return false;
  }
  bake_target_ = target;
  bake_installed_.store(true, std::memory_order_release);
  return true;
}

bool RtRangeHook::InstallActivateAt(void* eval_dist, void* eval_state, void* did_settings_change,
                                    void* calc_bucket_dist, const RtSettings* settings) {
  if (activate_installed_.load(std::memory_order_acquire)) return true;
  if (eval_dist == nullptr || eval_state == nullptr || did_settings_change == nullptr || calc_bucket_dist == nullptr) {
    return false;
  }
  const MH_STATUS init = MH_Initialize();
  if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) return false;
  g_settings.store(settings, std::memory_order_release);
  g_last_act_range.store(0.0f, std::memory_order_relaxed);

  void* orig_dist = nullptr;
  void* orig_state = nullptr;
  void* orig_dirty = nullptr;
  void* orig_bucket = nullptr;
  auto rollback = [&]() {
    for (void* p : {eval_dist, eval_state, did_settings_change, calc_bucket_dist}) {
      MH_DisableHook(p);
      MH_RemoveHook(p);
    }
    g_orig_eval_dist.store(nullptr, std::memory_order_release);
    g_orig_eval_state.store(nullptr, std::memory_order_release);
    g_orig_did_settings_change.store(nullptr, std::memory_order_release);
    g_orig_calc_bucket_dist.store(nullptr, std::memory_order_release);
  };

  if (MH_CreateHook(eval_dist, reinterpret_cast<void*>(&RtRangeHook::EvalRtDistDetour), &orig_dist) != MH_OK ||
      MH_CreateHook(eval_state, reinterpret_cast<void*>(&RtRangeHook::EvalRtStateDetour), &orig_state) != MH_OK ||
      MH_CreateHook(did_settings_change, reinterpret_cast<void*>(&RtRangeHook::DidSettingsChangeDetour), &orig_dirty) !=
          MH_OK ||
      MH_CreateHook(calc_bucket_dist, reinterpret_cast<void*>(&RtRangeHook::CalcBucketDistDetour), &orig_bucket) !=
          MH_OK) {
    rollback();
    return false;
  }
  g_orig_eval_dist.store(reinterpret_cast<EvalRtDistFn>(orig_dist), std::memory_order_release);
  g_orig_eval_state.store(reinterpret_cast<EvalRtStateFn>(orig_state), std::memory_order_release);
  g_orig_did_settings_change.store(reinterpret_cast<DidSettingsChangeFn>(orig_dirty), std::memory_order_release);
  g_orig_calc_bucket_dist.store(reinterpret_cast<CalcBucketDistFn>(orig_bucket), std::memory_order_release);
  if (MH_EnableHook(eval_dist) != MH_OK || MH_EnableHook(eval_state) != MH_OK ||
      MH_EnableHook(did_settings_change) != MH_OK || MH_EnableHook(calc_bucket_dist) != MH_OK) {
    rollback();
    return false;
  }
  eval_dist_target_ = eval_dist;
  eval_state_target_ = eval_state;
  did_settings_change_target_ = did_settings_change;
  calc_bucket_dist_target_ = calc_bucket_dist;
  activate_installed_.store(true, std::memory_order_release);
  return true;
}

bool RtRangeHook::InstallAt(void* target, const RtSettings* settings) {
  if (installed_.load(std::memory_order_acquire)) return true;
  if (target == nullptr) {
    status_ = "null target";
    return false;
  }
  const MH_STATUS init = MH_Initialize();
  if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) {
    status_ = std::string("MH_Initialize failed: ") + MH_StatusToString(init);
    return false;
  }
  g_settings.store(settings, std::memory_order_release);
  void* orig = nullptr;
  const MH_STATUS created = MH_CreateHook(target, reinterpret_cast<void*>(&RtRangeHook::Detour), &orig);
  if (created != MH_OK) {
    status_ = std::string("MH_CreateHook failed: ") + MH_StatusToString(created);
    return false;
  }
  g_orig_admit.store(reinterpret_cast<AdmitFn>(orig), std::memory_order_release);
  const MH_STATUS enabled = MH_EnableHook(target);
  if (enabled != MH_OK) {
    MH_RemoveHook(target);
    g_orig_admit.store(nullptr, std::memory_order_release);
    status_ = std::string("MH_EnableHook failed: ") + MH_StatusToString(enabled);
    return false;
  }
  target_ = target;
  installed_.store(true, std::memory_order_release);
  char buf[96];
  if (target_rva_ != 0)
    std::snprintf(buf, sizeof(buf), "installed (+0x%llX)", static_cast<unsigned long long>(target_rva_));
  else
    std::snprintf(buf, sizeof(buf), "installed");
  status_ = buf;
  return true;
}

void RtRangeHook::Remove() {
  const bool had_bake = bake_installed_.exchange(false, std::memory_order_acq_rel);
  if (had_bake && bake_target_ != nullptr) {
    MH_DisableHook(bake_target_);
    MH_RemoveHook(bake_target_);
    bake_target_ = nullptr;
    g_orig_update_dyn_blas.store(nullptr, std::memory_order_release);
  }
  const bool had_act = activate_installed_.exchange(false, std::memory_order_acq_rel);
  if (had_act) {
    for (void** slot : {&eval_dist_target_, &eval_state_target_, &did_settings_change_target_,
                        &calc_bucket_dist_target_}) {
      if (*slot != nullptr) {
        MH_DisableHook(*slot);
        MH_RemoveHook(*slot);
        *slot = nullptr;
      }
    }
    g_orig_eval_dist.store(nullptr, std::memory_order_release);
    g_orig_eval_state.store(nullptr, std::memory_order_release);
    g_orig_did_settings_change.store(nullptr, std::memory_order_release);
    g_orig_calc_bucket_dist.store(nullptr, std::memory_order_release);
    g_last_act_range.store(0.0f, std::memory_order_relaxed);
  }
  const bool had_admit = installed_.exchange(false, std::memory_order_acq_rel);
  if (had_admit && target_ != nullptr) {
    MH_DisableHook(target_);
    MH_RemoveHook(target_);
    target_ = nullptr;
  }
  if (!had_admit && !had_act && !had_bake) return;
  g_orig_admit.store(nullptr, std::memory_order_release);
  g_settings.store(nullptr, std::memory_order_release);
  status_ = "removed";
}

void RtRangeHook::SetCamera(const float pos[3]) {
  if (pos == nullptr || !std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2])) return;
  std::lock_guard lock(g_cam_write_mutex);
  const uint32_t seq = g_cam_seq.load(std::memory_order_relaxed);
  g_cam_seq.store(seq + 1u, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  g_cam_pos[0] = pos[0];
  g_cam_pos[1] = pos[1];
  g_cam_pos[2] = pos[2];
  g_cam_seq.store(seq + 2u, std::memory_order_release);
  g_cam_valid.store(true, std::memory_order_release);
}

RtRangeHook::FrameStats RtRangeHook::SnapshotFrame() {
  FrameStats snap;
  snap.total = g_live.total.exchange(0, std::memory_order_relaxed);
  snap.not_ready = g_live.not_ready.exchange(0, std::memory_order_relaxed);
  snap.native_cam = g_live.native_cam.exchange(0, std::memory_order_relaxed);
  snap.native_sun = g_live.native_sun.exchange(0, std::memory_order_relaxed);
  snap.native_both = g_live.native_both.exchange(0, std::memory_order_relaxed);
  snap.culled = g_live.culled.exchange(0, std::memory_order_relaxed);
  snap.forced = g_live.forced.exchange(0, std::memory_order_relaxed);
  snap.act_extended = g_live.act_extended.exchange(0, std::memory_order_relaxed);
  snap.trees_baked = g_live.trees_baked.exchange(0, std::memory_order_relaxed);
  snap.trees_live = g_live.trees_live.exchange(0, std::memory_order_relaxed);
  snap.trees_deferred = g_live.trees_deferred.exchange(0, std::memory_order_relaxed);
  snap.skinned_live = g_live.skinned_live.exchange(0, std::memory_order_relaxed);
  g_live.distant_init_builds.store(0, std::memory_order_relaxed);
  g_live.distant_rebuilds.store(0, std::memory_order_relaxed);
  std::lock_guard lock(g_snapshot_mutex);
  g_last_frame = snap;
  return snap;
}

RtRangeHook::FrameStats RtRangeHook::LastFrame() const {
  std::lock_guard lock(g_snapshot_mutex);
  return g_last_frame;
}

void RtRangeHook::ClearSnapshot() {
  std::lock_guard lock(g_snapshot_mutex);
  g_last_frame = {};
}

}  // namespace erdlss
