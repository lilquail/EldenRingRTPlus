// Hooks Elden Ring's per-object RT scene-gather admission predicate (GXRtBLASModelInstance vtable +0x08).
// Counts ready / not-ready / camera-admitted / sun-admitted / culled / forced objects per frame, and optionally
// overrides ONLY the camera/sun volume rejection inside a chosen radius around the camera (never readiness checks).
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "rt_settings.hpp"

namespace erdlss {

class RtRangeHook {
 public:
  struct FrameStats {
    uint32_t total = 0;        // total calls to the admit predicate
    uint32_t not_ready = 0;    // returned false before reaching volume checks (never overridden)
    uint32_t native_cam = 0;   // ready; admitted natively by camera volume only
    uint32_t native_sun = 0;   // ready; admitted natively by sun volume only
    uint32_t native_both = 0;  // ready; admitted natively by both volumes
    uint32_t culled = 0;       // ready; rejected by both volumes and left rejected
    uint32_t forced = 0;       // ready; rejected by both volumes, overridden to admitted by rtrange/rtactivate
    uint32_t act_extended = 0; // CSLodItem RT activation checks extended past ER's ~110 m cap by rtactivate
    uint32_t trees_baked = 0;    // distant non-skinned dynamic RT foliage updates skipped (baked/frozen BLAS kept live)
    uint32_t trees_live = 0;     // near or rebuilding non-skinned dynamic RT foliage updates run normally
    uint32_t trees_deferred = 0; // distant unbuilt trees paced to next frame by per-frame initial-build budget
    uint32_t skinned_live = 0;   // skinned character/animal/cloth dynamic BLAS updates kept live

    uint32_t Ready() const { return native_cam + native_sun + native_both + culled + forced; }
    uint32_t NativeAdmitted() const { return native_cam + native_sun + native_both; }
    uint32_t TotalAdmitted() const { return NativeAdmitted() + forced; }
  };

  struct ActivateTargets {
    uintptr_t eval_dist = 0;            // CSLodRtEvaluator::EvalDistance (0x140B13FD0 in 2.7.2.0)
    uintptr_t eval_state = 0;           // PartsDrawParam::EvalRtState (0x140D45D50 in 2.7.2.0)
    uintptr_t did_settings_change = 0;  // CSLod_DidSettingsChange (0x140CCA5F0 in 2.7.2.0)
    uintptr_t calc_bucket_dist = 0;     // CSLodItem::CalcDistanceToNextTransition (0x140B54450 in 2.7.2.0)
    bool Complete() const {
      return eval_dist != 0 && eval_state != 0 && did_settings_change != 0 && calc_bucket_dist != 0;
    }
  };

  // Scans executable PE sections of `module` (null = current process executable) for the unique byte pattern of
  // GXRtBLASModelInstance's admission predicate (0x141ac21b0 in 2.7.2.0). Returns 0 if not found or ambiguous.
  static uintptr_t FindTarget(const uint8_t* module = nullptr);

  // Scans executable PE sections for ER's upstream CSLodItem RT activation predicates (EvalDistance + EvalRtState).
  static ActivateTargets FindActivateTargets(const uint8_t* module = nullptr);

  // Scans executable PE sections for GXRtBLASModel::UpdateDynamicBlas (0x141AC3030 in 2.7.2.0).
  static uintptr_t FindBakeTarget(const uint8_t* module = nullptr);

  // Installs the MinHook detour on the current process's admission predicate, reading mode/radius from `settings`.
  // Safe to call once on device init; returns false and fills status() on failure.
  bool Install(const RtSettings* settings, const uint8_t* module = nullptr);

  // Removes the MinHook detour and shuts down MinHook cleanly.
  void Remove();

  // Publishes the current world-space camera position (lock-free, called from scene constant capture).
  void SetCamera(const float pos[3]);

  // Snapshots and resets the live per-frame counters (called once per TLAS build).
  FrameStats SnapshotFrame();

  // Last snapshotted frame counters (safe to read from UI / remote commands).
  FrameStats LastFrame() const;

  // Resets the displayed last-frame snapshot (e.g. when RT is inactive).
  void ClearSnapshot();

  bool installed() const { return installed_.load(std::memory_order_acquire); }
  bool activate_installed() const { return activate_installed_.load(std::memory_order_acquire); }
  bool bake_installed() const { return bake_installed_.load(std::memory_order_acquire); }
  const std::string& status() const { return status_; }

  // Helper exposed for unit testing: tests whether AABB [min.xyz, pad, max.xyz, pad] lies within `radius_m` of `cam`.
  static bool AabbWithinRadius(const float aabb[8], const float cam[3], float radius_m);

  // Installs hooks against explicit function pointers (for unit tests without loading the game executable).
  bool InstallAt(void* target, const RtSettings* settings);
  bool InstallActivateAt(void* eval_dist, void* eval_state, void* did_settings_change, void* calc_bucket_dist,
                         const RtSettings* settings);
  bool InstallBakeAt(void* target, const RtSettings* settings);

 private:
  static uint8_t __fastcall Detour(void* inst, void* view_ctx, void* cam_vol, void* sun_vol);
  static uint8_t __fastcall EvalRtDistDetour(void* eval, float* out_scaled_dist, const void* obb);
  static uint32_t __fastcall EvalRtStateDetour(const void* wrapper, uint32_t prev_state, float scaled_dist,
                                               float limit_override);
  static uint8_t __fastcall DidSettingsChangeDetour(void* self);
  static float __fastcall CalcBucketDistDetour(const void* item, const float* cam_pos, float lod_scale);
  static uint8_t __fastcall UpdateDynamicBlasDetour(void* model, void* cmd_ctx);

  std::atomic<bool> installed_{false};
  std::atomic<bool> activate_installed_{false};
  std::atomic<bool> bake_installed_{false};
  uintptr_t target_rva_ = 0;
  uintptr_t eval_dist_rva_ = 0;
  uintptr_t eval_state_rva_ = 0;
  uintptr_t did_settings_change_rva_ = 0;
  uintptr_t calc_bucket_dist_rva_ = 0;
  uintptr_t bake_rva_ = 0;
  void* target_ = nullptr;
  void* eval_dist_target_ = nullptr;
  void* eval_state_target_ = nullptr;
  void* did_settings_change_target_ = nullptr;
  void* calc_bucket_dist_target_ = nullptr;
  void* bake_target_ = nullptr;
  std::string status_ = "not initialized";
};

}  // namespace erdlss
