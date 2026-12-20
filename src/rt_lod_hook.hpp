// Engine-side LOD debug hooks for Elden Ring (raster LOD evaluation + native RT BLAS LOD controls).
// All controls are opt-in and restore exact native game behavior when left at defaults.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "rt_settings.hpp"

namespace erdlss {

class RtHitScene;

class RtLodHook {
 public:
  // Pattern-scanned addresses inside eldenring.exe (0 if not found or ambiguous).
  struct Targets {
    uintptr_t eval_crossfade = 0;   // PartsDrawParam::EvalLodCrossFade (0x140d459c0 in 2.7.2.0)
    uintptr_t eval_hysteresis = 0;  // PartsDrawParam::EvalLodHysteresis (0x140d45b30 in 2.7.2.0)
    uintptr_t create_from_flver = 0;  // GXRtModelRes::CreateFromFlver (0x141aa1410 in 2.7.2.0)
    uintptr_t set_lod = 0;          // GXRtBLAS::SetLod (0x141ac2c70 in 2.7.2.0)

    bool HasRaster() const { return eval_crossfade != 0 && eval_hysteresis != 0; }
    bool HasRtCreate() const { return create_from_flver != 0; }
    bool HasRtSetLod() const { return set_lod != 0; }
    bool Any() const { return HasRaster() || HasRtCreate() || HasRtSetLod(); }
  };

  struct Stats {
    uint64_t rt_models_loaded = 0;
    uint64_t rt_models_lod0 = 0;
    uint64_t rt_blas_lod_switches = 0;
  };

  // Descriptor passed as r9 to GXRtModelRes::CreateFromFlver (verified 12 bytes read by ER 2.7.2.0).
  struct CreateFromFlverDesc {
    uint8_t start_lod = 0;      // +0x00: (flver->lod_count > 1) ? 1 : 0 natively
    uint8_t max_lod_count = 0;  // +0x01: 0 = build all remaining LODs
    uint8_t total_lods = 0;     // +0x02: flver->lod_count
    uint8_t pad3 = 0;           // +0x03
    uint32_t blas_type = 0;     // +0x04
    uint8_t flag8 = 0;          // +0x08
    uint8_t pad9[3] = {};       // +0x09..+0x0b
  };
  static_assert(sizeof(CreateFromFlverDesc) == 12);

  // State struct passed as rdx to GXRtBLAS::SetLod (0x141ac2c70).
  struct RtBlasLodState {
    uint8_t lod = 0;
    uint8_t pad0[7] = {};
    uint64_t mask_lo = 0;
    uint64_t mask_hi = 0;
    uint8_t flag = 0;
    uint8_t pad1[7] = {};
  };
  static_assert(sizeof(RtBlasLodState) == 32);

  // Scans executable PE sections of `module` (null = current process executable) for unique byte patterns.
  static Targets FindTargets(const uint8_t* module = nullptr);

  // Installs all uniquely matched LOD hooks for the current process, reading live settings from `settings`.
  bool Install(const RtSettings* settings, const uint8_t* module = nullptr, RtHitScene* scene = nullptr);

  // Installs hooks against explicit function pointers (for unit tests without loading the game executable).
  bool InstallAt(const Targets& targets, const RtSettings* settings, RtHitScene* scene = nullptr);

  // Disables and removes all hooks installed by this instance.
  void Remove();

  // Fast-path check called by RtRangeHook::Detour before touching [inst + 0xb0].
  // Returns false (single atomic load) when native RT BLAS LOD step has never been changed from 0.
  static bool NeedsRtBlasLodSync();

  // Live-switches a ready GXRtModelItem* (`[GXRtBLASModelInstance + 0xb0]`) to the requested RT BLAS LOD step
  // via ER's own GXRtBLAS::SetLod, with full bounds and null validation. No-op when already at desired LOD.
  static void ApplyRtBlasLod(void* blas_item);

  bool raster_installed() const { return raster_installed_.load(std::memory_order_acquire); }
  bool rt_create_installed() const { return rt_create_installed_.load(std::memory_order_acquire); }
  bool rt_set_lod_available() const { return rt_set_lod_available_.load(std::memory_order_acquire); }
  bool any_installed() const {
    return raster_installed() || rt_create_installed() || rt_set_lod_available();
  }
  const std::string& status() const { return status_; }

  static Stats GetStats();
  static void ResetStats();

 private:
  static int __fastcall DetourEvalCrossFade(const void* wrapper, float* out_fade_weight, float eff_dist);
  static int __fastcall DetourEvalHysteresis(const void* wrapper, int prev_lod, float eff_dist);
  static uint8_t __fastcall DetourCreateFromFlver(void* model_res, void* rdx, void* flver_model,
                                                  const CreateFromFlverDesc* desc);

  std::atomic<bool> raster_installed_{false};
  std::atomic<bool> rt_create_installed_{false};
  std::atomic<bool> rt_set_lod_available_{false};
  void* crossfade_target_ = nullptr;
  void* hysteresis_target_ = nullptr;
  void* create_target_ = nullptr;
  std::string status_ = "not initialized";
};

}  // namespace erdlss
