// Adds scene debug views to the native ray tracing pipeline.
//
// ReShade's create_pipeline event cannot do this: when an add-on changes a D3D12 state object, ReShade 6.8 rebuilds
// it from its own description, which drops the local root signatures the game's shader records depend on. So the
// native device's CreateStateObject is hooked below ReShade, and the game's description gets our DXIL libraries and
// local root signature associations. Debug views extend the game parameters with a root
// UAV (u0, space1), a root SRV for custom TLAS (t0, space1), and 4 root constants (b0, space1) without touching ER's heap.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace erdlss {

enum class RtExport : uint32_t {
  kGameSun = 0,
  kGameAo,
  kDebugInstances,
  kDebugHitDist,
  kDebugAlpha,
  kDebugMissing,
  kCount,
};

namespace rt_pipeline {

struct LocalRootRange {
  D3D12_DESCRIPTOR_RANGE_TYPE type = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  uint32_t num_descriptors = 0;
  uint32_t base_register = 0;
  uint32_t register_space = 0;
  uint32_t offset_in_table = 0;
};

struct LocalRootParam {
  D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  std::vector<LocalRootRange> ranges;  // for D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
  uint32_t shader_register = 0;        // for CBV/SRV/UAV/32BIT_CONSTANTS
  uint32_t register_space = 0;
  uint32_t num_32bit_values = 0;       // for D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
};

using LocalRootQuery = std::function<bool(ID3D12RootSignature*, std::vector<LocalRootParam>* out)>;

struct ExtraRecordLayout {
  uint32_t er_args_bytes = 0;  // bytes to copy from ER's raygen record starting at offset 32
  uint32_t uav_offset = 32;    // byte offset in our raygen record for u0, space1 (8-byte GPU VA)
  uint32_t tlas_offset = 40;   // byte offset in our raygen record for t0, space1 (8-byte TLAS GPU VA)
  uint32_t const_offset = 48;  // byte offset in our raygen record for b0, space1 (4 x uint32)
  uint32_t record_size = 64;   // 32-byte aligned total record size (<= 256)
};

// Hooks the native device's CreateStateObject. Call once, before the game creates its ray tracing pipeline.
bool InstallHook(ID3D12Device* device, LocalRootQuery local_rs_query = {});
// Releases device-owned extended local root signatures and clears cached pipeline IDs (call on device destroy).
void Shutdown();
// Restores the device's CreateStateObject (before the add-on unloads).
void RemoveHook();

// Resolves an extra-pass shader export (e.g. kDebugInstances) for the pipeline matching `current_sun_id`.
bool ResolveExtraPass(const void* current_sun_id, RtExport wanted, void* out_id, ExtraRecordLayout* out_layout);

// True when the 32-byte shader identifier is the game's AO ray generation shader (GXRayGen_ao, half size).
bool IsGameAo(const void* id);
// True when the 32-byte shader identifier is the game's directional sun shadow raygen (GXRayGen_dirLightShadow).
bool IsGameSun(const void* id);

enum class RtHitGroupKind : uint8_t {
  kOpaque = 0,          // HitGroup_Dummy or no AnyHit shader
  kSpeedTree = 1,       // SpeedTree: t69 f16x2 UV at +8, t0 diffuse alpha, cb3 FC_AlphaRef.x
  kFlver = 2,           // FLVER [A]: t69 i16x2/2048 UV at +24/+32/+36, cb1 tiling, t0 alpha, cb3 FC_AlphaRef.x
  kFlverCloth = 3,      // FLVER cloth [A]: t70 i16x2/2048 UV at +8/+16/+20, cb1 tiling, t0 alpha, cb3 FC_AlphaRef.x
  kAlphaConstOnly = 4,  // Constant-only AnyHit (e.g. M[AMSN_V], [Mb2], [cheap_A]): ignore only if cb3 FC_AlphaRef.x > 1
  kIgnore = 5,          // HitGroup_Ignore[shadow/radiance]: always ignore hit
};

// Classifies any 32-byte shader identifier from Elden Ring's HitGroupTable SBT for alpha-aware RayQuery.
RtHitGroupKind ClassifyHitGroup(const void* id);

std::string Status();

}  // namespace rt_pipeline
}  // namespace erdlss
