// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_pipeline.hpp"

#include <reshade.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "d3d12_util.hpp"
#include "kRtExtraRays.h"

namespace erdlss::rt_pipeline {
namespace {

enum class ExportGroup : uint8_t {
  kGame = 0,       // already in ER's pipeline, queried only
  kExtraLib = 2,   // in kRtExtraRays (lib_6_5), uses our extended local root signature (u0/b0 space1)
};

struct ExportEntry {
  RtExport id;
  const wchar_t* name;
  ExportGroup group;
};

// Single source of truth for all RT exports: adding a new extra pass is one enum value + one row here.
constexpr ExportEntry kExports[] = {
    {RtExport::kGameSun, L"GXRayGen_dirLightShadow", ExportGroup::kGame},
    {RtExport::kGameAo, L"GXRayGen_ao", ExportGroup::kGame},
    {RtExport::kDebugInstances, L"ErdlssDebugInstancesRayGen", ExportGroup::kExtraLib},
    {RtExport::kDebugHitDist, L"ErdlssDebugHitDistRayGen", ExportGroup::kExtraLib},
    {RtExport::kDebugAlpha, L"ErdlssDebugAlphaRayGen", ExportGroup::kExtraLib},
    {RtExport::kDebugMissing, L"ErdlssDebugMissingRayGen", ExportGroup::kExtraLib},
};
static_assert(std::size(kExports) == static_cast<size_t>(RtExport::kCount));

constexpr size_t kExportCount = static_cast<size_t>(RtExport::kCount);
constexpr wchar_t kGameSunExport[] = L"GXRayGen_dirLightShadow";
// offsetof(ID3D12Device5Vtbl, CreateStateObject) / sizeof(void*) in the Windows SDK's C declaration of the interface
// (COM vtable layouts never change).
constexpr size_t kCreateStateObjectSlot = 62;
constexpr size_t kIdSize = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES;

using CreateStateObjectFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device5*, const D3D12_STATE_OBJECT_DESC*, REFIID,
                                                         void**);
std::atomic<CreateStateObjectFn> g_original{nullptr};
void** g_slot = nullptr;

struct PipelineEntry {
  std::array<std::array<uint8_t, kIdSize>, kExportCount> ids{};
  std::array<bool, kExportCount> valid{};
  ExtraRecordLayout extra_layout{};
  bool has_extra = false;
};

bool LocalRootParamsEqual(const std::vector<LocalRootParam>& a, const std::vector<LocalRootParam>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].type != b[i].type || a[i].shader_register != b[i].shader_register ||
        a[i].register_space != b[i].register_space || a[i].num_32bit_values != b[i].num_32bit_values ||
        a[i].ranges.size() != b[i].ranges.size())
      return false;
    for (size_t r = 0; r < a[i].ranges.size(); ++r) {
      const LocalRootRange& ra = a[i].ranges[r];
      const LocalRootRange& rb = b[i].ranges[r];
      if (ra.type != rb.type || ra.num_descriptors != rb.num_descriptors || ra.base_register != rb.base_register ||
          ra.register_space != rb.register_space || ra.offset_in_table != rb.offset_in_table)
        return false;
    }
  }
  return true;
}

struct CachedExtraLocalRs {
  ID3D12Device5* device = nullptr;
  std::vector<LocalRootParam> er_params;  // keyed by value (no raw ID3D12RootSignature* pointer ABA)
  ID3D12RootSignature* extended_rs = nullptr;
  ExtraRecordLayout layout{};
};

struct ShaderIdKey {
  uint64_t w[4] = {};
  bool operator==(const ShaderIdKey& o) const = default;
};
struct ShaderIdKeyHash {
  size_t operator()(const ShaderIdKey& k) const noexcept {
    uint64_t h = k.w[0] * 0x9E3779B97F4A7C15ull;
    h ^= k.w[1] * 0xBF58476D1CE4E5B9ull;
    h ^= k.w[2] * 0x94D049BB133111EBull;
    h ^= k.w[3] * 0x517CC1B727220A95ull;
    return static_cast<size_t>(h ^ (h >> 33));
  }
};

struct CollectionHitGroup {
  std::wstring name;
  RtHitGroupKind kind = RtHitGroupKind::kOpaque;
};

constexpr size_t kMaxCachedPipelines = 128;

struct HitGroupSnapshot {
  struct Slot {
    ShaderIdKey key;
    RtHitGroupKind kind = RtHitGroupKind::kOpaque;
    bool occupied = false;
  };
  std::vector<Slot> slots;
  uint32_t mask = 0;
};

std::mutex g_mutex;
LocalRootQuery g_local_rs_query;
std::vector<PipelineEntry> g_pipelines;  // under g_mutex: newest last
std::vector<CachedExtraLocalRs> g_extra_local_rs;
std::unordered_map<ID3D12StateObject*, std::vector<CollectionHitGroup>> g_collection_hgs;
std::unordered_map<ShaderIdKey, RtHitGroupKind, ShaderIdKeyHash> g_hit_group_kinds;
std::atomic<const HitGroupSnapshot*> g_hg_snap{nullptr};
std::vector<HitGroupSnapshot*> g_owned_hg_snaps;  // freed in Shutdown() so lock-free readers never fault

void PublishHitGroupSnapshotLocked() {
  if (g_hit_group_kinds.empty()) {
    g_hg_snap.store(nullptr, std::memory_order_release);
    return;
  }
  size_t cap = 64;
  while (cap < g_hit_group_kinds.size() * 4u) cap <<= 1;
  auto* snap = new HitGroupSnapshot();
  snap->slots.resize(cap);
  snap->mask = static_cast<uint32_t>(cap - 1u);
  ShaderIdKeyHash hasher;
  for (const auto& [k, kind] : g_hit_group_kinds) {
    uint32_t idx = static_cast<uint32_t>(hasher(k)) & snap->mask;
    while (snap->slots[idx].occupied) idx = (idx + 1u) & snap->mask;
    snap->slots[idx] = {k, kind, true};
  }
  g_owned_hg_snaps.push_back(snap);
  g_hg_snap.store(snap, std::memory_order_release);
}
uint64_t g_total_extended = 0;
uint64_t g_total_extra_extended = 0;
std::string g_status = "no ray tracing pipeline seen";

bool BlobContainsAscii(const void* data, size_t size, const char* needle) {
  if (data == nullptr || size == 0 || needle == nullptr) return false;
  const std::string_view hay(static_cast<const char*>(data), size);
  return hay.find(needle) != std::string_view::npos;
}

RtHitGroupKind ClassifyAnyHitDesc(const wchar_t* hg_name, const wchar_t* ah_name, const void* dxil_bytes,
                                  size_t dxil_size) {
  if (hg_name == nullptr || ah_name == nullptr || ah_name[0] == L'\0') return RtHitGroupKind::kOpaque;
  if (std::wcsstr(hg_name, L"HitGroup_Ignore") != nullptr) return RtHitGroupKind::kIgnore;
  if (dxil_bytes != nullptr && dxil_size > 0) {
    if (!BlobContainsAscii(dxil_bytes, dxil_size, "l_geomAttrib_0")) {
      return BlobContainsAscii(dxil_bytes, dxil_size, "cbMtdParam") ? RtHitGroupKind::kAlphaConstOnly
                                                                    : RtHitGroupKind::kIgnore;
    }
    if (BlobContainsAscii(dxil_bytes, dxil_size, "l_geomAttrib_1")) return RtHitGroupKind::kFlverCloth;
    if (BlobContainsAscii(dxil_bytes, dxil_size, "l_texDiffuse")) return RtHitGroupKind::kSpeedTree;
    return RtHitGroupKind::kFlver;
  }
  if (std::wcsstr(hg_name, L"SpeedTree") != nullptr) return RtHitGroupKind::kSpeedTree;
  if (std::wcsstr(hg_name, L"_cloth") != nullptr) return RtHitGroupKind::kFlverCloth;
  if (std::wcsstr(hg_name, L"[cheap_A]") != nullptr || std::wcsstr(hg_name, L"[Mb2]") != nullptr)
    return RtHitGroupKind::kAlphaConstOnly;
  return RtHitGroupKind::kFlver;
}

std::vector<CollectionHitGroup> ExtractNonOpaqueHitGroups(const D3D12_STATE_OBJECT_DESC* desc) {
  std::vector<CollectionHitGroup> out;
  if (desc == nullptr || desc->pSubobjects == nullptr) return out;
  // Map exported shader names to their DXIL bytecode slice within this state object description.
  std::unordered_map<std::wstring, std::pair<const void*, size_t>> export_dxil;
  for (UINT i = 0; i < desc->NumSubobjects; ++i) {
    if (desc->pSubobjects[i].Type != D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY || desc->pSubobjects[i].pDesc == nullptr)
      continue;
    const auto& lib = *static_cast<const D3D12_DXIL_LIBRARY_DESC*>(desc->pSubobjects[i].pDesc);
    for (UINT e = 0; e < lib.NumExports; ++e) {
      if (lib.pExports[e].Name != nullptr) {
        export_dxil[lib.pExports[e].Name] = {lib.DXILLibrary.pShaderBytecode, lib.DXILLibrary.BytecodeLength};
      }
    }
  }
  for (UINT i = 0; i < desc->NumSubobjects; ++i) {
    if (desc->pSubobjects[i].Type != D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP || desc->pSubobjects[i].pDesc == nullptr)
      continue;
    const auto& hg = *static_cast<const D3D12_HIT_GROUP_DESC*>(desc->pSubobjects[i].pDesc);
    if (hg.HitGroupExport == nullptr || hg.AnyHitShaderImport == nullptr || hg.AnyHitShaderImport[0] == L'\0')
      continue;
    const void* dxil_ptr = nullptr;
    size_t dxil_sz = 0;
    auto it = export_dxil.find(hg.AnyHitShaderImport);
    if (it != export_dxil.end()) {
      dxil_ptr = it->second.first;
      dxil_sz = it->second.second;
    }
    const RtHitGroupKind kind = ClassifyAnyHitDesc(hg.HitGroupExport, hg.AnyHitShaderImport, dxil_ptr, dxil_sz);
    if (kind != RtHitGroupKind::kOpaque) {
      out.push_back({hg.HitGroupExport, kind});
    }
  }
  return out;
}

void Log(reshade::log::level level, const std::string& text) {
  reshade::log::message(level, ("[ERDLSS] " + text).c_str());
}

bool Exports(const D3D12_DXIL_LIBRARY_DESC& library, const wchar_t* name) {
  for (UINT i = 0; i < library.NumExports; ++i)
    if (library.pExports[i].Name != nullptr && std::wcscmp(library.pExports[i].Name, name) == 0) return true;
  return false;
}

bool Lists(const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION& association, const wchar_t* name) {
  for (UINT i = 0; i < association.NumExports; ++i)
    if (association.pExports[i] != nullptr && std::wcscmp(association.pExports[i], name) == 0) return true;
  return false;
}

bool MatchesSun(const PipelineEntry& entry, const void* current) {
  constexpr size_t idx = static_cast<size_t>(RtExport::kGameSun);
  return entry.valid[idx] && std::memcmp(current, entry.ids[idx].data(), kIdSize) == 0;
}


// Clones ER's raygen local root signature parameters (when ER provides a local RS) and appends:
//   - Root UAV (u0, space1): our pass's output RWByteAddressBuffer GPU VA
//   - Root SRV (t0, space1): optional custom TLAS GPU VA (Plan A)
//   - Root Constants (b0, space1): 4 x 32-bit pass parameters
bool GetOrCreateExtraLocalRs(ID3D12Device5* device, ID3D12RootSignature* er_local_rs, ID3D12RootSignature** out_rs,
                             ExtraRecordLayout* out_layout) {
  std::vector<LocalRootParam> cloned;
  LocalRootQuery query;
  {
    std::lock_guard lock(g_mutex);
    query = g_local_rs_query;
  }
  const bool have_er_params = query && er_local_rs != nullptr && query(er_local_rs, &cloned);
  // If ER provided a local RS but we could not clone its parameters, fail cleanly rather than creating a broken RS.
  if (er_local_rs != nullptr && !have_er_params) return false;

  {
    std::lock_guard lock(g_mutex);
    for (const CachedExtraLocalRs& c : g_extra_local_rs) {
      if (c.device == device && c.extended_rs != nullptr && LocalRootParamsEqual(c.er_params, cloned)) {
        *out_rs = c.extended_rs;
        *out_layout = c.layout;
        return true;
      }
    }
  }

  // Build D3D12 root parameter array and compute exact DXR shader-record offsets.
  std::vector<std::vector<D3D12_DESCRIPTOR_RANGE>> table_ranges;
  std::vector<D3D12_ROOT_PARAMETER> params;
  uint32_t offset = static_cast<uint32_t>(kIdSize);

  if (have_er_params) {
    table_ranges.reserve(cloned.size());
    params.reserve(cloned.size() + 3);
    for (const LocalRootParam& src : cloned) {
      D3D12_ROOT_PARAMETER p = {};
      p.ParameterType = src.type;
      p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      if (src.type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
        std::vector<D3D12_DESCRIPTOR_RANGE> ranges;
        ranges.reserve(src.ranges.size());
        for (const LocalRootRange& r : src.ranges) {
          D3D12_DESCRIPTOR_RANGE dr = {};
          dr.RangeType = r.type;
          dr.NumDescriptors = r.num_descriptors;
          dr.BaseShaderRegister = r.base_register;
          dr.RegisterSpace = r.register_space;
          dr.OffsetInDescriptorsFromTableStart = r.offset_in_table;
          ranges.push_back(dr);
        }
        table_ranges.push_back(std::move(ranges));
        p.DescriptorTable = {static_cast<UINT>(table_ranges.back().size()), table_ranges.back().data()};
        offset = AlignUp32(offset, 8u) + 8u;
      } else if (src.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
        p.Constants = {src.shader_register, src.register_space, src.num_32bit_values};
        offset = AlignUp32(offset, 4u) + src.num_32bit_values * 4u;
      } else {
        p.Descriptor = {src.shader_register, src.register_space};
        offset = AlignUp32(offset, 8u) + 8u;
      }
      params.push_back(p);
    }
  } else {
    params.reserve(3);
  }

  ExtraRecordLayout layout;
  layout.er_args_bytes = offset - static_cast<uint32_t>(kIdSize);

  // Append u0, space1 (Root UAV: 8-byte GPU VA), t0, space1 (Root SRV: 8-byte TLAS GPU VA),
  // and b0, space1 (4 x 32-bit root constants).
  layout.uav_offset = AlignUp32(offset, 8u);
  D3D12_ROOT_PARAMETER uav_param = {};
  uav_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  uav_param.Descriptor = {0, 1};
  uav_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params.push_back(uav_param);
  offset = layout.uav_offset + 8u;

  layout.tlas_offset = AlignUp32(offset, 8u);
  D3D12_ROOT_PARAMETER tlas_param = {};
  tlas_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  tlas_param.Descriptor = {0, 1};
  tlas_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params.push_back(tlas_param);
  offset = layout.tlas_offset + 8u;

  layout.const_offset = AlignUp32(offset, 4u);
  D3D12_ROOT_PARAMETER const_param = {};
  const_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  const_param.Constants = {0, 1, 4};
  const_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params.push_back(const_param);
  offset = layout.const_offset + 16u;

  layout.record_size = AlignUp32(offset, 32u);
  if (layout.record_size > 256u) return false;

  D3D12_ROOT_SIGNATURE_DESC rs_desc = {};
  rs_desc.NumParameters = static_cast<UINT>(params.size());
  rs_desc.pParameters = params.data();
  rs_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE;

  ID3D12RootSignature* created = CreateRootSignature(device, rs_desc);
  if (created == nullptr) return false;

  {
    std::lock_guard lock(g_mutex);
    g_extra_local_rs.push_back({device, std::move(cloned), created, layout});
  }
  char text[192];
  std::snprintf(text, sizeof(text),
                "Extra RT local root signature created (%zu cloned ER params, er_args=%u B, uav@%u, tlas@%u, const@%u, rec=%u B).",
                have_er_params ? cloned.size() : size_t{0}, layout.er_args_bytes, layout.uav_offset,
                layout.tlas_offset, layout.const_offset, layout.record_size);
  Log(reshade::log::level::info, text);
  *out_rs = created;
  *out_layout = layout;
  return true;
}

void SaveIdentifiers(ID3D12StateObject* pipeline, const D3D12_STATE_OBJECT_DESC* desc, bool has_extra,
                     const ExtraRecordLayout& extra_layout) {
  ID3D12StateObjectProperties* properties = nullptr;
  if (FAILED(pipeline->QueryInterface(IID_PPV_ARGS(&properties)))) return;

  PipelineEntry entry;
  entry.extra_layout = extra_layout;
  bool have_sun = true;
  bool extra_complete = has_extra;
  for (const ExportEntry& e : kExports) {
    const size_t idx = static_cast<size_t>(e.id);
    if (!has_extra && e.group == ExportGroup::kExtraLib) continue;
    const void* ptr = properties->GetShaderIdentifier(e.name);
    if (ptr != nullptr) {
      std::memcpy(entry.ids[idx].data(), ptr, kIdSize);
      entry.valid[idx] = true;
    } else if (e.id == RtExport::kGameSun) {
      have_sun = false;
    } else if (e.group == ExportGroup::kExtraLib) {
      extra_complete = false;
    }
  }

  // Resolve 32-byte shader identifiers for all non-opaque HitGroups linked into this RT pipeline.
  std::vector<CollectionHitGroup> candidates = ExtractNonOpaqueHitGroups(desc);
  {
    std::lock_guard lock(g_mutex);
    if (desc != nullptr && desc->pSubobjects != nullptr) {
      for (UINT i = 0; i < desc->NumSubobjects; ++i) {
        if (desc->pSubobjects[i].Type != D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION ||
            desc->pSubobjects[i].pDesc == nullptr)
          continue;
        const auto& ec = *static_cast<const D3D12_EXISTING_COLLECTION_DESC*>(desc->pSubobjects[i].pDesc);
        auto cit = g_collection_hgs.find(ec.pExistingCollection);
        if (cit != g_collection_hgs.end()) {
          candidates.insert(candidates.end(), cit->second.begin(), cit->second.end());
        }
      }
    }
  }
  std::vector<std::pair<ShaderIdKey, RtHitGroupKind>> resolved_hgs;
  resolved_hgs.reserve(candidates.size());
  for (const CollectionHitGroup& c : candidates) {
    const void* ptr = properties->GetShaderIdentifier(c.name.c_str());
    if (ptr != nullptr) {
      ShaderIdKey key;
      std::memcpy(key.w, ptr, kIdSize);
      resolved_hgs.emplace_back(key, c.kind);
    }
  }
  properties->Release();

  {
    std::lock_guard lock(g_mutex);
    bool changed = false;
    for (const auto& [k, kind] : resolved_hgs) {
      auto it = g_hit_group_kinds.find(k);
      if (it == g_hit_group_kinds.end() || it->second != kind) {
        g_hit_group_kinds[k] = kind;
        changed = true;
      }
    }
    if (changed) PublishHitGroupSnapshotLocked();
  }

  if (!have_sun) return;
  entry.has_extra = extra_complete;

  const size_t sun_idx = static_cast<size_t>(RtExport::kGameSun);
  std::lock_guard lock(g_mutex);
  for (auto it = g_pipelines.begin(); it != g_pipelines.end(); ++it) {
    if (std::memcmp(it->ids[sun_idx].data(), entry.ids[sun_idx].data(), kIdSize) == 0) {
      g_pipelines.erase(it);
      break;
    }
  }
  if (g_pipelines.size() >= kMaxCachedPipelines) g_pipelines.erase(g_pipelines.begin());
  g_pipelines.push_back(entry);
  ++g_total_extended;
  if (extra_complete) ++g_total_extra_extended;
  g_status = "Tracked " + std::to_string(g_total_extended) + " pipeline(s) (" +
             std::to_string(g_total_extra_extended) + " with extra passes, " + std::to_string(g_pipelines.size()) +
             " cached)";
}

HRESULT STDMETHODCALLTYPE HookedCreateStateObject(ID3D12Device5* self, const D3D12_STATE_OBJECT_DESC* desc,
                                                  REFIID riid, void** out) {
  const CreateStateObjectFn original = g_original.load();
  if (desc == nullptr || out == nullptr || riid != __uuidof(ID3D12StateObject)) return original(self, desc, riid, out);
  if (desc->Type == D3D12_STATE_OBJECT_TYPE_COLLECTION) {
    const HRESULT hr = original(self, desc, riid, out);
    if (SUCCEEDED(hr) && *out != nullptr) {
      std::vector<CollectionHitGroup> hgs = ExtractNonOpaqueHitGroups(desc);
      if (!hgs.empty()) {
        std::lock_guard lock(g_mutex);
        g_collection_hgs[static_cast<ID3D12StateObject*>(*out)] = std::move(hgs);
      }
    }
    return hr;
  }
  if (desc->Type != D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE) return original(self, desc, riid, out);

  // The game's pipeline: the library with GXRayGen_dirLightShadow and the local root signature associated with it.
  const D3D12_STATE_SUBOBJECT* const subobjects = desc->pSubobjects;
  const UINT count = desc->NumSubobjects;
  bool has_game_raygen = false;
  ptrdiff_t local_root_signature = -1;
  for (UINT i = 0; i < count; ++i) {
    if (subobjects[i].Type == D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY &&
        Exports(*static_cast<const D3D12_DXIL_LIBRARY_DESC*>(subobjects[i].pDesc), kGameSunExport))
      has_game_raygen = true;
    if (subobjects[i].Type == D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION) {
      const auto& association = *static_cast<const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION*>(subobjects[i].pDesc);
      const ptrdiff_t target = association.pSubobjectToAssociate - subobjects;
      if (target >= 0 && target < static_cast<ptrdiff_t>(count) &&
          subobjects[target].Type == D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE &&
          Lists(association, kGameSunExport))
        local_root_signature = target;
    }
  }
  if (!has_game_raygen || local_root_signature < 0) return original(self, desc, riid, out);

  // Build export lists directly from kExports[].
  std::vector<D3D12_EXPORT_DESC> extra_exports;
  std::vector<LPCWSTR> extra_names;
  for (const ExportEntry& e : kExports) {
    if (e.group == ExportGroup::kExtraLib) {
      extra_exports.push_back({e.name, nullptr, D3D12_EXPORT_FLAG_NONE});
      extra_names.push_back(e.name);
    }
  }

  // Extra passes (lib_6_5 RayQuery) require DXR 1.1 and an extended local root signature.
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5 = {};
  const bool dxr11 = SUCCEEDED(self->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5))) &&
                     opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
  ID3D12RootSignature* extra_rs = nullptr;
  ExtraRecordLayout extra_layout{};
  const auto* er_lrs_desc =
      static_cast<const D3D12_LOCAL_ROOT_SIGNATURE*>(subobjects[local_root_signature].pDesc);
  const bool want_extra = dxr11 && !extra_exports.empty() && er_lrs_desc != nullptr &&
                          GetOrCreateExtraLocalRs(self, er_lrs_desc->pLocalRootSignature, &extra_rs, &extra_layout);

  // Copy the description and append our libraries/associations without reallocating `extended` or `associations`.
  auto build_and_create = [&]() -> HRESULT {
    std::vector<D3D12_STATE_SUBOBJECT> extended(subobjects, subobjects + count);
    extended.reserve(count + 3);
    std::vector<D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION> associations;
    associations.reserve(count + 1);
    for (UINT i = 0; i < count; ++i) {
      if (extended[i].Type != D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION) continue;
      D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION association =
          *static_cast<const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION*>(extended[i].pDesc);
      const ptrdiff_t target = association.pSubobjectToAssociate - subobjects;
      if (target >= 0 && target < static_cast<ptrdiff_t>(count)) association.pSubobjectToAssociate = &extended[target];
      associations.push_back(association);
      extended[i].pDesc = &associations.back();
    }

    D3D12_DXIL_LIBRARY_DESC extra_lib = {};
    D3D12_LOCAL_ROOT_SIGNATURE extra_lrs_subobj = {extra_rs};
    {
      extra_lib = {{kRtExtraRays, sizeof(kRtExtraRays)}, static_cast<UINT>(extra_exports.size()), extra_exports.data()};
      extended.push_back({D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &extra_lib});
      const size_t lrs_idx = extended.size();
      extended.push_back({D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE, &extra_lrs_subobj});
      associations.push_back({&extended[lrs_idx], static_cast<UINT>(extra_names.size()), extra_names.data()});
      extended.push_back({D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION, &associations.back()});
    }

    const D3D12_STATE_OBJECT_DESC extended_desc = {desc->Type, static_cast<UINT>(extended.size()), extended.data()};
    return original(self, &extended_desc, riid, out);
  };

  bool used_extra = want_extra;
  HRESULT hr = used_extra ? build_and_create() : original(self, desc, riid, out);
  if (FAILED(hr) && used_extra) {
    Log(reshade::log::level::warning, "Scene debug shaders unavailable. Using the native pipeline.");
    used_extra = false;
    hr = original(self, desc, riid, out);
  }
  if (FAILED(hr) || !*out) return hr;
  SaveIdentifiers(static_cast<ID3D12StateObject*>(*out), desc, used_extra, extra_layout);
  Log(reshade::log::level::info, "Ray tracing pipeline: " + Status() + ".");
  return hr;
}

}  // namespace

bool InstallHook(ID3D12Device* device, LocalRootQuery local_rs_query) {
  {
    std::lock_guard lock(g_mutex);
    g_local_rs_query = std::move(local_rs_query);
  }
  ID3D12Device5* device5 = nullptr;
  if (device == nullptr || FAILED(device->QueryInterface(IID_PPV_ARGS(&device5)))) return false;
  void** const vtable = *reinterpret_cast<void***>(device5);
  device5->Release();
  void** const slot = &vtable[kCreateStateObjectSlot];
  if (*slot == reinterpret_cast<void*>(&HookedCreateStateObject)) return true;
  DWORD protect = 0;
  if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protect)) return false;
  g_original = reinterpret_cast<CreateStateObjectFn>(*slot);
  *slot = reinterpret_cast<void*>(&HookedCreateStateObject);
  VirtualProtect(slot, sizeof(void*), protect, &protect);
  g_slot = slot;
  return true;
}

void Shutdown() {
  DeferredReleaseList to_release;
  std::lock_guard lock(g_mutex);
  for (CachedExtraLocalRs& c : g_extra_local_rs) to_release.Take(c.extended_rs);
  g_extra_local_rs.clear();
  g_pipelines.clear();
  g_collection_hgs.clear();
  g_hit_group_kinds.clear();
  g_hg_snap.store(nullptr, std::memory_order_release);
  for (HitGroupSnapshot* s : g_owned_hg_snaps) delete s;
  g_owned_hg_snaps.clear();
  g_local_rs_query = {};
}

void RemoveHook() {
  if (g_slot == nullptr || *g_slot != reinterpret_cast<void*>(&HookedCreateStateObject)) return;
  DWORD protect = 0;
  if (!VirtualProtect(g_slot, sizeof(void*), PAGE_READWRITE, &protect)) return;
  *g_slot = reinterpret_cast<void*>(g_original.load());
  VirtualProtect(g_slot, sizeof(void*), protect, &protect);
  g_slot = nullptr;
}

bool ResolveExtraPass(const void* current_sun_id, RtExport wanted, void* out_id, ExtraRecordLayout* out_layout) {
  if (current_sun_id == nullptr || out_id == nullptr || out_layout == nullptr) return false;
  const size_t want_idx = static_cast<size_t>(wanted);
  if (want_idx >= kExportCount || kExports[want_idx].group != ExportGroup::kExtraLib) return false;
  std::lock_guard lock(g_mutex);
  for (auto it = g_pipelines.rbegin(); it != g_pipelines.rend(); ++it) {
    if (!MatchesSun(*it, current_sun_id)) continue;
    if (!it->has_extra || !it->valid[want_idx]) return false;
    std::memcpy(out_id, it->ids[want_idx].data(), kIdSize);
    *out_layout = it->extra_layout;
    return true;
  }
  return false;
}

bool IsGameAo(const void* id) {
  if (id == nullptr) return false;
  const size_t ao_idx = static_cast<size_t>(RtExport::kGameAo);
  std::lock_guard lock(g_mutex);
  for (auto it = g_pipelines.rbegin(); it != g_pipelines.rend(); ++it)
    if (it->valid[ao_idx] && std::memcmp(id, it->ids[ao_idx].data(), kIdSize) == 0) return true;
  return false;
}

bool IsGameSun(const void* id) {
  if (id == nullptr) return false;
  std::lock_guard lock(g_mutex);
  for (auto it = g_pipelines.rbegin(); it != g_pipelines.rend(); ++it)
    if (MatchesSun(*it, id)) return true;
  return false;
}

RtHitGroupKind ClassifyHitGroup(const void* id) {
  if (id == nullptr) return RtHitGroupKind::kOpaque;
  const HitGroupSnapshot* const snap = g_hg_snap.load(std::memory_order_acquire);
  if (snap == nullptr || snap->slots.empty()) return RtHitGroupKind::kOpaque;
  ShaderIdKey key;
  std::memcpy(key.w, id, kIdSize);
  ShaderIdKeyHash hasher;
  uint32_t idx = static_cast<uint32_t>(hasher(key)) & snap->mask;
  for (;;) {
    const auto& slot = snap->slots[idx];
    if (!slot.occupied) return RtHitGroupKind::kOpaque;
    if (slot.key == key) return slot.kind;
    idx = (idx + 1u) & snap->mask;
  }
}

std::string Status() {
  std::lock_guard lock(g_mutex);
  return g_status;
}

}  // namespace erdlss::rt_pipeline
