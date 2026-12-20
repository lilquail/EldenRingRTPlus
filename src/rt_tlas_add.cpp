// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_tlas_add.hpp"

#include <MinHook.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "cpu_prof.hpp"
#include "d3d12_util.hpp"
#include "pe_pattern.hpp"

namespace erdlss {

namespace {

static_assert(sizeof(RtTlasAdd::Allocation) == 12);
using AllocateTlasFn = uint8_t(__fastcall*)(void*, const RtTlasAdd::Allocation*);
AllocateTlasFn original_allocate = nullptr;
void* allocation_target = nullptr;
std::atomic<uint32_t> reserved_instances{0};

uint8_t __fastcall AllocateTlas(void* self, const RtTlasAdd::Allocation* request) {
  // Change the reservation before ER queries DXR. ER still creates the result, scratch and SRV,
  // and supplies the actual live instance count independently at build time.
  auto allocation = *request;
  allocation.capacity = (std::max)(allocation.capacity, RtHitScene::kMaxGpuInsts);
  allocation.limit = (std::max)(allocation.limit, allocation.capacity);
  const uint8_t result = original_allocate(self, &allocation);
  reserved_instances.store(result ? allocation.capacity : 0u, std::memory_order_relaxed);
  return result;
}

}  // namespace

uintptr_t RtTlasAdd::FindAllocationTarget(const uint8_t* module) {
  // Match ER's TLAS allocator through the copy of the three settings to self+0x40
  // and the top-level prebuild query (type 1). Ignore only RIP-relative displacements.
  static constexpr uint8_t pattern[] = {
      0x40, 0x55, 0x53, 0x57, 0x48, 0x8D, 0x6C, 0x24, 0xB9, 0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00,
      0x48, 0x8B, 0x05, 0x00, 0x00, 0x00, 0x00, 0x48, 0x33, 0xC4, 0x48, 0x89, 0x45, 0x37, 0x48, 0x8B,
      0xDA, 0x48, 0x8B, 0xF9, 0xE8, 0x00, 0x00, 0x00, 0x00, 0xF2, 0x0F, 0x10, 0x03, 0x48, 0x8D, 0x55,
      0x87, 0xF2, 0x0F, 0x11, 0x47, 0x40, 0x48, 0x8D, 0x4F, 0x10, 0x8B, 0x43, 0x08, 0x89, 0x47, 0x48,
      0x33, 0xC0, 0x48, 0x89, 0x45, 0x87, 0x48, 0x89, 0x45, 0x8F, 0x48, 0x89, 0x45, 0x97, 0x8B, 0x05,
      0x00, 0x00, 0x00, 0x00, 0x89, 0x45, 0x8B, 0x8B, 0x03, 0x89, 0x45, 0x8F, 0xC7, 0x45, 0x87, 0x01,
      0x00, 0x00, 0x00, 0xE8};
  static constexpr auto wildcard = [] {
    std::array<bool, sizeof(pattern)> mask{};
    for (size_t offset : {19u, 37u, 80u}) std::fill_n(mask.begin() + offset, 4, true);
    return mask;
  }();
  return FindUniqueExecPattern(module, pattern, wildcard.data(), sizeof(pattern));
}

bool RtTlasAdd::InstallAllocationHook(uintptr_t target) {
  if (!target || allocation_target) return false;
  const auto init = MH_Initialize();
  if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) return false;
  auto* address = reinterpret_cast<void*>(target);
  void* original = nullptr;
  if (MH_CreateHook(address, reinterpret_cast<void*>(&AllocateTlas), &original) != MH_OK) return false;
  original_allocate = reinterpret_cast<AllocateTlasFn>(original);
  if (MH_EnableHook(address) != MH_OK) {
    MH_RemoveHook(address);
    original_allocate = nullptr;
    return false;
  }
  allocation_target = address;
  return true;
}

void RtTlasAdd::RemoveAllocationHook() {
  if (!allocation_target) return;
  MH_DisableHook(allocation_target);
  MH_RemoveHook(allocation_target);
  allocation_target = nullptr;
  original_allocate = nullptr;
  reserved_instances.store(0, std::memory_order_relaxed);
}

uint32_t RtTlasAdd::ReservedInstances() {
  return reserved_instances.load(std::memory_order_relaxed);
}

void RtTlasAdd::Shutdown() {
  DeferredReleaseList releases;
  std::lock_guard lock(mutex_);
  for (RingSlot& s : slots_) {
    if (s.inst_upload != nullptr) {
      s.inst_upload->Unmap(0, nullptr);
      releases.Take(s.inst_upload);
      s.inst_mapped = nullptr;
      s.inst_bytes = 0;
    }
  }
  releases.Take(fixed_tlas_);
  fixed_tlas_bytes_ = 0;
  releases.Take(fixed_scratch_);
  fixed_scratch_bytes_ = 0;
  last_prepared_frame_.store(0, std::memory_order_release);
  retired_.DrainInto(&releases.items);
  {
    std::unique_lock block(blas_track_mutex_);
    static_native_blas_.clear();
    sticky_native_.clear();
    sticky_epoch_ = 0;
  }
  last_sticky_count.store(0u, std::memory_order_relaxed);
  last_er_count.store(0u, std::memory_order_relaxed);
  last_added_count.store(0u, std::memory_order_relaxed);
  last_omitted_count.store(0u, std::memory_order_relaxed);
  builds.store(0, std::memory_order_relaxed);
  fails.store(0, std::memory_order_relaxed);
}

void RtTlasAdd::ReplaceNativeLocked(uint64_t va, bool is_static) {
  if (is_static) static_native_blas_.insert(va);
  else static_native_blas_.erase(va);
  auto it = sticky_native_.lower_bound({va, INT32_MIN, INT32_MIN, INT32_MIN});
  while (it != sticky_native_.end() && it->first.blas_va == va) it = sticky_native_.erase(it);
}

void RtTlasAdd::OnNativeBlasBuilt(uint64_t va, bool is_static) {
  if (!va) return;
  if (!is_static) {
    std::shared_lock lock(blas_track_mutex_);
    if (!static_native_blas_.contains(va)) return;  // common animated refit
  }
  std::unique_lock lock(blas_track_mutex_);
  ReplaceNativeLocked(va, is_static);
}

void RtTlasAdd::OnNativeBlasCopied(uint64_t src, uint64_t dst) {
  if (!src || !dst || src == dst) return;
  std::unique_lock lock(blas_track_mutex_);
  ReplaceNativeLocked(dst, static_native_blas_.contains(src));
}

void RtTlasAdd::OnBufferDestroyed(uint64_t start, uint64_t end) {
  if (start >= end) return;
  {
    std::shared_lock lock(blas_track_mutex_);
    auto it = static_native_blas_.lower_bound(start);
    if (it == static_native_blas_.end() || *it >= end) return;
  }
  std::unique_lock lock(blas_track_mutex_);
  static_native_blas_.erase(static_native_blas_.lower_bound(start), static_native_blas_.lower_bound(end));
  sticky_native_.erase(sticky_native_.lower_bound({start, INT32_MIN, INT32_MIN, INT32_MIN}),
                       sticky_native_.lower_bound({end, INT32_MIN, INT32_MIN, INT32_MIN}));
}

bool RtTlasAdd::EnsureInstUploadLocked(ID3D12Device5* dev5, RingSlot& slot, uint32_t total_count, uint64_t frame) {
  const uint64_t need_inst = static_cast<uint64_t>(total_count) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
  if (slot.inst_upload != nullptr && slot.inst_bytes >= need_inst) return true;
  if (slot.inst_upload != nullptr) {
    slot.inst_upload->Unmap(0, nullptr);
    retired_.Push(frame, slot.inst_upload);
    slot.inst_upload = nullptr;
    slot.inst_mapped = nullptr;
    slot.inst_bytes = 0;
  }
  const uint64_t alloc_inst = AlignUp64((std::max)(need_inst + need_inst / 4ull, uint64_t{65536}), 65536ull);
  ID3D12Resource* buf = CreateBuffer(dev5, alloc_inst, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  if (buf == nullptr) {
    return false;
  }
  void* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  if (FAILED(buf->Map(0, &none, &mapped)) || mapped == nullptr) {
    retired_.Push(frame, buf);
    return false;
  }
  slot.inst_upload = buf;
  slot.inst_mapped = static_cast<uint8_t*>(mapped);
  slot.inst_bytes = alloc_inst;
  return true;
}

bool RtTlasAdd::EnsureTlasBuffersLocked(ID3D12Device5* dev5, uint64_t need_tlas, uint64_t need_scratch,
                                        uint64_t frame) {
  auto ensure = [&](ID3D12Resource*& buffer, uint64_t& capacity, uint64_t required, uint64_t minimum,
                    D3D12_RESOURCE_STATES state, const wchar_t* name) {
    if (required <= capacity) return true;
    const auto size = AlignUp64K((std::max)(required * 2, minimum));
    auto* next = CreateBuffer(dev5, size, D3D12_HEAP_TYPE_DEFAULT, state,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, name);
    if (!next) return false;
    retired_.Push(frame, std::exchange(buffer, next));
    capacity = size;
    return true;
  };
  return ensure(fixed_tlas_, fixed_tlas_bytes_, need_tlas, 2ull << 20,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, L"EldenRingDLSS standalone TLAS") &&
         ensure(fixed_scratch_, fixed_scratch_bytes_, need_scratch, 4ull << 20,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, L"EldenRingDLSS TLAS scratch");
}

bool RtTlasAdd::PrepareFromInstances(ID3D12Device* native_dev, const D3D12_RAYTRACING_INSTANCE_DESC* er_instances,
                                     uint32_t er_count, uint64_t frame, const float camera[3], bool camera_valid,
                                     PreparedTlasBuild* out, RtPropBlas* prop_blas, RtHitScene* hit_scene,
                                     RtTlasTarget target) {
  const bool want_hit_scene = hit_scene != nullptr && hit_scene->ready();
  if ((!target.va && prop_blas == nullptr && !want_hit_scene) || native_dev == nullptr ||
      (er_count > 0 && er_instances == nullptr) || er_count > 65535u || out == nullptr) {
    return false;
  }
  last_prepared_frame_.store(frame + 1, std::memory_order_release);

  ID3D12Device5* dev5 = nullptr;
  if (FAILED(native_dev->QueryInterface(IID_PPV_ARGS(&dev5))) || dev5 == nullptr) {
    ++fails;
    return false;
  }

  DeferredReleaseList releases;
  releases.items.push_back(dev5);
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> extra_insts;
  RtPropBlas::WorldFrame world;
  PreTlasPropOps prop_ops;
  std::vector<RtMaterialBinding> prop_materials;

  if (prop_blas != nullptr) {
    ScopedCpuProf cpu_prof(CpuBucket::kPropBlasSync);
    world = prop_blas->PrepareForTlas(dev5, er_instances, er_count, frame, camera, camera_valid,
                                      &prop_ops, &extra_insts, want_hit_scene ? &prop_materials : nullptr);
  }

  // Once prop_blas has queued BLAS builds/compactions into `prop_ops`, its cache holds those new VAs; if any later
  // TLAS-expansion step fails, still hand `prop_ops` back so the GPU executes them (preventing uninitialized BLAS VAs).
  auto bail_preserving_prop_ops = [&](bool count_fail) -> bool {
    if (count_fail) ++fails;
    if (want_hit_scene && er_count) hit_scene->BuildFrameGeometryTable(frame, er_instances, er_count, prop_blas);
    if (!prop_ops.empty()) {
      *out = {};
      out->has_tlas_change = false;
      out->pre_tlas_prop_ops = std::move(prop_ops);
      return true;
    }
    return false;
  };

  // Keep recently-seen nearby static (non-updatable) native ER BLAS instances sticky when ER's indoor
  // portal/occlusion culler drops a wall behind the camera (e.g. Volcano Manor adjacent-room light leaks).
  std::vector<RtHitScene::RetainedShadow> retained;
  {
    std::unique_lock block(blas_track_mutex_);
    if (!er_count || (prop_blas && sticky_epoch_ != world.epoch)) {
      sticky_native_.clear();
      sticky_epoch_ = world.epoch;
    }
    if (prop_blas && er_count) {
      const auto& eye = world.stable_camera;
      auto make_key = [](const D3D12_RAYTRACING_INSTANCE_DESC& inst) -> StickyNativeKey {
        return {inst.AccelerationStructure, static_cast<int32_t>(std::lround(inst.Transform[0][3] * 10.0f)),
                static_cast<int32_t>(std::lround(inst.Transform[1][3] * 10.0f)),
                static_cast<int32_t>(std::lround(inst.Transform[2][3] * 10.0f))};
      };

      constexpr float kStickyRecordDist2 = 60.0f * 60.0f;
      constexpr float kStickyKeepDist2 = 70.0f * 70.0f;

      for (uint32_t i = 0; i < er_count; ++i) {
        auto inst = er_instances[i];
        const uint8_t mask = inst.InstanceMask & 0x03u;
        if (inst.AccelerationStructure == 0 || mask == 0) continue;
        if (static_native_blas_.find(inst.AccelerationStructure) == static_native_blas_.end()) continue;
        // Cache both the key and the placement in stable coordinates. Only the emitted
        // copy needs to follow ER's current floating origin.
        for (int axis = 0; axis < 3; ++axis) inst.Transform[axis][3] -= world.origin[axis];
        const StickyNativeKey key = make_key(inst);
        // The live hit table is decoded after this build. Check materials when a placement first
        // goes missing, so even a panel visible for just one frame can supply its shadow records.
        if (camera_valid) {
          const float dx = inst.Transform[0][3] - eye[0];
          const float dy = inst.Transform[1][3] - eye[1];
          const float dz = inst.Transform[2][3] - eye[2];
          if (dx * dx + dy * dy + dz * dz > kStickyRecordDist2) {
            // Live placements in the hysteresis band suppress duplicates without refreshing the TTL.
            if (auto it = sticky_native_.find(key); it != sticky_native_.end()) it->second.present = true;
            continue;
          }
        }
        auto& ent = sticky_native_[key];
        ent.present = true;
        ent.desc = inst;
        ent.desc.InstanceID = 0;
        // Preserve ER's exact AO/sun mask bits (never promote AO-only 0x01 geometry to cast sun shadows!).
        ent.desc.InstanceMask = mask;
        ent.last_seen_frame = frame;
        ent.live_index = i;
        ent.shadow.reset();
      }

      struct StickyCand {
        const StickyNativeEntry* entry = nullptr;
        float dist2 = 0.0f;
      };
      std::vector<StickyCand> missing;
      missing.reserve(sticky_native_.size());
      std::erase_if(sticky_native_, [&](auto& pair) {
        auto& ent = pair.second;
        if (frame > ent.last_seen_frame + kStickyTtlFrames) return true;
        const float dx = ent.desc.Transform[0][3] - eye[0];
        const float dy = ent.desc.Transform[1][3] - eye[1];
        const float dz = ent.desc.Transform[2][3] - eye[2];
        const float d2 = camera_valid ? dx * dx + dy * dy + dz * dz : 0.0f;
        if (d2 > kStickyKeepDist2) return true;
        if (std::exchange(ent.present, false)) return false;

        // A missing object in clear view may have been destroyed. Walls behind the camera last longer.
        if (frame > ent.last_seen_frame + kStickyInFrontExpireFrames && d2 > 0.25f && d2 < 25.0f * 25.0f) {
          const float cosine = d2 < 6.0f * 6.0f ? 0.55f : 0.80f;
          if (world.view.has_vp ? world.view.NearCenter(dx, dy, dz)
                                : world.view.Facing(dx, dy, dz, d2, cosine * cosine)) return true;
        }
        if (!(ent.desc.Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE)) {
          if (!want_hit_scene) return true;
          const auto va = ent.desc.AccelerationStructure;
          if (!ent.shadow && !(ent.desc.Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE) &&
              hit_scene->IsKnownOpaqueBlas(va)) {
            ent.desc.Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
          } else {
            if (!ent.shadow) ent.shadow = hit_scene->CaptureShadow(ent.last_seen_frame, ent.live_index, va);
            if (!ent.shadow || !hit_scene->ShadowResourcesLive(*ent.shadow)) return true;
          }
        }
        missing.push_back({&ent, d2});
        return false;
      });
      if (missing.size() > kMaxStickyNative) {
        std::nth_element(missing.begin(), missing.begin() + kMaxStickyNative, missing.end(),
                         [](const StickyCand& a, const StickyCand& b) { return a.dist2 < b.dist2; });
        missing.resize(kMaxStickyNative);
      }
      retained.reserve(missing.size());
      for (const StickyCand& c : missing) {
        extra_insts.push_back(c.entry->desc);
        for (int axis = 0; axis < 3; ++axis) extra_insts.back().Transform[axis][3] += world.origin[axis];
        extra_insts.back().InstanceContributionToHitGroupIndex = 0;
        retained.push_back(c.entry->shadow);
      }
    }
  }
  // ER owns the result allocation. Fit only the optional tail to its capacity, never truncate ER.
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
  inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
  auto measure = [&](uint32_t added) {
    inputs.NumDescs = er_count + added;
    pre = {};
    if (inputs.NumDescs) dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &pre);
    return pre.ResultDataMaxSizeInBytes && pre.ScratchDataSizeInBytes &&
           (!target.va || (!target.bytes && !added) || pre.ResultDataMaxSizeInBytes <= target.bytes);
  };
  const uint32_t requested = static_cast<uint32_t>(extra_insts.size());
  // Driver alignment can leave spare bytes beyond the last addressable material record.
  const uint32_t slots = er_count < RtHitScene::kMaxGpuInsts ? RtHitScene::kMaxGpuInsts - er_count : 0;
  uint32_t added_count = (std::min)(requested, slots);
  bool fits = measure(added_count);
  if (target.va && added_count && !fits) {
    uint32_t lo = 0, hi = target.bytes ? added_count : 0;
    while (lo + 1 < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (measure(mid)) lo = mid;
      else hi = mid;
    }
    added_count = lo;
    fits = measure(added_count);
  }
  if (added_count < requested) {
    const size_t props = requested - retained.size();
    retained.resize(added_count > props ? added_count - props : 0);
    if (prop_materials.size() > added_count) prop_materials.resize(added_count);
    extra_insts.resize(added_count);
  }
  last_er_count.store(er_count, std::memory_order_relaxed);
  last_added_count.store(added_count, std::memory_order_relaxed);
  last_sticky_count.store(static_cast<uint32_t>(retained.size()), std::memory_order_relaxed);
  last_omitted_count.store(requested - added_count, std::memory_order_relaxed);

  const uint32_t total_count = er_count + added_count;
  if (!total_count || (!target.va && !added_count)) {
    return bail_preserving_prop_ops(false);
  }
  if (!fits) return bail_preserving_prop_ops(true);
  const uint64_t req_result = AlignUp64(pre.ResultDataMaxSizeInBytes, 256ull);
  const uint64_t req_scratch = AlignUp64(pre.ScratchDataSizeInBytes, 256ull);

  // The game indexes its shader table by instance contribution + geometry index. Preserve
  // the complete ER prefix. Only our inline rays can visit additions without game records.
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> combined_insts(total_count);
  if (er_count) {
    std::copy_n(er_instances, er_count, combined_insts.begin());
    if (want_hit_scene) hit_scene->StampKnownOpaqueFlags(combined_insts.data(), er_count);
  }
  for (auto& inst : extra_insts) inst.InstanceMask = (inst.InstanceMask & 3u) << 6;
  std::copy(extra_insts.begin(), extra_insts.end(), combined_insts.begin() + er_count);

  std::unique_lock lock(mutex_);
  retired_.CollectInto(frame, kRetireFrames, &releases.items);
  RingSlot& slot = slots_[next_slot_++ % kRingSlots];
  if (!EnsureInstUploadLocked(dev5, slot, total_count, frame) ||
      !EnsureTlasBuffersLocked(dev5, target.va ? 0 : req_result, req_scratch, frame)) {
    lock.unlock();
    return bail_preserving_prop_ops(true);
  }
  std::memcpy(slot.inst_mapped, combined_insts.data(),
              static_cast<size_t>(total_count) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));

  *out = {};
  out->has_tlas_change = true;
  out->total_count = total_count;
  out->pre_tlas_prop_ops = std::move(prop_ops);
  out->tlas_desc.DestAccelerationStructureData = target.va ? target.va : fixed_tlas_->GetGPUVirtualAddress();
  out->tlas_desc.ScratchAccelerationStructureData = fixed_scratch_->GetGPUVirtualAddress();
  out->tlas_desc.SourceAccelerationStructureData = 0;
  out->tlas_desc.Inputs = inputs;
  out->tlas_desc.Inputs.InstanceDescs = slot.inst_upload->GetGPUVirtualAddress();
  out->tlas_res = target.va ? nullptr : fixed_tlas_;

  last_req_result_bytes.store(req_result, std::memory_order_relaxed);
  last_alloc_result_bytes.store(target.va ? target.bytes : fixed_tlas_bytes_, std::memory_order_relaxed);
  last_req_scratch_bytes.store(req_scratch, std::memory_order_relaxed);
  last_alloc_scratch_bytes.store(fixed_scratch_bytes_, std::memory_order_relaxed);
  ++builds;
  lock.unlock();
  if (want_hit_scene)
    hit_scene->BuildFrameGeometryTable(frame, combined_insts.data(), total_count, prop_blas, retained, prop_materials);
  return true;
}

std::string RtTlasAdd::Status() const {
  char buf[384];
  const uint32_t added = last_added_count.load(std::memory_order_relaxed);
  if (builds.load(std::memory_order_relaxed) > 0) {
    std::snprintf(buf, sizeof(buf),
                  "TLAS: %u + %u inst, res %.1f/%.1f KB, scr %.1f/%.1f KB (builds %llu, fails %llu)",
                  last_er_count.load(), added, static_cast<double>(last_req_result_bytes.load()) / 1024.0,
                  static_cast<double>(last_alloc_result_bytes.load()) / 1024.0,
                  static_cast<double>(last_req_scratch_bytes.load()) / 1024.0,
                  static_cast<double>(last_alloc_scratch_bytes.load()) / 1024.0,
                  static_cast<unsigned long long>(builds.load()), static_cast<unsigned long long>(fails.load()));
  } else {
    std::snprintf(buf, sizeof(buf), "off (builds %llu, fails %llu)",
                  static_cast<unsigned long long>(builds.load()), static_cast<unsigned long long>(fails.load()));
  }
  return buf;
}

}  // namespace erdlss
