// Assemble the shared instance list for ER's TLAS and the add-on's material table.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <map>
#include <utility>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_hit_scene.hpp"
#include "rt_prop_blas.hpp"

namespace erdlss {

struct RtTlasTarget {
  D3D12_GPU_VIRTUAL_ADDRESS va = 0;  // zero for standalone builds
  uint64_t bytes = 0;               // unknown capacity permits only ER's original count
};

struct PreparedTlasBuild {
  bool has_tlas_change = false;  // true when our unified extended TLAS should be built
  uint32_t total_count = 0;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlas_desc = {};
  ID3D12Resource* tlas_res = nullptr;
  PreTlasPropOps pre_tlas_prop_ops;
};

class RtTlasAdd {
 public:
  // ER uses the same allocation routine to create and grow its world TLAS.
  struct Allocation {
    uint32_t capacity;
    float growth;
    uint32_t limit;
  };
  static uintptr_t FindAllocationTarget(const uint8_t* module);
  static bool InstallAllocationHook(uintptr_t target);
  static void RemoveAllocationHook();
  static uint32_t ReservedInstances();

  void Shutdown();

  // Rebuild at ER's destination with the original instance array as an unchanged prefix.
  bool PrepareFromInstances(ID3D12Device* native_dev, const D3D12_RAYTRACING_INSTANCE_DESC* er_instances,
                            uint32_t er_count, uint64_t frame, const float camera[3], bool camera_valid,
                            PreparedTlasBuild* out, RtPropBlas* prop_blas = nullptr, RtHitScene* hit_scene = nullptr,
                            RtTlasTarget target = {});

  // Tracks static (non-updatable) native ER BLASes so indoor portal/frustum culling behind the camera
  // (e.g. Volcano Manor walls separating adjacent rooms) never creates RT shadow/reflection holes when turning around.
  void OnNativeBlasBuilt(uint64_t blas_va, bool is_static);
  void OnNativeBlasCopied(uint64_t src_va, uint64_t dst_va);
  void OnBufferDestroyed(uint64_t va_start, uint64_t va_end);

  // Returns true if PrepareFromInstances already ran on `frame`.
  bool WasPreparedOnFrame(uint64_t frame) const {
    return last_prepared_frame_.load(std::memory_order_acquire) == frame + 1;
  }

  std::string Status() const;

  std::atomic<uint64_t> builds{0};
  std::atomic<uint64_t> fails{0};
  std::atomic<uint64_t> last_req_result_bytes{0};
  std::atomic<uint64_t> last_alloc_result_bytes{0};
  std::atomic<uint64_t> last_req_scratch_bytes{0};
  std::atomic<uint64_t> last_alloc_scratch_bytes{0};
  std::atomic<uint32_t> last_er_count{0};
  std::atomic<uint32_t> last_added_count{0};
  std::atomic<uint32_t> last_sticky_count{0};
  std::atomic<uint32_t> last_omitted_count{0};
  std::atomic<uint64_t> last_prepared_frame_{0};

 private:
  static constexpr uint32_t kRingSlots = 8;
  static constexpr uint64_t kRetireFrames = 8;
  static constexpr uint32_t kMaxStickyNative = 384;
  static constexpr uint64_t kStickyTtlFrames = 1800;         // ~30 s at 60 fps for off-screen / behind-camera walls
  static constexpr uint64_t kStickyInFrontExpireFrames = 10; // ~0.17 s on-screen expiry for smashed/opened destructibles

  struct StickyNativeKey {
    uint64_t blas_va = 0;
    int32_t qx = 0, qy = 0, qz = 0;
    auto operator<=>(const StickyNativeKey&) const = default;
  };
  struct StickyNativeEntry {
    D3D12_RAYTRACING_INSTANCE_DESC desc = {};
    uint64_t last_seen_frame = 0;
    uint32_t live_index = 0;
    bool present = false;
    RtHitScene::RetainedShadow shadow;
  };

  struct RingSlot {
    ID3D12Resource* inst_upload = nullptr;
    uint8_t* inst_mapped = nullptr;
    uint64_t inst_bytes = 0;
  };

  bool EnsureInstUploadLocked(ID3D12Device5* dev5, RingSlot& slot, uint32_t total_count, uint64_t frame);
  bool EnsureTlasBuffersLocked(ID3D12Device5* dev5, uint64_t need_tlas, uint64_t need_scratch, uint64_t frame);

  mutable std::mutex mutex_;
  mutable std::shared_mutex blas_track_mutex_;
  RingSlot slots_[kRingSlots]{};
  uint32_t next_slot_ = 0;
  // ER owns the normal destination. Only frames without an ER build use fixed_tlas_.
  ID3D12Resource* fixed_tlas_ = nullptr;
  uint64_t fixed_tlas_bytes_ = 0;
  ID3D12Resource* fixed_scratch_ = nullptr;
  uint64_t fixed_scratch_bytes_ = 0;
  DeferredRetireQueue retired_;
  std::set<uint64_t> static_native_blas_;  // ordered by VA for O(log N) OnBufferDestroyed range checks
  // Ordering by BLAS address first makes overwrites and range destruction local erases.
  std::map<StickyNativeKey, StickyNativeEntry> sticky_native_;
  uint64_t sticky_epoch_ = 0;
  void ReplaceNativeLocked(uint64_t va, bool is_static);
};

}  // namespace erdlss
