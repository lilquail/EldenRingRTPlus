// Shipping: On-demand GPU BLAS cache for rigid static props missing from Elden Ring's TLAS (Stakes of Marika,
// candles, wooden stakes, barrels, fences, clutter, and distant landmarks/ruins).
//
// Features:
//  - Captures eligible G-buffer rigid static prop draws (R32G32B32_FLOAT POSITION + R16/R32_UINT IB + b4/b5-verified
//    world 3x4 matrix), requires stationary confirmation across >=2 frames (rejecting moving particles/leaves), and
//    deduplicates against ER's live TLAS origins (< 0.25 m).
//  - Frame-exact floating-origin sync: tracks unique static BLAS origins inside ER's live TLAS to detect ER's
//    16 m / 32 m open-world origin snaps on the exact frame they occur, shifting retained off-screen placements in
//    lockstep (compensating 1-frame TAA camera lag) while clearing immediately on loading gaps or unexplained jumps.
//  - Frustum-aware off-screen retention + merged distant chunk BLASes: keeps all missing props within 60 m as
//    per-prop instances, and merges confirmed distant static placements (>= 110 m from camera, >= 36 indices) in each
//    256 m x 256 m snap-invariant world cell into compacted multi-geometry chunk BLASes (via DXR Transform3x4) so
//    thousands of distant placements collapse into dozens of full-360 TLAS instances.
//  - Zero-stall async BLAS compaction: emits postbuild COMPACTED_SIZE on build, reads it back 4 frames later, and
//    compacts via CopyRaytracingAccelerationStructure(..., COMPACT) right before the TLAS build (~60% VRAM savings).
// Zero GPU allocations or draw overhead when disabled.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_blas_arena.hpp"
#include "rt_hit_scene.hpp"

namespace erdlss {

struct PropMeshKey {
  uint64_t vb_va = 0;
  uint64_t ib_va = 0;
  uint32_t first_index = 0;
  uint32_t index_count = 0;
  int32_t vertex_offset = 0;
  uint32_t vb_stride = 0;
  uint32_t ib_size = 0;  // 2 (R16_UINT) or 4 (R32_UINT)
  uint32_t pos_offset = 0;

  bool operator==(const PropMeshKey&) const = default;
};

struct PropMeshKeyHash {
  size_t operator()(const PropMeshKey& k) const noexcept {
    uint64_t h = k.vb_va * 0x9E3779B97F4A7C15ull;
    h ^= k.ib_va * 0xBF58476D1CE4E5B9ull;
    h ^= (static_cast<uint64_t>(k.first_index) << 32 | k.index_count) * 0x94D049BB133111EBull;
    h ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.vertex_offset)) << 16) ^ (k.vb_stride << 3) ^ k.ib_size ^
         (static_cast<uint64_t>(k.pos_offset) << 48);
    return static_cast<size_t>(h ^ (h >> 33));
  }
};

struct PropDrawRecord {
  PropMeshKey key;
  RtMaterialBinding material;  // Per placement. The BLAS cache only keys on geometry.
  uint64_t vb_avail = 0;
  uint64_t ib_avail = 0;
  float transform[3][4] = {};
  bool is_terrain_blend = false;  // true for [Mb4/[3Mask/Far_AN terrain tiles (distinguishes m60 tile terrain vs props)
};

// Owned geometry + build desc for one new prop or merged-chunk BLAS to be recorded right before ER's TOP_LEVEL build.
struct PreTlasBlasBuild {
  size_t geom_offset = 0;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc = {};
  uint64_t postbuild_offset = UINT64_MAX;
};

struct PreTlasBlasCompact {
  D3D12_GPU_VIRTUAL_ADDRESS dst_va = 0;
  D3D12_GPU_VIRTUAL_ADDRESS src_va = 0;
};

// Batched pre-TLAS GPU work (new BLAS builds + async BLAS compactions + targeted 8-byte postbuild size readbacks).
struct PreTlasPropOps {
  std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geoms;
  std::vector<PreTlasBlasBuild> builds;
  std::vector<PreTlasBlasCompact> compacts;
  ID3D12Resource* postbuild_uav = nullptr;
  ID3D12Resource* postbuild_rb = nullptr;

  bool empty() const { return builds.empty() && compacts.empty(); }
};

class RtPropBlas {
 public:
  // Returns true for rigid G-buffer prop materials eligible for static opaque BLAS injection (excludes vegetation,
  // characters, billboards, sky/clouds/water, birds, and by default multi-mask terrain/tower blends unless
  // `include_terrain` is enabled).
  static bool IsEligibleMaterial(const std::string& material_name, bool include_terrain = false,
                                 RtPropShader pixel_shader = RtPropShader::kUnknown);

  // Maximum cbObjMatrix (VS b5) byte size Elden Ring allocates for `max_instances` single-bone rigid props:
  // align256(next_pow2(max(4, max_instances)) * 48). Multi-bone breakable/articulated props exceed this size.
  static uint64_t MaxSingleBoneCbSize(uint32_t max_instances);

  // Returns false when a draw's cbObjMatrix (VS b5) size or per-instance `obj_base` stride proves >1 bone per
  // instance (e.g. breakable fences/crates/barrels, hinged doors, windmills).
  static bool IsSingleBoneObjMatrixLayout(uint32_t instance_count, uint64_t b4_size, uint64_t b5_size,
                                          const int32_t* obj_bases, uint32_t obj_base_count);

  // Detects 2..5-bone articulated/breakable props with instance_count == 1 that still fit inside ER's minimum
  // 256-byte cbObjMatrix (b5) allocation (e.g. Volcano Manor's 3-bone double doors: right leaf, left leaf, arch).
  // `b5_slots` holds `b5_slot_count` contiguous 3x4 row-major matrices starting at `obj_base`; `b4_next` optionally
  // holds `b4[1]` (12 floats) + `b4_next_obj_base` so 2-instance single-bone CBs drawn with inst=1 are not rejected.
  static bool HasMultiBoneSingleInstanceLayout(const float* b5_slots, uint32_t b5_slot_count, const float* b4_next,
                                               int32_t b4_next_obj_base);

  static constexpr float kMinRangeMeters = 15.0f;
  static constexpr float kMaxRangeMeters = 6000.0f;
  static constexpr float kCaptureRangeMarginMeters = 40.0f;
  // Coarse capture pre-filter (includes +40 m margin for 1-frame TAA lag across 16/32 m origin snaps).
  // max_dist <= 0.0f means unlimited (All), so every distance passes.
  static bool WithinCoarseCaptureRange(float max_dist, float dist2) {
    if (max_dist <= 0.0f) return true;
    const float d = max_dist + kCaptureRangeMarginMeters;
    return dist2 <= d * d;
  }

  ~RtPropBlas() { Shutdown(); }
  void Shutdown();

  // Drains retired buffers and releases cached BLAS VRAM after the feature or ER RT has been idle for >= kRetireFrames.
  void ReleaseWhenIdle(uint64_t frame);

  // Maximum camera distance (meters) for capturing & injecting missing static props (0 = unlimited / All).
  void SetMaxDistance(float meters);
  float MaxDistance() const { return max_dist_.load(std::memory_order_acquire); }

  // Controls off-screen placement retention and 256m merged distant chunk BLASes (both default on).
  void SetKeepOffscreen(bool enabled) { keep_offscreen_.store(enabled, std::memory_order_release); }
  void SetMergeChunks(bool enabled) { merge_chunks_.store(enabled, std::memory_order_release); }

  // Updates unit camera forward direction & camera-relative ViewProj for frustum-aware off-screen placement retention.
  void UpdateCameraForward(const float fwd[3]);
  void UpdateCameraViewProj(const float view_proj[16]);

  struct CpuTimings {
    double total_ms = 0.0;
    double sync_ms = 0.0;
    double merge_ms = 0.0;
    double emit_ms = 0.0;
    double capture_ms = 0.0;
    uint32_t max_bucket = 0;
  };

  // Records a G-buffer rigid static prop instance (or a batched array) observed on `frame`.
  void RecordDraw(uint64_t frame, PropDrawRecord rec);
  void RecordDrawsMove(uint64_t frame, std::vector<PropDrawRecord>& recs, bool skip_dyn_ib_check = false);

  // Accumulates CapturePropForBlas QPC ticks across G-buffer worker threads (zero cost when profiling is off).
  void AddCaptureTicks(uint64_t qpc_ticks);
  CpuTimings GetCpuTimings() const;

  // Registers a FLVER index-buffer GPU VA range owned by ER's native dynamic/animated BLAS builds or refits
  // (ALLOW_UPDATE / PERFORM_UPDATE) so RtPropBlas never injects a static copy of a breakable/animated prop.
  void RegisterDynamicIbRange(uint64_t va_start, uint64_t va_end);
  bool IsDynamicIb(uint64_t ib_va) const;

  // Evicts any cached BLAS, pending draw, or retained placement referencing a freed D3D12 buffer VA range.
  void OnBufferDestroyed(uint64_t va_start, uint64_t va_end);

  struct CameraView {
    float forward[3]{}, vp[16]{};
    bool has_forward = false, has_vp = false;
    bool NearCenter(float x, float y, float z) const;
    bool Facing(float x, float y, float z, float distance2, float cosine2) const;
  };

  // Coordinates for this build, captured under the placement lock. Subtract origin from
  // ER positions to compare them across snaps. The camera already includes lag correction.
  struct WorldFrame {
    CameraView view;
    float origin[3] = {};
    float stable_camera[3] = {};
    uint64_t epoch = 0;
  };

  // Deduplicates active & off-screen retained placements against `er_instances[0..er_count-1]`, schedules up to
  // `kMaxBuildsPerFrame` new BLAS builds and `kMaxCompactsPerFrame` async compactions into `out_ops`, and appends
  // ready instances and their matching material bindings. Chunks carry materials per geometry instead.
  WorldFrame PrepareForTlas(ID3D12Device5* native_dev, const D3D12_RAYTRACING_INSTANCE_DESC* er_instances,
                            uint32_t er_count, uint64_t frame, const float camera[3], bool camera_valid,
                            PreTlasPropOps* out_ops, std::vector<D3D12_RAYTRACING_INSTANCE_DESC>* out_instances,
                            std::vector<RtMaterialBinding>* out_materials = nullptr);

  std::string Status() const;
  size_t ArenaSlabCount() const;
  bool GetOriginAccum(uint64_t frame, float out_origin[3], uint64_t* out_epoch) const;
  // Single-lock zero-copy batch view used by RtHitScene::BuildFrameGeometryTable (eliminates per-instance locking).
  class ScopedGeomLookup {
   public:
    explicit ScopedGeomLookup(const RtPropBlas* owner)
        : owner_(owner),
          lock_(owner != nullptr ? std::unique_lock<std::mutex>(owner->mutex_) : std::unique_lock<std::mutex>()) {}
    bool Lookup(uint64_t blas_va, const BlasGeomSrc** out_ptr, uint32_t* out_count,
                uint64_t* out_uid = nullptr) const;
    const RtMaterialBinding* NativeMaterial(uint64_t vertex_va, uint32_t stride, const float transform[3][4]);

   private:
    bool indexed_ = false;
    const RtPropBlas* owner_ = nullptr;
    std::unique_lock<std::mutex> lock_;
  };
  std::vector<std::string> DumpDebugPlacements(const float camera[3], bool camera_valid, size_t max_entries = 32,
                                               size_t far_entries = 0) const;

  std::atomic<uint32_t> cached_blas_count{0};
  std::atomic<uint64_t> cached_blas_bytes{0};
  std::atomic<uint32_t> chunk_blas_count{0};
  std::atomic<uint64_t> chunk_blas_bytes{0};
  std::atomic<uint32_t> chunk_baked_members{0};
  std::atomic<uint32_t> last_chunk_emitted{0};
  std::atomic<uint32_t> last_near_chunk_emitted{0};
  std::atomic<uint32_t> last_mid_chunk_emitted{0};
  std::atomic<uint32_t> last_far_chunk_emitted{0};
  std::atomic<uint64_t> compacted_saved_bytes{0};
  std::atomic<uint32_t> compacted_count{0};
  std::atomic<uint32_t> last_injected_count{0};
  std::atomic<uint32_t> last_offscreen_count{0};
  std::atomic<uint64_t> build_failures{0};
  std::atomic<uint64_t> evictions{0};
  std::atomic<uint64_t> origin_snaps{0};
  std::atomic<uint32_t> dynamic_ib_count{0};

 private:
  static constexpr uint32_t kMaxBuildsPerFrame = 8;
  static constexpr uint64_t kMaxBuildIndicesPerFrame = 90000;
  static constexpr uint32_t kMaxCompactsPerFrame = 12;
  static constexpr uint64_t kMaxCompactBytesPerFrame = 8ull * 1024ull * 1024ull;
  static constexpr uint32_t kMaxInjectedPerFrame = 16384;
  static constexpr size_t kMaxCachedBlas = 4096;
  static constexpr size_t kMaxPlacements = 32768;
  static constexpr uint64_t kMaxCachedBytes = 512ull * 1024ull * 1024ull;
  static constexpr uint32_t kPostbuildSlots = 512;
  static constexpr uint64_t kCompactDelayFrames = 4;
  static constexpr uint64_t kRetireFrames = 8;
  static constexpr uint64_t kInFrontExpireFrames = 15;      // <= 60 m dead-center unseen expiry (smashed/opened props)
  static constexpr uint64_t kFarInFrontExpireFrames = 120;  // > 60 m dead-center unseen expiry (retired far HLOD chunks)
  static constexpr uint32_t kFarOffscreenMinIndices = 36;   // >= 12 tris retained off-screen beyond 60 m up to max_dist_
  static constexpr float kNearChunkSize = 32.0f;            // tier 0: 32 m x 32 m near dynamic cluster cell
  static constexpr float kMidChunkSize = 128.0f;            // tier 1: 128 m x 128 m mid dynamic cluster cell (4x4 near)
  static constexpr float kChunkSize = 256.0f;               // tier 2: 256 m x 256 m far cluster cell (2x2 mid)
  static constexpr float kChunkBakeMinDist = 110.0f;        // far 256 m tier: build when d_256 >= 110 m
  static constexpr float kChunkRetireNearDist = 80.0f;      // retire far 256 m when d_256 <= 80 m (30 m hysteresis)
  static constexpr float kMidChunkBakeMinDist = 60.0f;      // mid 128 m tier: build when d_256 < 110 m && d_128 >= 60 m
  static constexpr float kMidChunkRetireNearDist = 35.0f;   // retire mid 128 m when d_128 <= 35 m (25 m hysteresis)
  static constexpr float kMidChunkRetireFarDist = 140.0f;   // retire mid 128 m when parent d_256 >= 140 m (30 m hysteresis)
  static constexpr float kNearChunkRetireFarDist = 85.0f;   // retire near 32 m when parent d_128 >= 85 m (25 m hysteresis)
  static constexpr uint64_t kChunkSettleFrames = 15;        // wait 15 quiet frames before baking small cells
  static constexpr uint32_t kNearChunkMinStaticFrames = 4;  // require >=4 observed frames before near/mid clustering
  static constexpr size_t kNearChunkMinMembers = 4;         // minimum settled placements in a near 32 m cell
  static constexpr size_t kMidChunkMinMembers = 3;          // minimum settled placements in a mid 128 m cell
  static constexpr size_t kChunkMinMembers = 3;             // minimum settled placements in a far 256 m cell
  static constexpr size_t kNearChunkImmediateBatch = 32;    // bake near 32 m cell immediately once >= 32 unbaked collect
  static constexpr size_t kMidChunkImmediateBatch = 48;     // bake mid 128 m cell immediately once >= 48 unbaked collect
  static constexpr size_t kChunkImmediateBatch = 64;        // bake far 256 m cell immediately once >= 64 unbaked collect
  static constexpr size_t kChunkMaxGeomsPerBuild = 256;     // max geometries per compacted multi-geom sub-chunk BLAS
  static constexpr uint64_t kChunkMaxIndicesPerBuild = 450000;
  static constexpr uint64_t kChunkMaxIndicesPerFrame = 500000;
  static constexpr uint32_t kMaxChunkBuildsPerFrame = 2;
  static constexpr size_t kMaxChunkBlas = 1024;
  static constexpr uint64_t kMaxChunkBytes = 384ull * 1024ull * 1024ull;
  static constexpr uint64_t kXformRingBytes = 256ull * 1024ull;
  static constexpr uint32_t kMinStaticFrames = 2;  // require same world origin across >=2 frames (rejects moving particles)
  static constexpr uint32_t kMaxPropIndices = 600000;  // admit large merged m60 landmark submeshes (up to 200k tris)
  static constexpr float kOffscreenRetainDist = 60.0f;  // retain all props off-screen within 60 m; >=36-idx landmarks beyond
  static constexpr float kErTlasMatchDist = 0.25f;
  static constexpr float kTeleportJumpDist = 12.0f;  // unexplained >12 m single-frame jump (real 16/32 m origin snaps tracked via ER BLASes)
  static constexpr uint64_t kSceneGapFrames = 30;  // A loading screen can resume at the same local coordinates.

  struct RetiredAlloc {
    uint64_t frame = 0;
    bool transient = false;
    BlasAlloc alloc;
  };

  struct CacheEntry {
    BlasAlloc alloc;
    uint64_t last_used_frame = 0;
    uint64_t build_frame = 0;
    uint32_t compact_slot = kPostbuildSlots;  // no pending readback
    bool alloc_transient = false;
  };

  struct FrameBucket {
    uint64_t frame = 0;
    std::vector<PropDrawRecord> draws;
  };

  struct ChunkKey {
    int32_t cx = 0;
    int32_t cz = 0;
    uint8_t tier = 2;  // 0 = 32 m near, 1 = 128 m mid, 2 = 256 m far
    bool operator==(const ChunkKey&) const = default;
  };

  struct ChunkKeyHash {
    size_t operator()(const ChunkKey& k) const noexcept {
      return static_cast<size_t>(static_cast<uint64_t>(static_cast<uint32_t>(k.cx)) * 0x9E3779B97F4A7C15ull ^
                                 static_cast<uint64_t>(static_cast<uint32_t>(k.cz)) * 0xBF58476D1CE4E5B9ull ^
                                 (static_cast<uint64_t>(k.tier) * 0x94D049BB133111EBull));
    }
  };

  struct KnownPlacement {
    PropDrawRecord rec;
    uint64_t first_seen_frame = 0;
    uint64_t last_seen_frame = 0;
    uint32_t seen_frames = 1;
    bool er_covered = false;      // covered by ER while visible, do not emit duplicate geometry
    // The geometry table owns this fixed-size array until the cell retires, even through compaction.
    BlasGeomSrc* baked_geom = nullptr;
    ChunkKey baked_cell = {};
    mutable bool native_material = false;  // retain the matching draw for native hits off screen
  };

  struct BakedChunkBlas : CacheEntry {
    ChunkKey cell;
  };
  using Cells = std::unordered_set<ChunkKey, ChunkKeyHash>;

  struct PlacementBucket {
    std::vector<KnownPlacement> items;
    size_t sorted_count = 0;   // prefix [0, sorted_count) is sorted by transform[0][3]; unsorted tail <= 64
    size_t unbaked_count = 0;  // live items with !baked_geom (allows PrepareForTlas to skip baked buckets in O(1))
    uint64_t last_seen_frame = 0;
    uint64_t new_pos_frame = 0;
  };

  struct UnbuiltCandidate {
    PropDrawRecord rec;
    float dist2 = 0.0f;
  };

  static bool BuildGeomDesc(const PropDrawRecord& rec, D3D12_RAYTRACING_GEOMETRY_DESC* out_geom);
  void SyncWorldOriginLocked(const D3D12_RAYTRACING_INSTANCE_DESC* er_instances, uint32_t er_count, uint64_t frame,
                             const float camera[3], bool camera_valid, float eff_cam[3]);
  void MergeAndPrunePlacementsLocked(uint64_t frame, const float eff_cam[3], bool camera_valid);
  void ScheduleCompactionsLocked(ID3D12Device* native_dev, uint64_t frame, PreTlasPropOps* out_ops);
  bool QueueBuildLocked(ID3D12Device5* dev, uint64_t frame, std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geoms,
                        std::span<KnownPlacement*> members, CacheEntry& entry, uint64_t& scratch, PreTlasPropOps& ops);
  void RetireBlasLocked(const CacheEntry& entry, uint64_t frame, uint64_t& bytes);
  static constexpr float ChunkSizeForTier(uint8_t tier) {
    return tier == 0 ? kNearChunkSize : (tier == 1 ? kMidChunkSize : kChunkSize);
  }
  static constexpr int32_t FloorDivInt(int32_t v, int32_t d) {
    return v >= 0 ? (v / d) : -((-v + d - 1) / d);
  }
  static constexpr ChunkKey ParentCell(const ChunkKey& c) {
    if (c.tier == 0) return {FloorDivInt(c.cx, 4), FloorDivInt(c.cz, 4), 1};
    return {FloorDivInt(c.cx, 2), FloorDivInt(c.cz, 2), 2};
  }
  ChunkKey CellForWorldPosLocked(float wx, float wz, uint8_t tier) const;
  void ChunkOriginLocked(const ChunkKey& cell, float out_origin[3]) const;
  float ChunkBoxDistXzLocked(const ChunkKey& cell, const float cam[3]) const;
  void RetireChunksLocked(uint64_t frame, const Cells* cells = nullptr);
  void ScheduleChunkBuildsLocked(ID3D12Device5* dev5, uint64_t frame, const float eff_cam[3],
                                 bool have_cam, PreTlasPropOps* out_ops);
  void EvictChunksIfOverBudgetLocked(uint64_t frame);
  bool EnsureScratchLocked(ID3D12Device* dev, uint64_t needed_bytes, uint64_t frame);
  bool EnsureXformRingLocked(ID3D12Device* dev);
  bool EnsurePostbuildLocked(ID3D12Device* dev);
  bool AllocPostbuildSlotLocked(uint64_t frame, uint32_t* out_slot);
  void EvictIfOverBudgetLocked(uint64_t frame);
  void CollectRetiredLocked(uint64_t frame, std::vector<IUnknown*>& pending);
  void ResetCacheLocked(std::vector<IUnknown*>& pending);
  void NoteRefVa(uint64_t va);
  void RecordDraws(uint64_t frame, std::span<PropDrawRecord> recs, bool skip_dyn_ib_check);
  void UpdateDynamicIbRange(uint64_t start, uint64_t end, bool add);

  std::atomic<float> max_dist_{1000.0f};  // 0 = unlimited (All)
  std::atomic<bool> keep_offscreen_{true};
  std::atomic<bool> merge_chunks_{true};

  mutable std::mutex mutex_;
  mutable std::mutex draw_mutex_;  // lightweight lock solely for buckets_ so G-buffer worker threads never stall
  mutable std::shared_mutex ref_va_mutex_;  // O(log N) fast pre-check in OnBufferDestroyed before locking mutex_
  std::set<uint64_t> ref_vas_;              // exact set of all VB/IB VAs ever seen by RecordDraws
  std::array<std::atomic<uint64_t>, 4096> ref_va_cache_{};  // lock-free direct-mapped seen-VA cache for RecordDraws
  // Readers pin just the version they use. Old tables disappear after their last reader.
  std::atomic<std::shared_ptr<const VaRangeSet>> dyn_ib_{std::make_shared<VaRangeSet>()};
  std::mutex dyn_ib_mutex_;
  FrameBucket buckets_[2]{};
  std::atomic<uint64_t> discard_draws_through_frame_{0};
  std::unordered_map<PropMeshKey, PlacementBucket, PropMeshKeyHash> known_placements_;
  // Rebuilt lazily inside ScopedGeomLookup. Bucket pointers never escape the placement lock.
  struct NativeDraw {
    uint64_t va;
    const PlacementBucket* bucket;
  };
  mutable std::vector<NativeDraw> scratch_native_draws_;
  size_t placement_count_ = 0;
  std::atomic<uint64_t> capture_ticks_accum_{0};
  CpuTimings cpu_timings_ = {};
  bool cpu_timings_init_ = false;
  CameraView view_;
  float prev_cam_[3] = {};
  bool prev_cam_valid_ = false;
  float origin_accum_[3] = {};  // cumulative ER 16/32 m floating-origin snaps so chunk keys & local transforms stay invariant
  uint64_t origin_epoch_ = 1;
  float pending_cam_snap_[3] = {};
  uint64_t pending_cam_snap_frame_ = 0;
  struct ErOriginEntry {
    uint64_t va = 0;
    float pos[3] = {};
    bool duplicate = false;
  };
  std::vector<ErOriginEntry> prev_er_origins_;  // sorted by va, unique only
  std::vector<ErOriginEntry> scratch_cur_er_origins_;

  struct Geometry {
    std::vector<BlasGeomSrc> sources;
    uint64_t uid = 0;
  };
  std::unordered_map<PropMeshKey, CacheEntry, PropMeshKeyHash> cache_;
  std::unordered_map<uint64_t, Geometry> geometry_by_va_;
  uint64_t next_geom_uid_ = 1;
  std::vector<BakedChunkBlas> baked_chunks_;
  std::unordered_map<ChunkKey, uint64_t, ChunkKeyHash> chunk_last_add_frame_;
  BlasArena transient_arena_;  // short-lived uncompacted BLASes waiting 4 frames for compaction
  BlasArena steady_arena_;     // long-lived compacted/final BLASes (always distinct resource from transient_arena_)
  ID3D12Resource* build_scratch_ = nullptr;
  uint64_t build_scratch_bytes_ = 0;
  ID3D12Resource* xform_ring_ = nullptr;
  uint8_t* xform_ring_mapped_ = nullptr;
  D3D12_GPU_VIRTUAL_ADDRESS xform_ring_va_ = 0;
  uint64_t xform_ring_head_ = 0;
  ID3D12Resource* postbuild_uav_ = nullptr;
  ID3D12Resource* postbuild_rb_ = nullptr;
  const uint64_t* postbuild_mapped_ = nullptr;
  uint64_t postbuild_slot_ready_frame_[kPostbuildSlots]{};
  bool postbuild_slot_in_use_[kPostbuildSlots]{};
  uint32_t next_postbuild_slot_ = 0;
  uint64_t last_frame_ = 0;
  DeferredRetireQueue retired_;
  std::vector<RetiredAlloc> retired_allocs_;

  // Reusable per-frame scratch buffers for PrepareForTlas (zero steady-state heap alloc/free churn).
  struct ActivePoseScratch {
    uint64_t ib_va = 0;
    uint64_t first_seen_frame = 0;
    float transform[3][4] = {};
  };
  struct ErAnchorScratch {
    float tx = 0.0f;
    float ty = 0.0f;
    float tz = 0.0f;
    uint32_t idx = 0;
  };
  struct TerrainPoseScratch {
    float tx = 0.0f;
    uint64_t ib_va = 0;
    float transform[3][4] = {};
  };
  struct ReadyItemScratch {
    const PropDrawRecord* rec = nullptr;
    CacheEntry* entry = nullptr;
    const KnownPlacement* kp = nullptr;
    float dist2 = 0.0f;
  };
  std::vector<ActivePoseScratch> scratch_active_poses_;
  std::vector<ErAnchorScratch> scratch_er_anchors_;
  std::vector<TerrainPoseScratch> scratch_terrain_poses_;
  std::vector<ReadyItemScratch> scratch_ready_onscreen_;
  std::vector<ReadyItemScratch> scratch_ready_offscreen_;
  std::vector<UnbuiltCandidate> scratch_unbuilt_onscreen_;
  std::vector<std::array<float, 3>> scratch_new_pos_;
  Cells scratch_superseded_cells_;
  std::vector<KnownPlacement*> scratch_visible_near_mid_baked_;
  std::vector<KnownPlacement*> scratch_chunk_cands_;
  std::unordered_map<ChunkKey, std::vector<KnownPlacement*>, ChunkKeyHash> scratch_cell_groups_;
};

}  // namespace erdlss
