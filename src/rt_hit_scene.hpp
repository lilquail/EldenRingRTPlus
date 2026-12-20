// Secondary-Hit Geometry Metadata, Bindless Buffers, Material Maps & World Lighting Registry.
//
// Provides geometry and lighting data for ray queries against native and added geometry.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <array>
#include <deque>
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
#include <vector>


namespace reshade::api {
struct device;
}

namespace erdlss {

class Descriptors;
class RtPropBlas;

// Shared across draw capture, individual BLASes, merged chunks and hit shaders.
// Texture handles include a generation until publication to the GPU. Tiling and tint
// belong to a draw, so two draws can sample the same texture without sharing constants.
enum class RtMapType : uint8_t { kColor, kLinear };
// Numeric values shared with rt_material.hlsli.
enum class RtPropShader : uint16_t {
  kUnknown = 0, kAmsn = 1, kCheapA = 2, kOverlayN = 3, kOverlayAN = 4,
  kMb2N = 5, kMb2AN = 6, kMb3 = 7, kMb3MaskN2 = 8, kMb4MaskN2 = 9,
  kMb4MaskAN = 10, kMb4Ch2MaskAN = 11, kCheapC = 12, kMb4FarAN = 13
};

constexpr bool RtVertexWeights(RtPropShader shader) {
  return shader == RtPropShader::kMb2N || shader == RtPropShader::kMb2AN || shader == RtPropShader::kMb3;
}

struct RtMapBinding {
  uint32_t handle = 0, scale = 0x3c003c00, bias = 0;
  bool operator==(const RtMapBinding&) const = default;
};

// Layer zero lives in the base binding. Additional layers and their control maps
// are shared across placements. No game resource pointers survive draw capture.
struct RtLayerSet {
  RtMapBinding colors[3], surfaces[3], mask, detail, overlay;
  uint32_t sharp_xy = 0, sharp_z_strength = 0;
  float overlay_amount = 0;
  uint32_t palette[4][2] = {};  // Far_AN linear half3 tints in blend order
  bool operator==(const RtLayerSet&) const = default;
};
static_assert(sizeof(RtLayerSet) == 152);

struct RtGpuBinding {
  uint32_t color = 0;
  uint32_t surface = 0;  // AMSN normal.xy and smoothness.z. Packed LODs need only the color slot.
  uint32_t color_scale = 0x3c003c00, color_bias = 0;      // half2
  uint32_t surface_scale = 0x3c003c00, surface_bias = 0;
  uint32_t tint_rg = 0x3c003c00;
  uint16_t tint_b = 0x3c00;
  uint16_t uv_offset = 0;  // FLVER signed short2 relative to position, zero for constant maps
  // The pixel shader saturates the variant color before applying the draw and instance tint.
  uint32_t variant_rg = 0x3c003c00;
  uint16_t variant_b = 0x3c00;
  RtPropShader shader = RtPropShader::kUnknown;
  uint32_t layer_index = 0;  // 1-based, assigned only in the frame copy
  bool operator==(const RtGpuBinding&) const = default;
};
static_assert(sizeof(RtGpuBinding) == 44);

struct RtMaterialBinding : RtGpuBinding {
  std::shared_ptr<const RtLayerSet> layers;
  bool operator==(const RtMaterialBinding& rhs) const {
    return RtGpuBinding::operator==(rhs) &&
           (layers == rhs.layers || (layers && rhs.layers && *layers == *rhs.layers));
  }
};

// Per-geometry metadata uploaded once per frame for all TLAS instances.
struct RtGeomMeta {
  uint32_t vb_srv = 0xFFFFFFFFu;       // index into g_rawBufs[] (0xFFFFFFFF = invalid)
  uint32_t vb_offset = 0;              // byte offset of vertex 0 + pos_offset inside vb resource
  uint32_t vb_stride = 12;             // vertex stride in bytes (12 for native ER, >=12 for props)
  uint32_t vb_max_byte = 0;            // vb resource byte size - 12 (for safe clamping)

  // Sequential vertices are valid only for a genuinely non-indexed BLAS. Keep an unresolved IB distinct.
  static constexpr uint32_t kMissingIndexBuffer = 0xFFFFFFFEu;
  static constexpr uint32_t kFlagStatic = 1u << 13u;
  uint32_t ib_srv = 0xFFFFFFFFu;       // index into g_rawBufs[] (0xFFFFFFFF = non-indexed)
  uint32_t ib_offset = 0;              // byte offset of index 0 inside ib resource
  uint32_t packed_flags = 0xFFFF0000u; // bit 0: ib_is_32bit; bit 13: static; bits 16..31: xform_idx
  uint32_t ib_max_byte = 0;            // ib resource byte size - 4 (for safe clamping)
  // Native position streams contain no attributes. Zero stride selects the prop's interleaved VB.
  uint32_t attr_srv = 0xFFFFFFFFu, attr_offset = 0, attr_stride = 0, attr_count = 0;
  RtGpuBinding material;
};
static_assert(sizeof(RtGeomMeta) == 92, "RtGeomMeta must match HLSL layout");

// Self-contained per-geometry alpha-test metadata (32 bytes = 2 x uint4), indexed identically to RtGeomMeta[gIdx].
// Packs IB + UV + alpha texture descriptors together so EvalCandidateAlphaHit never touches g_geomMeta[gIdx].
// Mode 0 (opaque) has packed0 == 0 so solid triangles fast-commit on 1 L1-cached uint load without touching IB/UV/texture.
struct RtAlphaMeta {
  // Bit 30 of packed0: non-opaque SBT record failed to decode (or IB/UV/tex unavailable).
  // Distinct from verified mode 0 (solid opaque) so direct sun visibility can cleanly fall back to ER's mask.
  static constexpr uint32_t kFlagUnresolved = 1u << 30u;

  // bits 0..1:   mode (0 = opaque, 1 = SpeedTree f16x2, 2 = FLVER i16x2/2048, 3 = always ignore)
  // bits 2..13:  alpha_tex_srv (0..2047 index into g_hitTextures[] space2; 0xFFF = invalid)
  // bits 14..27: uv_buf_srv (0..8191 index into g_rawBufs[] space1; 0x3FFF = invalid)
  // bit  28:     ib_is_32 (1 = 32-bit indices, 0 = 16-bit indices)
  // bit  29:     has_ib (1 = indexed via ib_srv, 0 = non-indexed sequential primIdx*3+{0,1,2})
  // bit  30:     unresolved (1 = failed SBT/descriptor decode; never treat as verified opaque)
  uint32_t packed0 = 0;
  // bits 0..13:  ib_srv (0..8191 index into g_rawBufs[] space1; 0x3FFF = invalid/non-indexed)
  // bits 14..25: uv_stride (0..4095 vertex stride in bytes)
  uint32_t packed1 = 0x3FFFu;
  uint32_t ib_offset = 0;    // byte offset of index 0 inside ib_srv
  uint32_t uv_offset = 0;    // byte offset in uv_buf (FirstElement*4 + vertex UV byte offset)

  uint32_t uv_max_vert = 0;  // max valid vertex index: (uv_buf_bytes - 4 - uv_offset) / uv_stride
  float alpha_ref = 0.0f;    // FC_AlphaRef.x (ignore hit if tex.a < alpha_ref)
  uint32_t uv_scale_xy = 0x3C003C00u;  // packed f16x2 (FC_TextureTilingScale[0].x, .y); default (1.0, 1.0)
  uint32_t uv_bias_xy = 0;   // packed f16x2 (FC_TextureTilingScale[0].z, .w)
};
static_assert(sizeof(RtAlphaMeta) == 32, "RtAlphaMeta must match HLSL layout (32 bytes)");

// World-space native ER local-light record for off-screen reflection shading. See rt_er_light.hlsli.
struct RtHitLight {
  float pos_w[3] = {};       // world-space light position (same space as SC_CameraPos / TLAS)
  float inv_r2 = 0.0f;       // 1 / (range * range); 0 = inactive slot
  float color[3] = {};       // scene-linear ER diffuse color (includes 1/pi)
  float inv_a = 1.0f;        // ER PointLight/SpotLight invA falloff param
  float spec_color[3] = {};  // scene-linear ER specular color (includes 1/pi)
  uint32_t is_spot = 0;
  float projection[4][4] = {};

  // Retain all four clip coordinates, including the near plane and any offsets.
  // View-to-world rotation also transforms the projection row normals.
  void SetSpotProjection(const float* view_to_light, const float* cam, const float* view_pos) {
    is_spot = 1;
    for (auto& row : projection) {
      for (int j = 0; j < 3; ++j) {
        const float* axis = cam + 4 * j;
        row[j] = axis[0] * view_to_light[0] + axis[1] * view_to_light[1] + axis[2] * view_to_light[2];
      }
      row[3] = view_to_light[3] + view_pos[0] * view_to_light[0] + view_pos[1] * view_to_light[1] +
               view_pos[2] * view_to_light[2];
      view_to_light += 4;
    }
  }
};
static_assert(sizeof(RtHitLight) == 112, "RtHitLight must match HLSL layout (112 bytes)");

// Sun / directional lighting parameters captured from GXLightAcc_DDirLightShadowed1 (cb5 + cb8) or g_sceneCB.
struct RtHitSunParams {
  float sun_dir0[3] = {0.0f, 1.0f, 0.0f};
  float pre_exposure = 1.0f;
  float sun_col0[3] = {0.0f, 0.0f, 0.0f};
  uint32_t flags = 0;  // bit 0: valid, bit 1: from_cb_light (exact ER units)
  float sun_dir1[3] = {0.0f, -1.0f, 0.0f};
  float default_albedo = 0.18f;
  float sun_col1[3] = {0.0f, 0.0f, 0.0f};
  uint32_t pad0 = 0;
  float shadow_color[3] = {1.0f, 1.0f, 1.0f};
  float pad1 = 0.0f;
};
static_assert(sizeof(RtHitSunParams) == 80, "RtHitSunParams must match HLSL layout (80 bytes)");

// CPU-side geometry source descriptor recorded on BLAS build (native ER or RtPropBlas).
struct BlasGeomSrc {
  uint64_t vb_va = 0;
  uint32_t vb_stride = 12;
  uint32_t pos_offset = 0;
  uint64_t ib_va = 0;
  uint32_t index_count = 0;
  bool ib_is_32bit = false;
  bool is_static = false;  // true for stationary opaque world geometry (static native BLAS or RtPropBlas)
  RtMaterialBinding material;
  bool has_rot = false;
  float rot3x3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // row-major 3x3 for multi-geom chunk Transform3x4
};

// Read-only GPU view of the captured scene.
struct RtHitSceneView {
  bool valid = false;
  bool alpha_ready = false;  // true when alpha_meta_buf is frame-synced with geom_meta_buf
  ID3D12DescriptorHeap* shared_heap = nullptr;
  D3D12_GPU_DESCRIPTOR_HANDLE bindless_raw_gpu = {0};    // t0[], space1 (kMaxBindlessRawBufs volatile raw buffer SRVs)
  D3D12_GPU_DESCRIPTOR_HANDLE bindless_textures_gpu = {0};  // t0[], space2 (cutout and material Texture2D SRVs)
  uint32_t srv_inc = 0;
  // Pass descriptor ring allocator inside shared_heap (caller writes its own t/u table here so 1 SetDescriptorHeaps suffices).
  ID3D12Resource* inst_to_geom_buf = nullptr;  // StructuredBuffer<uint>
  uint32_t inst_count = 0;
  ID3D12Resource* geom_meta_buf = nullptr;     // StructuredBuffer<RtGeomMeta>
  uint32_t geom_count = 0;
  ID3D12Resource* geom_xform_buf = nullptr;    // StructuredBuffer<float4> (3 float4 per xform)
  uint32_t xform_count = 0;
  ID3D12Resource* alpha_meta_buf = nullptr;    // StructuredBuffer<RtAlphaMeta> (parallel to geom_meta_buf)
  ID3D12Resource* albedo_palette = nullptr;    // Texture2D<float4> (kMaxBindlessAlphaTexs x 2, NON_PIXEL_SHADER_RESOURCE)
  ID3D12Resource* hit_lights_buf = nullptr;    // StructuredBuffer<RtHitLight> (up to kMaxHitLights native ER lights)
  uint32_t hit_lights_count = 0;               // active slot span in hit_lights_buf (0..kMaxHitLights)
  RtHitSunParams sun = {};
};

class RtHitScene {
 public:
  static constexpr uint32_t kMaxBindlessRawBufs = 8192;
  static constexpr uint32_t kMaxBindlessAlphaTexs = 2048;
  static constexpr uint32_t kPassRingDescriptors = 8192;
  static constexpr uint32_t kMaterialSlots = 4096;
  static constexpr uint32_t kMapResolution = 128;
  static constexpr uint32_t kMaterialBase = kMaxBindlessRawBufs + kMaxBindlessAlphaTexs;
  static constexpr uint32_t kTotalHeapDescriptors = kMaterialBase + kMaterialSlots + kPassRingDescriptors;
  static constexpr uint32_t kUploadRingSlots = 6;
  static constexpr uint64_t kRetireFrames = 8;
  static constexpr uint32_t kInstHeaderUints = 4;  // [0]=instCount, [1]=geomCount, [2]=xformCount, [3]=frame
  static constexpr uint32_t kMaxGpuInsts = 16384;
  static constexpr uint32_t kMaxGpuGeoms = 65536;
  static constexpr uint64_t kLayersOffset = static_cast<uint64_t>(kMaxGpuGeoms) * sizeof(RtGeomMeta);
  static constexpr uint64_t kLayerBytes = static_cast<uint64_t>(kMaterialSlots) * sizeof(RtLayerSet);
  static constexpr uint32_t kMaxGpuXforms = 65536;
  static constexpr uint32_t kMaxHitLights = 64;
  static constexpr uint32_t kMaxHeroLights = 16;
  static constexpr uint32_t kExtractCbRingSlots = 8;
  static constexpr uint32_t kExtractCbStride = 2048;

  bool Init(ID3D12Device* device);
  void Shutdown();
  bool ready() const { return ready_.load(std::memory_order_acquire); }

  // Allocates a contiguous slice of `count` descriptors from the dynamic pass ring inside the shared CBV_SRV_UAV heap.
  bool AllocPassDescriptors(uint32_t count, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                            D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu);

  // Buffer & texture lifecycle hooks (called from OnInitResource / OnDestroyResource).
  void OnBufferCreated(ID3D12Resource* res, uint64_t gpu_va, uint64_t size_bytes);
  uint64_t TlasResultBytes(uint64_t va);
  void OnResourceDestroyed(ID3D12Resource* res, uint64_t gpu_va, uint64_t size_bytes);

  // Snapshot the FLVER mesh/LOD links while the model loader owns its file view.
  void RegisterNativeModel(const void* model, const void* file_view, const void* flver);

  // Native ER BLAS geometry registration (called from OnBuildAccelerationStructure(BOTTOM_LEVEL) & CopyAS).
  void RegisterNativeBlas(uint64_t blas_va, const BlasGeomSrc* geoms, uint32_t geom_count);
  void OnBlasCopied(uint64_t src_va, uint64_t dst_va);

  // Snapshot textures through pixel reads so compute never needs a transition on an ER texture.
  uint32_t AcquireMaterialMap(ID3D12Resource* tex, RtMapType type);
  void BakePendingMaterials(ID3D12GraphicsCommandList* cmd, uint64_t frame);

  // Capture the exact shadow material of a placement on the first frame ER omits it.
  struct ShadowSnapshot;
  using RetainedShadow = std::shared_ptr<const ShadowSnapshot>;
  RetainedShadow CaptureShadow(uint64_t frame, uint32_t instance, uint64_t blas_va) const;
  bool ShadowResourcesLive(const ShadowSnapshot& shadow) const;

  // Builds the per-frame CPU-uploaded geometry lookup buffers (g_instToGeomBase, g_geomMeta, g_geomXforms) from the
  // exact TLAS instance array (`er_instances` + optional `extra_instances` from RtTlasAdd/RtPropBlas).
  bool BuildFrameGeometryTable(uint64_t frame, const D3D12_RAYTRACING_INSTANCE_DESC* instances, uint32_t count,
                               const RtPropBlas* prop_blas = nullptr, std::span<const RetainedShadow> retained = {},
                               std::span<const RtMaterialBinding> prop_materials = {});

  // Copies frame's uploaded geometry table into the fixed GPU DEFAULT-heap buffers on the BuildAS_Top command list
  // so GXLightDeferredAO(N) always reads frame N's exact table in lockstep with fixed_tlas_ (zero off-by-1 flicker).
  bool EmitGpuTableUpload(ID3D12GraphicsCommandList* cmd, uint64_t frame);

  // Parses Elden Ring's HitGroupTable SBT at OnDispatchRays(N) to populate & GPU-upload gpu_alpha_buf_
  // in lockstep with frame N's geom_meta_buf (before GXLightDeferredAO / GXRend_TileBasedLighting execute).
  bool BuildAndUploadAlphaTable(ID3D12GraphicsCommandList* cmd, reshade::api::device* rdev, const Descriptors* desc,
                                const uint8_t* sbt_bytes, uint64_t sbt_size, uint64_t sbt_stride,
                                uint32_t ray_type_shadow_idx, uint32_t ray_type_num, uint64_t frame);

  // Standalone GPU test helpers (register a bindless alpha Texture2D / raw UV buffer SRV and upload RtAlphaMeta[]).
  uint32_t RegisterAlphaTexForTest(ID3D12Resource* tex);
  uint32_t RegisterRawBufForTest(uint64_t va, uint64_t* out_byte_offset, uint64_t* out_res_size);
  bool UploadAlphaMetasForTest(ID3D12GraphicsCommandList* cmd, const RtAlphaMeta* metas, uint32_t count, uint64_t frame);

  // Lighting capture hooks:
  // 1) Sun fallback from ER's DispatchRays g_sceneCB (available before GXLightDeferredAO even on frame 0).
  void RecordRtSceneSun(const float dir[3], const float diff_col[3], float pre_exposure);
  // 2) Exact ER sun + secondary fill + shadow color from GXLightAcc_DDirLightShadowed1 (cb5 + cb8).
  void RecordDirLightSun(const float dir0[3], const float col0[3], const float dir1[3], const float col1[3],
                         const float shadow_color[3], float pre_exposure);
  // 2b) Zero-transition GPU readback of DEFAULT-heap cbLight (b5) at GXLightAcc_DDirLightShadowed1.
  bool CaptureDirLightGpu(ID3D12GraphicsCommandList* cmd, D3D12_GPU_VIRTUAL_ADDRESS cb_light_va,
                          const float shadow_color[3], float pre_exposure, uint64_t frame);
  // 3) Hero shadow-mapped point/spot lights captured from GXLightAcc_DPointLightShadowed1 / DSpotLightShadowed1 (b1).
  void RecordHeroLight(uint64_t frame, const RtHitLight& light);
  // 4) Zero-transition ps_6_5 GPU extraction of ER's t61 (PointLight) & t62 (SpotLight) at GXRend_TileBasedLighting.
  //    Filters strictly against ER's active t59/t60 tile lists when provided so stale/unused pool slots never leak.
  void ExtractTileLights(ID3D12GraphicsCommandList* cmd, ID3D12Resource* point_lights, ID3D12Resource* spot_lights,
                         uint32_t point_count, uint32_t spot_count, const float cam_mat[16], float local_gain,
                         uint64_t frame, ID3D12Resource* light_indices = nullptr,
                         ID3D12Resource* light_lookup = nullptr, uint32_t tile_count = 0);
  // 5) Uploads CPU-only hero lights if no tile-lighting draw ran recently (e.g. indoor rooms with only a hero Grace).
  void SyncHeroOnlyLights(ID3D12GraphicsCommandList* cmd, uint64_t frame);

  // Returns true iff `blas_va` was verified 100% kOpaque (zero non-opaque/AnyHit/Ignore geometries).
  bool IsKnownOpaqueBlas(uint64_t blas_va) const;
  // Stamps D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE onto live ER TLAS instances whose BLAS was verified
  // 100% HitGroup_Opaque so hardware RT cores commit them in fixed-function silicon without SM alpha fallback.
  uint32_t StampKnownOpaqueFlags(D3D12_RAYTRACING_INSTANCE_DESC* instances, uint32_t count);
  void SetOpaqueBlasForTest(uint64_t blas_va, bool opaque);

  // Returns the latest ready view for the requested frame.
  bool TryGetView(uint64_t frame, RtHitSceneView* out) const;

  std::string Status() const;

  std::atomic<uint32_t> last_inst_count{0};
  std::atomic<uint32_t> last_resolved_insts{0};
  std::atomic<uint32_t> last_geom_count{0};
  std::atomic<uint32_t> last_resolved_geoms{0};
  std::atomic<uint32_t> last_xform_count{0};
  std::atomic<uint32_t> alpha_geom_count{0};
  std::atomic<uint32_t> unresolved_alpha_count{0};
  std::atomic<uint32_t> alpha_tex_count{0};
  std::atomic<uint32_t> last_opaque_stamped{0};
  std::atomic<uint32_t> last_textured_geoms{0};
  std::atomic<uint32_t> last_layered_geoms{0};
  std::atomic<uint32_t> last_native_streams{0}, last_native_textured{0}, native_links{0};
  std::atomic<uint32_t> material_map_count{0};
  std::atomic<uint32_t> last_light_count{0};
  std::atomic<uint64_t> tables_built{0};
  std::atomic<uint64_t> material_bakes{0};
  std::atomic<uint64_t> blas_copies{0};

 private:
  struct BufferRangeEntry {
    uint64_t va_start = 0;
    uint64_t va_end = 0;
    uint64_t prefix_max_va_end = 0;  // running max(va_end) across buffers_[0..i] for O(1) backward-scan termination
    ID3D12Resource* res = nullptr;
    uint32_t bindless_slot = 0xFFFFFFFFu;  // assigned lazily on first geometry reference
    bool alive = true;
  };

  struct PendingMaterialMap {
    ID3D12Resource* tex = nullptr;
    uint32_t handle = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    bool manual_srgb = false;
  };

  struct PendingAlphaCovBake {
    ID3D12Resource* tex = nullptr;
    uint32_t alpha_slot = 0;
  };

  struct RetiredSlot {
    uint32_t slot = 0;
    uint64_t frame = 0;
  };

  struct FrameGeomRing {
    ID3D12Resource* inst_buf = nullptr;
    uint32_t* inst_mapped = nullptr;
    uint32_t inst_cap = 0;

    ID3D12Resource* geom_buf = nullptr;
    RtGeomMeta* geom_mapped = nullptr;
    uint32_t geom_cap = 0;
    uint32_t layer_count = 0;

    ID3D12Resource* xform_buf = nullptr;
    float* xform_mapped = nullptr;
    uint32_t xform_cap = 0;

    ID3D12Resource* alpha_buf = nullptr;
    RtAlphaMeta* alpha_mapped = nullptr;
    uint32_t alpha_cap = 0;

    struct GeomIbInfo {
      uint32_t ib_srv = 0x3FFFu;
      uint32_t ib_offset = 0;
      uint8_t has_ib = 0;
      uint8_t ib_is_32 = 0;
    };

    std::vector<uint32_t> geom_sbt_base;    // Only live ER geometry has a shader table entry.
    std::vector<uint16_t> geom_local_idx;   // per-geom local geometry index within its BLAS
    std::vector<uint64_t> geom_blas_va;     // per-geom native ER BLAS VA (0 = prop/non-native)
    std::vector<GeomIbInfo> geom_ib_info;   // per-geom cached CPU IB metadata (avoids reading WC geom_mapped)

    uint32_t inst_count = 0;
    uint32_t geom_count = 0;
    // Retained native instances form the tail of the combined TLAS, after live ER geometry and added props.
    std::vector<RtAlphaMeta> retained_alpha;
    uint32_t xform_count = 0;
    uint64_t frame = 0;
  };

  struct RetiredResource {
    ID3D12Resource* res = nullptr;
    uint64_t frame = 0;
  };

  void CollectRetiredLocked(uint64_t frame, std::vector<IUnknown*>* to_release);
  void EnsureBuffersSortedLocked();
  uint32_t ResolveBufferSrvLocked(uint64_t va, uint64_t* out_byte_offset, uint64_t* out_res_size);
  uint32_t ResolveAlphaTexSrvLocked(ID3D12Resource* tex);
  bool EnsureRingBuffersLocked(FrameGeomRing& slot, uint32_t need_inst, uint32_t need_geom, uint32_t need_xform,
                               uint64_t frame);
  bool EnsureAlphaRingBufferLocked(FrameGeomRing& slot, uint32_t need_geom, uint64_t frame);
  void ShutdownLocked(std::vector<IUnknown*>* to_release);

  mutable std::mutex gpu_mutex_;
  std::atomic<bool> ready_{false};
  ID3D12Device* device_ = nullptr;
  ID3D12DescriptorHeap* shared_heap_ = nullptr;  // shader-visible: [0..8191] bindless raw bufs, [8192..16383] pass ring
  uint32_t srv_inc_ = 0;
  std::atomic<uint32_t> pass_ring_cursor_{0};

  // Material snapshots and two-row cutout palette.
  ID3D12Resource* albedo_palette_ = nullptr;
  ID3D12DescriptorHeap* palette_rtv_heap_ = nullptr;
  ID3D12RootSignature* bake_rs_ = nullptr;
  ID3D12PipelineState* bake_pso_ = nullptr;
  bool palette_initialized_ = false;

  // Sun cbLight (b5) GPU readback helper (1x1 ps_6_5 -> 64 B UAV -> 6-slot READBACK ring; zero ER transitions).
  struct SunReadbackSlot {
    ID3D12Resource* buf = nullptr;
    const float* mapped = nullptr;
    uint64_t frame = 0;
    float shadow_color[3] = {1.0f, 1.0f, 1.0f};
    float pre_exposure = 1.0f;
    bool pending = false;
  };
  ID3D12RootSignature* sun_cap_rs_ = nullptr;
  ID3D12PipelineState* sun_cap_pso_ = nullptr;
  ID3D12Resource* sun_uav_buf_ = nullptr;  // 256 B DEFAULT (rest: COPY_SOURCE)
  SunReadbackSlot sun_rb_ring_[kUploadRingSlots]{};
  uint32_t sun_rb_cursor_ = 0;

  // Native ER tiled & hero local-light extractor (64x64 wave-reduced active mask + 64x1 ps_6_5 -> 64 x 112 B UAV).
  ID3D12Resource* hit_lights_buf_ = nullptr;  // 64 * 112 B DEFAULT (rest: ALL_SHADER_RESOURCE)
  ID3D12Resource* active_mask_buf_ = nullptr;  // 256 B DEFAULT (rest: UNORDERED_ACCESS)
  ID3D12DescriptorHeap* active_mask_cpu_heap_ = nullptr;  // non-shader-visible UAV for ClearUnorderedAccessViewUint
  ID3D12RootSignature* extract_rs_ = nullptr;
  ID3D12PipelineState* extract_pso_ = nullptr;
  ID3D12PipelineState* extract_mask_pso_ = nullptr;
  ID3D12Resource* extract_cb_ring_ = nullptr;
  uint8_t* extract_cb_mapped_ = nullptr;
  uint32_t extract_cb_cursor_ = 0;

  // Bindless slot allocators (protected by gpu_mutex_; tracked_alpha_texs_ mirrors membership under alpha_tex_mutex_
  // so OnResourceDestroyed skips gpu_mutex_ completely for unrelated textures).
  uint32_t next_bindless_slot_ = 0;
  std::vector<uint32_t> free_bindless_slots_;
  std::vector<RetiredSlot> retired_bindless_slots_;
  uint32_t next_alpha_slot_ = 0;
  std::vector<uint32_t> free_alpha_slots_;
  std::vector<RetiredSlot> retired_alpha_slots_;
  std::unordered_map<ID3D12Resource*, uint32_t> tex_to_alpha_slot_;
  std::vector<PendingAlphaCovBake> pending_alpha_bakes_;  // both rows of albedo_palette_ (protected by gpu_mutex_)
  mutable std::shared_mutex alpha_tex_mutex_;
  std::unordered_set<ID3D12Resource*> tracked_alpha_texs_;

  // VA -> buffer resource map (protected by buf_mutex_).
  struct BindlessBufInfo {
    uint32_t slot = 0xFFFFFFFFu;
    uint64_t size = 0;
  };
  struct ResolvedBufVa {
    uint32_t slot = 0xFFFFFFFFu;
    uint64_t offset = 0;
    uint64_t size = 0;
  };
  mutable std::shared_mutex buf_mutex_;
  std::vector<BufferRangeEntry> buffers_;  // prefix [0, sorted_buffer_count_) sorted by va_start
  size_t sorted_buffer_count_ = 0;
  size_t dead_buffer_count_ = 0;
  bool buffers_dirty_ = false;
  std::atomic<uint64_t> buf_create_gen_{1};         // incremented on OnBufferCreated so partial-miss BLASes retry once
  std::atomic<uint64_t> buf_destroy_gen_{1};        // incremented ONLY when a bindless raw buffer slot is destroyed
  std::unordered_map<ID3D12Resource*, BindlessBufInfo> res_to_bindless_;
  std::unordered_map<uint64_t, ResolvedBufVa> va_resolve_cache_;

  // Registered during model load, evicted on destruction of either resource. Protected by buf_mutex_.
  struct NativeBuffer {
    uint64_t va, size;
    std::vector<uint64_t> linked_indices;
  };
  struct NativeStream {
    ID3D12Resource* indices;
    ID3D12Resource* attributes;
    uint64_t vertex_va;
    uint32_t stride, count, index_count, index_size;
    bool operator==(const NativeStream&) const = default;
  };
  std::unordered_map<ID3D12Resource*, NativeBuffer> native_buffers_;
  std::unordered_map<uint64_t, NativeStream> native_streams_;
  std::atomic<uint64_t> native_generation_{0};
  void ForgetNativeBufferLocked(ID3D12Resource* res);
  uint64_t ResolveNativeStreamLocked(const BlasGeomSrc& src, RtGeomMeta& meta);

  // Native ER BLAS VA -> geometries + cached RtGeomMeta (protected by blas_mutex_).
  struct NativeBlasEntry {
    std::vector<BlasGeomSrc> geoms;
    mutable std::vector<RtGeomMeta> cached_metas;
    mutable std::vector<uint64_t> attribute_vas;
    mutable uint64_t cached_native_generation = 0;
    mutable std::vector<FrameGeomRing::GeomIbInfo> cached_ib_info;
    mutable uint64_t cached_destroy_gen = 0;
    mutable uint64_t cached_create_gen = 0;
    mutable uint32_t cached_resolved_geoms = 0;
    mutable bool cached_fully_resolved = false;
  };
  void UploadShadowRecords(ID3D12GraphicsCommandList* cmd, FrameGeomRing& ring);
  mutable std::shared_mutex blas_mutex_;
  std::unordered_map<uint64_t, NativeBlasEntry> native_blas_;
  std::set<uint64_t> native_blas_vas_;  // ordered mirror for O(log N) OnResourceDestroyed range eviction
  std::unordered_set<uint64_t> opaque_blas_;  // native BLASes verified 100% kOpaque (zero AnyHit shaders)
  std::set<uint64_t> opaque_blas_vas_;        // ordered mirror for O(log N) OnResourceDestroyed range eviction

  // Cached RtGeomMeta + xforms for RtPropBlas individual props & multi-geom chunks (protected by gpu_mutex_).
  struct PropBlasCacheEntry {
    std::vector<RtGeomMeta> metas;  // xf_idx relative to 0 (or 0xFFFF if !has_rot)
    std::vector<float> xforms;      // 12 floats per has_rot geometry
    uint64_t destroy_gen = 0;
    uint64_t create_gen = 0;
    uint32_t resolved_geoms = 0;
    uint64_t last_used_frame = 0;
    bool fully_resolved = false;
  };
  std::unordered_map<uint64_t, PropBlasCacheEntry> prop_blas_cache_;  // keyed by monotonic RtPropBlas geom_uid

  // Reusable per-frame scratch buffers (protected by gpu_mutex_).
  std::vector<uint32_t> scratch_inst_bases_;
  std::vector<RtGeomMeta> scratch_metas_;
  std::vector<RtLayerSet> scratch_layers_;
  std::array<uint16_t, kMaterialSlots * 2> scratch_layer_ids_{};
  std::vector<float> scratch_xforms_;
  std::vector<RtAlphaMeta> scratch_alpha_out_;
  // Slot retirement is tracked individually so unrelated texture/buffer streaming cannot drop a shadow.
  std::array<std::atomic<uint64_t>, kMaxBindlessRawBufs + kMaxBindlessAlphaTexs> shadow_slot_retired_{};
  std::vector<uint32_t> sbt_parse_stamp_;
  std::vector<RtAlphaMeta> sbt_cached_alpha_;
  std::vector<uint8_t> sbt_cached_opaque_;
  std::vector<uint8_t> scratch_sbt_copy_;
  uint32_t sbt_parse_gen_ = 0;
  struct BlasOpaqueSlot {
    uint64_t va = 0;
    uint32_t gen = 0;
    uint8_t all_opaque = 0;
  };
  std::vector<BlasOpaqueSlot> scratch_blas_opaque_table_;
  std::vector<uint32_t> scratch_blas_opaque_used_;
  uint32_t blas_opaque_gen_ = 0;

  // One snapshot per source and interpretation. Slot zero is reserved for missing maps.
  mutable std::shared_mutex mat_mutex_;
  std::unordered_map<ID3D12Resource*, std::array<uint32_t, 2>> texture_handles_;
  std::deque<RetiredSlot> retired_maps_;
  uint32_t next_map_slot_ = 1;
  std::vector<PendingMaterialMap> pending_bakes_;
  std::array<std::atomic<uint32_t>, kMaterialSlots> published_maps_{};
  std::array<ID3D12Resource*, kMaterialSlots> material_maps_{};  // GPU mutex, lazy persistent SRVs

  // Per-frame geometry upload ring + fixed GPU DEFAULT-heap mirror (protected by gpu_mutex_).
  FrameGeomRing geom_ring_[kUploadRingSlots]{};
  uint32_t active_geom_slot_ = 0;
  bool has_geom_slot_ = false;
  ID3D12Resource* gpu_inst_buf_ = nullptr;        // (4 + kMaxGpuInsts) * 4 B (rest: ALL_SHADER_RESOURCE)
  ID3D12Resource* gpu_geom_buf_ = nullptr;        // geometry followed by layer sets (rest: ALL_SHADER_RESOURCE)
  ID3D12Resource* gpu_xform_buf_ = nullptr;   // kMaxGpuXforms * 48 B (rest: ALL_SHADER_RESOURCE)
  ID3D12Resource* gpu_alpha_buf_ = nullptr;   // kMaxGpuGeoms * 32 B (rest: ALL_SHADER_RESOURCE)
  uint64_t last_gpu_upload_frame_ = 0;
  uint64_t last_alpha_upload_frame_ = 0;
  bool has_gpu_table_ = false;
  std::vector<RetiredResource> retired_res_;

  // Sun & native ER local-light parameters (protected by light_mutex_).
  struct HeroLightEntry {
    RtHitLight light = {};
    uint64_t last_seen_frame = 0;
  };
  mutable std::mutex light_mutex_;
  RtHitSunParams sun_params_ = {};
  std::vector<HeroLightEntry> hero_cache_;
  uint64_t hero_frame_ = 0;
  uint64_t last_extract_frame_ = 0;
  uint64_t last_tile_extract_frame_ = 0;
  uint32_t active_hit_lights_ = 0;
};

}  // namespace erdlss
