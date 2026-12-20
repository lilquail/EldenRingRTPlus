// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_prop_capture.hpp"

#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

#include "cmd_state.hpp"
#include "cpu_prof.hpp"
#include "d3d12_util.hpp"
#include "descriptors.hpp"
#include "rt_hit_scene_internal.hpp"

namespace erdlss {

using namespace reshade::api;

void RtPropCmdCache::FlushDraws(RtPropBlas& prop_blas, bool profile_cpu) {
  if (draws.empty()) return;
  LARGE_INTEGER t0 = {};
  if (profile_cpu) QueryPerformanceCounter(&t0);
  {
    ScopedCpuProf rec_prof(CpuBucket::kCapRecord);
    prop_blas.RecordDrawsMove(draws_frame, draws, /*skip_dyn_ib_check=*/true);
  }
  if (profile_cpu) {
    LARGE_INTEGER t1 = {};
    QueryPerformanceCounter(&t1);
    if (t1.QuadPart > t0.QuadPart) prop_blas.AddCaptureTicks(static_cast<uint64_t>(t1.QuadPart - t0.QuadPart));
  }
  draws.clear();
}

void RtPropCmdCache::Cleanup(RtPropBlas& prop_blas, bool flush_draws, bool profile_cpu) {
  if (flush_draws) {
    FlushDraws(prop_blas, profile_cpu);
  } else {
    draws.clear();
  }
  if (!maps.empty()) {
    const D3D12_RANGE zero_written = {0, 0};
    for (const MappedUpload& m : maps) {
      if (m.res != nullptr) m.res->Unmap(0, &zero_written);
    }
    maps.clear();
  }
}

void RtPropCmdCache::ResetPreserveCapacity() {
  mat_pipe = 0;
  mat = {};
  last_dyn_ib_va = 0;
  last_dyn_ib = false;
  maps.clear();
  b4_buf.clear();
  b5_buf.clear();
  draws.clear();
  draws_frame = 0;
}

const uint8_t* RtPropCmdCache::MapUploadCached(resource buf, uint64_t offset, uint64_t size) {
  if (buf.handle == 0 || size == 0) return nullptr;
  auto* const native = reinterpret_cast<ID3D12Resource*>(buf.handle);
  for (const MappedUpload& m : maps) {
    if (m.res == native) {
      return (offset <= m.size && size <= m.size - offset) ? (m.ptr + offset) : nullptr;
    }
  }
  D3D12_HEAP_PROPERTIES hp = {};
  if (FAILED(native->GetHeapProperties(&hp, nullptr)) || hp.Type != D3D12_HEAP_TYPE_UPLOAD) return nullptr;
  const uint64_t width = native->GetDesc().Width;
  if (offset > width || size > width - offset) return nullptr;
  void* ptr = nullptr;
  if (FAILED(native->Map(0, nullptr, &ptr)) || ptr == nullptr) return nullptr;
  const auto* const bytes = static_cast<const uint8_t*>(ptr);
  maps.push_back({native, bytes, width});
  return bytes + offset;
}

namespace {

using hit_scene_internal::PackHalf2;

struct DrawMaterial {
  RtMaterialBinding binding;
  float tint[3] = {1, 1, 1};
  int color_slot = -1;

  RtMaterialBinding ForInstance(const uint8_t* b4) const {
    RtMaterialBinding m = binding;
    if (!m.color) return {};
    float mul[3] = {1, 1, 1};
    if (color_slot >= 0) std::memcpy(mul, b4 + (9 + color_slot) * 16, sizeof(mul));
    m.tint_rg = PackHalf2(mul[0] * tint[0], mul[1] * tint[1]);
    m.tint_b = hit_scene_internal::FloatToHalf(mul[2] * tint[2]);
    return m;
  }
};

DrawMaterial ReadDrawMaterial(device* dev, const CmdState& state, const Descriptors& descriptors,
                              RtPropCmdCache& cache, RtHitScene* scene, uint32_t stride) {
  using S = RtPropShader;
  const auto& layout = cache.mat;
  const auto shader = layout.shader;
  const RtPropMaps maps = PropMaps(shader);
  const bool uv_pair = shader == S::kMb4Ch2MaskAN;
  const uint32_t uv_bytes = (uv_pair || RtVertexWeights(shader)) ? 8u : 4u;
  if (!scene || !scene->ready() || !maps.count || !layout.uv_offset ||
      layout.pos_offset + layout.uv_offset + uv_bytes > stride || (stride | layout.uv_offset) % 4u != 0) return {};

  const auto inputs = descriptors.FindPropPixelInputs(dev, state.gfx_layout, state.gfx_tables,
                                                       state.gfx_table_count, maps.registers);
  auto read = [&](const buffer_range& range, uint32_t row, float* dst, uint32_t count) {
    const uint32_t bytes = count * sizeof(float);
    if (!range.buffer.handle || range.size < row * 16u + bytes) return false;
    const bool pad16 = bytes < 16u && range.size >= row * 16u + 16u;
    const auto* src = cache.MapUploadCached(range.buffer, range.offset + row * 16u, pad16 ? 16u : bytes);
    if (!src) return false;
    if (pad16 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
      alignas(16) uint8_t tmp[16];
      const __m128i v = _mm_stream_load_si128(reinterpret_cast<const __m128i*>(src));
      _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v);
      std::memcpy(dst, tmp, bytes);
    } else {
      StreamCopyFromWc(dst, src, bytes);
    }
    return true;
  };

  DrawMaterial draw;
  auto& m = draw.binding;
  m.uv_offset = layout.uv_offset;
  m.shader = shader;
  float scroll[8] = {1, 1, 0, 0, 1, 1, 0, 0};
  float tile[Descriptors::kPropTextures * 4] = {};
  const auto& [b1, b2, b3] = inputs.constants;
  if (inputs.scroll.buffer.handle && !read(inputs.scroll, 0, scroll, uv_pair ? 8u : 4u)) return {};
  if (!read(b1, 0, tile, maps.registers * 4)) return {};
  if (!read(b3, 0, draw.tint, 3)) return {};  // FC_DifMapMulCol
  float dyn[4] = {};
  if (!read(b2, 0, dyn, 4)) return {};
  if (dyn[3] >= 0 && dyn[3] < 4) draw.color_slot = static_cast<int>(dyn[3]);

  auto texture = [&](int reg, RtMapType type, bool second = false) -> RtMapBinding {
    if (reg < 0 || !inputs.textures[reg].handle) return {};
    const auto res = dev->get_resource_from_view(inputs.textures[reg]);
    const uint32_t handle = scene->AcquireMaterialMap(reinterpret_cast<ID3D12Resource*>(res.handle), type);
    return hit_scene_internal::BindPropMap(handle, scroll + (second ? 4 : 0), tile + reg * 4);
  };

  const bool packed = maps.surfaces[0] < 0;
  const auto color = texture(maps.colors[0], packed ? RtMapType::kLinear : RtMapType::kColor, uv_pair);
  const auto surface = texture(maps.surfaces[0], RtMapType::kLinear, uv_pair);
  if (!color.handle) return {};
  m.color = color.handle;
  m.color_scale = color.scale;
  m.color_bias = color.bias;
  m.surface = surface.handle;
  m.surface_scale = surface.scale;
  m.surface_bias = surface.bias;

  if (packed || shader == S::kAmsn) {
    float variant[3] = {};
    if (!read(packed ? b3 : b2, packed ? 9 : 17, variant, 3)) return {};
    m.variant_rg = PackHalf2(variant[0], variant[1]);
    m.variant_b = hit_scene_internal::FloatToHalf(variant[2]);
    if (shader == S::kCheapC) {
      float params[2] = {};
      if (!read(b3, 10, params, 2)) return {};
      m.surface_scale = PackHalf2(params[0], params[1]);  // threshold and green mix, no surface map
    }
  } else if (maps.count > 1 || maps.mask >= 0 || maps.overlay >= 0) {
    if (!m.surface) return {};
    RtLayerSet layers;
    for (uint32_t i = 1; i < maps.count; ++i) {
      layers.colors[i - 1] = texture(maps.colors[i], RtMapType::kColor, uv_pair);
      layers.surfaces[i - 1] = texture(maps.surfaces[i], RtMapType::kLinear, uv_pair);
      if (!layers.colors[i - 1].handle || !layers.surfaces[i - 1].handle) return {};
    }
    layers.mask = texture(maps.mask, RtMapType::kLinear);
    layers.detail = texture(maps.detail, RtMapType::kLinear);
    layers.overlay = texture(maps.overlay, RtMapType::kColor);
    if ((maps.mask >= 0 && !layers.mask.handle) || (maps.detail >= 0 && !layers.detail.handle) ||
        (maps.overlay >= 0 && !layers.overlay.handle)) return {};

    float params[8] = {};
    if (shader == S::kMb4FarAN) {
      // The far LOD blends four tints on one diffuse map, with one shared smoothness.
      float palette[16] = {};
      if (!read(b3, 9, palette, 16) || !read(b2, 17, params, 3)) return {};
      constexpr int rows[] = {12, 10, 9, 11};
      for (int i = 0; i < 4; ++i) {
        const auto* rgb = palette + (rows[i] - 9) * 4;
        layers.palette[i][0] = PackHalf2(rgb[0], rgb[1]);
        layers.palette[i][1] = hit_scene_internal::FloatToHalf(rgb[2]);
      }
      layers.sharp_xy = PackHalf2(params[0], params[1]);
      layers.sharp_z_strength = PackHalf2(params[2], 0);
    } else if (shader == S::kMb4MaskAN || uv_pair) {
      if (!read(b2, 17, params, 5)) return {};
      layers.sharp_xy = PackHalf2(params[0], params[2]);
      layers.sharp_z_strength = PackHalf2(params[3], params[4]);
    } else {
      if (!read(b3, 9, params, maps.mask >= 0 ? 8u : 4u)) return {};
      if (maps.mask >= 0) {
        layers.sharp_xy = PackHalf2(params[0], params[4]);
        layers.sharp_z_strength = maps.count == 4 ? PackHalf2(params[5], params[6]) : PackHalf2(0, params[5]);
      } else {
        layers.sharp_xy = shader == S::kMb3 ? PackHalf2(params[1], params[0]) : PackHalf2(params[0], 0);
        layers.overlay_amount = shader == S::kOverlayAN ? params[1] : params[2];
      }
    }
    m.layers = std::make_shared<const RtLayerSet>(layers);
  }
  return draw;
}

}  // namespace

const RtPropBoundVb* RtPropCaptureDraw::StaticPropVertices(const RtPropMaterialInfo& mat) const {
  if (mat.pos_slot >= std::size(vbs)) return nullptr;
  const auto& vb = vbs[mat.pos_slot];
  if (vb.va == 0 || vb.stride < 12 || vb.avail < 36) return nullptr;

  // AEG230_990 is the non-shadow-casting cavern sky shell in m12_02, m12_05 and m12_07.
  // The G-buffer draw has no asset name. Match its single FLVER face set and packed
  // 16-byte-aligned index/vertex streams before it can enter any retained or merged BLAS.
  constexpr uint32_t kIndices = 66675, kVertices = 11427, kStride = 28;
  if (index_count == kIndices && mat.shader == RtPropShader::kOverlayN && first_index == 0 &&
      vertex_offset == 0 && index_size == 2 && mat.pos_offset == 0 && vb.stride == kStride) {
    const uint32_t index_bytes = AlignUp32(kIndices * index_size, 16);
    const uint32_t vertex_bytes = AlignUp32(kVertices * kStride, 16);
    if (vb.va == index_va + index_bytes && vb.avail == vertex_bytes && index_avail == index_bytes + vertex_bytes)
      return nullptr;
  }
  return &vb;
}

void CapturePropForBlas(command_list* cmd_list, RtPropCmdCache& cache, const RtPropCaptureDraw& draw,
                        const RtPropCaptureHost& host) {
  if (cmd_list == nullptr || host.prop_blas == nullptr || host.lookup_material == nullptr) return;
  if (draw.index_count < 3 || (draw.index_count % 3) != 0 || draw.instance_count == 0 || draw.first_instance != 0 ||
      draw.index_va == 0 || (draw.index_size != 2 && draw.index_size != 4))
    return;
  // Fast O(1) rejection of all non-G-buffer draws (shadow maps, depth prepass, forward, post, UI) before any locks.
  if (draw.main_depth == 0 || draw.pipeline == 0 || draw.bound_rt_count != 5 || draw.bound_dsv_res != draw.main_depth)
    return;

  ScopedCpuProf prof_cap(CpuBucket::kPropCap);
  struct CapPhaseTimer {
    bool active;
    CpuBucket cur;
    uint64_t t0;
    uint64_t acc[4] = {};
    bool saw[4] = {};
    explicit CapPhaseTimer(bool on) : active(on), cur(CpuBucket::kCapLookup), t0(on ? CpuProfiler::NowTsc() : 0) {}
    void Switch(CpuBucket next) {
      if (!active) return;
      const uint64_t now = CpuProfiler::NowTsc();
      const size_t idx = static_cast<size_t>(cur) - static_cast<size_t>(CpuBucket::kCapLookup);
      if (now > t0) acc[idx] += (now - t0);
      saw[idx] = true;
      cur = next;
      t0 = now;
    }
    ~CapPhaseTimer() {
      if (!active) return;
      const uint64_t now = CpuProfiler::NowTsc();
      const size_t idx = static_cast<size_t>(cur) - static_cast<size_t>(CpuBucket::kCapLookup);
      if (now > t0) acc[idx] += (now - t0);
      saw[idx] = true;
      auto& p = GlobalCpuProfiler();
      for (size_t i = 0; i < 4; ++i) {
        if (saw[i]) p.Record(static_cast<CpuBucket>(static_cast<size_t>(CpuBucket::kCapLookup) + i), acc[i], 1);
      }
    }
  } phase_timer(GlobalCpuProfiler().Enabled());

  LARGE_INTEGER cap_t0 = {};
  if (host.profile_cpu) QueryPerformanceCounter(&cap_t0);
  struct CapTimerGuard {
    bool active;
    RtPropBlas* prop_blas;
    LARGE_INTEGER t0;
    ~CapTimerGuard() {
      if (!active) return;
      LARGE_INTEGER t1 = {};
      QueryPerformanceCounter(&t1);
      if (t1.QuadPart > t0.QuadPart) prop_blas->AddCaptureTicks(static_cast<uint64_t>(t1.QuadPart - t0.QuadPart));
    }
  } cap_guard{host.profile_cpu, host.prop_blas, cap_t0};

  // Per-CL material cache: avoids material mutex shared_lock + hash lookup on consecutive draws using the same PSO.
  if (cache.mat_pipe != draw.pipeline) {
    cache.mat_pipe = draw.pipeline;
    cache.mat = {};
    host.lookup_material(draw.pipeline, &cache.mat);
  }

  if (!(host.include_terrain ? cache.mat.eligible_terrain : cache.mat.eligible_base)) return;
  const auto* const vertices = draw.StaticPropVertices(cache.mat);
  if (!vertices) return;
  const RtPropBoundVb& vb = *vertices;
  const uint16_t pos_offset = cache.mat.pos_offset;
  const bool is_terrain_blend = !cache.mat.eligible_base && cache.mat.eligible_terrain;
  const bool has_dither_fade = cache.mat.has_dither_fade;

  device* const dev = cmd_list->get_device();
  if (draw.index_va != cache.last_dyn_ib_va) {
    cache.last_dyn_ib_va = draw.index_va;
    cache.last_dyn_ib = host.prop_blas->IsDynamicIb(draw.index_va);
  }
  if (cache.last_dyn_ib) return;  // ER already animates/refits this FLVER in native RT

  CmdState* const state = GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0) return;

  // Single-shot lookup of VS b4, b5, and b10 from ER's material descriptor table.
  buffer_range b4_range = {}, b5_range = {}, b10_range = {};
  descriptors->FindVsMaterialCbs(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, &b4_range,
                                 &b5_range, &b10_range);
  if (b4_range.buffer == 0 || b4_range.size < 208u) return;
  const uint32_t max_b4_insts = static_cast<uint32_t>((std::min)(b4_range.size / 208u, uint64_t{315}));
  const uint32_t count = (std::min)({draw.instance_count, 256u, max_b4_insts});
  if (count == 0) return;

  const bool has_b5 = b5_range.buffer != 0 && b5_range.size >= 48u;
  const bool have_b4_next = (draw.instance_count == 1 && count == 1 && b4_range.size >= 416u);
  const uint64_t b4_map_bytes = have_b4_next ? 416u : static_cast<uint64_t>(count) * 208u;
  const uint64_t b5_map_bytes = has_b5 ? (std::min)(b5_range.size, uint64_t{1365u * 48u}) : 0u;

  // Resolve cached upload-heap CPU pointers (mapped once per command list, unmapped on Close/Reset/Destroy).
  phase_timer.Switch(CpuBucket::kCapMap);
  const bool b10_pad16 = b10_range.buffer != 0 && b10_range.size >= 16u;
  const uint8_t* b10_ptr = (b10_range.buffer != 0 && b10_range.size >= sizeof(int32_t))
                               ? cache.MapUploadCached(b10_range.buffer, b10_range.offset,
                                                       b10_pad16 ? 16u : sizeof(int32_t))
                               : nullptr;
  const uint8_t* b4_src = cache.MapUploadCached(b4_range.buffer, b4_range.offset, b4_map_bytes);
  if (b4_src == nullptr) return;
  const uint8_t* b5_src = has_b5 ? cache.MapUploadCached(b5_range.buffer, b5_range.offset, b5_map_bytes) : nullptr;

  phase_timer.Switch(CpuBucket::kCapRead);
  // ER's g_InstanceIndexBuffer (t25) is in DEFAULT heap, while cbInstanceData (b4) is sized per draw with b10 == 0.
  if (b10_ptr != nullptr) {
    int32_t idx_offset = 0;
    if (b10_pad16 && (reinterpret_cast<uintptr_t>(b10_ptr) & 15u) == 0) {
      alignas(16) uint8_t tmp[16];
      _mm_store_si128(reinterpret_cast<__m128i*>(tmp),
                      _mm_stream_load_si128(reinterpret_cast<const __m128i*>(b10_ptr)));
      std::memcpy(&idx_offset, tmp, sizeof(idx_offset));
    } else {
      std::memcpy(&idx_offset, b10_ptr, sizeof(idx_offset));
    }
    if (idx_offset != 0) return;
  }

  // Stream-copy b4 ONCE from write-combined (WC) upload memory into L1-cached scratch via SSE4.1 MOVNTDQA.
  if (cache.b4_buf.size() < b4_map_bytes) cache.b4_buf.resize(static_cast<size_t>(b4_map_bytes));
  StreamCopyFromWc(cache.b4_buf.data(), b4_src, static_cast<size_t>(b4_map_bytes));
  const uint8_t* const b4_bytes = cache.b4_buf.data();

  // Reject multi-bone breakable/articulated props (fences, crates, barrels, doors, windmills) whose cbObjMatrix (b5)
  // holds >1 bone per instance: raw FLVER vertex positions are bone-local and would collapse onto bone 0.
  int32_t obj_bases[256] = {};
  uint32_t min_b5_slot = UINT32_MAX;
  uint32_t max_b5_slot = 0;
  for (uint32_t k = 0; k < count; ++k) {
    int32_t ob = -1;
    std::memcpy(&ob, b4_bytes + static_cast<size_t>(k) * 208u + 64u, sizeof(ob));
    obj_bases[k] = ob;
    if (b5_src != nullptr && ob >= 0 && static_cast<uint64_t>(ob + 1) * 48u <= b5_map_bytes) {
      const uint32_t u = static_cast<uint32_t>(ob);
      if (u < min_b5_slot) min_b5_slot = u;
      if (u > max_b5_slot) max_b5_slot = u;
    }
  }
  const bool single_bone = RtPropBlas::IsSingleBoneObjMatrixLayout(draw.instance_count, b4_range.size,
                                                                   has_b5 ? b5_range.size : 0, obj_bases, count);
  if (!single_bone) return;

  // Stream-copy ONLY the active slice of b5 from WC upload memory into L1-cached scratch.
  const uint8_t* b5_slice = nullptr;
  uint32_t b5_slice_base = 0;
  uint32_t b5_slice_slots = 0;
  if (b5_src != nullptr && min_b5_slot <= max_b5_slot) {
    const uint32_t total_slots = static_cast<uint32_t>(b5_map_bytes / 48u);
    const uint32_t extra = (draw.instance_count == 1 && count == 1) ? 5u : 1u;
    const uint32_t end_slot = (std::min)(max_b5_slot + extra, total_slots);
    if (end_slot > min_b5_slot) {
      const size_t slice_bytes = static_cast<size_t>(end_slot - min_b5_slot) * 48u;
      if (cache.b5_buf.size() < slice_bytes) cache.b5_buf.resize(slice_bytes);
      StreamCopyFromWc(cache.b5_buf.data(), b5_src + static_cast<size_t>(min_b5_slot) * 48u, slice_bytes);
      b5_slice = cache.b5_buf.data();
      b5_slice_base = min_b5_slot;
      b5_slice_slots = end_slot - min_b5_slot;
    }
  }

  float cam[3] = {};
  const bool cam_ok = host.read_camera_pos != nullptr && host.read_camera_pos(cam);
  // Coarse pre-filter includes +40 m margin so a 1-frame TAA lag across a 16/32 m origin snap never drops near-edge
  // props; PrepareForTlas enforces the exact range using origin-synced `eff_cam`. max_d <= 0 means All (no pre-filter).
  const float max_d = host.prop_blas->MaxDistance();
  const bool filter_range = cam_ok && max_d > 0.0f;
  if (!cache.draws.empty() && cache.draws_frame != host.frame) {
    phase_timer.Switch(CpuBucket::kCapRecord);
    cache.FlushDraws(*host.prop_blas, host.profile_cpu);
    phase_timer.Switch(CpuBucket::kCapRead);
  }
  cache.draws_frame = host.frame;

  // Filter instances in L1-cached scratch BEFORE touching pixel material descriptors / WC CBs so draws rejected by
  // b5 cross-checks, dither fade, or range skip ReadDrawMaterial + ReShade view lookups completely.
  struct ValidInst {
    uint32_t k = 0;
    float xform[12] = {};
  };
  ValidInst valid[256];
  uint32_t valid_n = 0;
  for (uint32_t k = 0; k < count; ++k) {
    const uint8_t* const b4_k = b4_bytes + static_cast<size_t>(k) * 208u;
    // Skip minor dithered LOD crossfade partner (b4[k]+0x70 = ditherFadeAlpha in (0, 0.5)) only on dither-capable
    // _Gbuf_[A] pixel shaders (FC_DitherEnable) so LOD1 and LOD2 [cheap_A] never stack as overlapping opaque BLASes.
    if (has_dither_fade) {
      float dither_alpha = 1.0f;
      std::memcpy(&dither_alpha, b4_k + 0x70u, sizeof(dither_alpha));
      if (std::isfinite(dither_alpha) && dither_alpha > 0.001f && dither_alpha < 0.5f) continue;
    }

    float b4[16] = {};
    std::memcpy(b4, b4_k, sizeof(b4));
    float xform[12] = {};
    std::memcpy(xform, b4, sizeof(xform));
    // Cross-check against cbObjMatrix (VS b5) at obj_base = asint(b4[16]): genuine single-part rigid props have
    // b5[obj_base] matching b4[k] (translation and 3x3).
    if (b5_src != nullptr) {
      const int32_t obj_base = obj_bases[k];
      if (obj_base < 0 || b5_slice == nullptr || static_cast<uint32_t>(obj_base) < b5_slice_base) continue;
      const uint32_t rel_slot = static_cast<uint32_t>(obj_base) - b5_slice_base;
      if (rel_slot >= b5_slice_slots) continue;
      const uint8_t* const b5_k = b5_slice + static_cast<size_t>(rel_slot) * 48u;
      float b5[12] = {};
      std::memcpy(b5, b5_k, sizeof(b5));
      const float ex = b5[3] - b4[3], ey = b5[7] - b4[7], ez = b5[11] - b4[11];
      if (ex * ex + ey * ey + ez * ez > 0.01f) continue;
      bool rot_ok = true;
      for (int r = 0; r < 3 && rot_ok; ++r) {
        for (int c = 0; c < 3; ++c) {
          if (std::fabs(b5[r * 4 + c] - b4[r * 4 + c]) > 0.05f) {
            rot_ok = false;
            break;
          }
        }
      }
      if (!rot_ok) continue;
      if (draw.instance_count == 1 && count == 1) {
        const uint32_t avail_slots = (std::min)(b5_slice_slots - rel_slot, 5u);
        if (avail_slots >= 2u) {
          float b5_slots[5 * 12] = {};
          std::memcpy(b5_slots, b5_k, static_cast<size_t>(avail_slots) * 48u);
          float b4_next[20] = {};
          int32_t b4_next_base = -1;
          if (have_b4_next) {
            std::memcpy(b4_next, b4_bytes + 208u, sizeof(b4_next));
            std::memcpy(&b4_next_base, &b4_next[16], sizeof(b4_next_base));
          }
          if (RtPropBlas::HasMultiBoneSingleInstanceLayout(b5_slots, avail_slots, have_b4_next ? b4_next : nullptr,
                                                           b4_next_base)) {
            continue;
          }
        }
      }
      std::memcpy(xform, b5, sizeof(xform));
    }
    if (filter_range) {
      const float dx = xform[3] - cam[0], dy = xform[7] - cam[1], dz = xform[11] - cam[2];
      if (!RtPropBlas::WithinCoarseCaptureRange(max_d, dx * dx + dy * dy + dz * dz)) continue;
    }
    ValidInst& vi = valid[valid_n++];
    vi.k = k;
    std::memcpy(vi.xform, xform, sizeof(xform));
  }
  if (valid_n == 0) return;

  const DrawMaterial material = ReadDrawMaterial(dev, *state, *descriptors, cache, host.hit_scene, vb.stride);

  for (uint32_t v = 0; v < valid_n; ++v) {
    const uint8_t* const b4_k = b4_bytes + static_cast<size_t>(valid[v].k) * 208u;
    PropDrawRecord rec;
    rec.key.vb_va = vb.va;
    rec.key.ib_va = draw.index_va;
    rec.key.first_index = draw.first_index;
    rec.key.index_count = draw.index_count;
    rec.key.vertex_offset = draw.vertex_offset;
    rec.key.vb_stride = vb.stride;
    rec.key.ib_size = draw.index_size;
    rec.key.pos_offset = pos_offset;
    rec.vb_avail = vb.avail;
    rec.ib_avail = draw.index_avail;
    std::memcpy(rec.transform, valid[v].xform, sizeof(rec.transform));
    rec.is_terrain_blend = is_terrain_blend;
    rec.material = material.ForInstance(b4_k);
    cache.draws.push_back(std::move(rec));
  }
  if (cache.draws.size() >= 256u) {
    phase_timer.Switch(CpuBucket::kCapRecord);
    host.prop_blas->RecordDrawsMove(host.frame, cache.draws, /*skip_dyn_ib_check=*/true);
  }
}

}  // namespace erdlss
