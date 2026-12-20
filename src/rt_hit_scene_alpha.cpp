// RtHitScene SBT alpha-cutout table parsing and bindless alpha texture SRV management.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <smmintrin.h>
#include "rt_hit_scene_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "cpu_prof.hpp"
#include "descriptors.hpp"
#include "rt_pipeline.hpp"

namespace erdlss {
using namespace hit_scene_internal;

namespace {

// Stream-reads 16-byte-aligned blocks from write-combined D3D12 upload heaps via SSE4.1 MOVNTDQA so SBT/CB parsing
// does not stall on uncacheable scalar loads. Falls back cleanly to memcpy for unaligned test buffers.
inline void StreamReadWc(void* dst, const void* src, size_t bytes) {
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  if (bytes >= 16u && (reinterpret_cast<uintptr_t>(s) & 15u) == 0) {
    size_t i = 0;
    while (i + 16u <= bytes) {
      const __m128i v = _mm_stream_load_si128(reinterpret_cast<const __m128i*>(s + i));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), v);
      i += 16u;
    }
    if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
  } else {
    std::memcpy(d, s, bytes);
  }
}

struct SbtRecKey {
  uint64_t w[7] = {};  // 32B shader identifier + 24B (tbl0, tbl1, tbl2)
  bool operator==(const SbtRecKey& o) const = default;
};
struct SbtRecKeyHash {
  size_t operator()(const SbtRecKey& k) const noexcept {
    uint64_t h = k.w[0] * 0x9E3779B97F4A7C15ull ^ k.w[4] * 0xBF58476D1CE4E5B9ull;
    h ^= k.w[5] * 0x94D049BB133111EBull ^ k.w[6] * 0x517CC1B727220A95ull;
    h ^= k.w[1] ^ k.w[2] ^ k.w[3];
    return static_cast<size_t>(h ^ (h >> 33));
  }
};
struct CachedParsedSbt {
  RtAlphaMeta meta = {};
  uint8_t is_opaque = 0;
};

// Reusable generation-stamped flat open-addressing cache (O(1) Reset, zero per-frame heap alloc/free).
template <typename Key, typename Val, typename Hash>
struct FlatGenMap {
  struct Slot {
    Key key{};
    Val val{};
    uint32_t gen = 0;
  };
  std::vector<Slot> slots;
  uint32_t mask = 0;
  uint32_t count = 0;
  uint32_t gen = 0;

  void Reset(size_t min_cap = 256) {
    if (slots.empty()) {
      size_t cap = 64;
      while (cap < min_cap) cap <<= 1;
      slots.resize(cap);
      mask = static_cast<uint32_t>(cap - 1u);
    }
    count = 0;
    if (++gen == 0u) {
      for (auto& s : slots) s.gen = 0u;
      gen = 1u;
    }
  }

  void Grow() {
    const size_t new_cap = slots.size() * 2u;
    std::vector<Slot> next(new_cap);
    const uint32_t new_mask = static_cast<uint32_t>(new_cap - 1u);
    Hash h;
    for (const auto& s : slots) {
      if (s.gen != gen) continue;
      uint32_t idx = static_cast<uint32_t>(h(s.key)) & new_mask;
      while (next[idx].gen == gen) idx = (idx + 1u) & new_mask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = new_mask;
  }

  const Val* Find(const Key& k) const {
    Hash h;
    uint32_t idx = static_cast<uint32_t>(h(k)) & mask;
    while (slots[idx].gen == gen) {
      if (slots[idx].key == k) return &slots[idx].val;
      idx = (idx + 1u) & mask;
    }
    return nullptr;
  }

  void Insert(const Key& k, const Val& v) {
    if ((count + 1u) * 2u > slots.size()) Grow();
    Hash h;
    uint32_t idx = static_cast<uint32_t>(h(k)) & mask;
    while (slots[idx].gen == gen) {
      if (slots[idx].key == k) {
        slots[idx].val = v;
        return;
      }
      idx = (idx + 1u) & mask;
    }
    slots[idx] = {k, v, gen};
    ++count;
  }
};

struct U64Hash {
  size_t operator()(uint64_t k) const noexcept {
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDull;
    k ^= k >> 33;
    return static_cast<size_t>(k);
  }
};

struct CachedUvView {
  uint32_t srv = 0xFFFFFFFFu;
  uint64_t off = 0;
  uint64_t sz = 0;
};

}  // namespace

uint32_t RtHitScene::ResolveAlphaTexSrvLocked(ID3D12Resource* tex) {
  if (tex == nullptr || shared_heap_ == nullptr || device_ == nullptr) return 0x3FFFu;
  auto it = tex_to_alpha_slot_.find(tex);
  if (it != tex_to_alpha_slot_.end()) return it->second;

  const D3D12_RESOURCE_DESC d = tex->GetDesc();
  if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width == 0 || d.Height == 0 || d.DepthOrArraySize > 6)
    return 0x3FFFu;
  DXGI_FORMAT srv_fmt = DXGI_FORMAT_UNKNOWN;
  if (!ResolveAlphaTexSrvFormat(d.Format, &srv_fmt)) return 0x3FFFu;

  uint32_t slot = 0x3FFFu;
  if (!free_alpha_slots_.empty()) {
    slot = free_alpha_slots_.back();
    free_alpha_slots_.pop_back();
  } else if (next_alpha_slot_ < kMaxBindlessAlphaTexs) {
    slot = next_alpha_slot_++;
  } else {
    return 0x3FFFu;
  }

  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = srv_fmt;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2D.MostDetailedMip = 0;
  sv.Texture2D.MipLevels = d.MipLevels > 0 ? d.MipLevels : 1u;
  D3D12_CPU_DESCRIPTOR_HANDLE dst = shared_heap_->GetCPUDescriptorHandleForHeapStart();
  dst.ptr += static_cast<SIZE_T>(kMaxBindlessRawBufs + slot) * srv_inc_;
  device_->CreateShaderResourceView(tex, &sv, dst);

  tex_to_alpha_slot_[tex] = slot;
  {
    std::unique_lock al(alpha_tex_mutex_);
    tracked_alpha_texs_.insert(tex);
  }
  tex->AddRef();
  pending_alpha_bakes_.push_back({tex, slot});
  alpha_tex_count.store(static_cast<uint32_t>(tex_to_alpha_slot_.size()), std::memory_order_relaxed);
  return slot;
}

bool RtHitScene::EnsureAlphaRingBufferLocked(FrameGeomRing& slot, uint32_t need_geom, uint64_t frame) {
  need_geom = (std::max)(need_geom, 512u);
  if (slot.alpha_buf != nullptr && slot.alpha_cap >= need_geom) return true;
  if (slot.alpha_buf != nullptr) {
    if (slot.alpha_mapped != nullptr) slot.alpha_buf->Unmap(0, nullptr);
    retired_res_.push_back({slot.alpha_buf, frame});
    slot.alpha_buf = nullptr;
    slot.alpha_mapped = nullptr;
  }
  const uint32_t cap = (std::max)(need_geom, slot.alpha_cap * 2u);
  slot.alpha_buf = CreateBuffer(device_, static_cast<uint64_t>(cap) * sizeof(RtAlphaMeta), D3D12_HEAP_TYPE_UPLOAD,
                                D3D12_RESOURCE_STATE_GENERIC_READ);
  if (slot.alpha_buf == nullptr ||
      FAILED(slot.alpha_buf->Map(0, nullptr, reinterpret_cast<void**>(&slot.alpha_mapped))))
    return false;
  slot.alpha_cap = cap;
  return true;
}


bool RtHitScene::BuildAndUploadAlphaTable(ID3D12GraphicsCommandList* cmd, reshade::api::device* rdev,
                                          const Descriptors* desc, const uint8_t* sbt_bytes, uint64_t sbt_size,
                                          uint64_t sbt_stride, uint32_t ray_type_shadow_idx, uint32_t ray_type_num,
                                          uint64_t frame) {
  ScopedCpuProf cpu_prof(CpuBucket::kHitAlphaTable);
  if (cmd == nullptr || rdev == nullptr || desc == nullptr || sbt_bytes == nullptr || sbt_size == 0 ||
      sbt_stride < 64u || frame == 0 || !ready_.load(std::memory_order_acquire))
    return false;
  if (ray_type_num == 0) ray_type_num = 1u;

  std::lock_guard gl(gpu_mutex_);
  if (!has_geom_slot_ || gpu_alpha_buf_ == nullptr) return false;

  FrameGeomRing* matched = nullptr;
  for (uint32_t i = 0; i < kUploadRingSlots; ++i) {
    const uint32_t idx = (active_geom_slot_ + kUploadRingSlots - i) % kUploadRingSlots;
    FrameGeomRing& cand = geom_ring_[idx];
    if (cand.frame == frame && cand.geom_count > 0) {
      matched = &cand;
      break;
    }
  }
  // If Present incremented g_frame between BuildAS_Top and DispatchRays on this command list, match active_geom_slot_.
  if (matched == nullptr) {
    FrameGeomRing& latest = geom_ring_[active_geom_slot_];
    if (latest.geom_count > 0 && latest.frame + 1ull == frame) {
      matched = &latest;
    }
  }
  if (matched == nullptr) return false;
  FrameGeomRing& r = *matched;
  if (last_alpha_upload_frame_ == r.frame) return false;
  if (!EnsureAlphaRingBufferLocked(r, r.geom_count, r.frame)) return false;

  // Cache upload buffer mappings within this call in a compact reusable vector (typically 4-16 buffers, zero allocs).
  struct MappedUploadBuf {
    ID3D12Resource* res = nullptr;
    const uint8_t* ptr = nullptr;
    uint64_t width = 0;
  };
  static thread_local std::vector<MappedUploadBuf> s_mapped_cbs;
  s_mapped_cbs.clear();
  auto cleanup_maps = [&]() {
    const D3D12_RANGE none = {0, 0};
    for (const auto& m : s_mapped_cbs) {
      if (m.res != nullptr && m.ptr != nullptr) m.res->Unmap(0, &none);
    }
    s_mapped_cbs.clear();
  };
  auto read_cb_from_table = [&](const Descriptors::GpuTableHandle& tbl, uint32_t slot, uint64_t byte_off, void* dst,
                                uint64_t bytes) -> bool {
    Descriptors::GpuDescriptorInfo info;
    if (!desc->ReadGpuTableSlot(tbl, slot, &info) || info.cbv.buffer == 0) return false;
    auto* const res = reinterpret_cast<ID3D12Resource*>(info.cbv.buffer.handle);
    if (res == nullptr) return false;
    const uint8_t* base = nullptr;
    uint64_t width = 0;
    bool found = false;
    for (const auto& m : s_mapped_cbs) {
      if (m.res == res) {
        base = m.ptr;
        width = m.width;
        found = true;
        break;
      }
    }
    if (found) {
      if (base == nullptr) return false;
    } else {
      D3D12_HEAP_PROPERTIES hp = {};
      if (FAILED(res->GetHeapProperties(&hp, nullptr)) || hp.Type != D3D12_HEAP_TYPE_UPLOAD) {
        s_mapped_cbs.push_back({res, nullptr, 0});
        return false;
      }
      width = res->GetDesc().Width;
      void* p = nullptr;
      if (FAILED(res->Map(0, nullptr, &p)) || p == nullptr) {
        s_mapped_cbs.push_back({res, nullptr, 0});
        return false;
      }
      base = static_cast<const uint8_t*>(p);
      s_mapped_cbs.push_back({res, base, width});
    }
    const uint64_t off = info.cbv.offset + byte_off;
    if (off > width || bytes > width - off) return false;
    if (bytes < 16u && (off & 15u) == 0 && off + 16u <= width &&
        (reinterpret_cast<uintptr_t>(base) & 15u) == 0) {
      alignas(16) uint8_t tmp[16];
      const __m128i v = _mm_stream_load_si128(reinterpret_cast<const __m128i*>(base + off));
      _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v);
      std::memcpy(dst, tmp, static_cast<size_t>(bytes));
    } else {
      StreamReadWc(dst, base + off, static_cast<size_t>(bytes));
    }
    return true;
  };

  const uint32_t sbt_count = static_cast<uint32_t>((std::min)(sbt_size / sbt_stride, uint64_t{65536u}));
  if (++sbt_parse_gen_ == 0u) {
    std::fill(sbt_parse_stamp_.begin(), sbt_parse_stamp_.end(), 0u);
    sbt_parse_gen_ = 1u;
  }
  if (sbt_parse_stamp_.size() < sbt_count) {
    sbt_parse_stamp_.resize(sbt_count, 0u);
    sbt_cached_alpha_.resize(sbt_count);
    sbt_cached_opaque_.resize(sbt_count, 0u);
  }
  const uint32_t cur_gen = sbt_parse_gen_;

  // Deduplicate identical 56-byte non-opaque SBT records and resolved SRV views in flat O(1) tables (zero per-frame allocs).
  static thread_local FlatGenMap<SbtRecKey, CachedParsedSbt, SbtRecKeyHash> s_rec_dedup;
  static thread_local FlatGenMap<uint64_t, CachedUvView, U64Hash> s_uv_view_cache;
  static thread_local FlatGenMap<uint64_t, uint32_t, U64Hash> s_tex_view_cache;
  s_rec_dedup.Reset(2048);
  s_uv_view_cache.Reset(512);
  s_tex_view_cache.Reset(512);

  // Resolve UV buffer SRV via O(1) res_to_bindless_ hit under shared_lock; only upgrade to unique_lock on first miss.
  auto resolve_uv_buf = [&](ID3D12Resource* uv_native, uint64_t* out_off, uint64_t* out_sz) -> uint32_t {
    {
      std::shared_lock rbl(buf_mutex_);
      auto bit = res_to_bindless_.find(uv_native);
      if (bit != res_to_bindless_.end()) {
        *out_off = 0;
        *out_sz = bit->second.size;
        return bit->second.slot;
      }
    }
    std::unique_lock ubl(buf_mutex_);
    EnsureBuffersSortedLocked();
    return ResolveBufferSrvLocked(uv_native->GetGPUVirtualAddress(), out_off, out_sz);
  };

  auto parse_sbt_slot = [&](uint32_t s, const uint8_t* rec) {
    sbt_parse_stamp_[s] = cur_gen;
    RtAlphaMeta am = {};
    uint8_t is_opaque = 0u;

    const rt_pipeline::RtHitGroupKind kind = rt_pipeline::ClassifyHitGroup(rec);
    if (kind == rt_pipeline::RtHitGroupKind::kOpaque) {
      sbt_cached_alpha_[s] = am;
      sbt_cached_opaque_[s] = 1u;
      return;
    }
    if (kind == rt_pipeline::RtHitGroupKind::kIgnore) {
      am.packed0 = 3u;
      sbt_cached_alpha_[s] = am;
      sbt_cached_opaque_[s] = 0u;
      return;
    }

    SbtRecKey rec_key;
    std::memcpy(rec_key.w, rec, sizeof(rec_key.w));
    if (const CachedParsedSbt* dit = s_rec_dedup.Find(rec_key)) {
      sbt_cached_alpha_[s] = dit->meta;
      sbt_cached_opaque_[s] = dit->is_opaque;
      return;
    }

    const uint64_t tbl0 = rec_key.w[4];
    const uint64_t tbl1 = rec_key.w[5];
    const uint64_t tbl2 = rec_key.w[6];

    auto finish_record = [&]() {
      sbt_cached_alpha_[s] = am;
      sbt_cached_opaque_[s] = is_opaque;
      s_rec_dedup.Insert(rec_key, CachedParsedSbt{am, is_opaque});
    };

    auto fail_record = [&]() {
      am = {};
      am.packed0 = RtAlphaMeta::kFlagUnresolved;
      is_opaque = 0u;
      finish_record();
    };

    Descriptors::GpuTableHandle tbl0_h;
    if (!desc->ResolveGpuTable(tbl0, &tbl0_h)) {
      fail_record();
      return;
    }

    // cb3 (cbMtdParam) at tbl0+3: FC_AlphaRef.x is at byte offset +16.
    float alpha_ref = 0.0f;
    if (!read_cb_from_table(tbl0_h, 3u, 16u, &alpha_ref, sizeof(alpha_ref)) || !std::isfinite(alpha_ref)) {
      fail_record();
      return;
    }
    if (kind == rt_pipeline::RtHitGroupKind::kAlphaConstOnly) {
      if (alpha_ref > 1.0f) {
        am.packed0 = 3u;
      }
      // Keep is_opaque = 0 because cbMtdParam.FC_AlphaRef can change per-frame; mode 0 in gpu_alpha_buf_ is already O(1).
      finish_record();
      return;
    }
    // SpeedTree bark, trunks, cliffs & opaque cards pass FC_AlphaRef.x <= 0.0 (e.g. -100.0): UNORM alpha >= 0 always passes!
    if (alpha_ref <= 0.0f) {
      finish_record();
      return;
    }
    if (alpha_ref > 1.0f) {
      am.packed0 = 3u;
      finish_record();
      return;
    }

    // cb16 (l_modelCB: GX_RTMODEL_CB) at tbl0+0 (32 bytes):
    //   [0]=isIndex16bit, [1]=indexByteOffset, [2]=isVertex16bit, [3]=isAutoSizeShort,
    //   [4]=bufferStride.x, [5]=bufferStride.y, [6]=isEnableSkin, [7]=pad
    uint32_t model_cb[8] = {};
    if (!read_cb_from_table(tbl0_h, 0u, 0u, model_cb, sizeof(model_cb))) {
      fail_record();
      return;
    }
    const bool is_auto_short = model_cb[3] != 0u;
    const bool is_skin = model_cb[6] != 0u;

    uint32_t uv_slot = 2u;  // t69 (l_geomAttrib_0)
    uint32_t vert_uv_off = 8u;
    uint32_t uv_stride = model_cb[4];
    uint32_t mode = 1u;  // SpeedTree f16x2
    float tiling[4] = {1.0f, 1.0f, 0.0f, 0.0f};

    if (kind == rt_pipeline::RtHitGroupKind::kFlver) {
      uv_slot = 2u;
      vert_uv_off = is_skin ? (is_auto_short ? 36u : 32u) : 24u;
      uv_stride = model_cb[4];
      mode = 2u;  // FLVER i16x2 / 2048
      float cb1_tiling[4] = {};
      if (read_cb_from_table(tbl0_h, 1u, 0u, cb1_tiling, sizeof(cb1_tiling)) && std::isfinite(cb1_tiling[0]) &&
          std::isfinite(cb1_tiling[1]) && (cb1_tiling[0] != 0.0f || cb1_tiling[1] != 0.0f)) {
        std::memcpy(tiling, cb1_tiling, sizeof(tiling));
      }
    } else if (kind == rt_pipeline::RtHitGroupKind::kFlverCloth) {
      uv_slot = 3u;  // t70 (l_geomAttrib_1)
      vert_uv_off = is_skin ? (is_auto_short ? 20u : 16u) : 8u;
      uv_stride = model_cb[5];
      mode = 2u;
      float cb1_tiling[4] = {};
      if (read_cb_from_table(tbl0_h, 1u, 0u, cb1_tiling, sizeof(cb1_tiling)) && std::isfinite(cb1_tiling[0]) &&
          std::isfinite(cb1_tiling[1]) && (cb1_tiling[0] != 0.0f || cb1_tiling[1] != 0.0f)) {
        std::memcpy(tiling, cb1_tiling, sizeof(tiling));
      }
    }
    if (uv_stride < 4u || uv_stride > 4095u) {
      fail_record();
      return;
    }

    // Resolve attribute UV buffer SRV (tbl1 + uv_slot -> t69 or t70), cached per resource_view within this frame.
    Descriptors::GpuDescriptorInfo uv_info;
    if (!desc->ResolveGpuDescriptor(tbl1, uv_slot, &uv_info) || uv_info.view == 0) {
      fail_record();
      return;
    }
    uint32_t uv_buf_srv = 0xFFFFFFFFu;
    uint64_t buf_off = 0, buf_sz = 0;
    if (const CachedUvView* cu = s_uv_view_cache.Find(uv_info.view.handle)) {
      uv_buf_srv = cu->srv;
      buf_off = cu->off;
      buf_sz = cu->sz;
    } else {
      const reshade::api::resource uv_rres = rdev->get_resource_from_view(uv_info.view);
      auto* const uv_native = uv_rres != 0 ? reinterpret_cast<ID3D12Resource*>(uv_rres.handle) : nullptr;
      if (uv_native != nullptr) uv_buf_srv = resolve_uv_buf(uv_native, &buf_off, &buf_sz);
      s_uv_view_cache.Insert(uv_info.view.handle, CachedUvView{uv_buf_srv, buf_off, buf_sz});
    }
    const uint64_t total_uv_off = buf_off + uv_info.byte_offset + vert_uv_off;
    if (uv_buf_srv == 0xFFFFFFFFu || uv_buf_srv >= kMaxBindlessRawBufs || buf_sz < 4ull ||
        total_uv_off > buf_sz - 4ull) {
      fail_record();
      return;
    }

    // Resolve diffuse alpha texture SRV (tbl2 + 0 -> t0), cached per resource_view within this frame.
    Descriptors::GpuDescriptorInfo tex_info;
    if (!desc->ResolveGpuDescriptor(tbl2, 0u, &tex_info) || tex_info.view == 0) {
      fail_record();
      return;
    }
    uint32_t alpha_tex_srv = 0x3FFFu;
    if (const uint32_t* ct = s_tex_view_cache.Find(tex_info.view.handle)) {
      alpha_tex_srv = *ct;
    } else {
      const reshade::api::resource tex_rres = rdev->get_resource_from_view(tex_info.view);
      auto* const tex_native = tex_rres != 0 ? reinterpret_cast<ID3D12Resource*>(tex_rres.handle) : nullptr;
      if (tex_native != nullptr) alpha_tex_srv = ResolveAlphaTexSrvLocked(tex_native);
      s_tex_view_cache.Insert(tex_info.view.handle, alpha_tex_srv);
    }
    if (alpha_tex_srv >= kMaxBindlessAlphaTexs) {
      fail_record();
      return;
    }

    am.packed0 = (mode & 3u) | ((alpha_tex_srv & 0xFFFu) << 2u) | ((uv_buf_srv & 0x3FFFu) << 14u);
    am.packed1 = 0x3FFFu | ((uv_stride & 0xFFFu) << 14u);
    am.ib_offset = 0u;
    am.uv_offset = static_cast<uint32_t>(total_uv_off);
    const uint64_t max_vert = (buf_sz - 4ull - total_uv_off) / uv_stride;
    am.uv_max_vert = static_cast<uint32_t>((std::min)(max_vert, uint64_t{0xFFFFFFFFu}));
    am.alpha_ref = alpha_ref;
    am.uv_scale_xy = PackHalf2(tiling[0], tiling[1]);
    am.uv_bias_xy = PackHalf2(tiling[2], tiling[3]);
    finish_record();
  };

  // Map native ER geometries [0, native_n) directly from this frame's live SBT records (exact per-instance
  // metadata every frame; kOpaque exits immediately and identical 56-byte non-opaque records share s_rec_dedup).
  // Only live ER geometry may index this frame's hit table.
  const uint32_t native_n = static_cast<uint32_t>(r.geom_sbt_base.size());
  auto& alpha_out = scratch_alpha_out_;
  alpha_out.resize(native_n);

  // Bulk stream-copy the active SBT span from write-combined upload memory into cached RAM once so record parsing
  // never interleaves thousands of scattered WC loads with pointer-chasing descriptor/table lookups.
  uint32_t min_sbt_slot = UINT32_MAX;
  uint32_t max_sbt_slot = 0u;
  for (uint32_t g = 0; g < native_n; ++g) {
    const uint32_t sbt_base = r.geom_sbt_base[g];
    if (sbt_base == 0xFFFFFFFFu) continue;
    const uint64_t sbt_idx =
        static_cast<uint64_t>(sbt_base) + static_cast<uint64_t>(r.geom_local_idx[g]) * ray_type_num + ray_type_shadow_idx;
    if (sbt_idx < sbt_count) {
      const uint32_t s = static_cast<uint32_t>(sbt_idx);
      if (s < min_sbt_slot) min_sbt_slot = s;
      if (s > max_sbt_slot) max_sbt_slot = s;
    }
  }
  bool have_sbt_copy = false;
  if (min_sbt_slot <= max_sbt_slot) {
    const uint64_t span_slots = static_cast<uint64_t>(max_sbt_slot - min_sbt_slot) + 1ull;
    const uint64_t span_bytes = span_slots * sbt_stride;
    if (span_bytes <= 4ull * 1024ull * 1024ull) {
      if (scratch_sbt_copy_.size() < span_bytes) scratch_sbt_copy_.resize(static_cast<size_t>(span_bytes));
      StreamReadWc(scratch_sbt_copy_.data(), sbt_bytes + static_cast<size_t>(min_sbt_slot) * sbt_stride,
                   static_cast<size_t>(span_bytes));
      have_sbt_copy = true;
    }
  }

  // Flat open-addressing table for per-BLAS opacity tracking (generation-stamped, zero per-frame alloc/free).
  if (scratch_blas_opaque_table_.empty()) scratch_blas_opaque_table_.resize(4096);
  if (++blas_opaque_gen_ == 0u) {
    for (auto& e : scratch_blas_opaque_table_) e.gen = 0u;
    blas_opaque_gen_ = 1u;
  }
  const uint32_t opq_gen = blas_opaque_gen_;
  scratch_blas_opaque_used_.clear();
  auto record_blas_opaque = [&](uint64_t bva, bool all_opq) {
    if (bva == 0ull) return;
    if ((scratch_blas_opaque_used_.size() + 1u) * 2u > scratch_blas_opaque_table_.size()) {
      const size_t new_cap = scratch_blas_opaque_table_.size() * 2u;
      std::vector<BlasOpaqueSlot> next(new_cap);
      const uint32_t new_mask = static_cast<uint32_t>(new_cap - 1u);
      U64Hash h;
      scratch_blas_opaque_used_.clear();
      for (const auto& s : scratch_blas_opaque_table_) {
        if (s.gen != opq_gen) continue;
        uint32_t idx = static_cast<uint32_t>(h(s.va)) & new_mask;
        while (next[idx].gen == opq_gen) idx = (idx + 1u) & new_mask;
        next[idx] = s;
        scratch_blas_opaque_used_.push_back(idx);
      }
      scratch_blas_opaque_table_.swap(next);
    }
    const uint32_t mask = static_cast<uint32_t>(scratch_blas_opaque_table_.size() - 1u);
    uint32_t idx = static_cast<uint32_t>(U64Hash{}(bva)) & mask;
    while (scratch_blas_opaque_table_[idx].gen == opq_gen) {
      if (scratch_blas_opaque_table_[idx].va == bva) {
        if (!all_opq) scratch_blas_opaque_table_[idx].all_opaque = 0u;
        return;
      }
      idx = (idx + 1u) & mask;
    }
    scratch_blas_opaque_table_[idx] = {bva, opq_gen, all_opq ? uint8_t{1} : uint8_t{0}};
    scratch_blas_opaque_used_.push_back(idx);
  };

  uint32_t active_alpha = 0;
  uint32_t unresolved_alpha = 0;
  bool opaque_set_changed = false;

  {
    std::shared_lock bl_read(blas_mutex_);

    // Collapse consecutive geometries belonging to the same BLAS so hash probes run once per BLAS instance, not per geom.
    uint64_t run_blas_va = 0ull;
    bool run_blas_all_opq = true;

    for (uint32_t g = 0; g < native_n; ++g) {
      RtAlphaMeta am = {};
      bool geom_opaque_hg = false;
      const uint32_t sbt_base = r.geom_sbt_base[g];
      const uint64_t blas_va = r.geom_blas_va[g];
      if (sbt_base != 0xFFFFFFFFu) {
        const uint16_t local_idx = r.geom_local_idx[g];
        const uint64_t sbt_idx =
            static_cast<uint64_t>(sbt_base) + static_cast<uint64_t>(local_idx) * ray_type_num + ray_type_shadow_idx;
        if (sbt_idx < sbt_count) {
          const uint32_t s = static_cast<uint32_t>(sbt_idx);
          if (sbt_parse_stamp_[s] == cur_gen) {
            am = sbt_cached_alpha_[s];
            geom_opaque_hg = sbt_cached_opaque_[s] != 0u;
          } else {
            if (have_sbt_copy) {
              parse_sbt_slot(s, scratch_sbt_copy_.data() + static_cast<size_t>(s - min_sbt_slot) * sbt_stride);
            } else {
              alignas(16) uint8_t rec[64];
              StreamReadWc(rec, sbt_bytes + static_cast<size_t>(s) * sbt_stride, 64u);
              parse_sbt_slot(s, rec);
            }
            am = sbt_cached_alpha_[s];
            geom_opaque_hg = sbt_cached_opaque_[s] != 0u;
          }
        } else {
          am.packed0 = RtAlphaMeta::kFlagUnresolved;
        }
      } else {
        geom_opaque_hg = true;
      }

      if (blas_va == run_blas_va) {
        if (!geom_opaque_hg) run_blas_all_opq = false;
      } else {
        if (run_blas_va != 0ull) record_blas_opaque(run_blas_va, run_blas_all_opq);
        run_blas_va = blas_va;
        run_blas_all_opq = geom_opaque_hg;
      }
      const uint32_t mode = am.packed0 & 3u;
      if (mode != 0u) {
        ++active_alpha;
        if ((mode == 1u || mode == 2u) && g < r.geom_ib_info.size()) {
          const FrameGeomRing::GeomIbInfo& ib = r.geom_ib_info[g];
          if (ib.has_ib != 0u && ib.ib_srv >= kMaxBindlessRawBufs) {
            am = {};
            am.packed0 = RtAlphaMeta::kFlagUnresolved;
          } else {
            am.packed0 |= ((static_cast<uint32_t>(ib.ib_is_32) & 1u) << 28u) |
                          ((static_cast<uint32_t>(ib.has_ib) & 1u) << 29u);
            am.packed1 = (am.packed1 & ~0x3FFFu) | (ib.ib_srv & 0x3FFFu);
            am.ib_offset = ib.ib_offset;
          }
        }
      }
      if ((am.packed0 & RtAlphaMeta::kFlagUnresolved) != 0u) {
        ++unresolved_alpha;
      }
      alpha_out[g] = am;
    }
    if (run_blas_va != 0ull) record_blas_opaque(run_blas_va, run_blas_all_opq);

    // Check under shared_lock whether opaque_blas_ actually needs any mutation (avoids unique_lock on steady frames).
    for (const uint32_t slot_idx : scratch_blas_opaque_used_) {
      const auto& entry = scratch_blas_opaque_table_[slot_idx];
      const bool cur_opq = (opaque_blas_.find(entry.va) != opaque_blas_.end());
      if (cur_opq != (entry.all_opaque != 0u)) {
        opaque_set_changed = true;
        break;
      }
    }
  }

  cleanup_maps();

  for (const auto& am : r.retained_alpha) {
    if ((am.packed0 & 3u) != 0u) ++active_alpha;
    if ((am.packed0 & RtAlphaMeta::kFlagUnresolved) != 0u) ++unresolved_alpha;
  }

  if (opaque_set_changed) {
    std::unique_lock bl(blas_mutex_);
    for (const uint32_t slot_idx : scratch_blas_opaque_used_) {
      const auto& entry = scratch_blas_opaque_table_[slot_idx];
      if (entry.all_opaque != 0u) {
        opaque_blas_.insert(entry.va);
        opaque_blas_vas_.insert(entry.va);
      } else {
        opaque_blas_.erase(entry.va);
        opaque_blas_vas_.erase(entry.va);
      }
    }
  }

  UploadShadowRecords(cmd, r);
  alpha_geom_count.store(active_alpha, std::memory_order_relaxed);
  unresolved_alpha_count.store(unresolved_alpha, std::memory_order_relaxed);
  return true;
}

void RtHitScene::UploadShadowRecords(ID3D12GraphicsCommandList* cmd, FrameGeomRing& r) {
  // The combined TLAS orders live ER instances, opaque prop additions, then retained native instances.
  const size_t tail = r.geom_count - r.retained_alpha.size();
  const size_t n = (std::min)(scratch_alpha_out_.size(), tail);
  if (n) std::memcpy(r.alpha_mapped, scratch_alpha_out_.data(), n * sizeof(RtAlphaMeta));
  if (tail > n) std::memset(r.alpha_mapped + n, 0, (tail - n) * sizeof(RtAlphaMeta));
  if (!r.retained_alpha.empty())
    std::memcpy(r.alpha_mapped + tail, r.retained_alpha.data(), r.retained_alpha.size() * sizeof(RtAlphaMeta));
  const D3D12_RESOURCE_BARRIER to_dst = Transition(gpu_alpha_buf_, kAllShaderResource, D3D12_RESOURCE_STATE_COPY_DEST);
  const D3D12_RESOURCE_BARRIER to_srv = Transition(gpu_alpha_buf_, D3D12_RESOURCE_STATE_COPY_DEST, kAllShaderResource);
  cmd->ResourceBarrier(1, &to_dst);
  cmd->CopyBufferRegion(gpu_alpha_buf_, 0, r.alpha_buf, 0, static_cast<uint64_t>(r.geom_count) * sizeof(RtAlphaMeta));
  cmd->ResourceBarrier(1, &to_srv);

  last_alpha_upload_frame_ = r.frame;
}

uint32_t RtHitScene::RegisterAlphaTexForTest(ID3D12Resource* tex) {
  std::lock_guard gl(gpu_mutex_);
  return ResolveAlphaTexSrvLocked(tex);
}


bool RtHitScene::UploadAlphaMetasForTest(ID3D12GraphicsCommandList* cmd, const RtAlphaMeta* metas, uint32_t count,
                                         uint64_t frame) {
  if (cmd == nullptr || metas == nullptr || count == 0 || !ready_.load(std::memory_order_acquire)) return false;
  std::lock_guard gl(gpu_mutex_);
  if (!has_geom_slot_ || gpu_alpha_buf_ == nullptr) return false;
  FrameGeomRing& r = geom_ring_[active_geom_slot_];
  if (!r.geom_count || !EnsureAlphaRingBufferLocked(r, r.geom_count, frame)) return false;
  const uint32_t n = (std::min)(count, static_cast<uint32_t>(r.geom_sbt_base.size()));
  scratch_alpha_out_.assign(metas, metas + n);
  UploadShadowRecords(cmd, r);
  uint32_t active = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if ((metas[i].packed0 & 3u) != 0u) ++active;
  }
  alpha_geom_count.store(active, std::memory_order_relaxed);
  return true;
}

}  // namespace erdlss
