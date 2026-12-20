// Native static FLVER mesh identity at GXRtModelRes::CreateFromFlver.
// SPDX-License-Identifier: MIT
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_hit_scene.hpp"

#include <algorithm>
#include <cstring>

namespace erdlss {
namespace {

using Bytes = const uint8_t*;
template <class T>
T Field(Bytes base, size_t offset) {
  T value;
  std::memcpy(&value, base + offset, sizeof(value));
  return value;
}

struct MeshLink {
  ID3D12Resource* ib;
  ID3D12Resource* attributes;
  uint32_t index_offset, index_count, index_size;
  uint32_t vertex_offset, vertex_count, stride;
};

// A GX buffer holds its D3D12 resource at +0x20 (141eae540). Treat the
// pointer only as an identity until it matches the resource creation registry.
ID3D12Resource* Resource(Bytes gx) {
  return gx ? Field<ID3D12Resource*>(gx, 0x20) : nullptr;
}

// 141aa2cf0 groups non-motion face sets by LOD and mesh. 141a9eb40 emits one
// section per nonempty group, in authored mesh order, before BLAS pass filtering.
// Check the entire correspondence before publishing anything. The DXR index
// range is the lookup key, so filtering, reordered triangles and BLAS copies
// never require guessing a section from GeometryIndex.
bool DecodeModel(Bytes model, Bytes view, Bytes flver, std::vector<MeshLink>& links) {
  if (!model || !view || !flver || Field<Bytes>(model, 0xe0) != flver) return false;
  const auto file = Field<Bytes>(view, 0);
  if (!file || std::memcmp(file, "FLVER\0L", 8) != 0 || Field<uint32_t>(file, 8) != 0x2001a) return false;
  const auto header_bytes = Field<uint32_t>(file, 0xc);
  const auto meshes = Field<uint32_t>(file, 0x20);
  const auto streams = Field<uint32_t>(file, 0x24);
  const auto faces = Field<uint32_t>(file, 0x50);
  const auto lods = Field<uint32_t>(flver, 0x30c);
  if (!meshes || meshes > 65536 || streams > 131072 || faces > 1048576 || !lods || lods > 16 ||
      Field<uint32_t>(flver, 0xa0) != meshes || Field<uint32_t>(flver, 0x280) != streams) return false;
  const auto mesh_table = Field<Bytes>(view, 0x20);
  const auto face_table = Field<Bytes>(view, 0x28);
  const auto stream_table = Field<Bytes>(view, 0x30);
  const auto raster = Field<Bytes>(flver, 0x288);
  const auto levels = Field<Bytes>(model, 0x28);
  const auto in_header = [&](Bytes table, uint32_t bytes) {
    const auto offset = reinterpret_cast<uintptr_t>(table) - reinterpret_cast<uintptr_t>(file);
    return offset >= 0x80 && offset <= header_bytes && bytes <= header_bytes - offset;
  };
  if (!in_header(mesh_table, meshes * 0x30) || !in_header(face_table, faces * 0x20) ||
      !in_header(stream_table, streams * 0x20) || !raster || !levels ||
      Field<Bytes>(model, 0x30) != levels + lods * 0x20) return false;

  for (uint32_t lod = 0; lod < lods; ++lod) {
    const auto level = levels + lod * 0x20;
    auto cursor = Field<Bytes>(level, 8);
    const auto end = Field<Bytes>(level, 16);
    if (cursor == end) continue;
    const auto bytes = reinterpret_cast<uintptr_t>(end) - reinterpret_cast<uintptr_t>(cursor);
    if (!cursor || bytes % 8 || bytes > meshes * 8) return false;
    for (uint32_t j = 0; j < meshes; ++j) {
      const auto mesh = mesh_table + j * 0x30;
      const auto n = Field<uint32_t>(mesh, 0x20);
      const auto offset = Field<uint32_t>(mesh, 0x24);
      if (n > faces || offset > header_bytes || n > (header_bytes - offset) / 4) return false;
      uint64_t indices = 0;
      for (uint32_t k = 0; k < n; ++k) {
        const auto id = Field<uint32_t>(file, offset + 4 * k);
        if (id >= faces) return false;
        const auto face = face_table + id * 0x20;
        const auto flags = Field<uint32_t>(face, 0);
        if ((flags & 0x80000000u) == 0 && ((flags >> 24) & 15u) == lod)
          indices += Field<uint32_t>(face, 8);
      }
      if (!indices) continue;
      if (cursor >= end) return false;
      const auto section = Field<Bytes>(cursor, 0);
      cursor += 8;
      if (!section || Field<uint16_t>(section, 0x50) != Field<uint32_t>(mesh, 4)) return false;
      const auto geom = Field<Bytes>(section, 0);
      if (!geom || Field<uint32_t>(geom, 0xbc) != indices) return false;

      // Restrict this path to a single rigid, interleaved FLVER vertex stream.
      // Use the raster VB table (141b0d240), including the buffer-local offset.
      if (Field<uint32_t>(mesh, 0x28) != 1 || Field<uint8_t>(mesh, 0) != 0) continue;
      const auto stream_list = Field<uint32_t>(mesh, 0x2c);
      if (stream_list > header_bytes || header_bytes - stream_list < 4) return false;
      const auto stream = Field<uint32_t>(file, stream_list);
      if (stream >= streams) return false;
      const auto row = raster + stream * 0xa0;
      const auto stride = Field<uint32_t>(section, 0x48);
      const auto vertices = Field<uint32_t>(geom, 0xc0);
      const auto width = Field<uint64_t>(geom, 0x50);
      const auto ib_offset = Field<uint64_t>(geom, 0x48);
      const auto authored = stream_table + stream * 0x20;
      const auto vb_offset = Field<uint32_t>(row, 0x78);
      if (stride < 16 || stride % 4 || stride > 2048 || stride != Field<uint32_t>(authored, 8) ||
          !vertices || vertices > Field<uint32_t>(row, 0x8c) || vertices > Field<uint32_t>(authored, 0xc) ||
          vb_offset % 4 || (width != 2 && width != 4) || ib_offset > UINT32_MAX || ib_offset % width ||
          indices % 3) continue;
      const auto ib = Resource(Field<Bytes>(geom, 0x40));
      const auto vb = Resource(Field<Bytes>(row, 0x70));
      if (ib && vb)
        links.push_back({ib, vb, static_cast<uint32_t>(ib_offset), static_cast<uint32_t>(indices),
                         static_cast<uint32_t>(width), vb_offset, vertices, stride});
    }
    if (cursor != end) return false;
  }
  return !links.empty();
}

// This hook also runs on unrecognised game builds. Keep all engine-owned
// reads inside the loader call, outside locks and behind a fault boundary.
bool TryDecodeModel(Bytes model, Bytes view, Bytes flver, std::vector<MeshLink>& links) {
  __try {
    return DecodeModel(model, view, flver, links);
  } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
    return false;
  }
}

}  // namespace

void RtHitScene::RegisterNativeModel(const void* model, const void* view, const void* flver) {
  std::vector<MeshLink> links;
  if (!TryDecodeModel(static_cast<Bytes>(model), static_cast<Bytes>(view), static_cast<Bytes>(flver), links)) return;

  std::unique_lock lock(buf_mutex_);
  bool changed = false;
  for (const auto& link : links) {
    const auto ib = native_buffers_.find(link.ib);
    const auto vb = native_buffers_.find(link.attributes);
    if (ib == native_buffers_.end() || vb == native_buffers_.end()) continue;
    if (link.index_offset + uint64_t{link.index_count} * link.index_size > ib->second.size ||
        link.vertex_offset + uint64_t{link.vertex_count} * link.stride > vb->second.size) continue;
    const auto key = ib->second.va + link.index_offset;
    const NativeStream stream{link.ib, link.attributes, vb->second.va + link.vertex_offset, link.stride,
                              link.vertex_count, link.index_count, link.index_size};
    const auto [it, inserted] = native_streams_.try_emplace(key, stream);
    if (!inserted) {
      // Conflicting live mappings must never inherit the first model's material.
      if (it->second != stream) {
        it->second.vertex_va = 0;
        changed = true;
      }
      continue;
    }
    ib->second.linked_indices.push_back(key);
    if (link.attributes != link.ib) vb->second.linked_indices.push_back(key);
    changed = true;
  }
  if (changed) {
    native_links.store(static_cast<uint32_t>(native_streams_.size()), std::memory_order_relaxed);
    native_generation_.fetch_add(1, std::memory_order_release);
  }
}

void RtHitScene::ForgetNativeBufferLocked(ID3D12Resource* res) {
  const auto buffer = native_buffers_.find(res);
  if (buffer == native_buffers_.end()) return;
  if (!buffer->second.linked_indices.empty()) {
    for (const auto key : buffer->second.linked_indices) {
      const auto it = native_streams_.find(key);
      if (it == native_streams_.end()) continue;
      const auto& stream = it->second;
      auto* other = stream.indices == res ? stream.attributes : stream.indices;
      if (other != res) {
        const auto peer = native_buffers_.find(other);
        if (peer != native_buffers_.end()) std::erase(peer->second.linked_indices, key);
      }
      native_streams_.erase(it);
    }
    native_links.store(static_cast<uint32_t>(native_streams_.size()), std::memory_order_relaxed);
    native_generation_.fetch_add(1, std::memory_order_release);
  }
  native_buffers_.erase(buffer);
}

uint64_t RtHitScene::ResolveNativeStreamLocked(const BlasGeomSrc& src, RtGeomMeta& meta) {
  if (!src.is_static || !src.ib_va || !src.index_count || src.vb_stride != 12) return 0;
  const auto it = native_streams_.find(src.ib_va);
  if (it == native_streams_.end()) return 0;
  const auto& stream = it->second;
  if (!stream.vertex_va || src.index_count != stream.index_count ||
      stream.index_size != (src.ib_is_32bit ? 4u : 2u)) return 0;
  const auto ib = res_to_bindless_.find(stream.indices);
  if (ib == res_to_bindless_.end() || ib->second.slot != meta.ib_srv) return 0;
  uint64_t offset = 0, size = 0;
  const auto slot = ResolveBufferSrvLocked(stream.vertex_va, &offset, &size);
  const auto vb = res_to_bindless_.find(stream.attributes);
  if (vb == res_to_bindless_.end() || vb->second.slot != slot || offset > UINT32_MAX ||
      offset + uint64_t{stream.stride} * stream.count > std::min<uint64_t>(size, UINT32_MAX)) return 0;
  meta.attr_srv = slot;
  meta.attr_offset = static_cast<uint32_t>(offset);
  meta.attr_stride = stream.stride;
  meta.attr_count = stream.count;
  return stream.vertex_va;
}

}  // namespace erdlss
