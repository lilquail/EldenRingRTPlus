// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_blas_arena.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>

#include "d3d12_util.hpp"

namespace erdlss {

BlasAlloc BlasArena::Alloc(ID3D12Device* dev, uint64_t req_bytes) {
  if (dev == nullptr || req_bytes == 0) return {};
  const uint64_t size = AlignUp256((std::max)(req_bytes, uint64_t{256}));
  if (size > kSlabBytes) {
    const uint64_t cap = AlignUp64K(size);
    ID3D12Resource* res =
        CreateBuffer(dev, cap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (res == nullptr) return {};
    Slab s;
    s.id = next_id_++;
    s.res = res;
    s.base_va = res->GetGPUVirtualAddress();
    s.capacity = cap;
    s.used_bytes = size;
    s.dedicated = true;
    slabs_.push_back(std::move(s));
    return {slabs_.back().id, 0, size, slabs_.back().base_va};
  }

  // Best-fit search across existing 16 MB slabs (typically 1-8 slabs -> <100 ns, zero kernel syscalls).
  size_t best_si = SIZE_MAX;
  size_t best_bi = SIZE_MAX;
  uint64_t best_size = UINT64_MAX;
  for (size_t si = 0; si < slabs_.size(); ++si) {
    const Slab& s = slabs_[si];
    if (s.dedicated) continue;
    for (size_t bi = 0; bi < s.free_blocks.size(); ++bi) {
      const uint64_t bs = s.free_blocks[bi].size;
      if (bs >= size && bs < best_size) {
        best_si = si;
        best_bi = bi;
        best_size = bs;
        if (bs == size) break;
      }
    }
    if (best_size == size) break;
  }

  if (best_si != SIZE_MAX) {
    Slab& s = slabs_[best_si];
    FreeBlock& fb = s.free_blocks[best_bi];
    const uint64_t off = fb.offset;
    if (fb.size == size) {
      s.free_blocks.erase(s.free_blocks.begin() + static_cast<ptrdiff_t>(best_bi));
    } else {
      fb.offset += size;
      fb.size -= size;
    }
    s.used_bytes += size;
    return {s.id, off, size, s.base_va + off};
  }

  ID3D12Resource* res =
      CreateBuffer(dev, kSlabBytes, D3D12_HEAP_TYPE_DEFAULT,
                   D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  if (res == nullptr) return {};
  Slab s;
  s.id = next_id_++;
  s.res = res;
  s.base_va = res->GetGPUVirtualAddress();
  s.capacity = kSlabBytes;
  s.used_bytes = size;
  s.dedicated = false;
  if (kSlabBytes > size) s.free_blocks.push_back({size, kSlabBytes - size});
  slabs_.push_back(std::move(s));
  return {slabs_.back().id, 0, size, slabs_.back().base_va};
}

void BlasArena::Free(const BlasAlloc& a, std::vector<IUnknown*>& pending) {
  if (!a.valid()) return;
  for (size_t si = 0; si < slabs_.size(); ++si) {
    Slab& s = slabs_[si];
    if (s.id != a.slab_id) continue;
    s.used_bytes = s.used_bytes >= a.size ? (s.used_bytes - a.size) : 0;
    if (s.dedicated) {
      pending.push_back(s.res);
      slabs_.erase(slabs_.begin() + static_cast<ptrdiff_t>(si));
      return;
    }
    // Insert into sorted free_blocks and coalesce with adjacent neighbors.
    auto it = std::lower_bound(s.free_blocks.begin(), s.free_blocks.end(), a.offset,
                               [](const FreeBlock& fb, uint64_t off) { return fb.offset < off; });
    it = s.free_blocks.insert(it, {a.offset, a.size});
    if (it != s.free_blocks.begin()) {
      auto prev = std::prev(it);
      if (prev->offset + prev->size == it->offset) {
        prev->size += it->size;
        it = s.free_blocks.erase(it);
        it = prev;
      }
    }
    auto next = std::next(it);
    if (next != s.free_blocks.end() && it->offset + it->size == next->offset) {
      it->size += next->size;
      s.free_blocks.erase(next);
    }
    // Keep at most 1 warm empty non-dedicated slab so transient churn never thrashes CreateCommittedResource.
    if (s.used_bytes == 0) {
      size_t empty_count = 0;
      for (const Slab& other : slabs_) {
        if (!other.dedicated && other.used_bytes == 0) ++empty_count;
      }
      if (empty_count > 1u) {
        pending.push_back(s.res);
        slabs_.erase(slabs_.begin() + static_cast<ptrdiff_t>(si));
      }
    }
    return;
  }
}

void BlasArena::DrainInto(std::vector<IUnknown*>& pending) {
  for (Slab& s : slabs_) pending.push_back(s.res);
  slabs_.clear();
  next_id_ = 0;
}

}  // namespace erdlss
