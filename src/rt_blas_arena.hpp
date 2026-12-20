// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <vector>

namespace erdlss {

struct BlasAlloc {
  uint32_t slab_id = UINT32_MAX;
  uint64_t offset = 0;
  uint64_t size = 0;
  D3D12_GPU_VIRTUAL_ADDRESS va = 0;
  bool valid() const { return va != 0 && slab_id != UINT32_MAX; }
};

// Sub-allocates 256-byte-aligned DXR BLAS ranges out of 16 MB DEFAULT slabs to eliminate per-prop
// CreateCommittedResource / Release kernel syscalls and 64 KB committed-resource padding waste.
class BlasArena {
 public:
  static constexpr uint64_t kSlabBytes = 16ull * 1024ull * 1024ull;

  BlasAlloc Alloc(ID3D12Device* dev, uint64_t bytes);
  // Return resources to the caller for release outside the prop cache lock.
  void Free(const BlasAlloc& a, std::vector<IUnknown*>& pending);
  void DrainInto(std::vector<IUnknown*>& pending);
  size_t SlabCount() const { return slabs_.size(); }

 private:
  struct FreeBlock {
    uint64_t offset = 0;
    uint64_t size = 0;
  };
  struct Slab {
    uint32_t id = 0;
    ID3D12Resource* res = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS base_va = 0;
    uint64_t capacity = 0;
    uint64_t used_bytes = 0;
    bool dedicated = false;
    std::vector<FreeBlock> free_blocks;
  };
  std::vector<Slab> slabs_;
  uint32_t next_id_ = 0;
};

}  // namespace erdlss
