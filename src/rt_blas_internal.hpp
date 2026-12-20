// Internal helpers shared across the RtBlasBatch translation units (hooks, scratch pool, core state machine).
// SPDX-License-Identifier: MIT
#pragma once

#include "d3d12_util.hpp"
#include "rt_blas_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace erdlss::rt_blas_internal {

using ResourceBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using BuildASFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList4*,
                                           const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*, UINT,
                                           const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*);
void SetActiveBatcher(RtBlasBatch* batcher);
void RemoveAllBlasHooks(RtBlasBatch* owner);
// Suppresses RtBlasBatch command-list vtable hooks on the current thread while recording internal DXR work.
struct ScopedSuppressCmdHooks {
  ScopedSuppressCmdHooks();
  ~ScopedSuppressCmdHooks();
  ScopedSuppressCmdHooks(const ScopedSuppressCmdHooks&) = delete;
  ScopedSuppressCmdHooks& operator=(const ScopedSuppressCmdHooks&) = delete;
};

// Accumulates D3D12 driver ticks spent inside forwarded orig_barrier_fn/orig_build_fn so CpuBucket::kBlasHook
// measures pure add-on overhead rather than NVIDIA's native driver time.
void AddBlasDriverTicks(uint64_t ticks);
uint64_t GetBlasDriverTicks();

}  // namespace erdlss::rt_blas_internal
