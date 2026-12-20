// Shared DXR 1.1 GPU fixture for RT regression tests (D3D12 debug layer, moving-triangle BLASes, RayQuery probe).
// SPDX-License-Identifier: MIT
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <vector>

#include "rt_blas_batch.hpp"

namespace erdlss_test {

struct RtTestFixture {
  using ComPtrResource = Microsoft::WRL::ComPtr<ID3D12Resource>;

  static constexpr uint32_t kNumObjects = 10;
  static constexpr D3D12_RESOURCE_STATES kErReadState = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER |
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

  struct TriObj {
    ComPtrResource vb;
    ComPtrResource blas;
    float base_x = 0.0f;
  };

  ~RtTestFixture();

  // Returns false (and prints a skip notice) if no hardware DXR 1.1 adapter is available.
  bool Init();
  void Shutdown();

  void CheckNoD3dErrors(const char* where);
  void WaitQueue(ID3D12CommandQueue* q);
  ComPtrResource MakeBuffer(UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                            D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE);

  ComPtrResource MakeSky(ID3D12GraphicsCommandList* list, float r, float g, float b);
  D3D12_RAYTRACING_GEOMETRY_DESC MakeGeom(uint32_t i) const;
  void RecordAnim(ID3D12GraphicsCommandList4* cl, uint32_t i, float dx, float dy, float dz,
                  ID3D12PipelineState* pso = nullptr);
  void RecordBlasRefit(ID3D12GraphicsCommandList4* cl, uint32_t i, bool use_ptr_layout = false);
  void RecordBlasFullBuild(ID3D12GraphicsCommandList4* cl, uint32_t i, bool reverse_barriers);
  void RecordTlasBuild(ID3D12GraphicsCommandList4* cl);
  void TraceShadows(uint32_t expected_mask, const char* label, bool rebuild_tlas = true);

  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<ID3D12Device5> dev5;
  Microsoft::WRL::ComPtr<ID3D12InfoQueue> info_queue;
  bool has_iq = false;

  HMODULE d3dcompiler = nullptr;
  Microsoft::WRL::ComPtr<ID3D12RootSignature> anim_rs;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> anim_pso;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> other_pso;
  Microsoft::WRL::ComPtr<ID3D12RootSignature> probe_rs;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> probe_pso;

  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_b;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc_b;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList4> cmd;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList4> cmd_b;

  Microsoft::WRL::ComPtr<ID3D12Fence> sync_fence;
  HANDLE fence_ev = nullptr;
  UINT64 fence_val = 0;

  std::atomic<bool> rt_plus_enabled{true};
  erdlss::RtBlasBatch batch{rt_plus_enabled};

  ComPtrResource shared_ib;
  std::vector<TriObj> objs;
  D3D12_RAYTRACING_GEOMETRY_DESC sample_geom = {};
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS blas_pre_in = {};
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO blas_pre = {};
  UINT64 shared_scratch_bytes = 0;
  ComPtrResource shared_scratch;
  ComPtrResource tlas;
  ComPtrResource inst_buf;
  ComPtrResource hits_uav;
  ComPtrResource hits_rb;
};

void RunRtBlasTests(RtTestFixture& fx);
void RunRtFeatureTests(RtTestFixture& fx);
void RunRtPipelineTlasTests(RtTestFixture& fx);
void RunRtD3d12HooksTests(RtTestFixture& fx);
void RunRtHitSceneTests(RtTestFixture& fx);
void RunRtPropBlasTests(RtTestFixture& fx);
void RunRtSurfaceTests(RtTestFixture& fx);
void RunRtIndirectTests(RtTestFixture& fx);
void RunRtSunTests(RtTestFixture& fx);
void RunRtLocalTests(RtTestFixture& fx);

}  // namespace erdlss_test
