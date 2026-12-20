// Shared DXR 1.1 GPU fixture implementation for RT regression tests.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "d3d12_util.hpp"
#include "kTestBlasProbeCs.h"
#include "test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace erdlss_test {

using Microsoft::WRL::ComPtr;

RtTestFixture::~RtTestFixture() { Shutdown(); }

void RtTestFixture::CheckNoD3dErrors(const char* where) {
  if (!has_iq) return;
  const UINT64 count = info_queue->GetNumStoredMessages();
  for (UINT64 i = 0; i < count; ++i) {
    SIZE_T len = 0;
    info_queue->GetMessage(i, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
    if (SUCCEEDED(info_queue->GetMessage(i, msg, &len)) &&
        (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR || msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)) {
      throw std::runtime_error(std::string("D3D12 debug error in ") + where + ": " + msg->pDescription);
    }
  }
  info_queue->ClearStoredMessages();
}

void RtTestFixture::WaitQueue(ID3D12CommandQueue* q) {
  const UINT64 v = ++fence_val;
  Check(SUCCEEDED(q->Signal(sync_fence.Get(), v)), "signal sync fence");
  if (sync_fence->GetCompletedValue() < v) {
    Check(SUCCEEDED(sync_fence->SetEventOnCompletion(v, fence_ev)), "set fence event");
    Check(WaitForSingleObject(fence_ev, 10000) == WAIT_OBJECT_0, "wait for GPU");
  }
}

RtTestFixture::ComPtrResource RtTestFixture::MakeBuffer(UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                                                        D3D12_RESOURCE_FLAGS flags) {
  D3D12_HEAP_PROPERTIES hp = {};
  hp.Type = heap;
  D3D12_RESOURCE_DESC rd = {};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = bytes;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.SampleDesc.Count = 1;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = flags;
  ComPtr<ID3D12Resource> res;
  Check(SUCCEEDED(dev5->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res))),
        "create RT fixture buffer");
  return res;
}

RtTestFixture::ComPtrResource RtTestFixture::MakeSky(ID3D12GraphicsCommandList* list, float r, float g, float b) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = desc.Height = 4;
  desc.DepthOrArraySize = 6;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
  desc.SampleDesc.Count = 1;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  ComPtrResource sky;
  Check(SUCCEEDED(dev5->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                nullptr, IID_PPV_ARGS(&sky))), "Create uniform sky cube");
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  hd.NumDescriptors = 1;
  ComPtr<ID3D12DescriptorHeap> views;
  Check(SUCCEEDED(dev5->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&views))), "Create sky RTV heap");
  const auto rtv = views->GetCPUDescriptorHandleForHeapStart();
  dev5->CreateRenderTargetView(sky.Get(), nullptr, rtv);
  const float color[] = {r, g, b, 1.0f};
  list->ClearRenderTargetView(rtv, color, 0, nullptr);
  const auto barrier = erdlss::Transition(sky.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET,
                                          D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  list->ResourceBarrier(1, &barrier);
  return sky;
}

bool RtTestFixture::Init() {
  ComPtr<ID3D12Debug> debug;
  if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();

  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory for RT tests");
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> adapter;
    if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 ad = {};
    adapter->GetDesc1(&ad);
    if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    ComPtr<ID3D12Device5> cand;
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&cand)))) continue;
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
    if (SUCCEEDED(cand->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))) &&
        o5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1) {
      dev5 = cand;
      break;
    }
  }
  if (!dev5) {
    std::printf("DXR 1.1 GPU test skipped (no DXR 1.1 hardware adapter)\n");
    return false;
  }

  has_iq = SUCCEEDED(dev5.As(&info_queue));
  if (has_iq) info_queue->ClearStoredMessages();

  // Compile tiny compute shaders dynamically via d3dcompiler_47.dll (anim_pso writes shifted triangle vertices).
  d3dcompiler = LoadLibraryW(L"d3dcompiler_47.dll");
  Check(d3dcompiler != nullptr, "load d3dcompiler_47.dll for anim shader");
  using D3DCompileFn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const void*, void*, LPCSTR, LPCSTR, UINT, UINT,
                                        ID3DBlob**, ID3DBlob**);
  const auto pD3DCompile = reinterpret_cast<D3DCompileFn>(GetProcAddress(d3dcompiler, "D3DCompile"));
  Check(pD3DCompile != nullptr, "resolve D3DCompile");

  static const char kAnimShaderSrc[] = R"(
    cbuffer MoveCB : register(b0) { float4 v0; float4 v1; float4 v2; float4 delta; };
    RWByteAddressBuffer outVb : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
      outVb.Store3(0,  asuint(v0.xyz + delta.xyz));
      outVb.Store3(12, asuint(v1.xyz + delta.xyz));
      outVb.Store3(24, asuint(v2.xyz + delta.xyz));
    }
  )";
  static const char kOtherShaderSrc[] = R"(
    RWByteAddressBuffer outVb : register(u0);
    [numthreads(1, 1, 1)]
    void main() { outVb.Store(0, outVb.Load(0)); }
  )";
  ComPtr<ID3DBlob> anim_blob, other_blob, err_blob;
  Check(SUCCEEDED(pD3DCompile(kAnimShaderSrc, sizeof(kAnimShaderSrc) - 1, "anim.hlsl", nullptr, nullptr, "main",
                              "cs_5_0", 0, 0, &anim_blob, &err_blob)),
        "compile anim compute shader");
  Check(SUCCEEDED(pD3DCompile(kOtherShaderSrc, sizeof(kOtherShaderSrc) - 1, "other.hlsl", nullptr, nullptr, "main",
                              "cs_5_0", 0, 0, &other_blob, &err_blob)),
        "compile auxiliary compute shader");

  // Root signature: param 0 = 16 root constants (b0), param 1 = root UAV (u0).
  D3D12_ROOT_PARAMETER anim_params[2] = {};
  anim_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  anim_params[0].Constants = {0, 0, 16};
  anim_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  anim_params[1].Descriptor = {0, 0};
  D3D12_ROOT_SIGNATURE_DESC anim_rs_desc = {};
  anim_rs_desc.NumParameters = 2;
  anim_rs_desc.pParameters = anim_params;
  ComPtr<ID3DBlob> rs_blob;
  Check(SUCCEEDED(D3D12SerializeRootSignature(&anim_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &err_blob)),
        "serialize anim root signature");
  Check(SUCCEEDED(dev5->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(),
                                            IID_PPV_ARGS(&anim_rs))),
        "create anim root signature");

  D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = anim_rs.Get();
  pso_desc.CS = {anim_blob->GetBufferPointer(), anim_blob->GetBufferSize()};
  Check(SUCCEEDED(dev5->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&anim_pso))), "create anim PSO");
  pso_desc.CS = {other_blob->GetBufferPointer(), other_blob->GetBufferSize()};
  Check(SUCCEEDED(dev5->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&other_pso))), "create other PSO");

  // Command queues, allocators, command lists, fence.
  D3D12_COMMAND_QUEUE_DESC qd = {};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  Check(SUCCEEDED(dev5->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))), "create primary queue");
  Check(SUCCEEDED(dev5->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_b))), "create secondary queue");

  Check(SUCCEEDED(dev5->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))),
        "create primary allocator");
  Check(SUCCEEDED(dev5->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_b))),
        "create secondary allocator");

  Check(SUCCEEDED(dev5->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd))),
        "create primary list");
  Check(SUCCEEDED(cmd->Close()), "close primary list initially");
  Check(SUCCEEDED(dev5->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_b.Get(), nullptr,
                                          IID_PPV_ARGS(&cmd_b))),
        "create secondary list");
  Check(SUCCEEDED(cmd_b->Close()), "close secondary list initially");

  Check(SUCCEEDED(dev5->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&sync_fence))), "create sync fence");
  fence_ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);

  // Initialize RtBlasBatch and install hooks.
  Check(batch.Init(dev5.Get()), "init RtBlasBatch");
  Check(batch.InstallQueueHook(queue.Get()), "install RtBlasBatch queue hook A");
  Check(batch.InstallQueueHook(queue_b.Get()), "install RtBlasBatch queue hook B");
  Check(batch.InstallCommandListHook(cmd.Get()), "install RtBlasBatch cmd hook");
  Check(batch.InstallCommandListHook(cmd_b.Get()), "install RtBlasBatch cmd_b hook");
  Check(batch.IsRegisteredCommandList(cmd.Get()) && batch.IsRegisteredCommandList(cmd_b.Get()),
        "registered command lists tracked explicitly");
  batch.RegisterAnimPso(anim_pso.Get());

  // Build 10 moving triangle BLASes sharing one read-only index buffer [0, 1, 2].
  shared_ib = MakeBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  {
    void* p = nullptr;
    Check(SUCCEEDED(shared_ib->Map(0, nullptr, &p)), "map shared IB");
    const uint16_t idx[3] = {0, 1, 2};
    std::memcpy(p, idx, sizeof(idx));
    shared_ib->Unmap(0, nullptr);
  }

  objs.resize(kNumObjects);

  // Query BLAS prebuild size for 1 triangle (ALLOW_UPDATE | PREFER_FAST_BUILD).
  sample_geom = {};
  sample_geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
  sample_geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
  sample_geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
  sample_geom.Triangles.VertexCount = 3;
  sample_geom.Triangles.VertexBuffer.StrideInBytes = 12;
  sample_geom.Triangles.IndexFormat = DXGI_FORMAT_R16_UINT;
  sample_geom.Triangles.IndexCount = 3;
  blas_pre_in = {};
  blas_pre_in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  blas_pre_in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
  blas_pre_in.NumDescs = 1;
  blas_pre_in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  blas_pre_in.pGeometryDescs = &sample_geom;
  blas_pre = {};
  dev5->GetRaytracingAccelerationStructurePrebuildInfo(&blas_pre_in, &blas_pre);

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlas_pre_in = {};
  tlas_pre_in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  tlas_pre_in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  tlas_pre_in.NumDescs = kNumObjects;
  tlas_pre_in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlas_pre = {};
  dev5->GetRaytracingAccelerationStructurePrebuildInfo(&tlas_pre_in, &tlas_pre);

  shared_scratch_bytes =
      (std::max)((std::max)(blas_pre.ScratchDataSizeInBytes, tlas_pre.ScratchDataSizeInBytes), UINT64{65536});
  shared_scratch = MakeBuffer(shared_scratch_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  tlas = MakeBuffer((std::max)(tlas_pre.ResultDataMaxSizeInBytes, UINT64{65536}), D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  inst_buf = MakeBuffer(kNumObjects * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD,
                        D3D12_RESOURCE_STATE_GENERIC_READ);

  for (uint32_t i = 0; i < kNumObjects; ++i) {
    objs[i].base_x = static_cast<float>(i) * 4.0f;
    objs[i].vb = MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, kErReadState, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    objs[i].blas = MakeBuffer((std::max)(blas_pre.ResultDataMaxSizeInBytes, UINT64{65536}), D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  }
  {
    void* p = nullptr;
    Check(SUCCEEDED(inst_buf->Map(0, nullptr, &p)), "map TLAS instances");
    auto* inst = static_cast<D3D12_RAYTRACING_INSTANCE_DESC*>(p);
    for (uint32_t i = 0; i < kNumObjects; ++i) {
      inst[i] = {};
      inst[i].Transform[0][0] = 1.0f;
      inst[i].Transform[1][1] = 1.0f;
      inst[i].Transform[2][2] = 1.0f;
      inst[i].InstanceID = i;
      inst[i].InstanceMask = 0xFF;
      inst[i].Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
      inst[i].InstanceContributionToHitGroupIndex = 0;
      inst[i].AccelerationStructure = objs[i].blas->GetGPUVirtualAddress();
    }
    inst_buf->Unmap(0, nullptr);
  }

  // Initial full build of all 10 BLASes (in kNative mode) so subsequent updates are valid in-place refits.
  batch.SetMode(erdlss::RtBlasBatch::Mode::kNative);
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for initial BLAS builds");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for initial BLAS builds");
  for (uint32_t i = 0; i < kNumObjects; ++i) {
    RecordAnim(cmd.Get(), i, 0.0f, 0.0f, 0.0f);
    RecordBlasFullBuild(cmd.Get(), i, false);
  }
  RecordTlasBuild(cmd.Get());
  Check(SUCCEEDED(cmd->Close()), "close initial BLAS builds");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    WaitQueue(queue.Get());
  }
  CheckNoD3dErrors("initial BLAS builds");

  // Minimal DXR 1.1 RayQuery probe: traces 10 orthographic +Z rays at (i * 4.0, 0, 0) against TLAS.
  D3D12_ROOT_PARAMETER probe_params[2] = {};
  probe_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  probe_params[0].Descriptor = {0, 0};  // t0: TLAS
  probe_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  probe_params[1].Descriptor = {0, 0};  // u0: hits buffer
  D3D12_ROOT_SIGNATURE_DESC probe_rs_desc = {};
  probe_rs_desc.NumParameters = 2;
  probe_rs_desc.pParameters = probe_params;
  ComPtr<ID3DBlob> probe_rs_blob;
  Check(SUCCEEDED(D3D12SerializeRootSignature(&probe_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &probe_rs_blob, &err_blob)),
        "serialize probe root signature");
  Check(SUCCEEDED(dev5->CreateRootSignature(0, probe_rs_blob->GetBufferPointer(), probe_rs_blob->GetBufferSize(),
                                            IID_PPV_ARGS(&probe_rs))),
        "create probe root signature");
  D3D12_COMPUTE_PIPELINE_STATE_DESC probe_pso_desc = {};
  probe_pso_desc.pRootSignature = probe_rs.Get();
  probe_pso_desc.CS = {kTestBlasProbeCs, sizeof(kTestBlasProbeCs)};
  Check(SUCCEEDED(dev5->CreateComputePipelineState(&probe_pso_desc, IID_PPV_ARGS(&probe_pso))),
        "create probe PSO");

  hits_uav = MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  hits_rb = MakeBuffer(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  return true;
}

void RtTestFixture::Shutdown() {
  if (queue_b) batch.OnQueueDestroyed(queue_b.Get());
  if (queue) batch.OnQueueDestroyed(queue.Get());
  batch.Shutdown();
  if (fence_ev != nullptr) {
    CloseHandle(fence_ev);
    fence_ev = nullptr;
  }
  hits_rb.Reset();
  hits_uav.Reset();
  inst_buf.Reset();
  tlas.Reset();
  shared_scratch.Reset();
  objs.clear();
  shared_ib.Reset();
  sync_fence.Reset();
  cmd_b.Reset();
  cmd.Reset();
  alloc_b.Reset();
  alloc.Reset();
  queue_b.Reset();
  queue.Reset();
  probe_pso.Reset();
  probe_rs.Reset();
  other_pso.Reset();
  anim_pso.Reset();
  anim_rs.Reset();
  if (d3dcompiler != nullptr) {
    FreeLibrary(d3dcompiler);
    d3dcompiler = nullptr;
  }
  if (has_iq) {
    CheckNoD3dErrors("RT fixture teardown");
    info_queue.Reset();
    has_iq = false;
  }
  dev5.Reset();
  factory.Reset();
}

D3D12_RAYTRACING_GEOMETRY_DESC RtTestFixture::MakeGeom(uint32_t i) const {
  D3D12_RAYTRACING_GEOMETRY_DESC g = sample_geom;
  g.Triangles.VertexBuffer.StartAddress = objs[i].vb->GetGPUVirtualAddress();
  g.Triangles.IndexBuffer = shared_ib->GetGPUVirtualAddress();
  return g;
}

void RtTestFixture::RecordAnim(ID3D12GraphicsCommandList4* cl, uint32_t i, float dx, float dy, float dz,
                               ID3D12PipelineState* pso) {
  const D3D12_RESOURCE_BARRIER to_uav =
      erdlss::Transition(objs[i].vb.Get(), kErReadState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cl->ResourceBarrier(1, &to_uav);
  cl->SetComputeRootSignature(anim_rs.Get());
  cl->SetPipelineState(pso != nullptr ? pso : anim_pso.Get());
  const float cx = objs[i].base_x;
  const float consts[16] = {
      cx - 1.0f, -1.0f, 1.0f, 0.0f,
      cx + 1.0f, -1.0f, 1.0f, 0.0f,
      cx,         1.5f, 1.0f, 0.0f,
      dx,         dy,   dz,   0.0f,
  };
  cl->SetComputeRoot32BitConstants(0, 16, consts, 0);
  cl->SetComputeRootUnorderedAccessView(1, objs[i].vb->GetGPUVirtualAddress());
  cl->Dispatch(1, 1, 1);
  const D3D12_RESOURCE_BARRIER to_read =
      erdlss::Transition(objs[i].vb.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kErReadState);
  cl->ResourceBarrier(1, &to_read);
}

void RtTestFixture::RecordBlasRefit(ID3D12GraphicsCommandList4* cl, uint32_t i, bool use_ptr_layout) {
  D3D12_RAYTRACING_GEOMETRY_DESC g = MakeGeom(i);
  const D3D12_RAYTRACING_GEOMETRY_DESC* gp = &g;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
  bd.DestAccelerationStructureData = objs[i].blas->GetGPUVirtualAddress();
  bd.SourceAccelerationStructureData = objs[i].blas->GetGPUVirtualAddress();
  bd.ScratchAccelerationStructureData = shared_scratch->GetGPUVirtualAddress();
  bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD |
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
  bd.Inputs.NumDescs = 1;
  if (use_ptr_layout) {
    bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
    bd.Inputs.ppGeometryDescs = &gp;
  } else {
    bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bd.Inputs.pGeometryDescs = &g;
  }
  cl->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
  D3D12_RESOURCE_BARRIER uavs[2] = {};
  uavs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  uavs[0].UAV.pResource = shared_scratch.Get();
  uavs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  uavs[1].UAV.pResource = objs[i].blas.Get();
  cl->ResourceBarrier(2, uavs);
}

void RtTestFixture::RecordBlasFullBuild(ID3D12GraphicsCommandList4* cl, uint32_t i, bool reverse_barriers) {
  D3D12_RAYTRACING_GEOMETRY_DESC g = MakeGeom(i);
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
  bd.DestAccelerationStructureData = objs[i].blas->GetGPUVirtualAddress();
  bd.SourceAccelerationStructureData = 0;
  bd.ScratchAccelerationStructureData = shared_scratch->GetGPUVirtualAddress();
  bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
  bd.Inputs.NumDescs = 1;
  bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  bd.Inputs.pGeometryDescs = &g;
  cl->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
  D3D12_RESOURCE_BARRIER uavs[2] = {};
  uavs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  uavs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  if (reverse_barriers) {
    uavs[0].UAV.pResource = objs[i].blas.Get();
    uavs[1].UAV.pResource = shared_scratch.Get();
  } else {
    uavs[0].UAV.pResource = shared_scratch.Get();
    uavs[1].UAV.pResource = objs[i].blas.Get();
  }
  cl->ResourceBarrier(2, uavs);
}

void RtTestFixture::RecordTlasBuild(ID3D12GraphicsCommandList4* cl) {
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
  td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
  td.ScratchAccelerationStructureData = shared_scratch->GetGPUVirtualAddress();
  td.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  td.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  td.Inputs.NumDescs = kNumObjects;
  td.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  td.Inputs.InstanceDescs = inst_buf->GetGPUVirtualAddress();
  cl->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
  D3D12_RESOURCE_BARRIER uav = {};
  uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  uav.UAV.pResource = tlas.Get();
  cl->ResourceBarrier(1, &uav);
}

void RtTestFixture::TraceShadows(uint32_t expected_mask, const char* label, bool rebuild_tlas) {
  Check(SUCCEEDED(alloc_b->Reset()), "reset trace alloc");
  Check(SUCCEEDED(cmd_b->Reset(alloc_b.Get(), nullptr)), "reset trace cmd");
  if (rebuild_tlas) RecordTlasBuild(cmd_b.Get());
  cmd_b->SetComputeRootSignature(probe_rs.Get());
  cmd_b->SetPipelineState(probe_pso.Get());
  cmd_b->SetComputeRootShaderResourceView(0, tlas->GetGPUVirtualAddress());
  cmd_b->SetComputeRootUnorderedAccessView(1, hits_uav->GetGPUVirtualAddress());
  cmd_b->Dispatch(kNumObjects, 1, 1);
  D3D12_RESOURCE_BARRIER to_src =
      erdlss::Transition(hits_uav.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  cmd_b->ResourceBarrier(1, &to_src);
  cmd_b->CopyBufferRegion(hits_rb.Get(), 0, hits_uav.Get(), 0, kNumObjects * sizeof(uint32_t));
  D3D12_RESOURCE_BARRIER to_uav =
      erdlss::Transition(hits_uav.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd_b->ResourceBarrier(1, &to_uav);
  Check(SUCCEEDED(cmd_b->Close()), "close trace cmd");
  ID3D12CommandList* list = cmd_b.Get();
  queue->ExecuteCommandLists(1, &list);
  WaitQueue(queue.Get());
  void* p = nullptr;
  Check(SUCCEEDED(hits_rb->Map(0, nullptr, &p)), "map trace readback");
  const auto* hits = static_cast<const uint32_t*>(p);
  for (uint32_t i = 0; i < kNumObjects; ++i) {
    const bool expect_blocked = ((expected_mask >> i) & 1u) != 0;
    Check(hits[i] == (expect_blocked ? 1u : 0u), label);
  }
  const D3D12_RANGE none = {0, 0};
  hits_rb->Unmap(0, &none);
  CheckNoD3dErrors(label);
}

}  // namespace erdlss_test
