// GPU regression checks for RtBlasBatch: parity, hazards, replay, fence recycling, multi-device isolation, scratch cap.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "d3d12_util.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cstring>

namespace erdlss_test {

using BatchMode = erdlss::RtBlasBatch::Mode;
using Microsoft::WRL::ComPtr;

void RunRtBlasTests(RtTestFixture& fx) {
  auto& batch = fx.batch;
  auto& alloc = fx.alloc;
  auto& alloc_b = fx.alloc_b;
  auto& cmd = fx.cmd;
  auto& cmd_b = fx.cmd_b;
  auto& queue = fx.queue;
  auto& queue_b = fx.queue_b;
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  constexpr D3D12_RESOURCE_STATES kErReadState = RtTestFixture::kErReadState;

  // 1) Parity across native vs groupbarriers on moving triangles + shared IB (including ARRAY_OF_POINTERS layout on odd objects).
  Check(erdlss::RtBlasBatch::NormalizeMode(0) == BatchMode::kNative &&
            erdlss::RtBlasBatch::NormalizeMode(1) == BatchMode::kGroupBarriers &&
            erdlss::RtBlasBatch::NormalizeMode(2) == BatchMode::kGroupBarriers &&
            erdlss::RtBlasBatch::NormalizeMode(3) == BatchMode::kGroupBarriers,
        "legacy ini modes 1 and 2 must remap to kGroupBarriers");
  batch.SetRequireKnownAnimPso(true);
  batch.SetGroupCap(4);
  // Compare native, RT+ bypass with batching configured, and the same preset re-enabled.
  const uint32_t masks[] = {0b1010101010u, 0b1100001100u, 0b0011110011u};
  for (size_t m = 0; m < std::size(masks); ++m) {
    batch.ResetCounters();
    batch.SetMode(m == 0 ? BatchMode::kNative : BatchMode::kGroupBarriers);
    fx.rt_plus_enabled = m != 1;
    Check(SUCCEEDED(alloc->Reset()), "reset alloc for mode parity");
    Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for mode parity");
    for (uint32_t i = 0; i < kNumObjects; ++i) {
      const bool block = ((masks[m] >> i) & 1u) != 0;
      fx.RecordAnim(cmd.Get(), i, block ? 0.0f : 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), i, (i & 1u) != 0);
    }
    Check(SUCCEEDED(cmd->Close()), "close mode parity list");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    fx.TraceShadows(masks[m], "BLAS batcher moving-triangle shadow parity");
    const auto st = batch.GetStats();
    if (m < 2) {
      Check(st.refits_intercepted == 0 && st.groups_flushed == 0 && st.read_to_uav_hoisted == 0,
            "native mode must not intercept refits or hoist barriers");
    } else {
      Check(st.refits_intercepted == kNumObjects && st.refits_grouped == kNumObjects && st.groups_flushed == 3 &&
                st.early_flushes == 0 && st.read_to_uav_hoisted == kNumObjects - 1,
            "groupbarriers mode batches 10 refits into 3 groups (4+4+2), hoists 9 READ->UAV barriers, 0 early flushes");
    }
  }

  // 2) Duplicate destination BLAS hazard: BLAS 0 refit to lit, then refit AGAIN in same list to blocked.
  batch.ResetCounters();
  batch.SetMode(BatchMode::kGroupBarriers);
  batch.SetGroupCap(8);
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for duplicate dst");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for duplicate dst");
  fx.RecordAnim(cmd.Get(), 0, 200.0f, 0.0f, 0.0f);  // lit first
  fx.RecordBlasRefit(cmd.Get(), 0);
  fx.RecordAnim(cmd.Get(), 1, 0.0f, 0.0f, 0.0f);  // blocked
  fx.RecordBlasRefit(cmd.Get(), 1);
  // Overwrite VB 0 -> must trigger early flush BEFORE anim 0 overwrites VB 0, then refit BLAS 0 to blocked!
  fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 0);
  for (uint32_t i = 2; i < kNumObjects; ++i) {
    fx.RecordAnim(cmd.Get(), i, 200.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), i);
  }
  Check(SUCCEEDED(cmd->Close()), "close duplicate dst list");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  fx.TraceShadows(0b0000000011u, "duplicate destination & posed-VB overwrite preserve final pose");
  Check(batch.GetStats().early_flushes >= 1, "posed-VB overwrite / duplicate dst triggers early flush");

  // 3) Full BLAS build with reversed barrier order [UAV(dst), UAV(scratch)] between refits.
  batch.ResetCounters();
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for full build between refits");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for full build between refits");
  fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 0);
  fx.RecordAnim(cmd.Get(), 1, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasFullBuild(cmd.Get(), 1, /*reverse_barriers=*/true);
  fx.RecordAnim(cmd.Get(), 2, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 2);
  for (uint32_t i = 3; i < kNumObjects; ++i) {
    fx.RecordAnim(cmd.Get(), i, 200.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), i);
  }
  Check(SUCCEEDED(cmd->Close()), "close full-build-between-refits list");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  fx.TraceShadows(0b0000000111u, "full build with reversed barriers between refits keeps parity");
  Check(batch.GetStats().refits_intercepted == kNumObjects - 1 && batch.GetStats().early_flushes >= 1,
        "full build stays native and flushes preceding group");

  // 4) Postbuild descriptors, unrecognized PSO, mixed/NULL barriers, unexpected consumer, scheduler-skipped build.
  ComPtr<ID3D12Resource> postbuild_buf = fx.MakeBuffer(
      256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ComPtr<ID3D12Resource> copy_src = fx.MakeBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  ComPtr<ID3D12Resource> copy_dst = fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);

  batch.ResetCounters();
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for boundary/hazard tests");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for boundary/hazard tests");
  // Refit 0 (blocked)
  fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 0);
  // Scheduler-skipped build for BLAS 9 leaves a native [UAV(scratch), UAV(blas9)] pair (must not break or drop!).
  batch.NotifySchedulerSkippedBuild(cmd.Get(), fx.objs[9].blas->GetGPUVirtualAddress());
  {
    D3D12_RESOURCE_BARRIER skip_uavs[2] = {};
    skip_uavs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    skip_uavs[0].UAV.pResource = fx.shared_scratch.Get();
    skip_uavs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    skip_uavs[1].UAV.pResource = fx.objs[9].blas.Get();
    cmd->ResourceBarrier(2, skip_uavs);
  }
  // Unregistered compute PSO dispatch -> must trigger early flush!
  fx.RecordAnim(cmd.Get(), 1, 200.0f, 0.0f, 0.0f, fx.other_pso.Get());
  // Re-animate with real anim_pso so object 1 moves to blocked.
  fx.RecordAnim(cmd.Get(), 1, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 1);
  // Unexpected consumer (CopyBufferRegion) -> must trigger early flush!
  cmd->CopyBufferRegion(copy_dst.Get(), 0, copy_src.Get(), 0, 64);
  // Refit 2 (blocked), then NULL UAV barrier -> must trigger early flush!
  fx.RecordAnim(cmd.Get(), 2, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 2);
  {
    D3D12_RESOURCE_BARRIER null_uav = {};
    null_uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    null_uav.UAV.pResource = nullptr;
    cmd->ResourceBarrier(1, &null_uav);
  }
  // Refit 3 (blocked), then refit 4 with NumPostbuildInfoDescs == 1 -> must flush group & run refit 4 natively!
  fx.RecordAnim(cmd.Get(), 3, 0.0f, 0.0f, 0.0f);
  fx.RecordBlasRefit(cmd.Get(), 3);
  fx.RecordAnim(cmd.Get(), 4, 0.0f, 0.0f, 0.0f);
  {
    D3D12_RAYTRACING_GEOMETRY_DESC g = fx.MakeGeom(4);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
    bd.DestAccelerationStructureData = fx.objs[4].blas->GetGPUVirtualAddress();
    bd.SourceAccelerationStructureData = fx.objs[4].blas->GetGPUVirtualAddress();
    bd.ScratchAccelerationStructureData = fx.shared_scratch->GetGPUVirtualAddress();
    bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    bd.Inputs.NumDescs = 1;
    bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bd.Inputs.pGeometryDescs = &g;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC pbi = {};
    pbi.DestBuffer = postbuild_buf->GetGPUVirtualAddress();
    pbi.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE;
    cmd->BuildRaytracingAccelerationStructure(&bd, 1, &pbi);
    D3D12_RESOURCE_BARRIER uavs[2] = {};
    uavs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavs[0].UAV.pResource = fx.shared_scratch.Get();
    uavs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavs[1].UAV.pResource = fx.objs[4].blas.Get();
    cmd->ResourceBarrier(2, uavs);
  }
  for (uint32_t i = 5; i < kNumObjects; ++i) {
    fx.RecordAnim(cmd.Get(), i, 200.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), i);
  }
  Check(SUCCEEDED(cmd->Close()), "close boundary/hazard list");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  fx.TraceShadows(0b0000011111u, "boundary flushes, unknown PSO, postbuild & skipped build preserve parity");
  Check(batch.GetStats().early_flushes >= 4, "unknown PSO, CopyBufferRegion, NULL UAV, postbuild each flush early");

  // 5) Closed command-list replay + delayed per-queue fence retirement + scratch page recycling (no unbounded growth).
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for replay & fence test");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for replay & fence test");
  for (uint32_t i = 0; i < kNumObjects; ++i) {
    fx.RecordAnim(cmd.Get(), i, (i % 2 == 0) ? 0.0f : 200.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), i);
  }
  Check(SUCCEEDED(cmd->Close()), "close replay list");

  // Hold queue A behind a gate fence and submit cmd (execution #1).
  ComPtr<ID3D12Fence> gate_fence;
  Check(SUCCEEDED(fx.dev5->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate_fence))), "create gate fence");
  Check(SUCCEEDED(queue->Wait(gate_fence.Get(), 1)), "gate queue A");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
  }
  // While queue A is held, record an independent refit on cmd_b/queue_b -> MUST allocate a 2nd scratch page (never reuse A's!).
  ComPtr<ID3D12Resource> iso_vb =
      fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, kErReadState, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ComPtr<ID3D12Resource> iso_blas = fx.MakeBuffer(
      (std::max)(fx.blas_pre.ResultDataMaxSizeInBytes, UINT64{65536}), D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ComPtr<ID3D12Resource> iso_scratch =
      fx.MakeBuffer(fx.shared_scratch_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  // Build iso_blas initially on queue_b (native full build, no private scratch consumed).
  Check(SUCCEEDED(alloc_b->Reset()), "reset alloc_b for iso full build");
  Check(SUCCEEDED(cmd_b->Reset(alloc_b.Get(), nullptr)), "reset cmd_b for iso full build");
  {
    const D3D12_RESOURCE_BARRIER to_uav =
        erdlss::Transition(iso_vb.Get(), kErReadState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd_b->ResourceBarrier(1, &to_uav);
    cmd_b->SetComputeRootSignature(fx.anim_rs.Get());
    cmd_b->SetPipelineState(fx.anim_pso.Get());
    const float c[16] = {-1, -1, 1, 0, 1, -1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0};
    cmd_b->SetComputeRoot32BitConstants(0, 16, c, 0);
    cmd_b->SetComputeRootUnorderedAccessView(1, iso_vb->GetGPUVirtualAddress());
    cmd_b->Dispatch(1, 1, 1);
    const D3D12_RESOURCE_BARRIER to_rd =
        erdlss::Transition(iso_vb.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kErReadState);
    cmd_b->ResourceBarrier(1, &to_rd);
    D3D12_RAYTRACING_GEOMETRY_DESC g = fx.sample_geom;
    g.Triangles.VertexBuffer.StartAddress = iso_vb->GetGPUVirtualAddress();
    g.Triangles.IndexBuffer = fx.shared_ib->GetGPUVirtualAddress();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
    bd.DestAccelerationStructureData = iso_blas->GetGPUVirtualAddress();
    bd.ScratchAccelerationStructureData = iso_scratch->GetGPUVirtualAddress();
    bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    bd.Inputs.NumDescs = 1;
    bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bd.Inputs.pGeometryDescs = &g;
    cmd_b->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = iso_blas.Get();
    cmd_b->ResourceBarrier(1, &uav);
  }
  Check(SUCCEEDED(cmd_b->Close()), "close iso full build");
  {
    ID3D12CommandList* lb = cmd_b.Get();
    queue_b->ExecuteCommandLists(1, &lb);
    fx.WaitQueue(queue_b.Get());
  }
  const size_t pages_while_held_before = batch.ScratchPageCount();
  Check(pages_while_held_before >= 1, "queue A owns at least 1 scratch page");
  Check(SUCCEEDED(alloc_b->Reset()), "reset alloc_b for held-queue refit");
  Check(SUCCEEDED(cmd_b->Reset(alloc_b.Get(), nullptr)), "reset cmd_b for held-queue refit");
  {
    const D3D12_RESOURCE_BARRIER to_uav =
        erdlss::Transition(iso_vb.Get(), kErReadState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd_b->ResourceBarrier(1, &to_uav);
    cmd_b->SetComputeRootSignature(fx.anim_rs.Get());
    cmd_b->SetPipelineState(fx.anim_pso.Get());
    const float c[16] = {-1, -1, 1, 0, 1, -1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0};
    cmd_b->SetComputeRoot32BitConstants(0, 16, c, 0);
    cmd_b->SetComputeRootUnorderedAccessView(1, iso_vb->GetGPUVirtualAddress());
    cmd_b->Dispatch(1, 1, 1);
    const D3D12_RESOURCE_BARRIER to_rd =
        erdlss::Transition(iso_vb.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kErReadState);
    cmd_b->ResourceBarrier(1, &to_rd);
    D3D12_RAYTRACING_GEOMETRY_DESC g = fx.sample_geom;
    g.Triangles.VertexBuffer.StartAddress = iso_vb->GetGPUVirtualAddress();
    g.Triangles.IndexBuffer = fx.shared_ib->GetGPUVirtualAddress();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
    bd.DestAccelerationStructureData = iso_blas->GetGPUVirtualAddress();
    bd.SourceAccelerationStructureData = iso_blas->GetGPUVirtualAddress();
    bd.ScratchAccelerationStructureData = iso_scratch->GetGPUVirtualAddress();
    bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD |
                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    bd.Inputs.NumDescs = 1;
    bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bd.Inputs.pGeometryDescs = &g;
    cmd_b->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
    D3D12_RESOURCE_BARRIER uavs[2] = {};
    uavs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavs[0].UAV.pResource = iso_scratch.Get();
    uavs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavs[1].UAV.pResource = iso_blas.Get();
    cmd_b->ResourceBarrier(2, uavs);
  }
  Check(SUCCEEDED(cmd_b->Close()), "close held-queue refit");
  {
    ID3D12CommandList* lb = cmd_b.Get();
    queue_b->ExecuteCommandLists(1, &lb);
    fx.WaitQueue(queue_b.Get());
  }
  Check(batch.ScratchPageCount() > pages_while_held_before,
        "held queue A page must NOT be reused by queue B while queue A is pending");
  Check(SUCCEEDED(gate_fence->Signal(1)), "unblock queue A");
  fx.WaitQueue(queue.Get());
  // Replay the exact same closed command list a second time without Reset (its scratch page stays owned by cmd).
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  fx.TraceShadows(0b0101010101u, "closed-list replay preserves exact shadows");

  // Recycle single page & pre-barrier command list across 10 sequential frames on queue A (must not grow pools!).
  const size_t pages_after_replay = batch.ScratchPageCount();
  const size_t pre_cmds_after_replay = batch.PreBarrierCmdCount();
  Check(pre_cmds_after_replay >= 1, "hoisted barriers allocate at least 1 reusable pre-barrier command list");
  for (int iter = 0; iter < 10; ++iter) {
    Check(SUCCEEDED(alloc->Reset()), "reset alloc for recycling loop");
    Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for recycling loop");
    for (uint32_t i = 0; i < kNumObjects; ++i) {
      fx.RecordAnim(cmd.Get(), i, ((iter & 1) != 0) ? 0.0f : 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), i);
    }
    Check(SUCCEEDED(cmd->Close()), "close recycling loop cmd");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  Check(batch.ScratchPageCount() == pages_after_replay, "completed scratch page recycles across 10 frames without growth");
  Check(batch.PreBarrierCmdCount() == pre_cmds_after_replay,
        "completed pre-barrier command list recycles across 10 frames without growth");

  // Two independently recorded workers must each execute their own pre-list, including on replay.
  {
    auto record = [&](ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList4* worker, uint32_t first) {
      Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(worker->Reset(allocator, nullptr)), "reset paired worker");
      for (uint32_t i = first; i < first + kNumObjects / 2; ++i) {
        fx.RecordAnim(worker, i, i == 1 || i == 8 ? 0.0f : 200.0f, 0.0f, 0.0f);
        fx.RecordBlasRefit(worker, i);
      }
      Check(SUCCEEDED(worker->Close()), "close paired worker");
    };
    // Discard an open recording without submitting or closing it. The next worker must be able to
    // reset the companion allocator, even though no queue fence was ever issued for this recording.
    {
      ComPtr<ID3D12CommandAllocator> scratch_alloc;
      ComPtr<ID3D12GraphicsCommandList4> abandoned;
      constexpr auto type = D3D12_COMMAND_LIST_TYPE_DIRECT;
      Check(SUCCEEDED(fx.dev5->CreateCommandAllocator(type, IID_PPV_ARGS(&scratch_alloc))) &&
                SUCCEEDED(fx.dev5->CreateCommandList(0, type, scratch_alloc.Get(), nullptr, IID_PPV_ARGS(&abandoned))) &&
                batch.InstallCommandListHook(abandoned.Get()), "create worker for discarded recording");
      batch.ResetCounters();
      for (uint32_t i = 0; i < 2; ++i) {
        fx.RecordAnim(abandoned.Get(), i, 0.0f, 0.0f, 0.0f);
        fx.RecordBlasRefit(abandoned.Get(), i);
      }
      Check(batch.GetStats().read_to_uav_hoisted == 1, "discarded worker owns an open pre-list");
      batch.OnCommandListDestroyed(abandoned.Get());
    }
    const size_t after_discard = batch.PreBarrierCmdCount();
    batch.ResetCounters();
    record(alloc.Get(), cmd.Get(), 0);
    Check(batch.PreBarrierCmdCount() == after_discard, "reuse the discarded worker's pre-list");
    record(alloc_b.Get(), cmd_b.Get(), kNumObjects / 2);
    Check(batch.GetStats().read_to_uav_hoisted == kNumObjects - 2 && batch.PreBarrierCmdCount() >= 2,
          "Each closed worker has its own pre-list before submission");
    ID3D12CommandList* workers[] = {cmd_b.Get(), cmd.Get()};
    for (int i = 0; i < 2; ++i) {
      queue->ExecuteCommandLists(2, workers);
      fx.WaitQueue(queue.Get());
    }
    // TraceShadows reuses cmd_b, so only reset it after the second execution.
    fx.TraceShadows(0b0100000010u, "Two workers in reversed submission order preserve shadows on replay");
    fx.CheckNoD3dErrors("paired worker replay");
  }

  // 5b) P1 review regression: UAV->READ without recognized animation + SetPredication must NEVER leave buffer in UAV.
  {
    ComPtr<ID3D12Resource> pred_buf = fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    batch.ResetCounters();
    batch.SetMode(BatchMode::kGroupBarriers);
    batch.SetGroupCap(8);
    Check(SUCCEEDED(alloc->Reset()), "reset alloc for SetPredication regression");
    Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for SetPredication regression");
    // Case A: plain GENERIC_READ -> UAV -> GENERIC_READ with zero dispatches, immediately followed by SetPredication.
    const D3D12_RESOURCE_BARRIER p_to_uav =
        erdlss::Transition(pred_buf.Get(), D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const D3D12_RESOURCE_BARRIER p_to_read =
        erdlss::Transition(pred_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_GENERIC_READ);
    cmd->ResourceBarrier(1, &p_to_uav);
    cmd->ResourceBarrier(1, &p_to_read);
    cmd->SetPredication(pred_buf.Get(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    cmd->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    // Case B: unrecognized PSO dispatch between GENERIC_READ -> UAV and UAV -> GENERIC_READ, followed by SetPredication.
    cmd->ResourceBarrier(1, &p_to_uav);
    cmd->SetComputeRootSignature(fx.anim_rs.Get());
    cmd->SetPipelineState(fx.other_pso.Get());
    cmd->SetComputeRootUnorderedAccessView(1, pred_buf->GetGPUVirtualAddress());
    cmd->Dispatch(1, 1, 1);
    cmd->ResourceBarrier(1, &p_to_read);
    cmd->SetPredication(pred_buf.Get(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    cmd->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    // Case C: SetPredication while a grouped BLAS refit is pending -> must flush pending refits cleanly!
    fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), 0);
    cmd->SetPredication(pred_buf.Get(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    cmd->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    Check(SUCCEEDED(cmd->Close()), "close SetPredication regression cmd");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    Check(batch.GetStats().early_flushes >= 1, "SetPredication flushes pending grouped BLAS refit");
    fx.CheckNoD3dErrors("SetPredication & non-anim UAV->READ regression");
  }

  // 5c) P1 review regression: unregistered command list (same device AND second D3D12 device sharing the hooked
  // vtable) must forward every command directly untouched (no held barriers, no cross-device scratch VA substitution).
  {
    ComPtr<ID3D12CommandAllocator> unreg_alloc;
    ComPtr<ID3D12GraphicsCommandList4> unreg_cmd;
    Check(SUCCEEDED(fx.dev5->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&unreg_alloc))),
          "create unregistered allocator");
    Check(SUCCEEDED(fx.dev5->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, unreg_alloc.Get(), nullptr,
                                               IID_PPV_ARGS(&unreg_cmd))),
          "create unregistered cmd list");
    Check(!batch.IsRegisteredCommandList(unreg_cmd.Get()), "unregistered cmd list must not be tracked");

    ComPtr<ID3D12Resource> pred_buf = fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    batch.ResetCounters();
    batch.SetMode(BatchMode::kGroupBarriers);
    // Run anim + UAV->READ + SetPredication + BLAS refit on unregistered list -> must NOT intercept or delay!
    const D3D12_RESOURCE_BARRIER p_to_uav =
        erdlss::Transition(pred_buf.Get(), D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const D3D12_RESOURCE_BARRIER p_to_read =
        erdlss::Transition(pred_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_GENERIC_READ);
    unreg_cmd->ResourceBarrier(1, &p_to_uav);
    unreg_cmd->SetComputeRootSignature(fx.anim_rs.Get());
    unreg_cmd->SetPipelineState(fx.anim_pso.Get());
    const float c[16] = {-1, -1, 1, 0, 1, -1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0};
    unreg_cmd->SetComputeRoot32BitConstants(0, 16, c, 0);
    unreg_cmd->SetComputeRootUnorderedAccessView(1, pred_buf->GetGPUVirtualAddress());
    unreg_cmd->Dispatch(1, 1, 1);
    unreg_cmd->ResourceBarrier(1, &p_to_read);
    unreg_cmd->SetPredication(pred_buf.Get(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    unreg_cmd->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    fx.RecordAnim(unreg_cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(unreg_cmd.Get(), 0);
    Check(SUCCEEDED(unreg_cmd->Close()), "close unregistered cmd list");
    ID3D12CommandList* list = unreg_cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    Check(batch.GetStats().refits_intercepted == 0 && !batch.IsRegisteredCommandList(unreg_cmd.Get()),
          "unregistered cmd list on same device is never intercepted or auto-registered");
    fx.CheckNoD3dErrors("unregistered same-device cmd list");

    // Second independent D3D12 device (e.g. second adapter sharing the same runtime vtable).
    ComPtr<ID3D12Device5> dev5_other;
    for (UINT i = 0;; ++i) {
      ComPtr<IDXGIAdapter1> ad;
      if (fx.factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
      DXGI_ADAPTER_DESC1 desc = {};
      ad->GetDesc1(&desc);
      if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
      ComPtr<ID3D12Device5> cand;
      if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&cand)))) continue;
      D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
      if (SUCCEEDED(cand->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))) &&
          o5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0) {
        ComPtr<IUnknown> u1, u2;
        fx.dev5.As(&u1);
        cand.As(&u2);
        if (u1.Get() != u2.Get()) {
          dev5_other = cand;
          break;
        }
      }
    }
    if (dev5_other) {
      D3D12_COMMAND_QUEUE_DESC qd = {};
      qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
      ComPtr<ID3D12CommandQueue> q_other;
      ComPtr<ID3D12CommandAllocator> a_other;
      ComPtr<ID3D12GraphicsCommandList4> cl_other;
      Check(SUCCEEDED(dev5_other->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_other))), "create 2nd-device queue");
      Check(SUCCEEDED(dev5_other->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a_other))),
            "create 2nd-device alloc");
      Check(SUCCEEDED(dev5_other->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a_other.Get(), nullptr,
                                                    IID_PPV_ARGS(&cl_other))),
            "create 2nd-device cmd list");
      Check(!batch.InstallQueueHook(q_other.Get()) && !batch.QueueHookFailed(),
            "foreign device queue rejected without setting QueueHookFailed");
      Check(!batch.InstallCommandListHook(cl_other.Get()) && !batch.IsRegisteredCommandList(cl_other.Get()),
            "foreign device command list rejected");

      auto MakeOtherBuf = [&](UINT64 bytes, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st,
                              D3D12_RESOURCE_FLAGS fl = D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = ht;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = fl;
        ComPtr<ID3D12Resource> r;
        Check(SUCCEEDED(dev5_other->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr,
                                                            IID_PPV_ARGS(&r))),
              "create 2nd-device buffer");
        return r;
      };
      ComPtr<ID3D12Resource> vb2 = MakeOtherBuf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      {
        void* p = nullptr;
        Check(SUCCEEDED(vb2->Map(0, nullptr, &p)), "map 2nd-device vb");
        const float v[9] = {-1, -1, 1, 1, -1, 1, 0, 1, 1};
        std::memcpy(p, v, sizeof(v));
        vb2->Unmap(0, nullptr);
      }
      D3D12_RAYTRACING_GEOMETRY_DESC g2 = {};
      g2.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
      g2.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
      g2.Triangles.VertexCount = 3;
      g2.Triangles.VertexBuffer = {vb2->GetGPUVirtualAddress(), 12};
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in2 = {};
      in2.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
      in2.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
      in2.NumDescs = 1;
      in2.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      in2.pGeometryDescs = &g2;
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre2 = {};
      dev5_other->GetRaytracingAccelerationStructurePrebuildInfo(&in2, &pre2);
      ComPtr<ID3D12Resource> blas2 = MakeOtherBuf((std::max)(pre2.ResultDataMaxSizeInBytes, UINT64{65536}),
                                                  D3D12_HEAP_TYPE_DEFAULT,
                                                  D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      const UINT64 scratch2_bytes =
          (std::max)((std::max)(pre2.ScratchDataSizeInBytes, pre2.UpdateScratchDataSizeInBytes), UINT64{65536});
      ComPtr<ID3D12Resource> scratch2 = MakeOtherBuf(scratch2_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      batch.ResetCounters();
      batch.SetMode(BatchMode::kGroupBarriers);
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd2 = {};
      bd2.DestAccelerationStructureData = blas2->GetGPUVirtualAddress();
      bd2.ScratchAccelerationStructureData = scratch2->GetGPUVirtualAddress();
      bd2.Inputs = in2;
      cl_other->BuildRaytracingAccelerationStructure(&bd2, 0, nullptr);
      D3D12_RESOURCE_BARRIER uav2 = {};
      uav2.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
      uav2.UAV.pResource = blas2.Get();
      cl_other->ResourceBarrier(1, &uav2);
      bd2.SourceAccelerationStructureData = blas2->GetGPUVirtualAddress();
      bd2.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
      cl_other->BuildRaytracingAccelerationStructure(&bd2, 0, nullptr);
      cl_other->ResourceBarrier(1, &uav2);
      Check(SUCCEEDED(cl_other->Close()), "close 2nd-device refit cmd");
      ID3D12CommandList* l2 = cl_other.Get();
      q_other->ExecuteCommandLists(1, &l2);
      ComPtr<ID3D12Fence> f2;
      Check(SUCCEEDED(dev5_other->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f2))), "create 2nd-device fence");
      Check(SUCCEEDED(q_other->Signal(f2.Get(), 1)), "signal 2nd-device fence");
      if (f2->GetCompletedValue() < 1) {
        Check(SUCCEEDED(f2->SetEventOnCompletion(1, fx.fence_ev)), "set 2nd-device event");
        Check(WaitForSingleObject(fx.fence_ev, 10000) == WAIT_OBJECT_0, "wait 2nd-device GPU");
      }
      Check(batch.GetStats().refits_intercepted == 0,
            "2nd-device BLAS refit on shared vtable must never be intercepted by 1st-device batcher");
    }
  }

  // 5d) P2 review regression: vertex stride must be part of the scratch-size cache key (stride 12 vs 16).
  {
    ComPtr<ID3D12Resource> vb16 =
        fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, kErReadState, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    D3D12_RAYTRACING_GEOMETRY_DESC g16 = fx.sample_geom;
    g16.Triangles.VertexBuffer = {vb16->GetGPUVirtualAddress(), 16};
    g16.Triangles.IndexBuffer = fx.shared_ib->GetGPUVirtualAddress();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS pre16_in = fx.blas_pre_in;
    pre16_in.pGeometryDescs = &g16;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre16 = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&pre16_in, &pre16);
    ComPtr<ID3D12Resource> blas16 = fx.MakeBuffer(
        (std::max)(pre16.ResultDataMaxSizeInBytes, UINT64{65536}), D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    const size_t cache_before = batch.PrebuildCacheSize();
    batch.SetRequireKnownAnimPso(false);
    batch.SetMode(BatchMode::kGroupBarriers);
    Check(SUCCEEDED(alloc->Reset()), "reset alloc for stride-16 cache key test");
    Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for stride-16 cache key test");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd16 = {};
    bd16.DestAccelerationStructureData = blas16->GetGPUVirtualAddress();
    bd16.ScratchAccelerationStructureData = fx.shared_scratch->GetGPUVirtualAddress();
    bd16.Inputs = pre16_in;
    cmd->BuildRaytracingAccelerationStructure(&bd16, 0, nullptr);
    D3D12_RESOURCE_BARRIER uav16 = {};
    uav16.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav16.UAV.pResource = blas16.Get();
    cmd->ResourceBarrier(1, &uav16);
    bd16.SourceAccelerationStructureData = blas16->GetGPUVirtualAddress();
    bd16.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    cmd->BuildRaytracingAccelerationStructure(&bd16, 0, nullptr);
    D3D12_RESOURCE_BARRIER pair16[2] = {};
    pair16[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    pair16[0].UAV.pResource = fx.shared_scratch.Get();
    pair16[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    pair16[1].UAV.pResource = blas16.Get();
    cmd->ResourceBarrier(2, pair16);
    Check(SUCCEEDED(cmd->Close()), "close stride-16 cache key test");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    Check(batch.PrebuildCacheSize() == cache_before + 1,
          "geometry differing only in VertexBuffer.StrideInBytes (12 vs 16) must use a distinct prebuild cache key");
    batch.SetRequireKnownAnimPso(true);
    fx.CheckNoD3dErrors("stride-16 prebuild cache key test");
  }

  // 5e) Pre-command-list READ->UAV barrier hoisting: multi-list ExecuteCommandLists, mid-flight mode switch,
  // repeated hoisted VB hazard, and widened group cap (up to 256).
  {
    batch.SetGroupCap(999);
    Check(batch.GetGroupCap() == 256u, "SetGroupCap clamps cleanly at 256");
    batch.SetMode(BatchMode::kGroupBarriers);
    batch.ResetCounters();

    // Two worker lists submitted together in ONE ExecuteCommandLists(2, [cmd, cmd_b]) call.
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for multi-list hoist");
    Check(SUCCEEDED(alloc_b->Reset()) && SUCCEEDED(cmd_b->Reset(alloc_b.Get(), nullptr)),
          "reset cmd_b for multi-list hoist");
    const uint32_t multi_mask = 0b1101001011u;
    for (uint32_t i = 0; i < 5; ++i) {
      const bool block = ((multi_mask >> i) & 1u) != 0;
      fx.RecordAnim(cmd.Get(), i, block ? 0.0f : 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), i);
    }
    for (uint32_t i = 5; i < kNumObjects; ++i) {
      const bool block = ((multi_mask >> i) & 1u) != 0;
      fx.RecordAnim(cmd_b.Get(), i, block ? 0.0f : 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd_b.Get(), i);
    }
    Check(SUCCEEDED(cmd->Close()) && SUCCEEDED(cmd_b->Close()), "close multi-list hoist lists");
    ID3D12CommandList* two[2] = {cmd.Get(), cmd_b.Get()};
    queue->ExecuteCommandLists(2, two);
    fx.WaitQueue(queue.Get());
    fx.TraceShadows(multi_mask, "multi-list ExecuteCommandLists with per-list hoisted pre-barriers");
    Check(batch.GetStats().read_to_uav_hoisted == kNumObjects - 2,
          "multi-list submission hoists 4 READ->UAV barriers per list (8 total)");
    fx.CheckNoD3dErrors("multi-list READ->UAV hoisting");

    // Repeated hoisted VB (obj 1 animated & refit twice after obj 0) + mode toggled to kNative BEFORE execute.
    batch.ResetCounters();
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)),
          "reset cmd for repeated hoisted VB + mid-flight mode switch");
    fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), 0);
    fx.RecordAnim(cmd.Get(), 1, 200.0f, 0.0f, 0.0f);  // 1st obj 1 -> hoisted!
    fx.RecordBlasRefit(cmd.Get(), 1);
    fx.RecordAnim(cmd.Get(), 1, 0.0f, 0.0f, 0.0f);    // 2nd obj 1 -> already seen, must flush & run native!
    fx.RecordBlasRefit(cmd.Get(), 1);
    for (uint32_t i = 2; i < kNumObjects; ++i) {
      fx.RecordAnim(cmd.Get(), i, 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), i);
    }
    Check(SUCCEEDED(cmd->Close()), "close repeated hoisted VB cmd");
    Check(batch.GetStats().read_to_uav_hoisted == kNumObjects - 1,
          "repeated hoisted VB hoists first occurrence only (9 total)");
    // Switch mode to kNative BEFORE executing the already-recorded list: pre-barrier MUST still execute!
    batch.SetMode(BatchMode::kNative);
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    fx.TraceShadows(0b0000000011u, "repeated hoisted VB + pre-execute kNative switch preserve parity");
    fx.CheckNoD3dErrors("repeated hoisted VB + pre-execute kNative switch");
    batch.SetMode(BatchMode::kGroupBarriers);
    batch.SetGroupCap(8);
  }

  // The fixture's original TLAS descriptors must see the new triangles at
  // the same BLAS address. Change object zero from blocking to clear.
  auto rigid_build = [&](bool expect_replacement, uint32_t expected_mask) {
    batch.ResetCounters();
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset rigid build");
    fx.RecordAnim(cmd.Get(), 0, 200.0f, 0.0f, 0.0f);
    const auto geom = fx.MakeGeom(0);
    const auto* ptr = &geom;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
    build.DestAccelerationStructureData = fx.objs[0].blas->GetGPUVirtualAddress();
    build.ScratchAccelerationStructureData = fx.shared_scratch->GetGPUVirtualAddress();
    build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    build.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION |
                         D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    build.Inputs.NumDescs = 1;
    build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
    build.Inputs.ppGeometryDescs = &ptr;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC query{};
    query.DestBuffer = postbuild_buf->GetGPUVirtualAddress();
    query.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
    cmd->BuildRaytracingAccelerationStructure(&build, 1, &query);
    const auto barrier = erdlss::UavBarrier(nullptr);
    cmd->ResourceBarrier(1, &barrier);
    auto readback = fx.MakeBuffer(8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    auto copy = erdlss::Transition(postbuild_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->ResourceBarrier(1, &copy);
    cmd->CopyBufferRegion(readback.Get(), 0, postbuild_buf.Get(), 0, 8);
    std::swap(copy.Transition.StateBefore, copy.Transition.StateAfter);
    cmd->ResourceBarrier(1, &copy);
    Check(SUCCEEDED(cmd->Close()), "close rigid build");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    const auto stats = batch.GetStats();
    Check(stats.rigid_builds == (expect_replacement ? 1u : 0u) &&
              stats.rigid_passthrough == (expect_replacement ? 0u : 1u),
          "Rigid build uses private scratch when available and respects the scratch cap");
    void* data = nullptr;
    Check(SUCCEEDED(readback->Map(0, nullptr, &data)), "map rigid compacted size");
    const auto bytes = *static_cast<const uint64_t*>(data);
    readback->Unmap(0, nullptr);
    Check(bytes && bytes <= fx.objs[0].blas->GetDesc().Width, "Rigid build preserves the compacted size query");
    fx.TraceShadows(expected_mask, "Original TLAS sees rigid build at original VA");

    // Restore the fixture's updateable BLAS for subsequent checks.
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset to restore BLAS");
    fx.RecordAnim(cmd.Get(), 0, 0.0f, 0.0f, 0.0f);
    fx.RecordBlasFullBuild(cmd.Get(), 0, false);
    Check(SUCCEEDED(cmd->Close()), "close restored BLAS");
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    Check(batch.GetStats().rigid_builds == stats.rigid_builds &&
              batch.GetStats().rigid_passthrough == stats.rigid_passthrough,
          "TLAS and updateable BLAS builds stay outside rigid construction");
  };
  fx.rt_plus_enabled = false;
  rigid_build(false, 2u);
  fx.rt_plus_enabled = true;
  rigid_build(true, 2u);

  // 6) Scratch cap fallback: set max_scratch_bytes to 1 byte on a fresh batcher -> forces native fallback cleanly.
  batch.ResetCounters();
  batch.Shutdown();
  Check(batch.Init(fx.dev5.Get()), "re-init RtBlasBatch for cap fallback");
  Check(batch.InstallQueueHook(queue.Get()), "re-install queue hook");
  Check(batch.InstallCommandListHook(cmd.Get()), "re-install cmd hook");
  batch.RegisterAnimPso(fx.anim_pso.Get());
  batch.SetRequireKnownAnimPso(true);
  batch.SetMaxScratchBytes(1);  // smaller than any page -> guaranteed native fallback
  batch.SetMode(BatchMode::kGroupBarriers);
  Check(SUCCEEDED(alloc->Reset()), "reset alloc for cap fallback");
  Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for cap fallback");
  for (uint32_t i = 0; i < kNumObjects; ++i) {
    fx.RecordAnim(cmd.Get(), i, 0.0f, 0.0f, 0.0f);
    fx.RecordBlasRefit(cmd.Get(), i);
  }
  Check(SUCCEEDED(cmd->Close()), "close cap fallback cmd");
  {
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
  }
  fx.TraceShadows(0b1111111111u, "scratch cap fallback preserves exact shadows on native scratch");
  Check(batch.GetStats().fallbacks == kNumObjects && batch.ScratchPageCount() == 0,
        "scratch cap records fallback for every refit without allocating pages");
  rigid_build(false, 0b1111111110u);
}

}  // namespace erdlss_test
