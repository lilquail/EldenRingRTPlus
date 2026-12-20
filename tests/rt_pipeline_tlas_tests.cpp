// GPU regression checks for rt_pipeline, RtExtraPass, RtCategoryMap, RtTlasAdd, and RtPropBlas.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "cmd_state.hpp"
#include "d3d12_util.hpp"
#include "kRtDebugDisplayVs.h"
#include "kTestGameRtLib.h"
#include "rt_category_map.hpp"
#include "rt_debug_display.hpp"
#include "rt_extra_pass.hpp"
#include "rt_pipeline.hpp"
#include "rt_prop_blas.hpp"
#include "rt_tlas_add.hpp"
#include "test_common.hpp"
#include <cmath>
#include <cstring>

namespace erdlss_test {

using BatchMode = erdlss::RtBlasBatch::Mode;
using Microsoft::WRL::ComPtr;

void RunRtPipelineTlasTests(RtTestFixture& fx) {
  auto& batch = fx.batch;
  auto& alloc = fx.alloc;
  auto& cmd = fx.cmd;
  auto& queue = fx.queue;
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  (void)batch;
  (void)alloc;
  (void)cmd;
  (void)queue;
  (void)kNumObjects;

  // 9) RT pipeline end-to-end test: rt_pipeline export table + mixed lib_6_3/lib_6_5 state object + cloned local RS +
  // RtExtraPass dispatching RayQuery debug views (instances, hitdist, alpha) with readback verification.
  {
    // Global root signature matching ER's registers: b0 (g_sceneCB), t64 (g_scene TLAS), u0 (g_output).
    D3D12_DESCRIPTOR_RANGE g_ranges[3] = {};
    g_ranges[0] = erdlss::Range(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 0, 0);
    g_ranges[0].OffsetInDescriptorsFromTableStart = 0;
    g_ranges[1] = erdlss::Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 64, 0);
    g_ranges[1].OffsetInDescriptorsFromTableStart = 1;
    g_ranges[2] = erdlss::Range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0);
    g_ranges[2].OffsetInDescriptorsFromTableStart = 2;
    D3D12_ROOT_PARAMETER g_param = {};
    g_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    g_param.DescriptorTable = {3, g_ranges};
    g_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC g_rs_desc = {1, &g_param, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3D12RootSignature> global_rs;
    global_rs.Attach(erdlss::CreateRootSignature(fx.dev5.Get(), g_rs_desc));
    Check(global_rs != nullptr, "create RT pipeline global RT root signature");

    // Local root signature matching ER's raygen local RS (b16, t67, t68 via 2 descriptor table params = 16 bytes).
    D3D12_DESCRIPTOR_RANGE l_cbv = erdlss::Range(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 16, 0);
    l_cbv.OffsetInDescriptorsFromTableStart = 0;
    D3D12_DESCRIPTOR_RANGE l_srvs = erdlss::Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 67, 0);
    l_srvs.OffsetInDescriptorsFromTableStart = 0;
    D3D12_ROOT_PARAMETER l_params[2] = {};
    l_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    l_params[0].DescriptorTable = {1, &l_cbv};
    l_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    l_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    l_params[1].DescriptorTable = {1, &l_srvs};
    l_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC l_rs_desc = {2, l_params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE};
    ComPtr<ID3D12RootSignature> er_local_rs;
    er_local_rs.Attach(erdlss::CreateRootSignature(fx.dev5.Get(), l_rs_desc));
    Check(er_local_rs != nullptr, "create RT pipeline ER-style local RT root signature");

    // Hook CreateStateObject with a LocalRootQuery that returns our exact 2-param ER local RS layout.
    auto query = [&](ID3D12RootSignature* rs, std::vector<erdlss::rt_pipeline::LocalRootParam>* out) -> bool {
      if (rs != er_local_rs.Get() || out == nullptr) return false;
      erdlss::rt_pipeline::LocalRootParam p0;
      p0.type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      p0.ranges.push_back({D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 16, 0, 0});
      erdlss::rt_pipeline::LocalRootParam p1;
      p1.type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      p1.ranges.push_back({D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 67, 0, 0});
      out->push_back(std::move(p0));
      out->push_back(std::move(p1));
      return true;
    };
    Check(erdlss::rt_pipeline::InstallHook(fx.dev5.Get(), query), "install rt_pipeline CreateStateObject hook");

    D3D12_EXPORT_DESC game_exports[3] = {
        {L"GXRayGen_dirLightShadow", nullptr, D3D12_EXPORT_FLAG_NONE},
        {L"GXRayGen_ao", nullptr, D3D12_EXPORT_FLAG_NONE},
        {L"TestShadowMiss", nullptr, D3D12_EXPORT_FLAG_NONE},
    };
    D3D12_DXIL_LIBRARY_DESC game_lib = {{kTestGameRtLib, sizeof(kTestGameRtLib)}, 3, game_exports};
    D3D12_RAYTRACING_SHADER_CONFIG shader_cfg = {12, 8};
    D3D12_RAYTRACING_PIPELINE_CONFIG pipe_cfg = {1};
    D3D12_GLOBAL_ROOT_SIGNATURE g_rs_sub = {global_rs.Get()};
    D3D12_LOCAL_ROOT_SIGNATURE l_rs_sub = {er_local_rs.Get()};
    LPCWSTR l_assoc_names[2] = {L"GXRayGen_dirLightShadow", L"GXRayGen_ao"};

    D3D12_HIT_GROUP_DESC dummy_hg = {};
    dummy_hg.HitGroupExport = L"HitGroup_Dummy";
    dummy_hg.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;

    D3D12_STATE_SUBOBJECT subs[7] = {};
    subs[0] = {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &game_lib};
    subs[1] = {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader_cfg};
    subs[2] = {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipe_cfg};
    subs[3] = {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &g_rs_sub};
    subs[4] = {D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE, &l_rs_sub};
    D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION l_assoc = {&subs[4], 2, l_assoc_names};
    subs[5] = {D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION, &l_assoc};
    subs[6] = {D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &dummy_hg};

    D3D12_STATE_OBJECT_DESC so_desc = {D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 7, subs};
    ComPtr<ID3D12StateObject> rt_pso;
    Check(SUCCEEDED(fx.dev5->CreateStateObject(&so_desc, IID_PPV_ARGS(&rt_pso))),
          "CreateStateObject with mixed lib_6_3 + lib_6_5 and extended local RS");
    fx.CheckNoD3dErrors("after RT pipeline CreateStateObject");

    ComPtr<ID3D12StateObjectProperties> props;
    Check(SUCCEEDED(rt_pso.As(&props)), "QI ID3D12StateObjectProperties");
    const void* sun_id = props->GetShaderIdentifier(L"GXRayGen_dirLightShadow");
    const void* ao_id = props->GetShaderIdentifier(L"GXRayGen_ao");
    const void* dummy_id = props->GetShaderIdentifier(L"HitGroup_Dummy");
    Check(sun_id != nullptr && ao_id != nullptr && dummy_id != nullptr, "query synthetic game RT shader IDs");
    Check(erdlss::rt_pipeline::IsGameAo(ao_id) && !erdlss::rt_pipeline::IsGameAo(sun_id),
          "rt_pipeline table identifies GXRayGen_ao vs GXRayGen_dirLightShadow");
    Check(erdlss::rt_pipeline::ClassifyHitGroup(dummy_id) == erdlss::rt_pipeline::RtHitGroupKind::kOpaque,
          "ER's dummy hit group is opaque");

    uint8_t extra_id[D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES] = {};
    erdlss::rt_pipeline::ExtraRecordLayout layout{};
    Check(erdlss::rt_pipeline::ResolveExtraPass(sun_id, erdlss::RtExport::kDebugInstances, extra_id, &layout) &&
              layout.er_args_bytes == 16u && layout.uav_offset == 48u && layout.tlas_offset == 56u &&
              layout.const_offset == 64u && layout.record_size == 96u,
          "ResolveExtraPass computes exact cloned local RS offsets (16B ER args, uav@48, tlas@56, const@64, rec=96B)");
    Check(!erdlss::rt_pipeline::ResolveExtraPass(sun_id, erdlss::RtExport::kGameSun, extra_id, &layout) &&
              !erdlss::rt_pipeline::ResolveExtraPass(sun_id, erdlss::RtExport::kGameAo, extra_id, &layout),
          "Only scene diagnostics can be dispatched as extra passes");

    // Build descriptor heap (slots: 0=g_sceneCB, 1=TLAS, 2=dummy u0, 3=l_rayGenCB, 4=dummy l_normal, 5=dummy l_depth).
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))), "create RT pipeline descriptor heap");
    const UINT inc = fx.dev5->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpu_at = [&](UINT i) {
      D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
      h.ptr += static_cast<SIZE_T>(i) * inc;
      return h;
    };
    auto gpu_at = [&](UINT i) {
      D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart();
      h.ptr += static_cast<UINT64>(i) * inc;
      return h;
    };

    // Camera at (0, 0, -2) looking along +Z toward triangle 0 at (0, 0, 1) -> center ray hits at t = 3.0 m.
    // Reverse-Z projection: clipToView = (ndcX, ndcY, 1) / depth, clipDist = (0.1, 1000).
    ComPtr<ID3D12Resource> scene_cb = fx.MakeBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
      float cb[64] = {};
      cb[0] = 1.0f; cb[5] = 1.0f; cb[10] = 1.0f; cb[11] = -2.0f;  // g_viewToWorld: identity + origin (0, 0, -2)
      cb[14] = 0.1f; cb[15] = 1000.0f;                             // g_clipDist: near = 0.1 m, far = 1000 m
      cb[44] = 1.0f; cb[49] = 1.0f; cb[55] = 1.0f; cb[58] = 1.0f;  // g_clipToView: view = (ndcX, ndcY, 1.0) / depth
      void* p = nullptr;
      Check(SUCCEEDED(scene_cb->Map(0, nullptr, &p)), "map RT pipeline g_sceneCB");
      std::memcpy(p, cb, sizeof(cb));
      scene_cb->Unmap(0, nullptr);
    }
    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv = {scene_cb->GetGPUVirtualAddress(), 256};
    fx.dev5->CreateConstantBufferView(&cbv, cpu_at(0));
    fx.dev5->CreateConstantBufferView(&cbv, cpu_at(3));

    D3D12_SHADER_RESOURCE_VIEW_DESC tlas_srv = {};
    tlas_srv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    tlas_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    tlas_srv.RaytracingAccelerationStructure.Location = fx.tlas->GetGPUVirtualAddress();
    fx.dev5->CreateShaderResourceView(nullptr, &tlas_srv, cpu_at(1));

    D3D12_HEAP_PROPERTIES def_hp = {};
    def_hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC tex_desc = {};
    tex_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex_desc.Width = 32;
    tex_desc.Height = 32;
    tex_desc.DepthOrArraySize = 1;
    tex_desc.MipLevels = 1;
    tex_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    tex_desc.SampleDesc.Count = 1;
    tex_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> dummy_u0, dummy_srv;
    Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tex_desc,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                     IID_PPV_ARGS(&dummy_u0))),
          "create RT pipeline dummy u0");
    tex_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tex_desc,
                                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                     IID_PPV_ARGS(&dummy_srv))),
          "create RT pipeline dummy srv");

    // Synthetic R32_FLOAT G-buffer depth for kDebugMissing (l_depth at slot 5):
    //   rows 0..3   (128 px): depth = 0.0 (sky)
    //   rows 4..7   (128 px): depth = 1/1500 (sky dome >1000m -> excluded as sky)
    //   rows 8..15  (256 px): depth = 1/150 (far 100..1000m, missing from TLAS -> cyan)
    //   rows 16..31 (512 px): depth = 1/3 (near 3m; center hits triangle 0 -> matched, off-triangle -> red/magenta)
    D3D12_RESOURCE_DESC depth_desc = tex_desc;
    depth_desc.Format = DXGI_FORMAT_R32_FLOAT;
    ComPtr<ID3D12Resource> depth_tex;
    Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &depth_desc,
                                                     D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                     IID_PPV_ARGS(&depth_tex))),
          "create RT pipeline synthetic l_depth texture");
    ComPtr<ID3D12Resource> depth_up = fx.MakeBuffer(256 * 32, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
      void* p = nullptr;
      Check(SUCCEEDED(depth_up->Map(0, nullptr, &p)), "map synthetic l_depth upload");
      auto* bytes = static_cast<uint8_t*>(p);
      std::memset(bytes, 0, 256 * 32);
      for (uint32_t y = 0; y < 32; ++y) {
        auto* row = reinterpret_cast<float*>(bytes + y * 256);
        const float d = y < 4 ? 0.0f : (y < 8 ? (1.0f / 1500.0f) : (y < 16 ? (1.0f / 150.0f) : (1.0f / 3.0f)));
        for (uint32_t x = 0; x < 32; ++x) row[x] = d;
      }
      depth_up->Unmap(0, nullptr);
    }

    fx.dev5->CreateUnorderedAccessView(dummy_u0.Get(), nullptr, nullptr, cpu_at(2));
    fx.dev5->CreateShaderResourceView(dummy_srv.Get(), nullptr, cpu_at(4));
    fx.dev5->CreateShaderResourceView(depth_tex.Get(), nullptr, cpu_at(5));

    // Build ER-style sun raygen record: [32B sun_id][gpu_at(3) = l_rayGenCB][gpu_at(4) = l_normal/l_depth].
    uint8_t er_record[64] = {};
    std::memcpy(er_record, sun_id, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    const uint64_t h0 = gpu_at(3).ptr;
    const uint64_t h1 = gpu_at(4).ptr;
    std::memcpy(er_record + 32, &h0, 8);
    std::memcpy(er_record + 40, &h1, 8);

    // Ensure all 10 triangles are in place, upload synthetic l_depth, and build TLAS.
    // Exercise the add-on's native DXR routing on real BLAS/TLAS builds and a
    // real dispatch. The opaque owner is only used to identify this list.
    struct DxrProbe {
      uint32_t blas = 0, tlas = 0, dispatches = 0;
      D3D12_DISPATCH_RAYS_DESC rays = {};
    } probe;
    auto& tracker = erdlss::GlobalCmdState();
    tracker.Init(fx.dev5.Get(), nullptr);
    auto* tracked = tracker.AttachCommandList(cmd.Get());
    Check(tracked != nullptr, "track game list for DXR callbacks");
    tracked->dxr.owner = reinterpret_cast<reshade::api::command_list*>(&probe);
    tracked->dxr.build = [](reshade::api::command_list* owner, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& b) {
      auto& p = *reinterpret_cast<DxrProbe*>(owner);
      if (b.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL) ++p.blas;
      else if (b.Inputs.InstanceDescs) ++p.tlas;
      return false;
    };
    tracked->dxr.dispatch = [](reshade::api::command_list* owner, ID3D12GraphicsCommandList4* list,
                               const D3D12_DISPATCH_RAYS_DESC& rays) {
      auto& p = *reinterpret_cast<DxrProbe*>(owner);
      p.rays = rays;
      if (++p.dispatches == 1) list->DispatchRays(&rays);
      return true;
    };
    batch.SetMode(BatchMode::kNative);
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for RT pipeline TLAS");
    {
      D3D12_TEXTURE_COPY_LOCATION src_loc = {};
      src_loc.pResource = depth_up.Get();
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      src_loc.PlacedFootprint.Footprint = {DXGI_FORMAT_R32_FLOAT, 32, 32, 1, 256};
      D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
      dst_loc.pResource = depth_tex.Get();
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
      const D3D12_RESOURCE_BARRIER depth_to_srv = erdlss::Transition(
          depth_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      cmd->ResourceBarrier(1, &depth_to_srv);
    }
    for (uint32_t i = 0; i < kNumObjects; ++i) {
      fx.RecordAnim(cmd.Get(), i, 0.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), i);
    }
    fx.RecordTlasBuild(cmd.Get());
    Check(SUCCEEDED(cmd->Close()), "close RT pipeline TLAS cmd");
    {
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());
    }

    erdlss::RtExtraPass extra;
    constexpr uint32_t kW = 32, kH = 32;
    constexpr uint32_t kPitch = 256;
    ComPtr<ID3D12Resource> rb = fx.MakeBuffer(kPitch * kH, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    auto run_extra_and_readback = [&](erdlss::RtExport shader, uint64_t frame_id, D3D12_GPU_VIRTUAL_ADDRESS tlas_va,
                                      uint8_t out_center[4], uint8_t out_corner[4]) {
      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for RtExtraPass");
      ID3D12DescriptorHeap* heaps[1] = {heap.Get()};
      cmd->SetDescriptorHeaps(1, heaps);
      cmd->SetComputeRootSignature(global_rs.Get());
      cmd->SetComputeRootDescriptorTable(0, gpu_at(0));
      cmd->SetPipelineState1(rt_pso.Get());

      erdlss::ExtraPassDesc ep;
      ep.shader = shader;
      ep.width = kW;
      ep.height = kH;
      ep.format = DXGI_FORMAT_R8G8B8A8_UNORM;
      ep.tlas_va = tlas_va;
      ep.er_raygen_record = er_record;
      ep.er_raygen_size = sizeof(er_record);
      Check(extra.Dispatch(fx.dev5.Get(), cmd.Get(), frame_id, ep), "RtExtraPass::Dispatch");

      ID3D12Resource* tex = nullptr;
      DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
      uint32_t tw = 0, th = 0;
      Check(extra.TryGetOutput(frame_id, &tex, &fmt, &tw, &th) && tex != nullptr && tw == kW && th == kH,
            "RtExtraPass::TryGetOutput");
      const D3D12_RESOURCE_STATES srv_st =
          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      const D3D12_RESOURCE_BARRIER to_src = erdlss::Transition(tex, srv_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
      cmd->ResourceBarrier(1, &to_src);
      D3D12_TEXTURE_COPY_LOCATION src_loc = {};
      src_loc.pResource = tex;
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
      dst_loc.pResource = rb.Get();
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst_loc.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1, kPitch};
      cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
      const D3D12_RESOURCE_BARRIER to_srv = erdlss::Transition(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, srv_st);
      cmd->ResourceBarrier(1, &to_srv);
      Check(SUCCEEDED(cmd->Close()), "close RtExtraPass cmd");
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());

      void* p = nullptr;
      Check(SUCCEEDED(rb->Map(0, nullptr, &p)), "map RtExtraPass readback");
      const auto* bytes = static_cast<const uint8_t*>(p);
      std::memcpy(out_corner, bytes, 4);
      std::memcpy(out_center, bytes + (kH / 2) * kPitch + (kW / 2) * 4, 4);
      const D3D12_RANGE none = {0, 0};
      rb->Unmap(0, &none);
    };

    const D3D12_GPU_VIRTUAL_ADDRESS er_tlas_va = fx.tlas->GetGPUVirtualAddress();
    uint8_t inst_center[4] = {}, inst_corner[4] = {};
    run_extra_and_readback(erdlss::RtExport::kDebugInstances, 100, er_tlas_va, inst_center, inst_corner);
    Check(probe.blas == kNumObjects && probe.tlas == 1, "observe every native BLAS and TLAS once across list reset");
    Check(probe.dispatches == 1 && probe.rays.Width == kW && probe.rays.Height == kH &&
              probe.rays.RayGenerationShaderRecord.StartAddress != 0,
          "replaying a native dispatch retains its shader record without re-entering the game callback");
    tracker.DetachCommandList(cmd.Get());
    Check(!tracker.AttachCommandList(cmd.Get())->dxr.owner, "recycled command state forgets DXR owner");
    tracker.DetachCommandList(cmd.Get());
    tracker.Shutdown();
    Check(inst_corner[0] == 8 && inst_corner[1] == 13 && inst_corner[2] == 26 && inst_corner[3] == 255,
          "instances RayQuery miss pixel writes expected sky color");
    Check(inst_center[0] >= 40 || inst_center[1] >= 40 || inst_center[2] >= 40,
          "instances RayQuery center pixel hits triangle 0 and writes vivid instance color");

    uint8_t dist_center[4] = {}, dist_corner[4] = {};
    run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 101, er_tlas_va, dist_center, dist_corner);
    Check(dist_corner[0] == 5 && dist_corner[1] == 10 && dist_corner[2] == 36 && dist_corner[3] == 255,
          "hitdist RayQuery miss pixel writes expected sky color");
    // Expected hit distance t = 3.0 m -> 1 / (1 + 3 * 0.04) = 0.8929 -> ~228.
    Check(std::abs(static_cast<int>(dist_center[0]) - 228) <= 3 && dist_center[0] == dist_center[1] &&
              dist_center[1] == dist_center[2],
          "hitdist RayQuery center pixel matches exact 3.0 m distance to triangle 0");

    uint8_t alpha_center[4] = {}, alpha_corner[4] = {};
    run_extra_and_readback(erdlss::RtExport::kDebugAlpha, 102, er_tlas_va, alpha_center, alpha_corner);
    Check(alpha_corner[0] == 5 && alpha_corner[1] == 8 && alpha_corner[2] == 20,
          "alpha RayQuery miss pixel writes 0-layer sky color");
    Check(alpha_center[2] > alpha_corner[2], "alpha RayQuery center pixel counts triangle 0 non-opaque layer");

    // 9b) Missing-from-TLAS view (kDebugMissing) + GPU stats readback:
    //   - row 0 (sky, depth=0): alpha 0 (untouched game image)
    //   - row 12 (far >100m, missing): soft amber (alpha ~92)
    //   - center (16, 16) (depth=1/3, matches triangle 0 at 3m): alpha 0 (matched)
    //   - row 24, col 0 (depth=1/3, off-triangle -> near missing): vivid red (alpha ~148)
    {
      erdlss::RtDebugView parsed = erdlss::RtDebugView::kOff;
      Check(erdlss::RtDebugDisplay::ParseView("missing", &parsed) && parsed == erdlss::RtDebugView::kMissing &&
                std::string(erdlss::RtDebugDisplay::ViewName(parsed)) == "missing",
            "RtDebugDisplay parses and names 'missing' view");

      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for kDebugMissing");
      ID3D12DescriptorHeap* heaps[1] = {heap.Get()};
      cmd->SetDescriptorHeaps(1, heaps);
      cmd->SetComputeRootSignature(global_rs.Get());
      cmd->SetComputeRootDescriptorTable(0, gpu_at(0));
      cmd->SetPipelineState1(rt_pso.Get());

      erdlss::ExtraPassDesc ep;
      ep.shader = erdlss::RtExport::kDebugMissing;
      ep.width = kW;
      ep.height = kH;
      ep.format = DXGI_FORMAT_R8G8B8A8_UNORM;
      ep.enable_stats = true;
      ep.tlas_va = er_tlas_va;
      ep.er_raygen_record = er_record;
      ep.er_raygen_size = sizeof(er_record);
      Check(extra.Dispatch(fx.dev5.Get(), cmd.Get(), 1020, ep), "RtExtraPass::Dispatch kDebugMissing");

      ID3D12Resource* tex = nullptr;
      DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
      uint32_t tw = 0, th = 0;
      Check(extra.TryGetOutput(1020, &tex, &fmt, &tw, &th) && tex != nullptr, "TryGetOutput kDebugMissing");
      const D3D12_RESOURCE_STATES srv_st =
          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      const D3D12_RESOURCE_BARRIER to_src = erdlss::Transition(tex, srv_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
      cmd->ResourceBarrier(1, &to_src);
      D3D12_TEXTURE_COPY_LOCATION src_loc = {};
      src_loc.pResource = tex;
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
      dst_loc.pResource = rb.Get();
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst_loc.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1, kPitch};
      cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
      const D3D12_RESOURCE_BARRIER to_srv = erdlss::Transition(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, srv_st);
      cmd->ResourceBarrier(1, &to_srv);
      Check(SUCCEEDED(cmd->Close()), "close kDebugMissing cmd");
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());

      void* p = nullptr;
      Check(SUCCEEDED(rb->Map(0, nullptr, &p)), "map kDebugMissing readback");
      const auto* bytes = static_cast<const uint8_t*>(p);
      const uint8_t* sky_px = bytes + 0 * kPitch + 0 * 4;
      const uint8_t* skydome_px = bytes + 4 * kPitch + 0 * 4;
      const uint8_t* far_px = bytes + 12 * kPitch + 0 * 4;
      const uint8_t* match_px = bytes + 16 * kPitch + 16 * 4;
      const uint8_t* near_px = bytes + 24 * kPitch + 0 * 4;
      Check(sky_px[3] == 0 && skydome_px[3] == 0,
            "kDebugMissing sky and sky-dome (>500 m) pixels have alpha=0 (untouched game image)");
      Check(match_px[3] == 0, "kDebugMissing matched center pixel (triangle 0 at 3 m) has alpha=0");
      Check(near_px[0] == 255 && near_px[1] < 25 && near_px[2] > 50 && near_px[3] > 160,
            "kDebugMissing near missing pixel writes vivid red-magenta alpha tint");
      Check(far_px[0] < 30 && far_px[1] > 200 && far_px[2] == 255 && far_px[3] > 120 && far_px[3] < 160,
            "kDebugMissing far (>100 m) missing pixel writes electric cyan alpha tint");
      const D3D12_RANGE none = {0, 0};
      rb->Unmap(0, &none);

      uint32_t st[erdlss::RtExtraPass::kStatsCount] = {};
      Check(extra.TryReadLatestStatsNow(st), "RtExtraPass reads back GPU missing-TLAS counters");
      Check(st[0] == 768u && st[2] == 512u && st[3] > 0u && st[3] < 512u && st[1] == st[3] + 256u,
            "kDebugMissing GPU counters exact (768 surface, 512 near, exact matched vs missing split)");
      Check(st[4] == st[1] && st[10] == st[3] && st[5] == 0u && st[6] == 0u && st[7] == 0u && st[8] == 0u &&
                st[9] == 0u && st[11] == 0u && st[12] == 0u && st[13] == 0u && st[14] == 0u && st[15] == 0u,
            "kDebugMissing without category map attributes all missing pixels to category 0 (Other)");
    }

    // 9c) Per-category missing breakdown + RtCategoryMap end-to-end GPU test:
    //   - ClassifyMaterial maps real ER material names into the 6 buckets
    //   - RtCategoryMap::TagDraw lazily compiles a DepthFunc=EQUAL tag PSO, writes category IDs on matching depth,
    //     and rejects non-matching depth (like alpha-tested cutouts or occluded draws)
    //   - RtExtraPass::Dispatch copies R8_UNORM category texture into uav_buf_, tints missing pixels by category,
    //     accumulates exact per-category 16-uint GPU counters, and auto-clears the category texture back to 0.
    {
      using Cat = erdlss::RtDrawCategory;
      Check(erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V]_Grass2_Gbuf") == Cat::kGrass &&
                erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V]_Vesitation_Gbuf") == Cat::kGrass &&
                erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V][Sway]_Gbuf") == Cat::kGrass &&
                erdlss::RtCategoryMap::ClassifyMaterial("SpeedTree_50f1f_w321a7_Gbuf") == Cat::kSpeedTree &&
                erdlss::RtCategoryMap::ClassifyMaterial("C[DetailBlend]_Gbuf_Skin") == Cat::kCharacter &&
                erdlss::RtCategoryMap::ClassifyMaterial("P[ChrCustomize]_Fwd") == Cat::kCharacter &&
                erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V][Mb2]_Gbuf") == Cat::kTerrain &&
                erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V]_Road_Gbuf") == Cat::kTerrain &&
                erdlss::RtCategoryMap::ClassifyMaterial("M[AMSN_V]_Gbuf") == Cat::kProp &&
                erdlss::RtCategoryMap::ClassifyMaterial("") == Cat::kOther,
            "RtCategoryMap::ClassifyMaterial maps Elden Ring material names to expected categories");

      // Create empty root signature, 3-index triangle IB, and D32_FLOAT_S8X24_UINT depth buffer to exercise TagDraw.
      D3D12_ROOT_SIGNATURE_DESC empty_rs_desc = {};
      ComPtr<ID3DBlob> empty_rs_blob;
      ComPtr<ID3D12RootSignature> empty_rs;
      Check(SUCCEEDED(D3D12SerializeRootSignature(&empty_rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &empty_rs_blob,
                                                  nullptr)) &&
                SUCCEEDED(fx.dev5->CreateRootSignature(0, empty_rs_blob->GetBufferPointer(),
                                                       empty_rs_blob->GetBufferSize(), IID_PPV_ARGS(&empty_rs))),
            "create empty RS for RtCategoryMap test");

      D3D12_HEAP_PROPERTIES cat_up_hp = {};
      cat_up_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
      D3D12_HEAP_PROPERTIES cat_def_hp = {};
      cat_def_hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC ib_desc = {};
      ib_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      ib_desc.Width = 16;
      ib_desc.Height = 1;
      ib_desc.DepthOrArraySize = 1;
      ib_desc.MipLevels = 1;
      ib_desc.SampleDesc.Count = 1;
      ib_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      ComPtr<ID3D12Resource> ib;
      Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&cat_up_hp, D3D12_HEAP_FLAG_NONE, &ib_desc,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ib))),
            "create IB for RtCategoryMap test");
      {
        void* p = nullptr;
        Check(SUCCEEDED(ib->Map(0, nullptr, &p)), "map IB");
        const uint16_t idx[3] = {0, 1, 2};
        std::memcpy(p, idx, sizeof(idx));
        ib->Unmap(0, nullptr);
      }

      D3D12_RESOURCE_DESC dsv_tex_desc = {};
      dsv_tex_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      dsv_tex_desc.Width = kW;
      dsv_tex_desc.Height = kH;
      dsv_tex_desc.DepthOrArraySize = 1;
      dsv_tex_desc.MipLevels = 1;
      dsv_tex_desc.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
      dsv_tex_desc.SampleDesc.Count = 1;
      dsv_tex_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
      D3D12_CLEAR_VALUE dsv_cv = {};
      dsv_cv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
      ComPtr<ID3D12Resource> test_dsv_tex;
      Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&cat_def_hp, D3D12_HEAP_FLAG_NONE, &dsv_tex_desc,
                                                       D3D12_RESOURCE_STATE_DEPTH_WRITE, &dsv_cv,
                                                       IID_PPV_ARGS(&test_dsv_tex))),
            "create test DSV texture for RtCategoryMap");
      const D3D12_DESCRIPTOR_HEAP_DESC dsv_hd = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
      ComPtr<ID3D12DescriptorHeap> dsv_heap;
      Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&dsv_hd, IID_PPV_ARGS(&dsv_heap))), "create test DSV heap");
      D3D12_DEPTH_STENCIL_VIEW_DESC dsv_view = {};
      dsv_view.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
      dsv_view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
      const D3D12_CPU_DESCRIPTOR_HANDLE test_dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
      fx.dev5->CreateDepthStencilView(test_dsv_tex.Get(), &dsv_view, test_dsv);

      erdlss::RtCategoryMap cat_map;
      auto make_cat_desc = [&](Cat cat) {
        erdlss::RtCategoryPipelineDesc d;
        d.category = cat;
        d.root_signature = empty_rs.Get();
        d.vs.assign(kRtDebugDisplayVs, kRtDebugDisplayVs + sizeof(kRtDebugDisplayVs));
        d.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
        d.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        d.rasterizer.DepthClipEnable = TRUE;
        d.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        return d;
      };
      constexpr uint64_t kPipeTerrain = 0x1001;
      constexpr uint64_t kPipeGrass = 0x1002;
      constexpr uint64_t kPipeProp = 0x1003;
      cat_map.RegisterPipeline(kPipeTerrain, make_cat_desc(Cat::kTerrain));
      cat_map.RegisterPipeline(kPipeGrass, make_cat_desc(Cat::kGrass));
      cat_map.RegisterPipeline(kPipeProp, make_cat_desc(Cat::kProp));
      Check(cat_map.psos_compiled.load() == 0, "RegisterPipeline compiles zero PSOs eagerly");

      // Record TagDraw into 3 horizontal scissor bands where DSV == 0.0 (matches kRtDebugDisplayVs z=0):
      //   rows 8..15  -> Terrain (4)
      //   rows 16..23 -> Grass (1)
      //   rows 24..31 -> Prop (5)
      // Then clear DSV to 0.5 and attempt a Grass TagDraw over rows 24..31: DepthFunc=EQUAL must reject it.
      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for TagDraw");
      cmd->ClearDepthStencilView(test_dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0f, 0, 0, nullptr);
      cmd->SetGraphicsRootSignature(empty_rs.Get());
      cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      const D3D12_INDEX_BUFFER_VIEW ibv = {ib->GetGPUVirtualAddress(), 6, DXGI_FORMAT_R16_UINT};
      cmd->IASetIndexBuffer(&ibv);
      const D3D12_VIEWPORT vp = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
      cmd->RSSetViewports(1, &vp);

      auto tag_band = [&](uint64_t pipe, LONG top, LONG bottom) {
        const D3D12_RECT sc = {0, top, static_cast<LONG>(kW), bottom};
        cmd->RSSetScissorRects(1, &sc);
        return cat_map.TagDraw(fx.dev5.Get(), cmd.Get(), pipe, test_dsv, kW, kH, 1021, 3, 1, 0, 0, 0, false);
      };
      Check(tag_band(kPipeTerrain, 8, 16) && tag_band(kPipeGrass, 16, 24) && tag_band(kPipeProp, 24, 32),
            "RtCategoryMap::TagDraw records Terrain/Grass/Prop bands");
      // Mismatched depth (0.5 != 0.0) must NOT overwrite Prop band with Grass.
      cmd->ClearDepthStencilView(test_dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5f, 0, 0, nullptr);
      Check(tag_band(kPipeGrass, 24, 32), "RtCategoryMap::TagDraw with mismatched depth executes cleanly");
      Check(cat_map.psos_compiled.load() == 3 && cat_map.pso_failures.load() == 0 && cat_map.draws_tagged.load() == 4,
            "RtCategoryMap compiled 3 lazy tag PSOs with 0 failures");

      ID3D12Resource* cat_tex = nullptr;
      D3D12_CPU_DESCRIPTOR_HANDLE cat_rtv{};
      Check(cat_map.TryGetTexture(kW, kH, &cat_tex, &cat_rtv) && cat_tex != nullptr,
            "RtCategoryMap::TryGetTexture exposes R8_UNORM category texture");

      // Dispatch kDebugMissing using the live category map from TagDraw.
      ID3D12DescriptorHeap* heaps[1] = {heap.Get()};
      cmd->SetDescriptorHeaps(1, heaps);
      cmd->SetComputeRootSignature(global_rs.Get());
      cmd->SetComputeRootDescriptorTable(0, gpu_at(0));
      cmd->SetPipelineState1(rt_pso.Get());

      erdlss::ExtraPassDesc ep;
      ep.shader = erdlss::RtExport::kDebugMissing;
      ep.width = kW;
      ep.height = kH;
      ep.format = DXGI_FORMAT_R8G8B8A8_UNORM;
      ep.enable_stats = true;
      ep.category_tex = cat_tex;
      ep.category_rtv = cat_rtv;
      ep.tlas_va = er_tlas_va;
      ep.er_raygen_record = er_record;
      ep.er_raygen_size = sizeof(er_record);
      Check(extra.Dispatch(fx.dev5.Get(), cmd.Get(), 1021, ep), "RtExtraPass::Dispatch kDebugMissing with category map");

      ID3D12Resource* tex = nullptr;
      DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
      uint32_t tw = 0, th = 0;
      Check(extra.TryGetOutput(1021, &tex, &fmt, &tw, &th) && tex != nullptr, "TryGetOutput kDebugMissing (cat)");
      const D3D12_RESOURCE_STATES srv_st =
          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      const D3D12_RESOURCE_BARRIER to_src = erdlss::Transition(tex, srv_st, D3D12_RESOURCE_STATE_COPY_SOURCE);
      cmd->ResourceBarrier(1, &to_src);
      D3D12_TEXTURE_COPY_LOCATION src_loc = {};
      src_loc.pResource = tex;
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
      dst_loc.pResource = rb.Get();
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst_loc.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1, kPitch};
      cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
      const D3D12_RESOURCE_BARRIER to_srv = erdlss::Transition(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, srv_st);
      cmd->ResourceBarrier(1, &to_srv);

      // Also read back cat_tex after Dispatch to prove RtExtraPass auto-cleared it back to 0 in RENDER_TARGET state.
      D3D12_RESOURCE_DESC cat_rb_desc = {};
      cat_rb_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      cat_rb_desc.Width = kPitch * kH;
      cat_rb_desc.Height = 1;
      cat_rb_desc.DepthOrArraySize = 1;
      cat_rb_desc.MipLevels = 1;
      cat_rb_desc.SampleDesc.Count = 1;
      cat_rb_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      D3D12_HEAP_PROPERTIES rb_hp = {};
      rb_hp.Type = D3D12_HEAP_TYPE_READBACK;
      ComPtr<ID3D12Resource> cat_rb;
      Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &cat_rb_desc,
                                                       D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&cat_rb))),
            "create cat_tex readback buffer");
      const D3D12_RESOURCE_BARRIER cat_to_src =
          erdlss::Transition(cat_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
      cmd->ResourceBarrier(1, &cat_to_src);
      D3D12_TEXTURE_COPY_LOCATION csrc = {};
      csrc.pResource = cat_tex;
      csrc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION cdst = {};
      cdst.pResource = cat_rb.Get();
      cdst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      cdst.PlacedFootprint.Footprint = {DXGI_FORMAT_R8_UNORM, kW, kH, 1, kPitch};
      cmd->CopyTextureRegion(&cdst, 0, 0, 0, &csrc, nullptr);
      const D3D12_RESOURCE_BARRIER cat_to_rt =
          erdlss::Transition(cat_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
      cmd->ResourceBarrier(1, &cat_to_rt);

      Check(SUCCEEDED(cmd->Close()), "close kDebugMissing (cat) cmd");
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());

      void* p = nullptr;
      Check(SUCCEEDED(rb->Map(0, nullptr, &p)), "map kDebugMissing (cat) readback");
      const auto* bytes = static_cast<const uint8_t*>(p);
      const uint8_t* sky_px = bytes + 0 * kPitch + 0 * 4;
      const uint8_t* terr_far_px = bytes + 12 * kPitch + 0 * 4;
      const uint8_t* match_px = bytes + 16 * kPitch + 16 * 4;
      const uint8_t* grass_near_px = bytes + 20 * kPitch + 0 * 4;
      const uint8_t* prop_near_px = bytes + 28 * kPitch + 0 * 4;
      Check(sky_px[3] == 0 && match_px[3] == 0, "categorized kDebugMissing keeps sky & matched pixels transparent");
      Check(terr_far_px[0] < 40 && terr_far_px[1] > 200 && terr_far_px[2] == 255 && terr_far_px[3] > 100 &&
                terr_far_px[3] < 145,
            "categorized kDebugMissing tints far Terrain missing pixel electric cyan");
      Check(grass_near_px[0] < 60 && grass_near_px[1] > 230 && grass_near_px[2] < 90 && grass_near_px[3] > 170,
            "categorized kDebugMissing tints near Grass missing pixel vivid green");
      Check(prop_near_px[0] == 255 && prop_near_px[1] > 50 && prop_near_px[1] < 110 && prop_near_px[2] < 50 &&
                prop_near_px[3] > 170,
            "categorized kDebugMissing tints near Prop missing pixel vivid red-orange (mismatched depth rejected)");
      const D3D12_RANGE none = {0, 0};
      rb->Unmap(0, &none);

      void* cp = nullptr;
      Check(SUCCEEDED(cat_rb->Map(0, nullptr, &cp)), "map cat_tex readback");
      const auto* cbytes = static_cast<const uint8_t*>(cp);
      bool all_zero = true;
      for (uint32_t y = 0; y < kH && all_zero; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
          if (cbytes[y * kPitch + x] != 0) {
            all_zero = false;
            break;
          }
        }
      }
      cat_rb->Unmap(0, &none);
      Check(all_zero, "RtExtraPass automatically clears category texture back to 0 after copying");

      uint32_t st[erdlss::RtExtraPass::kStatsCount] = {};
      Check(extra.TryReadLatestStatsNow(st), "RtExtraPass reads back 16-uint per-category GPU stats");
      Check(st[0] == 768u && st[2] == 512u && st[4] == 0u && st[6] == 0u && st[7] == 0u && st[8] == 256u &&
                st[14] == 0u && st[5] > 0u && st[5] == st[11] && st[9] > 0u && st[9] == st[15] &&
                st[11] + st[15] == st[3] && st[5] + st[8] + st[9] == st[1],
            "kDebugMissing per-category GPU counters exact (256 far Terrain, near Grass + Prop sum to nearMiss)");

      cat_map.UnregisterPipeline(kPipeProp);
      cat_map.Shutdown();
    }

    // 10) In-place TLAS + RtPropBlas: move triangle 0 out of view, build a cached BLAS directly from an
    // ER-style packed IB+VB buffer, deduplicate an already-covered prop, inject the missing prop at (0, 0, 2) ->
    // distance 4.0 m, verify frame-2 cache hit (0 new BLAS builds), verify async compaction hits the same ray cleanly,
    // and verify that the replacement is consumed just once.
    // (The full RtPropBlas behavioral suite lives in tests/rt_prop_blas_tests.cpp.)
    {
      erdlss::RtTlasAdd tlas_add;

      std::vector<D3D12_RAYTRACING_INSTANCE_DESC> er_insts(kNumObjects);
      void* p = nullptr;
      Check(SUCCEEDED(fx.inst_buf->Map(0, nullptr, &p)), "map inst_buf for RtTlasAdd test");
      std::memcpy(er_insts.data(), p, kNumObjects * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
      fx.inst_buf->Unmap(0, nullptr);

      const float cam[3] = {0.0f, 0.0f, -2.0f};
      ID3D12CommandList* list = cmd.Get();

      // Move triangle 0 away so center is empty in ER's native TLAS.
      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd to clear center");
      fx.RecordAnim(cmd.Get(), 0, 200.0f, 0.0f, 0.0f);
      fx.RecordBlasRefit(cmd.Get(), 0);
      fx.RecordTlasBuild(cmd.Get());
      Check(SUCCEEDED(cmd->Close()), "close clear-center TLAS build cmd");
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());

      uint8_t er_center[4] = {}, er_corner[4] = {};
      run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 103, er_tlas_va, er_center, er_corner);
      Check(er_center[0] == 5 && er_center[1] == 10 && er_center[2] == 36,
            "ER's original TLAS misses center after moving triangle 0");

      {
        // Packed UPLOAD (GENERIC_READ) buffer mirroring ER's FLVER layout: R16_UINT IB at +0, stride-28 VB at +256.
        D3D12_HEAP_PROPERTIES p_up = {};
        p_up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC p_bd = {};
        p_bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        p_bd.Width = 4096;
        p_bd.Height = 1;
        p_bd.DepthOrArraySize = 1;
        p_bd.MipLevels = 1;
        p_bd.SampleDesc.Count = 1;
        p_bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> prop_buf;
        Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&p_up, D3D12_HEAP_FLAG_NONE, &p_bd,
                                                         D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                         IID_PPV_ARGS(&prop_buf))),
              "create packed prop IB+VB test buffer");
        {
          void* mp = nullptr;
          Check(SUCCEEDED(prop_buf->Map(0, nullptr, &mp)), "map packed prop buffer");
          std::memset(mp, 0, 4096);
          auto* bytes = static_cast<uint8_t*>(mp);
          const uint16_t idx[3] = {0, 1, 2};
          std::memcpy(bytes, idx, sizeof(idx));
          const float verts[3][3] = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
          for (int v = 0; v < 3; ++v) std::memcpy(bytes + 256 + v * 28, verts[v], 12);
          prop_buf->Unmap(0, nullptr);
        }
        const uint64_t buf_va = prop_buf->GetGPUVirtualAddress();

        erdlss::RtPropBlas prop_blas;
        prop_blas.SetMaxDistance(50.0f);
        auto make_prop_rec = [&](float tx, float ty, float tz) {
          erdlss::PropDrawRecord r;
          r.key.vb_va = buf_va + 256;
          r.key.ib_va = buf_va;
          r.key.first_index = 0;
          r.key.index_count = 3;
          r.key.vertex_offset = 0;
          r.key.vb_stride = 28;
          r.key.ib_size = 2;
          r.key.pos_offset = 0;
          r.vb_avail = 1024 - 256;
          r.ib_avail = 1024;
          r.transform[0][0] = 1.0f;
          r.transform[1][1] = 1.0f;
          r.transform[2][2] = 1.0f;
          r.transform[0][3] = tx;
          r.transform[1][3] = ty;
          r.transform[2][3] = tz;
          return r;
        };
        // Record one stationary missing prop at (0, 0, 2) across 2 frames (confirming static) + one moving particle
        // drifting +0.2 m/frame (must NEVER build a BLAS or leave a trail!) + one duplicate at er_insts[1]'s origin.
        prop_blas.RecordDraw(107, make_prop_rec(0.0f, 0.0f, 2.0f));
        prop_blas.RecordDraw(107, make_prop_rec(er_insts[1].Transform[0][3], er_insts[1].Transform[1][3],
                                                er_insts[1].Transform[2][3]));
        auto moving_rec = make_prop_rec(1.0f, 0.0f, 2.0f);
        moving_rec.key.vb_va = buf_va + 284;  // distinct key so we prove moving meshes never build a BLAS
        prop_blas.RecordDraw(107, moving_rec);

        const erdlss::RtTlasTarget target{er_tlas_va, fx.tlas->GetDesc().Width};
        erdlss::RtHitScene registry;
        registry.OnBufferCreated(fx.tlas.Get(), target.va, target.bytes);
        Check(registry.TlasResultBytes(target.va) == target.bytes && !registry.TlasResultBytes(target.va + 256),
              "only the base of a registered result buffer permits TLAS growth");
        registry.OnResourceDestroyed(fx.tlas.Get(), target.va, target.bytes);
        Check(!registry.TlasResultBytes(target.va), "retired TLAS buffer no longer permits growth");

        erdlss::PreparedTlasBuild prop_prep0;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 107, cam, true, &prop_prep0,
                                            &prop_blas, nullptr, target) &&
                  prop_prep0.has_tlas_change && prop_prep0.total_count == kNumObjects &&
                  prop_prep0.tlas_desc.DestAccelerationStructureData == er_tlas_va &&
                  prop_blas.cached_blas_count.load() == 0u,
              "RtPropBlas waits for stationary confirmation (>=2 frames) before building/injecting");

        // Frame 108: stationary prop stays at (0, 0, 2); moving particle drifts to (1.2, 0, 2) -> only static builds!
        prop_blas.RecordDraw(108, make_prop_rec(0.0f, 0.0f, 2.0f));
        moving_rec.transform[0][3] = 1.2f;
        prop_blas.RecordDraw(108, moving_rec);
        erdlss::PreparedTlasBuild prop_prep1;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 108, cam, true, &prop_prep1,
                                            &prop_blas, nullptr, target) &&
                  prop_prep1.has_tlas_change && prop_prep1.tlas_res == nullptr &&
                  prop_prep1.total_count == kNumObjects + 1u &&
                  prop_prep1.pre_tlas_prop_ops.builds.size() == 1u &&
                  prop_prep1.pre_tlas_prop_ops.postbuild_uav != nullptr &&
                  prop_prep1.pre_tlas_prop_ops.builds[0].postbuild_offset != UINT64_MAX &&
                  prop_blas.cached_blas_count.load() == 1u,
              "RtPropBlas builds only the confirmed static prop with targeted 8-byte postbuild copy");
        Check(prop_prep1.tlas_desc.DestAccelerationStructureData == er_tlas_va,
              "native passes and inline queries share ER's original TLAS address");
        const auto before = batch.GetStats();
        const uint64_t initial_blas_bytes = prop_blas.cached_blas_bytes.load();

        Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)),
              "reset cmd for RtPropBlas pre-TLAS BLAS + unified TLAS build");
        batch.SetNextTlasBuild(cmd.Get(), std::move(prop_prep1.pre_tlas_prop_ops), prop_prep1.tlas_desc, kNumObjects);
        fx.RecordTlasBuild(cmd.Get());
        Check(SUCCEEDED(cmd->Close()), "close RtPropBlas TLAS build cmd");
        queue->ExecuteCommandLists(1, &list);
        fx.WaitQueue(queue.Get());

        Check(batch.GetStats().tlas_builds == before.tlas_builds + 1 &&
                  batch.GetStats().tlas_passthrough == before.tlas_passthrough,
              "one replacement consumed, no duplicate game TLAS build");
        uint8_t prop_center[4] = {}, prop_corner[4] = {};
        run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 108, er_tlas_va, prop_center, prop_corner);
        // t = 4.0 m -> 1 / (1 + 4.0 * 0.04) = 0.8621 -> ~220.
        Check(std::abs(static_cast<int>(prop_center[0]) - 220) <= 3 && prop_corner[0] == 5,
              "injected static prop BLAS hits center ray in unified persistent TLAS at exact 4.0 m");

        // Second frame (109): same draw reuses cached BLAS with 0 new builds and exact same persistent TLAS VA.
        prop_blas.RecordDraw(109, make_prop_rec(0.0f, 0.0f, 2.0f));
        erdlss::PreparedTlasBuild prop_prep2;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 109, cam, true, &prop_prep2,
                                            &prop_blas, nullptr, target) &&
                  prop_prep2.has_tlas_change && prop_prep2.pre_tlas_prop_ops.empty() &&
                  prop_prep2.total_count == kNumObjects + 1u &&
                  prop_prep2.tlas_desc.DestAccelerationStructureData == er_tlas_va,
              "RtPropBlas reuses cached BLAS and persistent TLAS VA on subsequent frames with 0 new BLAS builds");

        // Frame 112 (+4 frames after build): async BLAS compaction reads postbuild size and compacts via CopyAS.
        prop_blas.RecordDraw(112, make_prop_rec(0.0f, 0.0f, 2.0f));
        erdlss::PreparedTlasBuild prop_prep_compact;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 112, cam, true,
                                            &prop_prep_compact, &prop_blas, nullptr, target) &&
                  prop_prep_compact.has_tlas_change && prop_prep_compact.pre_tlas_prop_ops.builds.empty(),
              "RtPropBlas evaluates async compaction at +4 frames with 0 new builds");
        Check(prop_blas.cached_blas_bytes.load() <= initial_blas_bytes,
              "RtPropBlas async compaction never grows BLAS memory");
        if (!prop_prep_compact.pre_tlas_prop_ops.empty()) {
          Check(prop_prep_compact.pre_tlas_prop_ops.compacts.size() == 1u && prop_blas.compacted_count.load() == 1u &&
                    prop_blas.compacted_saved_bytes.load() > 0u,
                "RtPropBlas schedules CopyRaytracingAccelerationStructure(COMPACT) and records bytes saved");
          Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)),
                "reset cmd for RtPropBlas async compaction + unified TLAS build");
          batch.SetNextTlasBuild(cmd.Get(), std::move(prop_prep_compact.pre_tlas_prop_ops), prop_prep_compact.tlas_desc, kNumObjects);
          fx.RecordTlasBuild(cmd.Get());
          Check(SUCCEEDED(cmd->Close()), "close RtPropBlas compaction cmd");
          queue->ExecuteCommandLists(1, &list);
          fx.WaitQueue(queue.Get());

          uint8_t comp_center[4] = {}, comp_corner[4] = {};
          run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 112, er_tlas_va, comp_center, comp_corner);
          Check(std::abs(static_cast<int>(comp_center[0]) - 220) <= 3 && comp_corner[0] == 5,
                "compacted prop BLAS still hits center ray at exact 4.0 m with zero D3D12 errors");
        }
        prop_blas.RecordDraw(113, make_prop_rec(0.0f, 0.0f, 2.0f));
        erdlss::PreparedTlasBuild limited;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 113, cam, true,
                                            &limited, &prop_blas, nullptr, {er_tlas_va, 0}) &&
                  limited.total_count == kNumObjects && tlas_add.last_omitted_count.load() == 1 &&
                  limited.tlas_desc.DestAccelerationStructureData == er_tlas_va,
              "unknown allocation size preserves every ER instance and omits the optional tail");

        // The last addressable instance is a prop at the center. All base triangles are out of view.
        constexpr uint32_t capacity = erdlss::RtHitScene::kMaxGpuInsts;
        auto inputs = limited.tlas_desc.Inputs;
        inputs.NumDescs = capacity;
        inputs.InstanceDescs = 0;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
        fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &pre);
        auto result = fx.MakeBuffer(pre.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        const erdlss::RtTlasTarget large{result->GetGPUVirtualAddress(), result->GetDesc().Width};
        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> base(capacity, er_insts[1]);
        for (uint32_t i = 0; i < capacity; ++i) {
          base[i].Transform[0][3] = 100.0f + static_cast<float>(i % 128);
          base[i].Transform[1][3] = static_cast<float>(i / 128);
        }
        prop_blas.RecordDraw(114, make_prop_rec(0.0f, 0.0f, 2.0f));
        erdlss::PreparedTlasBuild full;
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), base.data(), capacity - 1, 114, cam, true,
                                            &full, &prop_blas, nullptr, large) &&
                  full.total_count == capacity && full.pre_tlas_prop_ops.empty() &&
                  !tlas_add.last_omitted_count.load(), "full-size ER allocation admits the final prop");
        Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset full TLAS build");
        cmd->BuildRaytracingAccelerationStructure(&full.tlas_desc, 0, nullptr);
        const auto barrier = erdlss::UavBarrier(result.Get());
        cmd->ResourceBarrier(1, &barrier);
        Check(SUCCEEDED(cmd->Close()), "close full TLAS build");
        queue->ExecuteCommandLists(1, &list);
        fx.WaitQueue(queue.Get());
        run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 114, large.va, prop_center, prop_corner);
        Check(std::abs(static_cast<int>(prop_center[0]) - 220) <= 3,
              "last slot in the 16384-instance TLAS hits the prop at 4 m");
        prop_blas.RecordDraw(115, make_prop_rec(0.0f, 0.0f, 2.0f));
        Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), base.data(), capacity, 115, cam, true,
                                            &full, &prop_blas, nullptr, large) &&
                  full.total_count == capacity && tlas_add.last_omitted_count.load() == 1,
              "no addition can exceed the material table even with allocation padding");
        prop_blas.Shutdown();
      }

      // Without a pending replacement the next build restores ER's exact scene.
      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)),
            "reset cmd for restored native TLAS build");
      fx.RecordTlasBuild(cmd.Get());
      Check(SUCCEEDED(cmd->Close()), "close restored native TLAS build cmd");
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());
      uint8_t restored_center[4] = {}, restored_corner[4] = {};
      run_extra_and_readback(erdlss::RtExport::kDebugHitDist, 110, er_tlas_va, restored_center, restored_corner);
      Check(restored_center[0] == 5 && restored_center[1] == 10 && restored_center[2] == 36,
            "turning RtTlasAdd off restores ER's native TLAS with zero lingering add-on instances");
      tlas_add.Shutdown();
    }

    extra.Shutdown();
    erdlss::rt_pipeline::RemoveHook();
    erdlss::rt_pipeline::Shutdown();
    fx.CheckNoD3dErrors("RT pipeline rt_pipeline + RtExtraPass + RtTlasAdd");
  }

}

}  // namespace erdlss_test
