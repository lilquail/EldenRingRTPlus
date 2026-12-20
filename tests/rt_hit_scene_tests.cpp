// GPU regression checks for scene capture, alpha traversal and native lights.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "d3d12_util.hpp"
#include "kTestGeometryCs.h"
#include "rt_envmap.hpp"
#include "rt_hit_scene.hpp"
#include "rt_prop_blas.hpp"
#include "test_common.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace erdlss_test {

using Microsoft::WRL::ComPtr;

void RunRtHitSceneTests(RtTestFixture& fx) {
  auto& alloc = fx.alloc;
  auto& cmd = fx.cmd;
  auto& queue = fx.queue;
  {
    erdlss::RtHitScene hit_scene;
    Check(hit_scene.Init(fx.dev5.Get()), "RtHitScene init RtHitScene");

    auto make_buf = [&](uint64_t sz, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st,
                        D3D12_RESOURCE_FLAGS fl = D3D12_RESOURCE_FLAG_NONE) {
      ComPtr<ID3D12Resource> r;
      r.Attach(erdlss::CreateBuffer(fx.dev5.Get(), sz, ht, st, fl));
      Check(r != nullptr, "RtHitScene create buffer");
      return r;
    };
    auto make_tex = [&](uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
      D3D12_HEAP_PROPERTIES hp = {};
      hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC d = {};
      d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      d.Width = w;
      d.Height = h;
      d.DepthOrArraySize = 1;
      d.MipLevels = 1;
      d.Format = fmt;
      d.SampleDesc.Count = 1;
      d.Flags = fl;
      ComPtr<ID3D12Resource> r;
      Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))),
            "RtHitScene create texture");
      return r;
    };
    // Build an indexed horizontal quad BLAS in local y = 0 (4 vertices x 20 B, 6 uint16 indices).
    // Placed in TLAS with a 180-deg X rotation + translate (0, +2, 0) so world plane is y = +2 facing -Y (Ng = 0,-1,0).
    struct Vertex {
      float p[3];
      int16_t uv[2];
      int16_t extra[2];  // Reversed U or a UNORM byte ramp from 0 to 255.
    };
    const Vertex quad_verts[] = {
        {{-25, 0, -25}, {0, 0}, {2048, 0}}, {{25, 0, -25}, {2048, 0}, {-1, 0}},
        {{25, 0, 25}, {2048, 2048}, {-1, 2048}}, {{-25, 0, 25}, {0, 2048}, {2048, 2048}},
    };
    const uint16_t quad_idx[6] = {0, 2, 1, 0, 3, 2};
    ComPtr<ID3D12Resource> vb = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    ComPtr<ID3D12Resource> ib = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mp = nullptr;
    Check(SUCCEEDED(vb->Map(0, nullptr, &mp)), "RtHitScene map vb");
    std::memcpy(mp, quad_verts, sizeof(quad_verts));
    constexpr uint32_t stream_offset = 5 * sizeof(Vertex);
    std::memcpy(static_cast<uint8_t*>(mp) + stream_offset, quad_verts, sizeof(quad_verts));
    vb->Unmap(0, nullptr);
    Check(SUCCEEDED(ib->Map(0, nullptr, &mp)), "RtHitScene map ib");
    constexpr uint64_t native_ib_offset = 16;
    std::memcpy(static_cast<uint8_t*>(mp) + native_ib_offset, quad_idx, sizeof(quad_idx));
    const uint16_t raster_indices[] = {0, 1, 2, 0, 2, 3};
    std::memcpy(static_cast<uint8_t*>(mp) + 32, raster_indices, sizeof(raster_indices));
    ib->Unmap(0, nullptr);

    auto positions = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    Check(SUCCEEDED(positions->Map(0, nullptr, &mp)), "Map native float3 positions");
    for (size_t i = 0; i < 4; ++i)
      std::memcpy(static_cast<uint8_t*>(mp) + 12 * i, quad_verts[i].p, 12);
    positions->Unmap(0, nullptr);
    hit_scene.OnBufferCreated(positions.Get(), positions->GetGPUVirtualAddress(), 256);

    // Register VB/IB buffers with RtHitScene (just like OnInitResource does).
    hit_scene.OnBufferCreated(vb.Get(), vb->GetGPUVirtualAddress(), 256);
    hit_scene.OnBufferCreated(ib.Get(), ib->GetGPUVirtualAddress(), 256);

    D3D12_RAYTRACING_GEOMETRY_DESC gdesc = {};
    gdesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    gdesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    gdesc.Triangles.VertexBuffer = {positions->GetGPUVirtualAddress(), 12};
    gdesc.Triangles.VertexCount = 4;
    gdesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    gdesc.Triangles.IndexBuffer = ib->GetGPUVirtualAddress() + native_ib_offset;
    gdesc.Triangles.IndexCount = 6;
    gdesc.Triangles.IndexFormat = DXGI_FORMAT_R16_UINT;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS blas_in = {};
    blas_in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    blas_in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    blas_in.NumDescs = 1;
    blas_in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    blas_in.pGeometryDescs = &gdesc;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO blas_info = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&blas_in, &blas_info);
    ComPtr<ID3D12Resource> blas = make_buf(blas_info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                           D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> as_scratch = make_buf(std::max<uint64_t>(blas_info.ScratchDataSizeInBytes, 65536ull),
                                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // A red/blue split with mid-green tests spatial sampling and the color transfer function.
    auto surface_tex = make_tex(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12Resource> prop_tex =
        make_tex(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12Resource> prop_up = make_buf(4 * 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    Check(SUCCEEDED(prop_up->Map(0, nullptr, &mp)), "RtHitScene map prop_up");
    for (uint32_t y = 0; y < 4; ++y) {
      auto* row = static_cast<uint8_t*>(mp) + y * 256;
      for (uint32_t x = 0; x < 4; ++x) {
        row[x * 4 + 0] = x < 2 ? 255 : 0;
        row[x * 4 + 1] = 128;
        row[x * 4 + 2] = x < 2 ? 0 : 255;
        row[x * 4 + 3] = 255;
      }
    }
    prop_up->Unmap(0, nullptr);

    // Ceiling and optional blocker below the receiver.
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlas_in_info = {};
    tlas_in_info.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlas_in_info.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    tlas_in_info.NumDescs = 4;
    tlas_in_info.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlas_info = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&tlas_in_info, &tlas_info);
    ComPtr<ID3D12Resource> tlas = make_buf(tlas_info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                           D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> tlas_inst_buf =
        make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

    // Upload all static textures and build the ceiling BLAS once.
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "RtHitScene init cmd");
    erdlss::RtEnvMap env;
    Check(env.Init(fx.dev5.Get()), "Initialize sky capture");
    auto sky = fx.MakeSky(cmd.Get(), 1.0f, 0.5f, 0.25f);
    erdlss::RtEnvRegionInputs region;
    region.frame = 900;
    region.cube0 = sky.Get();
    erdlss::RtEnvMapView sky_view;
    Check(env.RecordRegion(cmd.Get(), region) && env.Finalize(cmd.Get(), region.frame) &&
              env.TryGetView(region.frame, &sky_view) && sky_view.valid && sky_view.env_cube,
          "Capture and finalize a native environment without a lighting pass");
    Check(!env.Finalize(cmd.Get(), 905) && !env.TryGetView(905, &sky_view), "Reject stale sky data after four frames");

    auto copy_tex = [&](ID3D12Resource* dst, ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h,
                        uint32_t pitch, D3D12_RESOURCE_STATES final_st) {
      D3D12_TEXTURE_COPY_LOCATION dloc = {};
      dloc.pResource = dst;
      dloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      D3D12_TEXTURE_COPY_LOCATION sloc = {};
      sloc.pResource = src;
      sloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      sloc.PlacedFootprint.Footprint = {fmt, w, h, 1, pitch};
      cmd->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
      const D3D12_RESOURCE_BARRIER b = erdlss::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, final_st);
      cmd->ResourceBarrier(1, &b);
    };
    const D3D12_RESOURCE_STATES kAllSrv =
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    copy_tex(surface_tex.Get(), prop_up.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 256,
             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    copy_tex(prop_tex.Get(), prop_up.Get(), DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 4, 4, 256,
             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC blas_desc = {};
    blas_desc.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
    blas_desc.Inputs = blas_in;
    blas_desc.ScratchAccelerationStructureData = as_scratch->GetGPUVirtualAddress();
    cmd->BuildRaytracingAccelerationStructure(&blas_desc, 0, nullptr);
    D3D12_RESOURCE_BARRIER uav_b = {};
    uav_b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav_b.UAV.pResource = blas.Get();
    cmd->ResourceBarrier(1, &uav_b);

    erdlss::RtMaterialBinding binding;
    binding.color = hit_scene.AcquireMaterialMap(prop_tex.Get(), erdlss::RtMapType::kColor);
    binding.surface = hit_scene.AcquireMaterialMap(surface_tex.Get(), erdlss::RtMapType::kLinear);
    binding.uv_offset = 12;
    binding.shader = erdlss::RtPropShader::kAmsn;
    Check(binding.color && binding.surface && binding.color != binding.surface &&
              hit_scene.AcquireMaterialMap(prop_tex.Get(), erdlss::RtMapType::kColor) == binding.color,
          "Material maps are shared across draws");
    hit_scene.BakePendingMaterials(cmd.Get(), 900);
    Check(hit_scene.material_bakes.load() == 2, "Bake one color map and one linear map");

    Check(SUCCEEDED(cmd->Close()), "RtHitScene close setup cmd");
    ID3D12CommandList* sl = cmd.Get();
    queue->ExecuteCommandLists(1, &sl);
    fx.WaitQueue(queue.Get());

    env.Shutdown();
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> probe;
    Check(SUCCEEDED(fx.dev5->CreateRootSignature(0, kTestGeometryCs, sizeof(kTestGeometryCs), IID_PPV_ARGS(&root))),
          "Create geometry probe root");
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = root.Get();
    desc.CS = {kTestGeometryCs, sizeof(kTestGeometryCs)};
    Check(SUCCEEDED(fx.dev5->CreateComputePipelineState(&desc, IID_PPV_ARGS(&probe))), "Create geometry probe");
    auto result = make_buf(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto readback = make_buf(64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    erdlss::RtPropBlas native_props;
    bool native = false;
    auto trace = [&](uint64_t frame, uint32_t mode, bool missing_indices, bool layered = false) {
      erdlss::BlasGeomSrc gsrc;
      gsrc.vb_va = vb->GetGPUVirtualAddress();
      gsrc.vb_stride = sizeof(Vertex);
      // Only the shader metadata loses its index buffer. The built TLAS still has both triangles.
      gsrc.ib_va = missing_indices ? 1ull : gdesc.Triangles.IndexBuffer;
      gsrc.ib_is_32bit = false;
      if (native) {
        gsrc.vb_va = positions->GetGPUVirtualAddress();
        gsrc.vb_stride = 12;
        gsrc.index_count = 6;
        gsrc.is_static = true;
      } else {
        gsrc.material = binding;
      }
      hit_scene.RegisterNativeBlas(blas->GetGPUVirtualAddress(), &gsrc, 1);

      D3D12_RAYTRACING_INSTANCE_DESC insts[4] = {};
      // Instance 0 faces down via a 180-degree X rotation.
      insts[0].Transform[0][0] = 1.0f;
      insts[0].Transform[1][1] = -1.0f;
      insts[0].Transform[1][3] = 2.0f;
      insts[0].Transform[2][2] = -1.0f;
      insts[0].InstanceMask = 0xFF;
      insts[0].AccelerationStructure = blas->GetGPUVirtualAddress();

      const uint32_t n_inst = layered ? 4u : 1u;
      for (uint32_t i = 1; i < n_inst; ++i) {
        insts[i] = insts[0];
        insts[i].Transform[1][3] = 0.5f * static_cast<float>(i);
      }
      Check(SUCCEEDED(tlas_inst_buf->Map(0, nullptr, &mp)), "RtHitScene map tlas_inst");
      std::memcpy(mp, insts, sizeof(D3D12_RAYTRACING_INSTANCE_DESC) * n_inst);
      tlas_inst_buf->Unmap(0, nullptr);

      Check(hit_scene.BuildFrameGeometryTable(frame, insts, n_inst, native ? &native_props : nullptr),
            "RtHitScene BuildFrameGeometryTable succeeds");

      Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "RtHitScene reset tlas cmd");
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
      td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
      td.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
      td.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
      td.Inputs.NumDescs = n_inst;
      td.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      td.Inputs.InstanceDescs = tlas_inst_buf->GetGPUVirtualAddress();
      td.ScratchAccelerationStructureData = as_scratch->GetGPUVirtualAddress();
      cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
      D3D12_RESOURCE_BARRIER tb = {};
      tb.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
      tb.UAV.pResource = tlas.Get();
      cmd->ResourceBarrier(1, &tb);
      Check(hit_scene.EmitGpuTableUpload(cmd.Get(), frame), "RtHitScene EmitGpuTableUpload succeeds");
      erdlss::RtAlphaMeta alpha[4] = {};
      alpha[0].packed0 = mode;
      for (uint32_t i = 1; i < n_inst; ++i) alpha[i].packed0 = 3u;
      Check(hit_scene.UploadAlphaMetasForTest(cmd.Get(), alpha, n_inst, frame), "Upload cutout metadata");
      erdlss::RtHitSceneView view;
      Check(hit_scene.TryGetView(frame, &view) && view.alpha_ready, "Get synchronized scene");
      D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
      D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
      Check(hit_scene.AllocPassDescriptors(1, &cpu, &gpu), "Allocate palette SRV");
      erdlss::WriteTex2DSrv(fx.dev5.Get(), view.albedo_palette, DXGI_FORMAT_R8G8B8A8_UNORM, cpu);
      cmd->SetDescriptorHeaps(1, &view.shared_heap);
      cmd->SetComputeRootSignature(root.Get());
      cmd->SetPipelineState(probe.Get());
      cmd->SetComputeRootShaderResourceView(0, tlas->GetGPUVirtualAddress());
      cmd->SetComputeRootShaderResourceView(1, view.inst_to_geom_buf->GetGPUVirtualAddress());
      cmd->SetComputeRootShaderResourceView(2, view.geom_meta_buf->GetGPUVirtualAddress());
      cmd->SetComputeRootShaderResourceView(3, view.geom_xform_buf->GetGPUVirtualAddress());
      cmd->SetComputeRootShaderResourceView(4, view.alpha_meta_buf->GetGPUVirtualAddress());
      cmd->SetComputeRootUnorderedAccessView(5, result->GetGPUVirtualAddress());
      cmd->SetComputeRootDescriptorTable(6, gpu);
      cmd->SetComputeRootDescriptorTable(7, view.bindless_raw_gpu);
      cmd->SetComputeRootDescriptorTable(8, view.bindless_textures_gpu);
      cmd->SetComputeRootShaderResourceView(9, view.geom_meta_buf->GetGPUVirtualAddress() + erdlss::RtHitScene::kLayersOffset);
      cmd->Dispatch(1, 1, 1);
      auto barrier = erdlss::Transition(result.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
      cmd->ResourceBarrier(1, &barrier);
      cmd->CopyBufferRegion(readback.Get(), 0, result.Get(), 0, 64);
      std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
      cmd->ResourceBarrier(1, &barrier);
      Check(SUCCEEDED(cmd->Close()), "Close geometry probe");
      ID3D12CommandList* tl = cmd.Get();
      queue->ExecuteCommandLists(1, &tl);
      fx.WaitQueue(queue.Get());
      Check(SUCCEEDED(readback->Map(0, nullptr, &mp)), "Read geometry probe");
      std::array<float, 16> values;
      std::memcpy(values.data(), mp, sizeof(values));
      readback->Unmap(0, nullptr);
      return values;
    };

    // Four ignored cards must leave the sky visible. A real surface at 2 m behind
    // three ignored cards must win regardless of the order in which DXR visits them.
    const auto sky_hits = trace(919, 3, false, true);
    Check(sky_hits[3] == 0 && sky_hits[7] == 0, "Stacked ignored cutouts pass both sky rays");
    const auto wall_hits = trace(920, 0, false, true);
    Check(wall_hits[3] == 2.0f && wall_hits[7] == 2.0f, "Closest solid wall survives three ignored cutouts");
    Check(trace(921, 3, false)[3] == 0, "Ignored geometry does not commit a hit");
    Check(trace(922, 0, true)[3] == 2, "Unresolved index buffers cannot be read as non-indexed triangles");
    auto v = trace(923, 0, false);
    Check(hit_scene.last_textured_geoms.load() == 1, "Count a ready material once for both triangles");
    Check(v[3] < -0.99f && v[7] < -0.99f && std::abs(v[8] - 0.25f) < 0.001f &&
              std::abs(v[9] - 0.46f) < 0.001f && std::abs(v[12] - 0.75f) < 0.001f,
          "Reconstruct rotated normals and barycentric FLVER UVs on both indexed triangles");
    Check(v[0] > 0.99f && std::abs(v[1] - 0.216f) < 0.01f && v[2] < 0.01f &&
              v[4] < 0.01f && std::abs(v[5] - 0.216f) < 0.01f && v[6] > 0.99f,
          "Two off-screen hits on one material return distinct linear texels without history");
    Check(v[10] > 0.99f && std::abs(v[14] - 0.05f) < 0.001f && v[11] == 0 && v[15] == 0,
          "AMSN samples smoothness separately and stays dielectric");
    const auto original = binding;
    binding.color_bias = 0x3800;  // +0.5 in U
    binding.variant_rg = 0x3c004000;  // red x 2, saturate before tint
    binding.tint_rg = 0x3c003800;  // red x 0.5
    v = trace(924, 0, false);
    Check(v[2] > 0.99f && std::abs(v[4] - 0.5f) < 0.01f && v[10] > 0.99f && v[14] < 0.051f,
          "A material-only change wraps color UVs and applies tint independently of the surface map");
    binding = original;
    binding.color = binding.surface;
    binding.surface = 0;
    binding.shader = erdlss::RtPropShader::kCheapA;
    v = trace(925, 0, false);
    Check(v[0] < 0.01f && v[1] < 0.01f && v[2] > 0.99f && v[4] > 0.99f &&
              std::abs(v[10] - (1.0f - 0.95f * std::sqrt(0.03f))) < 0.001f,
          "Packed cheap_A decodes BBA and constant smoothness");
    binding = original;
    binding.uv_offset = sizeof(Vertex);
    Check(trace(926, 0, false)[3] == 3, "Reject UVs outside the vertex stride");
    binding = original;
    hit_scene.OnResourceDestroyed(prop_tex.Get(), 0, 0);
    Check(trace(927, 0, false)[3] == 3, "A streamed-out map is unavailable to cached geometry");

    // Verify RegisterNativeBlas invalidates cached RtGeomMeta when only `is_static` flips (static -> dynamic)
    // while VB/IB/stride stay identical, and clears opaque BLAS status on re-registration.
    {
      const uint64_t flip_blas_va = 0x22220000ull;
      erdlss::BlasGeomSrc gsrc = {};
      gsrc.vb_va = vb->GetGPUVirtualAddress();
      gsrc.vb_stride = 12u;
      gsrc.ib_va = ib->GetGPUVirtualAddress();
      gsrc.ib_is_32bit = true;
      gsrc.is_static = true;
      hit_scene.RegisterNativeBlas(flip_blas_va, &gsrc, 1u);
      hit_scene.SetOpaqueBlasForTest(flip_blas_va, true);
      Check(hit_scene.IsKnownOpaqueBlas(flip_blas_va), "SetOpaqueBlasForTest marks BLAS opaque");

      D3D12_RAYTRACING_INSTANCE_DESC inst = {};
      inst.Transform[0][0] = inst.Transform[1][1] = inst.Transform[2][2] = 1.0f;
      inst.InstanceMask = 0x03u;
      inst.AccelerationStructure = flip_blas_va;

      auto read_gpu_meta = [&](uint64_t f) -> erdlss::RtGeomMeta {
        Check(hit_scene.BuildFrameGeometryTable(f, &inst, 1u, nullptr), "BuildFrameGeometryTable for is_static flip");
        Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "Reset cmd for is_static flip");
        Check(hit_scene.EmitGpuTableUpload(cmd.Get(), f), "EmitGpuTableUpload for is_static flip");
        erdlss::RtHitSceneView v;
        Check(hit_scene.TryGetView(f, &v) && v.geom_meta_buf != nullptr, "TryGetView for is_static flip");
        auto rb = make_buf(sizeof(erdlss::RtGeomMeta), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        const auto to_src = erdlss::Transition(v.geom_meta_buf, kAllSrv, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd->ResourceBarrier(1, &to_src);
        cmd->CopyBufferRegion(rb.Get(), 0, v.geom_meta_buf, 0, sizeof(erdlss::RtGeomMeta));
        const auto to_srv = erdlss::Transition(v.geom_meta_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, kAllSrv);
        cmd->ResourceBarrier(1, &to_srv);
        Check(SUCCEEDED(cmd->Close()), "Close cmd for is_static flip");
        ID3D12CommandList* cl = cmd.Get();
        queue->ExecuteCommandLists(1, &cl);
        fx.WaitQueue(queue.Get());
        void* mp = nullptr;
        erdlss::RtGeomMeta out = {};
        Check(SUCCEEDED(rb->Map(0, nullptr, &mp)), "Map RtGeomMeta readback");
        std::memcpy(&out, mp, sizeof(out));
        rb->Unmap(0, nullptr);
        return out;
      };

      const erdlss::RtGeomMeta m_static = read_gpu_meta(930);
      Check((m_static.packed_flags & erdlss::RtGeomMeta::kFlagStatic) != 0u,
            "Static native BLAS sets RtGeomMeta::kFlagStatic on GPU");

      // Re-register the exact same buffers as dynamic (is_static = false).
      gsrc.is_static = false;
      hit_scene.RegisterNativeBlas(flip_blas_va, &gsrc, 1u);
      Check(!hit_scene.IsKnownOpaqueBlas(flip_blas_va),
            "RegisterNativeBlas clears cached opaque status when BLAS metadata changes");
      const erdlss::RtGeomMeta m_dyn = read_gpu_meta(931);
      Check((m_dyn.packed_flags & erdlss::RtGeomMeta::kFlagStatic) == 0u,
            "Re-registering static BLAS as dynamic clears RtGeomMeta::kFlagStatic on GPU");
    }

    // The slot retires after eight table builds. The raw and color views of one
    // resource must be distinct, and the old generation must stay invalid after reuse.
    for (uint64_t frame = 932; frame <= 936; ++frame)
      Check(trace(frame, 0, false)[3] == 3, "An old handle stays unavailable while the slot retires");
    const auto reused = hit_scene.AcquireMaterialMap(surface_tex.Get(), erdlss::RtMapType::kColor);
    Check(reused == original.color + erdlss::RtHitScene::kMaterialSlots && reused != original.surface,
          "Reuse a map slot with a fresh generation and a distinct color-space key");
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "Reset for streamed texture");
    hit_scene.BakePendingMaterials(cmd.Get(), 937);
    Check(SUCCEEDED(cmd->Close()), "Close streamed texture bake");
    queue->ExecuteCommandLists(1, &sl);
    fx.WaitQueue(queue.Get());
    Check(trace(938, 0, false)[3] == 3 && hit_scene.last_textured_geoms.load() == 0, "Cached BLAS metadata cannot alias a newly baked texture");
    binding.color = reused;
    v = trace(939, 0, false);
    Check(v[0] > 0.99f && std::abs(v[1] - 0.216f) < 0.01f && v[6] > 0.99f,
          "Newly published binding samples recycled storage with manual sRGB conversion");

    using S = erdlss::RtPropShader;
    const auto current = binding;
    auto layered = [&](uint64_t frame, S shader, const erdlss::RtLayerSet& layers) {
      binding = current;
      binding.shader = shader;
      binding.layers = std::make_shared<const erdlss::RtLayerSet>(layers);
      return trace(frame, 0, false);
    };
    const auto near_value = [](float actual, float expected) { return std::abs(actual - expected) < 0.01f; };
    erdlss::RtLayerSet layers;
    layers.colors[0].handle = reused;
    layers.surfaces[0].handle = original.surface;
    layers.colors[0].bias = layers.surfaces[0].bias = 0x3800;  // +0.5 in U
    layers.detail = layers.surfaces[0];
    layers.sharp_xy = 0x3c003c00;  // (1, 1)
    v = layered(940, S::kMb2N, layers);
    Check(near_value(v[0], 0.7f) && near_value(v[2], 0.3f) && near_value(v[4], 0.3f) && near_value(v[6], 0.7f) &&
              near_value(v[10], 1 - 0.95f * std::sqrt(0.3f)) && near_value(v[14], 1 - 0.95f * std::sqrt(0.7f)),
          "Interpolated vertex weights and inverted detail mix both color and smoothness before GGX conversion");

    layers.colors[1].handle = reused;
    layers.surfaces[1].handle = layers.mask.handle = layers.detail.handle = original.surface;
    layers.detail.bias = 0;
    layers.sharp_z_strength = 0x38000000;  // (0, 0.5)
    v = layered(941, S::kMb3MaskN2, layers);
    const float w = 1 - 1.4f * (2 * (1 - 128 / 255.0f) - 0.5f);
    Check(near_value(v[0], w) && near_value(v[2], 1 - w) && near_value(v[6], 1) &&
              near_value(v[10], 1 - 0.95f * std::sqrt(1 - w)) && near_value(v[14], 0.05f),
          "3Mask sequentially blends the second and third textures with a linear detail map");
    Check(hit_scene.last_layered_geoms == 1 && hit_scene.last_textured_geoms == 1,
          "The layered counter counts ready geometry once");

    layers.colors[2] = layers.colors[0];
    layers.surfaces[2] = layers.surfaces[0];
    layers.sharp_z_strength = 0x3c00;
    v = layered(942, S::kMb4MaskN2, layers);
    Check(near_value(v[2], 1) && near_value(v[4], 1) && near_value(v[10], 0.05f) && near_value(v[14], 1),
          "Fourth layer is selected by the blue mask channel and has independent tiling");
    layers.overlay.handle = reused;
    v = layered(943, S::kMb4Ch2MaskAN, layers);
    Check(near_value(v[0], 1) && near_value(v[6], 1) && near_value(v[1], 4.55f * 0.216f * 0.216f) &&
              near_value(v[10], 1) && near_value(v[14], 0.05f),
          "Ch2 uses signed secondary UVs for layers and primary UVs for the mask and overlay");
    layers.mask.handle = original.color;  // Same slot as reused but wrong generation.
    v = layered(944, S::kMb4Ch2MaskAN, layers);
    Check(v[3] == 3 && v[7] == 3 && !hit_scene.last_layered_geoms && !hit_scene.last_textured_geoms,
          "A retired control map invalidates the whole layered material even after slot reuse");

    layers = {};
    layers.overlay.handle = reused;
    layers.overlay.bias = 0x3800;
    layers.overlay_amount = 1;
    v = layered(945, S::kOverlayAN, layers);
    Check(near_value(v[0], 0.75f) && near_value(v[2], 0.25f) && near_value(v[4], 0.25f) && near_value(v[6], 0.75f),
          "Single-material overlay applies the two opposing Ov_AN blend factors");
    binding = current;
    binding.shader = S::kCheapC;
    binding.color = original.surface;
    binding.surface = 0;
    binding.surface_scale = 0x38003c00;  // threshold 1, green mix 0.5
    binding.variant_rg = 0x3c003800;
    v = trace(946, 0, false);
    Check(near_value(v[0], 0.5f) && near_value(v[1], 0.5f) && near_value(v[2], 0) && near_value(v[6], 1),
          "Packed cheap_C applies the threshold tint and interpolates green from BA");

    layers = {};
    layers.mask.handle = original.surface;
    layers.sharp_xy = 0x3c003c00;
    layers.sharp_z_strength = 0x3c00;
    // The test mask has G just over 0.5. The third tint wins on the left,
    // the fourth wins on the right, and smoothness still comes from t2.
    layers.palette[2][0] = 0x38003400;
    layers.palette[3][1] = 0x3800;
    v = layered(947, S::kMb4FarAN, layers);
    Check(near_value(v[0], 0.25f) && near_value(v[1], 0.108f) && near_value(v[6], 0.5f) &&
              near_value(v[10], 1) && near_value(v[14], 0.05f),
          "Far_AN selects four linear tints without replacing the common smoothness map");

    // Model-load records for one native section. Its raster draw uses a different IB
    // and two placements, while DXR uses a position-only VB and the original index order.
    native = true;
    Check(trace(948, 0, false)[3] == 3, "Unlinked native geometry has no invented material");
    std::array<uint8_t, 0x170> file{};
    std::array<uint8_t, 0x38> view{};
    std::array<uint8_t, 0x310> flver{};
    std::array<uint8_t, 0xe8> model{};
    std::array<uint8_t, 0x40> levels{};
    std::array<uint8_t, 0x58> section{};
    std::array<uint8_t, 0xc8> geometry{};
    std::array<uint8_t, 0x140> rows{};
    std::array<uint8_t, 0x28> gx_vb{}, gx_ib{};
    auto put = [](auto& block, size_t offset, auto value) {
      std::memcpy(block.data() + offset, &value, sizeof(value));
    };
    // Only LOD1 was built. LOD0 shares its vertex stream, and the motion face
    // set has the same LOD flag but must not be added to the DXR index count.
    std::memcpy(file.data(), "FLVER\0L", 8);
    put(file, 8, 0x2001au);
    put(file, 0xc, static_cast<uint32_t>(file.size()));
    put(file, 0x20, 1u);
    put(file, 0x24, 2u);
    put(file, 0x50, 3u);
    put(file, 0x80 + 4, 17u);
    put(file, 0x80 + 0x20, 3u);
    put(file, 0x80 + 0x24, 0x160u);
    put(file, 0x80 + 0x28, 1u);
    put(file, 0x80 + 0x2c, 0x16cu);
    put(file, 0xc0 + 8, 12u);
    put(file, 0xe0, 0x01000000u);
    put(file, 0xe0 + 8, 6u);
    put(file, 0x100, 0x81000000u);
    put(file, 0x100 + 8, 6u);
    put(file, 0x140 + 8, static_cast<uint32_t>(sizeof(Vertex)));
    put(file, 0x140 + 12, 4u);
    put(file, 0x164, 1u);
    put(file, 0x168, 2u);
    put(file, 0x16c, 1u);
    put(view, 0, file.data());
    put(view, 0x20, file.data() + 0x80);
    put(view, 0x28, file.data() + 0xc0);
    put(view, 0x30, file.data() + 0x120);
    put(flver, 0xa0, 1u);
    put(flver, 0x280, 2u);
    put(flver, 0x288, rows.data());
    put(flver, 0x30c, 2u);
    put(model, 0xe0, flver.data());
    put(model, 0x28, levels.data());
    put(model, 0x30, levels.data() + levels.size());
    auto* section_ptr = section.data();
    put(levels, 0x20 + 8, &section_ptr);
    put(levels, 0x20 + 16, &section_ptr + 1);
    put(section, 0, geometry.data());
    put(section, 0x48, static_cast<uint32_t>(sizeof(Vertex)));
    put(geometry, 0x40, gx_ib.data());
    put(geometry, 0x48, native_ib_offset);
    put(geometry, 0x50, 2ull);
    put(geometry, 0xbc, 6u);
    put(geometry, 0xc0, 4u);
    put(rows, 0xa0 + 0x70, gx_vb.data());
    put(rows, 0xa0 + 0x78, stream_offset);
    put(rows, 0xa0 + 0x8c, 4u);
    put(gx_ib, 0x20, ib.Get());
    put(gx_vb, 0x20, vb.Get());
    hit_scene.RegisterNativeModel(model.data(), view.data(), flver.data());
    Check(!hit_scene.native_links.load(), "Reject a native section with a different FLVER material ID");
    put(section, 0x50, uint16_t{17});
    put(file, 0x16c, 0u);
    hit_scene.RegisterNativeModel(model.data(), view.data(), flver.data());
    Check(!hit_scene.native_links.load(), "A different vertex stream cannot lend this section its UVs");
    put(file, 0x16c, 1u);
    hit_scene.RegisterNativeModel(model.data(), view.data(), flver.data());
    Check(hit_scene.native_links.load() == 1 && trace(949, 0, false)[3] == 3 &&
              hit_scene.last_native_streams.load() == 1 && !hit_scene.last_native_textured.load(),
          "Late model registration refreshes a cached BLAS without guessing the placement tint");

    D3D12_RAYTRACING_INSTANCE_DESC placements[2] = {};
    erdlss::PropDrawRecord draws[2] = {};
    for (int i = 0; i < 2; ++i) {
      auto& inst = placements[i];
      inst.Transform[0][0] = 1;
      inst.Transform[1][1] = inst.Transform[2][2] = -1;
      inst.Transform[0][3] = 4.0f * i;
      inst.Transform[1][3] = 2;
      inst.InstanceMask = 0xff;
      inst.AccelerationStructure = blas->GetGPUVirtualAddress();
      auto& draw = draws[i];
      std::memcpy(draw.transform, inst.Transform, sizeof(draw.transform));
      draw.key.vb_va = vb->GetGPUVirtualAddress();
      draw.key.vb_stride = sizeof(Vertex);
      draw.key.vertex_offset = 5;
      draw.key.ib_va = ib->GetGPUVirtualAddress() + 32;
      draw.key.index_count = 6;
      draw.key.ib_size = 2;
      draw.vb_avail = 256;
      draw.ib_avail = 224;
      draw.material = current;
      if (i) draw.material.tint_rg = 0x3c003800;
    }
    const float camera[3] = {};
    erdlss::PreTlasPropOps ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> extra;
    for (uint64_t frame : {950ull, 951ull, 955ull}) {
      if (frame < 955)
        for (const auto& draw : draws) native_props.RecordDraw(frame, draw);
      native_props.PrepareForTlas(fx.dev5.Get(), placements, 2, frame, camera, true, &ops, &extra);
      Check(extra.empty(), "Native material retention never emits duplicate geometry");
      if (frame == 950) continue;
      {
        erdlss::RtPropBlas::ScopedGeomLookup lookup(&native_props);
        const auto* second = lookup.NativeMaterial(draws[1].key.vb_va + stream_offset, sizeof(Vertex),
                                                   placements[1].Transform);
        Check(second && *second == draws[1].material, "Native placements retain distinct tints across culling");
      }
      v = trace(frame, 0, false);
      Check(hit_scene.last_native_textured.load() == 1 && near_value(v[8], 0.25f) && near_value(v[12], 0.75f) &&
                near_value(v[0], 1) && near_value(v[6], 1) && near_value(v[10], 1) && near_value(v[14], 0.05f),
            "Native indexed hits read FLVER UVs, colors and smoothness after leaving the screen");
    }
    // Exercise the same metadata callbacks used when a BLAS is compacted, then
    // rebuilt in place. Only the original BLAS is submitted to the GPU.
    constexpr uint64_t copied_va = 0x40100000ull;
    hit_scene.OnBlasCopied(blas->GetGPUVirtualAddress(), copied_va);
    placements[0].AccelerationStructure = copied_va;
    Check(hit_scene.BuildFrameGeometryTable(956, placements, 1, &native_props) &&
              hit_scene.last_native_textured.load() == 1, "BLAS copies preserve the authored attribute stream");
    erdlss::BlasGeomSrc rebuilt;
    rebuilt.vb_va = positions->GetGPUVirtualAddress();
    rebuilt.ib_va = gdesc.Triangles.IndexBuffer;
    rebuilt.is_static = true;
    rebuilt.index_count = 3;
    hit_scene.RegisterNativeBlas(copied_va, &rebuilt, 1);
    Check(hit_scene.BuildFrameGeometryTable(957, placements, 1, &native_props) && !hit_scene.last_native_streams.load(),
          "Rebuilding a BLAS with a different index span discards its native material");
    rebuilt.index_count = 6;
    rebuilt.is_static = false;
    hit_scene.RegisterNativeBlas(copied_va, &rebuilt, 1);
    Check(hit_scene.BuildFrameGeometryTable(958, placements, 1, &native_props) && !hit_scene.last_native_streams.load(),
          "Animated geometry cannot inherit a rigid mesh binding");

    hit_scene.OnResourceDestroyed(vb.Get(), vb->GetGPUVirtualAddress(), 256);
    Check(!hit_scene.native_links.load() && trace(959, 0, false)[3] == 3 && !hit_scene.last_native_streams.load(),
          "Destroying the attribute VB revokes native bindings without losing the position-only hit");
    native_props.Shutdown();
    hit_scene.OnResourceDestroyed(positions.Get(), positions->GetGPUVirtualAddress(), 256);
    hit_scene.OnResourceDestroyed(ib.Get(), ib->GetGPUVirtualAddress(), 256);
    hit_scene.OnResourceDestroyed(surface_tex.Get(), 0, 0);
    Check(hit_scene.material_map_count.load() == 0, "Destroying a texture retires all of its map views");

    // Verify StampKnownOpaqueFlags stamps FORCE_OPAQUE onto verified opaque live ER instances while preserving
    // non-opaque BLASes and explicit FORCE_NON_OPAQUE overrides.
    {
      constexpr uint64_t kOpaqueBlas = 0x50100000ull;
      constexpr uint64_t kAlphaBlas = 0x50200000ull;
      hit_scene.SetOpaqueBlasForTest(kOpaqueBlas, true);
      hit_scene.SetOpaqueBlasForTest(kAlphaBlas, false);
      D3D12_RAYTRACING_INSTANCE_DESC insts[4] = {};
      insts[0].AccelerationStructure = kOpaqueBlas;
      insts[0].Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
      insts[1].AccelerationStructure = kAlphaBlas;
      insts[1].Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
      insts[2].AccelerationStructure = kOpaqueBlas;
      insts[2].Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE;
      insts[3].AccelerationStructure = kOpaqueBlas;
      insts[3].Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
      const uint32_t stamped = hit_scene.StampKnownOpaqueFlags(insts, 4);
      Check(stamped == 1u && hit_scene.last_opaque_stamped.load() == 1u,
            "StampKnownOpaqueFlags stamps only unstamped verified-opaque ER instances");
      Check((insts[0].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE) != 0u,
            "StampKnownOpaqueFlags sets FORCE_OPAQUE on verified-opaque instance");
      Check((insts[1].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE) == 0u,
            "StampKnownOpaqueFlags never stamps non-opaque BLAS");
      Check((insts[2].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE) == 0u &&
                (insts[2].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE) != 0u,
            "StampKnownOpaqueFlags respects explicit FORCE_NON_OPAQUE");
      Check(hit_scene.Status().find("opq=1") != std::string::npos,
            "RtHitScene::Status reports stamped opaque instance count");
    }

    hit_scene.Shutdown();
    fx.CheckNoD3dErrors("Native scene, sky and light capture");
  }

}

}  // namespace erdlss_test
