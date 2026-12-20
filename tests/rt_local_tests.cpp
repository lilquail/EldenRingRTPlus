// DXR 1.1 GPU regression tests for Native ER RT Local Light Shadows (RtLocal: SM 6.6 unified RIS over
// native ER tiled point/spot + hero lights with soft RT shadows, alpha cutouts, and transmittance).
// SPDX-License-Identifier: MIT

#include "rt_test_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_hit_scene.hpp"
#include "rt_local.hpp"
#include "rt_tlas_add.hpp"
#include "test_common.hpp"

namespace erdlss_test {
namespace {

using Microsoft::WRL::ComPtr;

ComPtr<ID3D12Resource> CreateTex2D(ID3D12Device* dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                                   D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
  ComPtr<ID3D12Resource> res;
  D3D12_RESOURCE_DESC d = {};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w;
  d.Height = h;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = fmt;
  d.SampleDesc.Count = 1;
  d.Flags = flags;
  D3D12_HEAP_PROPERTIES hp = {};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  Check(SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&res))),
        "RtLocal test create tex2d");
  return res;
}

void UploadTex2D(RtTestFixture& fx, ID3D12Resource* dst, uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* src,
                 uint32_t src_row_pitch, D3D12_RESOURCE_STATES cur_state, D3D12_RESOURCE_STATES final_state) {
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(src_row_pitch));
  auto up = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(up->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtLocal test map upload");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(mapped + static_cast<size_t>(y) * aligned_pitch,
                static_cast<const uint8_t*>(src) + static_cast<size_t>(y) * src_row_pitch, src_row_pitch);
  }
  up->Unmap(0, nullptr);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtLocal test upload reset");
  if (cur_state != D3D12_RESOURCE_STATE_COPY_DEST) {
    const auto to_dst = erdlss::Transition(dst, cur_state, D3D12_RESOURCE_STATE_COPY_DEST);
    fx.cmd->ResourceBarrier(1, &to_dst);
  }
  D3D12_TEXTURE_COPY_LOCATION dloc = {};
  dloc.pResource = dst;
  dloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  D3D12_TEXTURE_COPY_LOCATION sloc = {};
  sloc.pResource = up.Get();
  sloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  sloc.PlacedFootprint.Footprint.Format = fmt;
  sloc.PlacedFootprint.Footprint.Width = w;
  sloc.PlacedFootprint.Footprint.Height = h;
  sloc.PlacedFootprint.Footprint.Depth = 1;
  sloc.PlacedFootprint.Footprint.RowPitch = aligned_pitch;
  fx.cmd->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
  const auto to_final = erdlss::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, final_state);
  fx.cmd->ResourceBarrier(1, &to_final);
  Check(SUCCEEDED(fx.cmd->Close()), "RtLocal test upload close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());
}

void ReadbackRgba32F(RtTestFixture& fx, ID3D12Resource* src, uint32_t w, uint32_t h,
                     D3D12_RESOURCE_STATES cur_state, std::vector<float>* out) {
  const uint32_t row_bytes = w * 16u;
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(row_bytes));
  auto rb = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_READBACK,
                          D3D12_RESOURCE_STATE_COPY_DEST);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtLocal test rb reset");
  const auto to_src = erdlss::Transition(src, cur_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  fx.cmd->ResourceBarrier(1, &to_src);
  D3D12_TEXTURE_COPY_LOCATION dloc = {};
  dloc.pResource = rb.Get();
  dloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dloc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
  dloc.PlacedFootprint.Footprint.Width = w;
  dloc.PlacedFootprint.Footprint.Height = h;
  dloc.PlacedFootprint.Footprint.Depth = 1;
  dloc.PlacedFootprint.Footprint.RowPitch = aligned_pitch;
  D3D12_TEXTURE_COPY_LOCATION sloc = {};
  sloc.pResource = src;
  sloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  fx.cmd->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
  const auto to_back = erdlss::Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, cur_state);
  fx.cmd->ResourceBarrier(1, &to_back);
  Check(SUCCEEDED(fx.cmd->Close()), "RtLocal test rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h * 4u, 0.0f);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtLocal test map rb");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(out->data() + static_cast<size_t>(y) * w * 4u, mapped + static_cast<size_t>(y) * aligned_pitch,
                row_bytes);
  }
  rb->Unmap(0, nullptr);
}

uint32_t PackRgba8(float r, float g, float b, float a) {
  auto to_u8 = [](float v) -> uint32_t {
    const float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    return static_cast<uint32_t>(std::lround(c * 255.0f));
  };
  return to_u8(r) | (to_u8(g) << 8u) | (to_u8(b) << 16u) | (to_u8(a) << 24u);
}

// Analytical CPU mirror of SampleErLight + EvalErLightPbr at normal incidence
// (N = V = L = (0,1,0), wrap = 0, metallic = 0, enableTransmittance = false).
void CpuEvalErLightNormalIncidence(const float diff_col[3], const float spec_col[3], float dist, float inv_r2,
                                   float inv_a, float cone_fade, float roughness, float out_diff[3], float out_spec[3]) {
  constexpr float kPi = 3.14159265359f;
  const float d2 = dist * dist;
  const float fade = cone_fade * std::clamp(1.0f - d2 * inv_r2, 0.0f, 1.0f);
  const float d = dist * inv_a;
  const float atten = fade / (0.7f * d * d + 1.0f);
  for (int c = 0; c < 3; ++c) out_diff[c] = diff_col[c] * atten * 0.96f;

  const float a = roughness * roughness;
  const float broad_r = std::sqrt(a + (1.0f - a) / std::sqrt(3.5f * d * d + 5.0f));
  const float a_base = (std::max)(broad_r * broad_r, 0.002f);
  const float a2 = a_base * a_base;
  const float D = 1.0f / (kPi * a2);
  const float Vis = 0.25f;
  const float rx = -1.0f * broad_r + 1.0f;
  const float ry = -0.0275f * broad_r + 0.0425f;
  const float rz = -0.572f * broad_r + 1.04f;
  const float rw = 0.022f * broad_r - 0.04f;
  const float a004 = (std::min)(rx * rx, std::exp2(-9.28f)) * rx + ry;
  const float ab_x = -1.04f * a004 + rz;
  const float ab_y = 1.04f * a004 + rw;
  const float ess = std::clamp(ab_x + ab_y, 0.05f, 1.0f);
  const float f0 = 0.04f;
  const float ms = 1.0f + f0 * ((1.0f / ess) - 1.0f);
  const float ggx = f0 * ms * D * Vis;
  for (int c = 0; c < 3; ++c) out_spec[c] = spec_col[c] * (kPi * atten) * ggx;
}

struct TestErPointLight {
  float pos_and_inv_r2[4] = {};
  float diff_and_inv_a[4] = {};
  float spec_color[4] = {};
  float trans_param[4] = {};
  float extra[36] = {};
};
static_assert(sizeof(TestErPointLight) == 208, "TestErPointLight must match ER t61 stride");

struct TestErSpotLight {
  float pos_and_range[4] = {};
  float diff_and_inv_a[4] = {};
  float spec_color[4] = {};
  float trans_param[4] = {};
  float view_to_light[16] = {};
  float extra[16] = {};
};
static_assert(sizeof(TestErSpotLight) == 192, "TestErSpotLight must match ER t62 stride");

TestErPointLight MakeTestErPoint(float wx, float wy, float wz, float range, float r, float g, float b, float inv_a) {
  // Camera at (0, 4, 0) looking down -Y: cam_mat maps view (vx, vy, vz) -> world (vx, 4 - vz, vy).
  TestErPointLight pt = {};
  pt.pos_and_inv_r2[0] = wx;
  pt.pos_and_inv_r2[1] = wz;
  pt.pos_and_inv_r2[2] = 4.0f - wy;
  pt.pos_and_inv_r2[3] = 1.0f / (range * range);
  pt.diff_and_inv_a[0] = r;
  pt.diff_and_inv_a[1] = g;
  pt.diff_and_inv_a[2] = b;
  pt.diff_and_inv_a[3] = inv_a;
  pt.spec_color[0] = r;
  pt.spec_color[1] = g;
  pt.spec_color[2] = b;
  return pt;
}

}  // namespace

void RunRtLocalTests(RtTestFixture& fx) {
  std::printf("Running RtLocal (Native ER Local Light Shadows) GPU regression tests...\n");

  constexpr uint32_t kW = 32;
  constexpr uint32_t kH = 32;
  constexpr float kBaseDiff[4] = {0.25f, 0.30f, 0.35f, 1.0f};
  constexpr float kBaseSpec[4] = {0.15f, 0.20f, 0.25f, 1.0f};

  erdlss::RtLocal rt_local;
  Check(rt_local.Init(fx.dev5.Get()), "RtLocal::Init succeeds");
  erdlss::RtHitScene hit_scene;
  Check(hit_scene.Init(fx.dev5.Get()), "RtLocal test RtHitScene::Init succeeds");

  auto gbuf0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto depth_tex = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_COPY_DEST);
  auto gbuf1 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto gbuf2 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto rt0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT,
                         D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto rt1 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT,
                         D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);

  // Uniform floor at y=0, N=(0,1,0), metallic=0, smoothness=0.5 (roughness=0.5), baseColor=0.5, pixel (0,0) = sky.
  std::vector<uint32_t> g0_px(kW * kH, PackRgba8(0.5f, 1.0f, 0.5f, 1.0f));
  std::vector<float> depth_px(kW * kH, 0.5f);
  depth_px[0] = 0.0f;  // pixel (0,0) is sky
  std::vector<uint32_t> g1_px(kW * kH, PackRgba8(0.0f, 0.5f, 0.0f, 1.0f));
  std::vector<uint32_t> g2_px(kW * kH, PackRgba8(0.5f, 0.5f, 0.5f, 0.0f));

  UploadTex2D(fx, gbuf0.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g0_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, depth_tex.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, depth_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf1.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g1_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf2.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

  D3D12_DESCRIPTOR_HEAP_DESC rtv_hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  ComPtr<ID3D12DescriptorHeap> rtv_heap;
  Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&rtv_hd, IID_PPV_ARGS(&rtv_heap))), "RtLocal RTV heap");
  const uint32_t rtv_inc = fx.dev5->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv1 = {rtv0.ptr + rtv_inc};
  fx.dev5->CreateRenderTargetView(rt0.Get(), nullptr, rtv0);
  fx.dev5->CreateRenderTargetView(rt1.Get(), nullptr, rtv1);

  // Camera at (0, 4, 0) looking straight down (-Y) onto the y=0 floor:
  // At depth=0.5: posWorld = (ndc.x * 2 * xy_scale, 0, ndc.y * 2 * xy_scale), V = (0, 1, 0).
  auto MakeBaseInputs = [&](float xy_scale, float pre_exp, uint32_t rays) {
    erdlss::RtLocalInputs in;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth_tex.Get();
    in.gbuf1 = gbuf1.Get();
    in.gbuf2 = gbuf2.Get();
    in.diff_rtv = rtv0;
    in.spec_rtv = rtv1;
    in.rt0_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.rt1_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    in.active_width = kW;
    in.active_height = kH;
    in.inv_proj[0] = xy_scale;
    in.inv_proj[5] = xy_scale;
    in.inv_proj[11] = 2.0f;
    in.inv_proj[14] = 1.0f;
    in.cam_mat[0] = 1.0f;
    in.cam_mat[6] = -1.0f;
    in.cam_mat[7] = 4.0f;
    in.cam_mat[9] = 1.0f;
    in.cam_mat[15] = 1.0f;
    in.pre_exposure = pre_exp;
    in.shadow_rays_per_px = rays;
    in.hit_scene = &hit_scene;
    return in;
  };

  struct QuadBlas {
    ComPtr<ID3D12Resource> vb;
    ComPtr<ID3D12Resource> blas;
  };
  auto MakeQuadBlas = [&](float quad_y, float half_extent, bool opaque_geom) -> QuadBlas {
    QuadBlas out;
    const float h = half_extent;
    const float verts[18] = {
        -h, quad_y, -h,  h, quad_y, -h,  h, quad_y,  h,
        -h, quad_y, -h,  h, quad_y,  h, -h, quad_y,  h,
    };
    out.vb = fx.MakeBuffer(sizeof(verts), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mv = nullptr;
    Check(SUCCEEDED(out.vb->Map(0, nullptr, &mv)), "RtLocal quad map vb");
    std::memcpy(mv, verts, sizeof(verts));
    out.vb->Unmap(0, nullptr);

    D3D12_RAYTRACING_GEOMETRY_DESC g = {};
    g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    g.Flags = opaque_geom ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    g.Triangles.VertexBuffer = {out.vb->GetGPUVirtualAddress(), 12u};
    g.Triangles.VertexCount = 6u;
    g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi = {};
    bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    bi.NumDescs = 1;
    bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bi.pGeometryDescs = &g;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&bi, &pre);

    out.blas = fx.MakeBuffer(pre.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto scr = fx.MakeBuffer(pre.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtLocal BLAS reset");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
    bd.DestAccelerationStructureData = out.blas->GetGPUVirtualAddress();
    bd.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    bd.Inputs = bi;
    fx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
    const auto uav = erdlss::UavBarrier(out.blas.Get());
    fx.cmd->ResourceBarrier(1, &uav);
    Check(SUCCEEDED(fx.cmd->Close()), "RtLocal BLAS close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    erdlss::BlasGeomSrc src_geom = {};
    src_geom.vb_va = out.vb->GetGPUVirtualAddress();
    src_geom.vb_stride = 12u;
    src_geom.is_static = true;
    hit_scene.RegisterNativeBlas(out.blas->GetGPUVirtualAddress(), &src_geom, 1u);
    return out;
  };

  auto MakeInst = [](ID3D12Resource* blas, uint8_t mask, uint8_t flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE) {
    D3D12_RAYTRACING_INSTANCE_DESC id = {};
    id.Transform[0][0] = 1.0f;
    id.Transform[1][1] = 1.0f;
    id.Transform[2][2] = 1.0f;
    id.InstanceMask = mask;
    id.Flags = flags;
    id.AccelerationStructure = blas->GetGPUVirtualAddress();
    return id;
  };

  auto blas_far_dummy = MakeQuadBlas(100.0f, 1.0f, true);

  auto TraceLocalCase = [&](const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& td, ID3D12Resource* tlas,
                            const std::vector<erdlss::RtAlphaMeta>& alphas, uint64_t frame_num,
                            erdlss::RtLocalInputs in, std::vector<float>* out_diff, std::vector<float>* out_spec) {
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtLocal run reset");
    fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
    const auto uav = erdlss::UavBarrier(tlas);
    fx.cmd->ResourceBarrier(1, &uav);

    hit_scene.BakePendingMaterials(fx.cmd.Get(), frame_num);
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), frame_num), "RtLocal EmitGpuTableUpload");
    Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), alphas.data(), static_cast<uint32_t>(alphas.size()),
                                            frame_num),
          "RtLocal UploadAlphaMetasForTest");

    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);

    in.frame = frame_num;
    in.tlas_va = tlas->GetGPUVirtualAddress();
    in.tlas_frame = frame_num;
    Check(rt_local.Run(fx.cmd.Get(), in), "RtLocal::Run succeeds");

    Check(SUCCEEDED(fx.cmd->Close()), "RtLocal run close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    if (out_diff != nullptr)
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_diff);
    if (out_spec != nullptr)
      ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_spec);
  };

  auto RunCase = [&](const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& insts,
                     const std::vector<erdlss::RtAlphaMeta>& alphas, uint64_t frame_num,
                     erdlss::RtLocalInputs in, std::vector<float>* out_diff, std::vector<float>* out_spec) {
    auto inst_buf = fx.MakeBuffer(static_cast<UINT64>(insts.size()) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC),
                                  D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mi = nullptr;
    Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtLocal map inst");
    std::memcpy(mi, insts.data(), insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    inst_buf->Unmap(0, nullptr);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
    ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    ti.NumDescs = static_cast<UINT>(insts.size());
    ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);

    auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    Check(hit_scene.BuildFrameGeometryTable(frame_num, insts.data(), static_cast<uint32_t>(insts.size()), nullptr),
          "RtLocal BuildFrameGeometryTable");

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
    td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
    td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    td.Inputs = ti;
    TraceLocalCase(td, tlas.Get(), alphas, frame_num, in, out_diff, out_spec);
  };

  std::vector<float> diff, spec;
  const std::vector<D3D12_RAYTRACING_INSTANCE_DESC> empty_insts = {MakeInst(blas_far_dummy.blas.Get(), 0x02u)};
  const std::vector<erdlss::RtAlphaMeta> empty_alphas(1);
  const float kRough = 1.0f - 0.95f * std::sqrt(128.0f / 255.0f);

  auto RunHeroCase = [&](const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& insts,
                         const std::vector<erdlss::RtAlphaMeta>& alphas, uint64_t frame_num,
                         erdlss::RtLocalHeroInputs hin, std::vector<float>* out_diff, std::vector<float>* out_spec) {
    auto inst_buf = fx.MakeBuffer(static_cast<UINT64>(insts.size()) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC),
                                  D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mi = nullptr;
    Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtLocalHero map inst");
    std::memcpy(mi, insts.data(), insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    inst_buf->Unmap(0, nullptr);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
    ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    ti.NumDescs = static_cast<UINT>(insts.size());
    ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);

    auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    Check(hit_scene.BuildFrameGeometryTable(frame_num, insts.data(), static_cast<uint32_t>(insts.size()), nullptr),
          "RtLocalHero BuildFrameGeometryTable");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtLocalHero reset");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
    td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
    td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    td.Inputs = ti;
    fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
    const auto uav = erdlss::UavBarrier(tlas.Get());
    fx.cmd->ResourceBarrier(1, &uav);

    hit_scene.BakePendingMaterials(fx.cmd.Get(), frame_num);
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), frame_num), "RtLocalHero EmitGpuTableUpload");
    Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), alphas.data(), static_cast<uint32_t>(alphas.size()),
                                            frame_num),
          "RtLocalHero UploadAlphaMetasForTest");

    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);

    hin.frame = frame_num;
    hin.tlas_va = tlas->GetGPUVirtualAddress();
    hin.tlas_frame = frame_num;
    Check(rt_local.RunHero(fx.cmd.Get(), hin), "RtLocal::RunHero succeeds");
    Check(SUCCEEDED(fx.cmd->Close()), "RtLocalHero close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    if (out_diff != nullptr)
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_diff);
    if (out_spec != nullptr)
      ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_spec);
  };

  auto MakeUploadBuf = [&](const void* data, size_t bytes) {
    auto b = fx.MakeBuffer((std::max)(bytes, size_t{256}), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mp = nullptr;
    Check(SUCCEEDED(b->Map(0, nullptr, &mp)), "RtLocal map upload buf");
    std::memset(mp, 0, (std::max)(bytes, size_t{256}));
    if (data != nullptr && bytes > 0) std::memcpy(mp, data, bytes);
    b->Unmap(0, nullptr);
    return b;
  };

  // --- Test 0 (MANDATORY PARITY GATE): Native ER tiled point/spot + hero point/spot at 100% visibility ---
  {
    // Camera is at (0, 4, 0) looking straight down (-Y) with cam_mat = {1,0,0,0; 0,0,-1,4; 0,1,0,0; 0,0,0,1}:
    // World (0, 3, 0) -> view (0, 0, 1).
    TestErPointLight pt = {};
    pt.pos_and_inv_r2[0] = 0.0f;
    pt.pos_and_inv_r2[1] = 0.0f;
    pt.pos_and_inv_r2[2] = 1.0f;  // world (0, 3, 0), dist = 3.0 m above floor y = 0
    pt.pos_and_inv_r2[3] = 1.0f / (10.0f * 10.0f);
    pt.diff_and_inv_a[0] = 2.4f;
    pt.diff_and_inv_a[1] = 1.5f;
    pt.diff_and_inv_a[2] = 0.6f;
    pt.diff_and_inv_a[3] = 1.2f;  // invA
    pt.spec_color[0] = 2.4f;
    pt.spec_color[1] = 1.5f;
    pt.spec_color[2] = 0.6f;

    // Spot at world (0, 3, 0) pointing straight down (-Y = +Z_view):
    // viewToLight maps view (x, y, z) -> clip (x / 2.5, y / 2.5, z - 1.0, 1.0) so at floor (z=4) cone radius = 2.5 m.
    TestErSpotLight sp = {};
    sp.pos_and_range[0] = 0.0f;
    sp.pos_and_range[1] = 0.0f;
    sp.pos_and_range[2] = 1.0f;
    sp.pos_and_range[3] = 10.0f;  // range
    sp.diff_and_inv_a[0] = 1.0f;
    sp.diff_and_inv_a[1] = 2.0f;
    sp.diff_and_inv_a[2] = 0.5f;
    sp.diff_and_inv_a[3] = 0.8f;
    sp.spec_color[0] = 1.0f;
    sp.spec_color[1] = 2.0f;
    sp.spec_color[2] = 0.5f;
    sp.view_to_light[0] = 0.4f;
    sp.view_to_light[5] = 0.4f;
    sp.view_to_light[10] = 1.0f;
    sp.view_to_light[11] = -1.0f;
    sp.view_to_light[15] = 1.0f;

    const uint32_t indices_pt[2] = {0x80000000u | 0u, 0u};
    const uint32_t lookup_pt[3] = {0u, 1u, 1u};  // offset=0, nPoint=1, nSpot=0, active=1
    const uint32_t lookup_empty[3] = {0u, 0u, 0u};
    const uint32_t indices_sp[2] = {0x80000000u | 0u, 0u};
    const uint32_t lookup_sp[3] = {0u, (1u << 16u), (1u << 16u)};  // nPoint=0, nSpot=1

    auto buf_idx_pt = MakeUploadBuf(indices_pt, sizeof(indices_pt));
    auto buf_lk_pt = MakeUploadBuf(lookup_pt, sizeof(lookup_pt));
    auto buf_lk_empty = MakeUploadBuf(lookup_empty, sizeof(lookup_empty));
    auto buf_idx_sp = MakeUploadBuf(indices_sp, sizeof(indices_sp));
    auto buf_lk_sp = MakeUploadBuf(lookup_sp, sizeof(lookup_sp));
    auto buf_pts = MakeUploadBuf(&pt, sizeof(pt));
    auto buf_sps = MakeUploadBuf(&sp, sizeof(sp));

    // 0a: Native ER tiled point light (100% visibility parity gate, trace_shadows = false, preExposure = 2.0)
    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/2.0f, /*rays=*/1u);
    in.light_indices = buf_idx_pt.Get();
    in.light_lookup = buf_lk_pt.Get();
    in.er_points = buf_pts.Get();
    in.er_spots = buf_sps.Get();
    in.tile_size = 32;
    in.tiles_x = 1;
    in.tile_count = 1;
    in.trace_shadows = false;
    in.enable_transmittance = false;
    RunCase(empty_insts, empty_alphas, 90, in, &diff, &spec);

    float exp_d[3], exp_s[3];
    CpuEvalErLightNormalIncidence(pt.diff_and_inv_a, pt.spec_color, 3.0f, pt.pos_and_inv_r2[3], pt.diff_and_inv_a[3],
                                  1.0f, kRough, exp_d, exp_s);
    const size_t c_idx = (16 * kW + 16) * 4u;
    const float got_d = diff[c_idx] - kBaseDiff[0];
    const float got_s = spec[c_idx] - kBaseSpec[0];
    const float want_d = exp_d[0] * 2.0f;
    const float want_s = exp_s[0] * 2.0f;
    std::printf("  [RtLocal Test0a] Native ER Point 100%% parity: diff=%.5f (exp %.5f), spec=%.5f (exp %.5f)\n",
                got_d, want_d, got_s, want_s);
    Check(std::fabs(got_d - want_d) / (std::max)(want_d, 1e-4f) < 0.005f,
          "RtLocal Test0a native ER point diffuse matches exact vanilla ER attenuation within 0.5%");
    Check(std::fabs(got_s - want_s) / (std::max)(want_s, 1e-4f) < 0.005f,
          "RtLocal Test0a native ER point specular matches Turquin GGX + ErBroadenRoughness within 0.5%");
    Check(std::fabs(diff[0] - kBaseDiff[0]) < 1e-4f && std::fabs(spec[0] - kBaseSpec[0]) < 1e-4f,
          "RtLocal Test0a sky pixel untouched");

    // 0b: Empty tile zero-work early-out leaves RT[0]/RT[1] completely untouched
    in.light_lookup = buf_lk_empty.Get();
    RunCase(empty_insts, empty_alphas, 91, in, &diff, &spec);
    Check(std::fabs(diff[c_idx] - kBaseDiff[0]) < 1e-5f && std::fabs(spec[c_idx] - kBaseSpec[0]) < 1e-5f,
          "RtLocal Test0b empty tile early-out leaves RT[0]/RT[1] untouched");

    // 0c: Native ER tiled spot light cone (center inside cone vs right edge outside cone at xy_scale=2.5)
    auto in_sp = MakeBaseInputs(/*xy_scale=*/2.5f, /*pre_exp=*/1.0f, /*rays=*/1u);
    in_sp.light_indices = buf_idx_sp.Get();
    in_sp.light_lookup = buf_lk_sp.Get();
    in_sp.er_points = buf_pts.Get();
    in_sp.er_spots = buf_sps.Get();
    in_sp.tile_size = 32;
    in_sp.tiles_x = 1;
    in_sp.tile_count = 1;
    in_sp.trace_shadows = false;
    in_sp.enable_transmittance = false;
    RunCase(empty_insts, empty_alphas, 92, in_sp, &diff, &spec);
    const float sp_center = diff[c_idx + 1] - kBaseDiff[1];
    const float sp_outside = diff[(16 * kW + 31) * 4u + 1] - kBaseDiff[1];
    float exp_sd[3], exp_ss[3];
    CpuEvalErLightNormalIncidence(sp.diff_and_inv_a, sp.spec_color, 3.0f, 1.0f / 100.0f, sp.diff_and_inv_a[3],
                                  1.0f, kRough, exp_sd, exp_ss);
    std::printf("  [RtLocal Test0c] Native ER Spot 100%% parity: centerG=%.4f (exp %.4f), outsideG=%.4f (0.0)\n",
                sp_center, exp_sd[1], sp_outside);
    Check(std::fabs(sp_center - exp_sd[1]) < 0.02f && std::fabs(sp_outside) < 1e-4f,
          "RtLocal Test0c native ER spot matches vanilla cone + attenuation inside and zeroes outside");

    // 0d: Native ER Hero Point + Hero Spot parity (RtLocal::RunHero, trace_shadows = false) & Wall DXR shadow
    erdlss::RtLocalHeroInputs hin = {};
    hin.gbuf0 = gbuf0.Get();
    hin.depth = depth_tex.Get();
    hin.gbuf1 = gbuf1.Get();
    hin.gbuf2 = gbuf2.Get();
    hin.pos_world[0] = 0.0f;
    hin.pos_world[1] = 3.0f;
    hin.pos_world[2] = 0.0f;
    hin.inv_r2 = pt.pos_and_inv_r2[3];
    std::memcpy(hin.diff_color, pt.diff_and_inv_a, sizeof(hin.diff_color));
    hin.inv_a = pt.diff_and_inv_a[3];
    std::memcpy(hin.spec_color, pt.spec_color, sizeof(hin.spec_color));
    hin.diff_rtv = rtv0;
    hin.spec_rtv = rtv1;
    hin.rt0_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    hin.rt1_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    hin.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    hin.active_width = kW;
    hin.active_height = kH;
    hin.inv_proj[0] = 0.001f;
    hin.inv_proj[5] = 0.001f;
    hin.inv_proj[11] = 2.0f;
    hin.inv_proj[14] = 1.0f;
    hin.cam_mat[0] = 1.0f;
    hin.cam_mat[6] = -1.0f;
    hin.cam_mat[7] = 4.0f;
    hin.cam_mat[9] = 1.0f;
    hin.cam_mat[15] = 1.0f;
    hin.pre_exposure = 2.0f;
    hin.trace_shadows = false;
    hin.enable_transmittance = false;
    hin.hit_scene = &hit_scene;
    RunHeroCase(empty_insts, empty_alphas, 93, hin, &diff, &spec);
    const float hero_d = diff[c_idx] - kBaseDiff[0];
    const float hero_s = spec[c_idx] - kBaseSpec[0];
    std::printf("  [RtLocal Test0d] Native ER Hero Point 100%% parity: diff=%.5f (exp %.5f), spec=%.5f (exp %.5f)\n",
                hero_d, want_d, hero_s, want_s);
    Check(std::fabs(hero_d - want_d) / (std::max)(want_d, 1e-4f) < 0.005f,
          "RtLocal Test0d native ER hero point diffuse matches exact vanilla ER parity within 0.5%");
    Check(std::fabs(hero_s - want_s) / (std::max)(want_s, 1e-4f) < 0.005f,
          "RtLocal Test0d native ER hero point specular matches Turquin GGX parity within 0.5%");

    // 0e: Native ER tiled point + hero point DXR 1.1 shadows (wall 0x01 AO-only blocks; 8 cm sconce cage clears)
    auto blas_er_wall = MakeQuadBlas(1.5f, 2.0f, true);
    auto blas_er_cage = MakeQuadBlas(2.92f, 2.0f, true);  // 8 cm below torch at y = 3.0 m
    in.light_lookup = buf_lk_pt.Get();
    in.trace_shadows = true;
    RunCase({MakeInst(blas_er_wall.blas.Get(), 0x01u)}, empty_alphas, 94, in, &diff, &spec);
    const float er_wall_d = diff[c_idx] - kBaseDiff[0];
    RunCase({MakeInst(blas_er_cage.blas.Get(), 0x02u)}, empty_alphas, 95, in, &diff, &spec);
    const float er_cage_d = diff[c_idx] - kBaseDiff[0];
    hin.trace_shadows = true;
    RunHeroCase({MakeInst(blas_er_wall.blas.Get(), 0x02u)}, empty_alphas, 96, hin, &diff, &spec);
    const float hero_wall_d = diff[c_idx] - kBaseDiff[0];
    std::printf("  [RtLocal Test0e] Native ER shadows: tiledWall01=%.4f (0.0), tiledCage8cm=%.4f (>%.2f), heroWall=%.4f (0.0)\n",
                er_wall_d, er_cage_d, want_d * 0.9f, hero_wall_d);
    Check(std::fabs(er_wall_d) < 1e-4f, "RtLocal Test0e indoor AO-only prop (mask 0x01) shadows native ER tiled torch");
    Check(er_cage_d > want_d * 0.9f, "RtLocal Test0e 8 cm iron sconce cage clears native ER tiled torch cleanly");
    Check(std::fabs(hero_wall_d) < 1e-4f, "RtLocal Test0e wall blocks native ER hero point light shadow ray");

    // 0f: Native ER Hero Point transmittance energy conservation: front specular scales by (1 - tau)!
    auto gbuf1_wrap = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
    // metallic=0, smoothness=0.5, wrapRaw=0.10 (wrap=1.0 -> tau=0.50)
    std::vector<uint32_t> wrap_px(kW * kH, PackRgba8(0.0f, 0.5f, 0.10f, 1.0f));
    UploadTex2D(fx, gbuf1_wrap.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, wrap_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    hin.gbuf1 = gbuf1_wrap.Get();
    hin.trace_shadows = false;
    hin.enable_transmittance = false;
    RunHeroCase(empty_insts, empty_alphas, 97, hin, &diff, &spec);
    const float spec_no_trans = spec[c_idx] - kBaseSpec[0];
    hin.enable_transmittance = true;
    RunHeroCase(empty_insts, empty_alphas, 98, hin, &diff, &spec);
    const float spec_with_trans = spec[c_idx] - kBaseSpec[0];
    const float spec_ratio = spec_with_trans / (std::max)(spec_no_trans, 1e-5f);
    std::printf("  [RtLocal Test0f] Native ER wrap=1.0 (tau=0.50) front spec ratio: %.3f (expected ~0.50)\n", spec_ratio);
    Check(std::fabs(spec_ratio - 0.50f) < 0.03f,
          "RtLocal Test0f front-lit foliage specular scales by (1 - tau) when transmittance is enabled");

    // 0g: Frostbite sphere-form-factor terminator roll-off on close-range (0.8 m) handheld torch:
    //     At grazing angle (NoL = 0.0), ER's old +area2 hack kept brightness at ~40% peak and stamped flat
    //     polygon facets onto curved character shoulders; Frostbite rolls off smoothly below 5% of peak!
    auto gbuf0_graz = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
    // Surface normal faces +X (1, 0, 0) while torch is straight above at (0, 0.8, 0) -> NoL = 0.0 exactly.
    std::vector<uint32_t> graz_px(kW * kH, PackRgba8(1.0f, 0.5f, 0.5f, 1.0f));
    UploadTex2D(fx, gbuf0_graz.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, graz_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    hin.gbuf1 = gbuf1.Get();
    hin.pos_world[0] = 0.0f;
    hin.pos_world[1] = 0.8f;
    hin.pos_world[2] = 0.0f;
    hin.inv_a = 1.0f;
    hin.pre_exposure = 1.0f;
    hin.trace_shadows = false;
    hin.enable_transmittance = false;
    hin.gbuf0 = gbuf0.Get();  // NoL = 1.0 peak reference
    RunHeroCase(empty_insts, empty_alphas, 99, hin, &diff, nullptr);
    const float peak_08m = diff[c_idx] - kBaseDiff[0];
    hin.gbuf0 = gbuf0_graz.Get();  // NoL = 0.0 terminator grazing
    RunHeroCase(empty_insts, empty_alphas, 99, hin, &diff, nullptr);
    const float graz_08m = diff[c_idx] - kBaseDiff[0];
    const float term_ratio = graz_08m / (std::max)(peak_08m, 1e-5f);
    std::printf("  [RtLocal Test0g] Frostbite terminator @0.8m: NoL=0/NoL=1 ratio=%.4f (expect 0.005..0.05, NOT ER ~0.40)\n",
                term_ratio);
    Check(term_ratio > 0.005f && term_ratio < 0.05f,
          "RtLocal Test0g Frostbite sphere form factor smoothly darkens grazing terminators (zero low-poly facets)");
  }

  // Helper building single-tile ER point-light buffers for tests 2..11.
  struct ErTileSet {
    ComPtr<ID3D12Resource> indices;
    ComPtr<ID3D12Resource> lookup;
    ComPtr<ID3D12Resource> points;
    ComPtr<ID3D12Resource> spots;
    void Bind(erdlss::RtLocalInputs& in) const {
      in.light_indices = indices.Get();
      in.light_lookup = lookup.Get();
      in.er_points = points.Get();
      in.er_spots = spots.Get();
      in.tile_size = 32;
      in.tiles_x = 1;
      in.tile_count = 1;
    }
  };
  auto MakeErPointTile = [&](const std::vector<TestErPointLight>& pts) {
    ErTileSet ts;
    std::vector<uint32_t> idxs(pts.size());
    for (uint32_t i = 0; i < pts.size(); ++i) idxs[i] = 0x80000000u | i;
    const uint32_t n = static_cast<uint32_t>(pts.size());
    const uint32_t lk[3] = {0u, n, n};
    const TestErSpotLight dummy_sp = {};
    ts.indices = MakeUploadBuf(idxs.data(), idxs.size() * sizeof(uint32_t));
    ts.lookup = MakeUploadBuf(lk, sizeof(lk));
    ts.points = MakeUploadBuf(pts.data(), pts.size() * sizeof(TestErPointLight));
    ts.spots = MakeUploadBuf(&dummy_sp, sizeof(dummy_sp));
    return ts;
  };

  // --- Test 2: Wall occluder casts RT shadow (0x02 sun-caster & 0x01 indoor AO-only) + TryGetDebugOutput ---
  {
    auto blas_wall = MakeQuadBlas(1.5f, 2.0f, true);
    auto ts = MakeErPointTile({MakeTestErPoint(0.0f, 3.0f, 0.0f, 10.0f, 2.4f, 2.4f, 2.4f, 1.0f)});

    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    ts.Bind(in);
    in.debug_mode = 2;
    RunCase({MakeInst(blas_wall.blas.Get(), 0x02u)}, empty_alphas, 101, in, &diff, &spec);

    const size_t c_idx = (16 * kW + 16) * 4u;
    const float wall_d = diff[c_idx] - kBaseDiff[0];
    const float wall_s = spec[c_idx] - kBaseSpec[0];

    RunCase({MakeInst(blas_wall.blas.Get(), 0x01u)}, empty_alphas, 102, in, &diff, nullptr);
    const float ao_only_d = diff[c_idx] - kBaseDiff[0];

    std::printf("  [RtLocal Test2] Wall occluder: mask02=%.4f spec=%.4f, mask01=%.4f (expected 0.0)\n",
                wall_d, wall_s, ao_only_d);
    Check(std::fabs(wall_d) < 1e-4f && std::fabs(wall_s) < 1e-4f, "RtLocal Test2 wall blocks ER local light");
    Check(std::fabs(ao_only_d) < 1e-4f, "RtLocal Test2 indoor AO-only prop (mask 0x01) casts local shadow");

    ID3D12Resource* dbg_res = nullptr;
    DXGI_FORMAT dbg_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t dbg_w = 0, dbg_h = 0;
    Check(rt_local.TryGetDebugOutput(102, &dbg_res, &dbg_fmt, &dbg_w, &dbg_h) && dbg_res != nullptr &&
              dbg_w == kW && dbg_h == kH,
          "RtLocal Test2 TryGetDebugOutput returns valid fullscreen debug texture");
  }

  // --- Test 3: Lamp-fixture clearance (8 cm lantern cage passes; 60 cm external wall blocks) ---
  {
    auto blas_cage = MakeQuadBlas(2.92f, 2.0f, true);      // 8 cm below light at y=3.0 m
    auto blas_far_wall = MakeQuadBlas(2.40f, 2.0f, true);  // 60 cm below light at y=3.0 m
    auto ts = MakeErPointTile({MakeTestErPoint(0.0f, 3.0f, 0.0f, 10.0f, 2.4f, 2.4f, 2.4f, 1.0f)});

    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    ts.Bind(in);
    RunCase({MakeInst(blas_cage.blas.Get(), 0x02u)}, empty_alphas, 103, in, &diff, nullptr);
    const float dd_cage = diff[(16 * kW + 16) * 4u] - kBaseDiff[0];

    RunCase({MakeInst(blas_far_wall.blas.Get(), 0x02u)}, empty_alphas, 104, in, &diff, nullptr);
    const float dd_wall = diff[(16 * kW + 16) * 4u] - kBaseDiff[0];

    std::printf("  [RtLocal Test3] Lamp-fixture clearance: 8cm cage diff=%.4f (>0.2), 60cm wall diff=%.4f (0.0)\n",
                dd_cage, dd_wall);
    Check(dd_cage > 0.20f, "RtLocal Test3 8cm lamp cage cleared cleanly by end-cap margin");
    Check(std::fabs(dd_wall) < 1e-4f, "RtLocal Test3 60cm external blocker still shadows cleanly");
  }

  // --- Test 5: alpha-cutout grate/foliage between local light and surface ---
  {
    auto blas_cut = MakeQuadBlas(1.5f, 2.0f, /*opaque_geom=*/false);
    auto uv_buf = fx.MakeBuffer(256u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint32_t uvs[6];
    for (int i = 0; i < 6; ++i) uvs[i] = 1024u | (1024u << 16u);
    void* mu = nullptr;
    Check(SUCCEEDED(uv_buf->Map(0, nullptr, &mu)), "RtLocal Test5 map uv");
    std::memcpy(mu, uvs, sizeof(uvs));
    uv_buf->Unmap(0, nullptr);
    hit_scene.OnBufferCreated(uv_buf.Get(), uv_buf->GetGPUVirtualAddress(), 256u);
    uint64_t uv_off = 0, uv_sz = 0;
    const uint32_t uv_srv = hit_scene.RegisterRawBufForTest(uv_buf->GetGPUVirtualAddress(), &uv_off, &uv_sz);
    Check(uv_srv != 0xFFFFFFFFu, "RtLocal Test5 register UV buf");

    auto alpha_tex = CreateTex2D(fx.dev5.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> clear_tex(16, PackRgba8(1.0f, 1.0f, 1.0f, 0.0f));
    UploadTex2D(fx, alpha_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, clear_tex.data(), 16u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    const uint32_t tex_srv = hit_scene.RegisterAlphaTexForTest(alpha_tex.Get());
    Check(tex_srv < erdlss::RtHitScene::kMaxBindlessAlphaTexs, "RtLocal Test5 register alpha tex");

    erdlss::RtAlphaMeta am = {};
    am.packed0 = 2u | ((tex_srv & 0xFFFu) << 2u) | ((uv_srv & 0x3FFFu) << 14u);
    am.packed1 = 0x3FFFu | (4u << 14u);
    am.uv_offset = static_cast<uint32_t>(uv_off);
    am.uv_max_vert = 5u;
    am.alpha_ref = 0.5f;

    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts = {
        MakeInst(blas_cut.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE)};
    std::vector<erdlss::RtAlphaMeta> alphas = {am};

    auto ts = MakeErPointTile({MakeTestErPoint(0.0f, 3.0f, 0.0f, 10.0f, 2.4f, 2.4f, 2.4f, 1.0f)});
    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    ts.Bind(in);
    RunCase(insts, alphas, 107, in, &diff, nullptr);
    const float dd_trans = diff[(16 * kW + 16) * 4u] - kBaseDiff[0];

    std::vector<uint32_t> solid_tex(16, PackRgba8(1.0f, 1.0f, 1.0f, 1.0f));
    UploadTex2D(fx, alpha_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, solid_tex.data(), 16u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    // Same mesh, separate placement using HitGroup_Ignore. Its material must not replace the first panel's.
    auto ignored = insts[0];
    ignored.Transform[0][3] = 10.0f;
    ignored.InstanceContributionToHitGroupIndex = 1u;
    insts.push_back(ignored);
    alphas.emplace_back().packed0 = 3u;
    erdlss::RtTlasAdd tlas_add;
    erdlss::RtPropBlas props;
    tlas_add.OnNativeBlasBuilt(insts[0].AccelerationStructure, true);
    const float cam[3] = {0.0f, 4.0f, 0.0f};
    erdlss::PreparedTlasBuild visible;
    tlas_add.PrepareFromInstances(fx.dev5.Get(), insts.data(), 2, 108, cam, true, &visible, &props, &hit_scene);
    RunCase(insts, alphas, 108, in, &diff, nullptr);
    const float dd_solid = diff[(16 * kW + 16) * 4u] - kBaseDiff[0];

    std::printf("  [RtLocal Test5] alpha grate: transparent=%.4f (>0.2), opaque=%.4f (0.0)\n",
                dd_trans, dd_solid);
    Check(dd_trans > 0.20f, "RtLocal Test5 transparent alpha cutout passes local light");
    Check(std::fabs(dd_solid) < 1e-4f, "RtLocal Test5 opaque alpha cutout shadows local light");

    const float away[3] = {0.0f, 1.0f, 0.0f};
    props.UpdateCameraForward(away);
    auto TraceCulledPanel = [&](uint64_t frame) {
      erdlss::PreparedTlasBuild prep;
      const bool built = tlas_add.PrepareFromInstances(fx.dev5.Get(), empty_insts.data(), 1, frame, cam, true,
                                                       &prep, &props, &hit_scene);
      Check(built && prep.has_tlas_change && prep.total_count == 2 && tlas_add.last_sticky_count.load() == 1,
            "RtLocal Test5 keeps only the shadow-casting placement of the culled mesh");
      if (!built || !prep.tlas_res) return -1.0f;
      TraceLocalCase(prep.tlas_desc, prep.tlas_res, empty_alphas, frame, in, &diff, nullptr);
      return diff[(16 * kW + 16) * 4u] - kBaseDiff[0];
    };
    const float culled_solid = TraceCulledPanel(109);
    auto unrelated = CreateTex2D(fx.dev5.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Check(hit_scene.RegisterAlphaTexForTest(unrelated.Get()) < erdlss::RtHitScene::kMaxBindlessAlphaTexs,
          "RtLocal Test5 register unrelated texture");
    hit_scene.OnResourceDestroyed(unrelated.Get(), 0, 0);
    UploadTex2D(fx, alpha_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, clear_tex.data(), 16u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    const float culled_clear = TraceCulledPanel(119);
    std::printf("  [RtLocal Test5] Off-screen panel: opaque=%.4f, transparent=%.4f\n", culled_solid, culled_clear);
    Check(std::fabs(culled_solid - dd_solid) < 1e-4f, "RtLocal Test5 rotating away preserves panel shadow");
    Check(culled_clear > 0.20f, "RtLocal Test5 retained panel still samples its own alpha texture");

    hit_scene.OnResourceDestroyed(alpha_tex.Get(), 0, 0);
    erdlss::PreparedTlasBuild unloaded;
    tlas_add.PrepareFromInstances(fx.dev5.Get(), empty_insts.data(), 1, 120, cam, true, &unloaded, &props, &hit_scene);
    Check(tlas_add.last_sticky_count.load() == 0, "RtLocal Test5 unloaded panel texture cannot be reused");
    props.Shutdown();
    tlas_add.Shutdown();
  }

  // --- Test 6: Unified RIS convergence across 16 native ER tiled point lights (1 ray/px and 2 rays/px) ---
  {
    std::vector<TestErPointLight> pts;
    pts.reserve(16);
    for (uint32_t i = 0; i < 16; ++i) {
      const float ang = static_cast<float>(i) * (2.0f * std::numbers::pi_v<float> / 16.0f);
      const float c = 0.6f + 0.25f * static_cast<float>(i % 4u);
      pts.push_back(MakeTestErPoint(1.5f * std::cos(ang), 2.5f + 0.25f * static_cast<float>(i % 3u),
                                    1.5f * std::sin(ang), 12.0f, c, c, c, 1.0f));
    }
    auto ts = MakeErPointTile(pts);

    // Exact unshadowed reference (trace_shadows = false sums all 16 lights deterministically).
    auto in_ref = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    ts.Bind(in_ref);
    in_ref.trace_shadows = false;
    RunCase(empty_insts, empty_alphas, 120, in_ref, &diff, &spec);
    const double ref_diff_r = static_cast<double>(diff[(16 * kW + 16) * 4u] - kBaseDiff[0]);
    const double ref_spec_r = static_cast<double>(spec[(16 * kW + 16) * 4u] - kBaseSpec[0]);

    for (uint32_t rays = 1u; rays <= 2u; ++rays) {
      double sum_d = 0.0, sum_s = 0.0;
      uint32_t n_px = 0;
      for (uint32_t f = 0u; f < 4u; ++f) {
        const uint64_t frame_id = 140ull + static_cast<uint64_t>(rays) * 10ull + f;
        auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, rays);
        ts.Bind(in);
        RunCase(empty_insts, empty_alphas, frame_id, in, &diff, &spec);

        for (uint32_t y = 1; y < kH; ++y) {
          for (uint32_t x = 0; x < kW; ++x) {
            const size_t o = (static_cast<size_t>(y) * kW + x) * 4u;
            sum_d += static_cast<double>(diff[o] - kBaseDiff[0]);
            sum_s += static_cast<double>(spec[o] - kBaseSpec[0]);
            ++n_px;
          }
        }
      }
      const double mean_d = sum_d / n_px;
      const double mean_s = sum_s / n_px;
      const double err_d = std::fabs(mean_d - ref_diff_r) / (std::max)(ref_diff_r, 1e-4);
      const double err_s = std::fabs(mean_s - ref_spec_r) / (std::max)(ref_spec_r, 1e-4);
      std::printf("  [RtLocal Test6] Unified RIS (%u ray/px, 16 ER tiled): diff=%.4f (ref %.4f, err %.2f%%), "
                  "spec=%.4f (ref %.4f, err %.2f%%)\n",
                  rays, mean_d, ref_diff_r, err_d * 100.0, mean_s, ref_spec_r, err_s * 100.0);
      Check(err_d < 0.04, "RtLocal Test6 unified RIS diffuse converges unbiased to 16-light ER reference");
      Check(err_s < 0.06, "RtLocal Test6 unified RIS specular converges unbiased to 16-light ER reference");
    }
  }

  // --- Test 7: PBRT §9.1 geomN normal-map bevel behind geometric wall (zero light leak!) ---
  {
    auto gbuf0_tilt = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
    // Floor geomN = (0, 1, 0); normal-map bevel tilted toward +X: surf.N = (0.85, 0.5268, 0).
    // Place ER point light BELOW the floor at (3, -4, 0) -> geomNoL = -0.8 (blocked!), surf NoL = +0.0886 > 0!
    std::vector<uint32_t> tilt_px(kW * kH, PackRgba8(0.5f + 0.5f * 0.85f, 0.5f + 0.5f * 0.5268f, 0.5f, 1.0f));
    UploadTex2D(fx, gbuf0_tilt.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, tilt_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto ts = MakeErPointTile({MakeTestErPoint(3.0f, -4.0f, 0.0f, 20.0f, 8.0f, 8.0f, 8.0f, 1.0f)});
    auto in = MakeBaseInputs(/*xy_scale=*/0.032f, /*pre_exp=*/1.0f, /*rays=*/1u);
    in.gbuf0 = gbuf0_tilt.Get();
    ts.Bind(in);
    RunCase(empty_insts, empty_alphas, 150, in, &diff, &spec);

    const size_t c_idx = (16 * kW + 16) * 4u;
    const float dd = diff[c_idx] - kBaseDiff[0];
    const float ds = spec[c_idx] - kBaseSpec[0];
    std::printf("  [RtLocal Test7] Normal-map bevel behind geometric wall: diff=%.4f spec=%.4f (expected 0.0)\n",
                dd, ds);
    Check(std::fabs(dd) < 1e-4f && std::fabs(ds) < 1e-4f,
          "RtLocal Test7 geometric normal blocks normal-map light leaks from lights behind wall");

    // Same bevel, but the captured small crystal material permits light from either side.
    // The light faces the shading normal and lies behind the actual triangle.
    auto crystal = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> crystal_px(kW * kH, PackRgba8(0.0f, 178.0f / 255.0f, 0.8f, 1.0f));
    UploadTex2D(fx, crystal.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, crystal_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    in.gbuf1 = crystal.Get();
    auto facet = MakeQuadBlas(0.0f, 1.0f, true);
    auto wall = MakeQuadBlas(-0.25f, 1.0f, true);
    const auto receiver = MakeInst(facet.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE);
    const auto blocker = MakeInst(wall.blas.Get(), 0x01u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE);
    RunCase(empty_insts, empty_alphas, 150, in, &diff, nullptr);
    const float clear = diff[c_idx] - kBaseDiff[0];
    RunCase({receiver}, empty_alphas, 150, in, &diff, nullptr);
    const float self = diff[c_idx] - kBaseDiff[0];
    RunCase({receiver, blocker}, empty_alphas, 150, in, &diff, nullptr);
    const float blocked = diff[c_idx] - kBaseDiff[0];
    std::printf("  [RtLocal Test7b] Wrapped crystal bevel: clear=%.5f self=%.5f wall=%.5f\n", clear, self, blocked);
    Check(clear > 0.01f && std::fabs(self - clear) < 1e-4f && std::fabs(blocked) < 1e-4f,
          "RtLocal Test7b a wrapped facet must clear itself but still see a separate blocker");

    // At grazing incidence the emitter disk straddles the facet. A single side chosen from
    // the light center would still cast a speckled self-shadow for part of the disk.
    auto grazing = MakeErPointTile({MakeTestErPoint(2.0f, 0.0f, 0.0f, 10.0f, 2.0f, 2.0f, 2.0f, 0.4f)});
    grazing.Bind(in);
    std::vector<float> reference;
    RunCase(empty_insts, empty_alphas, 150, in, &reference, nullptr);
    RunCase({receiver}, empty_alphas, 150, in, &diff, nullptr);
    float max_error = 0.0f;
    for (uint32_t y = 2; y < kH; ++y) {
      for (uint32_t x = 0; x < kW; ++x) {
        const size_t idx = (static_cast<size_t>(y) * kW + x) * 4u;
        max_error = (std::max)(max_error, std::fabs(diff[idx] - reference[idx]));
      }
    }
    Check(reference[c_idx] > kBaseDiff[0] + 0.01f && max_error < 1e-4f,
          "RtLocal Test7c both halves of a grazing emitter disk must clear a wrapped facet");
  }

  // --- Test 8: Grazing double-sided cloth (TRIANGLE_CULL_DISABLE) with Frostbite sphere horizon ---
  {
    auto gbuf0_cloth = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
    // surf.N = (-0.17, 0.9854, 0.0) -> against L=(0.9888, 0.1494, 0) at (2.0, 0.30, 0):
    // geomNoL = +0.1494, surf NoL = -0.0209 (inside ErLocalEmitterRadius(0.4) = 0.12 m horizon sinSigma = 0.059).
    std::vector<uint32_t> cloth_px(kW * kH, PackRgba8(0.5f - 0.5f * 0.17f, 0.5f + 0.5f * 0.9854f, 0.5f, 1.0f));
    UploadTex2D(fx, gbuf0_cloth.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, cloth_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto blas_cloth = MakeQuadBlas(0.0f, 5.0f, true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> cloth_insts = {
        MakeInst(blas_cloth.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE)};

    auto ts = MakeErPointTile({MakeTestErPoint(2.0f, 0.30f, 0.0f, 10.0f, 2.0f, 2.0f, 2.0f, 0.4f)});
    auto in = MakeBaseInputs(/*xy_scale=*/0.032f, /*pre_exp=*/1.0f, /*rays=*/1u);
    in.gbuf0 = gbuf0_cloth.Get();
    ts.Bind(in);
    RunCase(cloth_insts, empty_alphas, 151, in, &diff, nullptr);

    uint32_t shadowed_px = 0;
    float min_dd = 1e9f;
    float max_dd = 0.0f;
    for (uint32_t y = 1; y < kH; ++y) {
      for (uint32_t x = 0; x < kW; ++x) {
        const float dd = diff[(static_cast<size_t>(y) * kW + x) * 4u] - kBaseDiff[0];
        if (dd < min_dd) min_dd = dd;
        if (dd > max_dd) max_dd = dd;
        if (dd < 0.001f) ++shadowed_px;
      }
    }
    std::printf("  [RtLocal Test8] Grazing double-sided cloth (NoL=-0.02): min=%.4f max=%.4f, shadowed=%u/992\n",
                min_dd, max_dd, shadowed_px);
    Check(shadowed_px == 0u && min_dd > 0.002f && max_dd < 0.25f,
          "RtLocal Test8 grazing cloth has smooth physical terminator without self-intersection");
  }

  // --- Test 10: Physically based local-light transmittance (thin leaf vs 2.5 cm skin vs 25 cm thick solid) ---
  {
    auto gbuf0_back = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> back_px(kW * kH, PackRgba8(0.5f, 0.0f, 0.5f, 1.0f));
    UploadTex2D(fx, gbuf0_back.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, back_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto gbuf1_sss = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> sss_px(kW * kH, PackRgba8(0.0f, 0.4f, 0.05f, 1.0f));
    UploadTex2D(fx, gbuf1_sss.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, sss_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto gbuf2_skin = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> skin_px(kW * kH, PackRgba8(0.70f, 0.48f, 0.38f, 0.0f));
    UploadTex2D(fx, gbuf2_skin.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, skin_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto ts = MakeErPointTile({MakeTestErPoint(0.0f, 1.0f, 0.0f, 10.0f, 2.0f, 2.0f, 2.0f, 1.0f)});
    const size_t c_idx = (16 * kW + 16) * 4u;

    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    in.gbuf0 = gbuf0_back.Get();
    in.gbuf1 = gbuf1_sss.Get();
    in.gbuf2 = gbuf2_skin.Get();
    ts.Bind(in);
    RunCase(empty_insts, empty_alphas, 153, in, &diff, nullptr);
    const float thin_r = diff[c_idx + 0] - kBaseDiff[0];

    auto blas_ear = MakeQuadBlas(0.025f, 4.0f, /*opaque_geom=*/true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> ear_insts = {
        MakeInst(blas_ear.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE)};
    RunCase(ear_insts, empty_alphas, 154, in, &diff, nullptr);
    const float ear_r = diff[c_idx + 0] - kBaseDiff[0];
    const float ear_g = diff[c_idx + 1] - kBaseDiff[1];
    const float ear_b = diff[c_idx + 2] - kBaseDiff[2];

    auto blas_thick = MakeQuadBlas(0.25f, 4.0f, /*opaque_geom=*/true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> thick_insts = {
        MakeInst(blas_thick.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE)};
    RunCase(thick_insts, empty_alphas, 155, in, &diff, nullptr);
    const float thick_r = diff[c_idx + 0] - kBaseDiff[0];

    std::printf(
        "  [RtLocal Test10] Transmittance: thinR=%.4f, skin2.5cm=(%.4f,%.4f,%.4f), thick25cm=%.4f (exp 0.0)\n",
        thin_r, ear_r, ear_g, ear_b, thick_r);
    Check(thin_r > 0.05f, "RtLocal Test10a backlit thin sheet glows under local light");
    Check(ear_r > 0.01f && ear_r < thin_r * 0.6f && ear_r > ear_g * 2.5f && ear_g > ear_b * 1.5f,
          "RtLocal Test10b thin 2.5 cm skin shows spectral Beer-Lambert red-dominant local transmittance");
    Check(std::fabs(thick_r) < 1e-4f, "RtLocal Test10c thick 25 cm solid blocks backlit transmittance");
  }

  // --- Test 11: Smooth engraved metal armor (broadened GGX area energy + Tokuyoshi-Kaplanyan specular AA) ---
  {
    auto gbuf0_fluted = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> fluted_px(kW * kH);
    for (uint32_t y = 0; y < kH; ++y) {
      for (uint32_t x = 0; x < kW; ++x) {
        const float sx = ((x & 1u) != 0u) ? 0.24f : -0.24f;
        const float sy = std::sqrt(1.0f - sx * sx);
        fluted_px[y * kW + x] = PackRgba8(0.5f + 0.5f * sx, 0.5f + 0.5f * sy, 0.5f, 1.0f);
      }
    }
    UploadTex2D(fx, gbuf0_fluted.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, fluted_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto gbuf1_metal = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> metal_px(kW * kH, PackRgba8(1.0f, 0.85f, 0.0f, 1.0f));
    UploadTex2D(fx, gbuf1_metal.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, metal_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto ts = MakeErPointTile({MakeTestErPoint(0.0f, 0.50f, 0.0f, 8.0f, 0.60f, 0.60f, 0.60f, 1.0f)});
    auto in = MakeBaseInputs(/*xy_scale=*/0.001f, /*pre_exp=*/1.0f, /*rays=*/1u);
    in.gbuf0 = gbuf0_fluted.Get();
    in.gbuf1 = gbuf1_metal.Get();
    ts.Bind(in);
    RunCase(empty_insts, empty_alphas, 156, in, nullptr, &spec);

    double sum_s = 0.0;
    float min_s = 1e9f, max_s = 0.0f;
    for (uint32_t y = 8; y < 24; ++y) {
      for (uint32_t x = 8; x < 24; ++x) {
        const float sr = spec[(y * kW + x) * 4u] - kBaseSpec[0];
        sum_s += sr;
        min_s = (std::min)(min_s, sr);
        max_s = (std::max)(max_s, sr);
      }
    }
    const double mean_s = sum_s / 256.0;
    std::printf("  [RtLocal Test11] Engraved steel armor @0.5m: mean=%.4f min=%.4f max=%.4f\n",
                mean_s, min_s, max_s);
    Check(mean_s > 0.05 && min_s > 0.04f && max_s < 1.5f,
          "RtLocal Test11 engraved metal produces smooth energy-conserving sheen without firefly sparkles or black voids");
  }

  rt_local.Shutdown();
  hit_scene.Shutdown();
  fx.CheckNoD3dErrors("RtLocal GPU regression suite");
  std::printf("RtLocal GPU regression suite passed.\n");
}

}  // namespace erdlss_test
