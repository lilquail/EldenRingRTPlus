// GPU regression tests for Physical Direct Sun (RtSun: SM 6.6 physical BRDF over ER t32.a and DXR 1.1 visibility).
// Verifies: zero SSAO on direct sun, Fresnel-conserving diffuse + Turquin/Karis GGX specular, additive MRT
// preservation of RT[0]/RT[1], sky & back-facing discard, GBuffer2.a light-group routing, drop_fake_fill on/off
// (FC_ShadowColor + dirLight[1..3]), dynamic-resolution dyn_scale UV sampling, and clean D3D12 debug layer.
// SPDX-License-Identifier: MIT

#include "rt_test_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <vector>

#include "d3d12_util.hpp"
#include "rt_hit_scene.hpp"
#include "rt_prop_blas.hpp"
#include "rt_sun.hpp"
#include "rt_tlas_add.hpp"
#include "test_common.hpp"

namespace erdlss_test {
namespace {

using Microsoft::WRL::ComPtr;

struct ErDirLightSetCpu {
  float vec[4][4] = {};
  float col[4][4] = {};
  float spc[4][4] = {};
  uint32_t b_local_light[4] = {};
  float ssao_weight[4] = {1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(ErDirLightSetCpu) == 224u, "ErDirLightSetCpu must match ER 224-byte cbLight stride");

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
        "RtSun test create tex2d");
  return res;
}

void UploadTex2D(RtTestFixture& fx, ID3D12Resource* dst, uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* src,
                 uint32_t src_row_pitch, D3D12_RESOURCE_STATES cur_state, D3D12_RESOURCE_STATES final_state) {
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(src_row_pitch));
  auto up = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(up->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtSun test map upload");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(mapped + static_cast<size_t>(y) * aligned_pitch,
                static_cast<const uint8_t*>(src) + static_cast<size_t>(y) * src_row_pitch, src_row_pitch);
  }
  up->Unmap(0, nullptr);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun test upload reset");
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
  Check(SUCCEEDED(fx.cmd->Close()), "RtSun test upload close");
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

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun test rb reset");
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
  Check(SUCCEEDED(fx.cmd->Close()), "RtSun test rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h * 4u, 0.0f);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtSun test map rb");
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

}  // namespace

void RunRtSunTests(RtTestFixture& fx) {
  constexpr uint32_t kW = 16;
  constexpr uint32_t kH = 16;
  constexpr float kPi = static_cast<float>(std::numbers::pi);

  erdlss::RtSun rt_sun;
  Check(rt_sun.Init(fx.dev5.Get()), "RtSun::Init succeeds");

  auto gbuf0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto depth = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto gbuf1 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto gbuf2 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto shadow_ao = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_COPY_DEST);
  auto rt0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT,
                         D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto rt1 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT,
                         D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);

  ComPtr<ID3D12DescriptorHeap> rtv_heap;
  D3D12_DESCRIPTOR_HEAP_DESC rhd = {};
  rhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  rhd.NumDescriptors = 2;
  Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&rhd, IID_PPV_ARGS(&rtv_heap))), "RtSun test RTV heap");
  const uint32_t rtv_inc = fx.dev5->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv1 = {rtv0.ptr + rtv_inc};
  fx.dev5->CreateRenderTargetView(rt0.Get(), nullptr, rtv0);
  fx.dev5->CreateRenderTargetView(rt1.Get(), nullptr, rtv1);

  // Build G-buffer rows:
  //   y 0..3 : sky (depth=0)
  //   y 4..7 : back-facing (N=(0,-1,0), wrap=0)
  //   y 8..11: front-facing group 0 dielectric (N=(0,1,0), metallic=0, smoothness=0.5, albedo=1)
  //   y 12..15: front-facing group 1 dielectric (GBuffer2.a = 1/255)
  std::vector<uint32_t> g0_px(kW * kH);
  std::vector<float> depth_px(kW * kH);
  std::vector<uint32_t> g1_px(kW * kH);
  std::vector<uint32_t> g2_px(kW * kH);
  for (uint32_t y = 0; y < kH; ++y) {
    for (uint32_t x = 0; x < kW; ++x) {
      const size_t i = static_cast<size_t>(y) * kW + x;
      const bool sky = (y < 4u);
      const bool back = (y >= 4u && y < 8u);
      const bool grp1 = (y >= 12u);
      depth_px[i] = sky ? 0.0f : 0.5f;
      g0_px[i] = back ? PackRgba8(0.5f, 0.0f, 0.5f, 1.0f) : PackRgba8(0.5f, 1.0f, 0.5f, 1.0f);
      g1_px[i] = PackRgba8(0.0f, 0.5f, 0.0f, 1.0f);
      g2_px[i] = PackRgba8(1.0f, 1.0f, 1.0f, grp1 ? (1.0f / 255.0f) : 0.0f);
    }
  }
  UploadTex2D(fx, gbuf0.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g0_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, depth.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, depth_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf1.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g1_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf2.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

  // Upload ER cbLight (b5): 2 x 224 bytes = 448 bytes (512-byte aligned buffer).
  ErDirLightSetCpu cb_light[2] = {};
  // Group 0: vertical sun (0, 1, 0), diffuse = (pi, pi, pi), spec = (1, 1, 1), fill[1] = (0.2*pi, 0.3*pi, 0.4*pi)
  cb_light[0].vec[0][1] = 1.0f;
  cb_light[0].col[0][0] = kPi;
  cb_light[0].col[0][1] = kPi;
  cb_light[0].col[0][2] = kPi;
  cb_light[0].spc[0][0] = 1.0f;
  cb_light[0].spc[0][1] = 1.0f;
  cb_light[0].spc[0][2] = 1.0f;
  cb_light[0].vec[1][1] = 1.0f;
  cb_light[0].col[1][0] = 0.2f * kPi;
  cb_light[0].col[1][1] = 0.3f * kPi;
  cb_light[0].col[1][2] = 0.4f * kPi;
  // Populate neon garbage in disabled slots [2] & [3] (b_local_light.xy == 0): must be ignored completely!
  cb_light[0].vec[2][1] = 1.0f;
  cb_light[0].col[2][1] = 50.0f * kPi;
  cb_light[0].spc[2][2] = 50.0f;
  cb_light[0].vec[3][1] = 1.0f;
  cb_light[0].col[3][2] = 50.0f * kPi;
  cb_light[0].spc[3][1] = 50.0f;
  cb_light[0].b_local_light[0] = 0u;
  cb_light[0].b_local_light[1] = 0u;
  // Group 1: vertical sun (0, 1, 0), distinct green-heavy color = (0.5*pi, 1.5*pi, 0.25*pi)
  cb_light[1].vec[0][1] = 1.0f;
  cb_light[1].col[0][0] = 0.5f * kPi;
  cb_light[1].col[0][1] = 1.5f * kPi;
  cb_light[1].col[0][2] = 0.25f * kPi;
  cb_light[1].spc[0][0] = 0.5f;
  cb_light[1].spc[0][1] = 1.0f;
  cb_light[1].spc[0][2] = 0.25f;

  auto cb_light_buf = fx.MakeBuffer(512u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  void* cb_mapped = nullptr;
  Check(SUCCEEDED(cb_light_buf->Map(0, nullptr, &cb_mapped)), "RtSun map cbLight");
  std::memcpy(cb_mapped, cb_light, sizeof(cb_light));
  cb_light_buf->Unmap(0, nullptr);

  // Camera at (0, 4, 0) looking straight down (-Y) so view +Z maps to world -Y -> V = (0, 1, 0) at center.
  // inv_proj maps ndc (x, y, z, 1) -> view (0.05*x, 0.05*y, 1, 1) so every pixel has V nearly vertical (0, 1, 0).
  auto MakeBaseInputs = [&](bool drop_fill, float pre_exp, float sx, float sy, uint32_t vp_w, uint32_t vp_h) {
    erdlss::RtSunInputs in;
    in.cb_light_va = cb_light_buf->GetGPUVirtualAddress();
    in.cb_light_size = 512u;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth.Get();
    in.gbuf1 = gbuf1.Get();
    in.gbuf2 = gbuf2.Get();
    in.shadow_ao = shadow_ao.Get();
    in.diff_rtv = rtv0;
    in.spec_rtv = rtv1;
    in.rt0_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.rt1_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.viewport = {0.0f, 0.0f, static_cast<float>(vp_w), static_cast<float>(vp_h), 0.0f, 1.0f};
    in.inv_proj[0] = 0.02f;
    in.inv_proj[5] = 0.02f;
    in.inv_proj[11] = 1.0f;
    in.inv_proj[14] = 0.5f;
    // cam_mat: world X = view X, world Y = -view Z + 4, world Z = view Y
    in.cam_mat[0] = 1.0f;
    in.cam_mat[6] = -1.0f;
    in.cam_mat[7] = 4.0f;
    in.cam_mat[9] = 1.0f;
    in.cam_mat[15] = 1.0f;
    in.shadow_color[0] = 0.7f;
    in.shadow_color[1] = 0.5f;
    in.shadow_color[2] = 0.2f;
    in.dyn_scale[0] = sx;
    in.dyn_scale[1] = sy;
    in.pre_exposure = pre_exp;
    in.angular_diameter_deg = 0.53f;
    in.drop_fake_fill = drop_fill;
    return in;
  };

  constexpr float kBaseDiff[4] = {0.10f, 0.20f, 0.30f, 1.0f};
  constexpr float kBaseSpec[4] = {0.05f, 0.06f, 0.07f, 1.0f};
  auto RunPass = [&](const erdlss::RtSunInputs& in, std::vector<float>* out_diff, std::vector<float>* out_spec) {
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun pass reset");
    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
    Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun::Run succeeds");
    Check(SUCCEEDED(fx.cmd->Close()), "RtSun pass close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_diff);
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_spec);
  };

  // --- Test 1: Unoccluded (t32.a = 1.0) with ZERO SSAO (t32.rg = 0.0), preExposure = 2.0, drop_fake_fill = true ---
  std::vector<uint32_t> mask_px(kW * kH, PackRgba8(0.0f, 0.0f, 0.0f, 1.0f));
  UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

  std::vector<float> diff, spec;
  {
    auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/2.0f, 1.0f, 1.0f, kW, kH);
    in.frame = 1;
    RunPass(in, &diff, &spec);

    // Sky (8, 2) and back-facing (8, 6): untouched additive base.
    const float* sky_d = &diff[(2 * kW + 8) * 4];
    const float* sky_s = &spec[(2 * kW + 8) * 4];
    Check(std::fabs(sky_d[0] - kBaseDiff[0]) < 1e-5f && std::fabs(sky_s[0] - kBaseSpec[0]) < 1e-5f,
          "RtSun discards sky pixels and preserves existing RT[0]/RT[1]");

    const float* back_d = &diff[(6 * kW + 8) * 4];
    const float* back_s = &spec[(6 * kW + 8) * 4];
    Check(std::fabs(back_d[0] - kBaseDiff[0]) < 1e-5f && std::fabs(back_s[0] - kBaseSpec[0]) < 1e-5f,
          "RtSun discards back-facing pixels with zero wrap SSS");

    // Lit group 0 (8, 9): Fresnel-conserving dielectric diffuse ~0.96 * preExp(2.0) = 1.92 (ignoring t32.rg = 0 SSAO!)
    const float* lit_d = &diff[(9 * kW + 8) * 4];
    const float* lit_s = &spec[(9 * kW + 8) * 4];
    const float dd = lit_d[0] - kBaseDiff[0];
    const float ds = lit_s[0] - kBaseSpec[0];
    std::printf("  [RtSun] Test1 lit diffDelta=%.4f specDelta=%.4f\n", dd, ds);
    Check(std::fabs(dd - 1.92f) < 0.02f && std::fabs((lit_d[1] - kBaseDiff[1]) - dd) < 1e-3f,
          "RtSun unoccluded diffuse matches Fresnel-conserving BRDF * preExposure with zero SSAO");
    Check(ds > 0.02f && ds < 1.0f, "RtSun unoccluded specular produces positive physical GGX highlight");

    // Lit group 1 (8, 13): routes GBuffer2.a == 1/255 to g_dirLight[1] (green-dominant).
    const float* g1_d = &diff[(13 * kW + 8) * 4];
    const float g1_r = g1_d[0] - kBaseDiff[0];
    const float g1_g = g1_d[1] - kBaseDiff[1];
    const float g1_b = g1_d[2] - kBaseDiff[2];
    Check(std::fabs(g1_r - 0.96f) < 0.02f && std::fabs(g1_g - 2.88f) < 0.03f && std::fabs(g1_b - 0.48f) < 0.02f,
          "RtSun routes GBuffer2.a lightGroup=1 to g_dirLight[1]");
  }

  // --- Test 2: Occluded (t32.a = 0.0) with drop_fake_fill = true -> exact zero added ---
  mask_px.assign(kW * kH, PackRgba8(1.0f, 1.0f, 1.0f, 0.0f));
  UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  {
    auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
    in.frame = 2;
    RunPass(in, &diff, &spec);
    const float* occ_d = &diff[(9 * kW + 8) * 4];
    const float* occ_s = &spec[(9 * kW + 8) * 4];
    Check(std::fabs(occ_d[0] - kBaseDiff[0]) < 1e-5f && std::fabs(occ_d[1] - kBaseDiff[1]) < 1e-5f &&
              std::fabs(occ_s[0] - kBaseSpec[0]) < 1e-5f,
          "RtSun occluded with drop_fake_fill=true adds exact zero diffuse and specular");
  }

  // --- Test 3: Occluded (t32.a = 0.0) with drop_fake_fill = false -> (1 - shadow_color) * sunDiff + dirLight[1] ---
  {
    auto in = MakeBaseInputs(/*drop_fill=*/false, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
    in.frame = 3;
    RunPass(in, &diff, &spec);
    const float* fill_d = &diff[(9 * kW + 8) * 4];
    const float* fill_s = &spec[(9 * kW + 8) * 4];
    // Expected: (1 - shadow_color) * 0.96 + fill[1] * 0.96 = (0.3+0.2, 0.5+0.3, 0.8+0.4) * 0.96
    const float exp_r = (0.3f + 0.2f) * 0.96f;
    const float exp_g = (0.5f + 0.3f) * 0.96f;
    const float exp_b = (0.8f + 0.4f) * 0.96f;
    const float dr = fill_d[0] - kBaseDiff[0];
    const float dg = fill_d[1] - kBaseDiff[1];
    const float db = fill_d[2] - kBaseDiff[2];
    std::printf("  [RtSun] Test3 shadow fill=(%.4f, %.4f, %.4f) expected=(%.4f, %.4f, %.4f)\n", dr, dg, db, exp_r, exp_g,
                exp_b);
    Check(std::fabs(dr - exp_r) < 0.015f && std::fabs(dg - exp_g) < 0.015f && std::fabs(db - exp_b) < 0.015f,
          "RtSun occluded with drop_fake_fill=false preserves FC_ShadowColor tint and dirLight[1] fill");
    Check(std::fabs(fill_s[0] - kBaseSpec[0]) < 1e-5f, "RtSun occluded keeps zero shadow specular");
  }

  // --- Test 4: Dynamic-resolution dyn_scale = (0.5, 0.5) samples top-left 8x8 quadrant of 16x16 t32 ---
  // Put front-facing floor at row 6 (inside 8x8 viewport) and make only top-left 8x8 of shadow_ao lit.
  for (uint32_t y = 0; y < kH; ++y) {
    for (uint32_t x = 0; x < kW; ++x) {
      const size_t i = static_cast<size_t>(y) * kW + x;
      depth_px[i] = 0.5f;
      g0_px[i] = PackRgba8(0.5f, 1.0f, 0.5f, 1.0f);
      g2_px[i] = PackRgba8(1.0f, 1.0f, 1.0f, 0.0f);
      const bool in_tl = (x < 8u && y < 8u);
      mask_px[i] = PackRgba8(0.0f, 0.0f, 0.0f, in_tl ? 1.0f : 0.0f);
    }
  }
  UploadTex2D(fx, gbuf0.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g0_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, depth.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, depth_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf2.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  {
    auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, /*sx=*/0.5f, /*sy=*/0.5f, /*vp_w=*/8, /*vp_h=*/8);
    in.frame = 4;
    RunPass(in, &diff, &spec);
    // Pixel (6, 6) is near bottom-right of 8x8 viewport; with dyn_scale=(0.5, 0.5) it must sample inside lit TL 8x8!
    const float* tl_d = &diff[(6 * kW + 6) * 4];
    const float* out_d = &diff[(10 * kW + 10) * 4];
    Check(std::fabs((tl_d[0] - kBaseDiff[0]) - 0.96f) < 0.02f,
          "RtSun dyn_scale=(0.5,0.5) samples active top-left quadrant of t32");
    Check(std::fabs(out_d[0] - kBaseDiff[0]) < 1e-5f,
          "RtSun respects active viewport scissor and leaves pixels outside untouched");
  }

  Check(rt_sun.runs.load() == 4u, "RtSun run counter incremented across 4 passes");

  // ========================================================================================================
  // DXR 1.1 Direct Sun Visibility Tests (masking, alpha cutouts, culling, fallback)
  // ========================================================================================================
  erdlss::RtHitScene hit_scene;
  Check(hit_scene.Init(fx.dev5.Get()), "RtSun DXR RtHitScene::Init succeeds");

  // Helper: build a 1-quad BLAS at y = height_y (ccw_downward = true makes triangle front-facing to +Y sun ray).
  struct BlockerBlas {
    ComPtr<ID3D12Resource> vb;
    ComPtr<ID3D12Resource> blas;
  };
  auto MakeQuadBlas = [&](float height_y, bool opaque_geom, bool front_to_up_ray) -> BlockerBlas {
    BlockerBlas b;
    // In D3D12 DXR (left-handed): front-facing triangle has dot(cross(v1 - v0, v2 - v0), rayDir) < 0.
    // For rayDir = (0, +1, 0):
    //   v0=(-10,y,-10), v1=(10,y,-10), v2=(10,y,10) -> cross = (0, -400, 0) -> dot < 0 -> FRONT-facing!
    //   v0=(-10,y,-10), v1=(-10,y,10), v2=(10,y,10) -> cross = (0, +400, 0) -> dot > 0 -> BACK-facing!
    float verts[18];
    if (front_to_up_ray) {
      const float v[18] = {
          -10.0f, height_y, -10.0f, 10.0f, height_y, -10.0f, 10.0f, height_y, 10.0f,
          -10.0f, height_y, -10.0f, 10.0f, height_y,  10.0f, -10.0f, height_y, 10.0f,
      };
      std::memcpy(verts, v, sizeof(verts));
    } else {
      const float v[18] = {
          -10.0f, height_y, -10.0f, -10.0f, height_y, 10.0f, 10.0f, height_y, 10.0f,
          -10.0f, height_y, -10.0f,  10.0f, height_y, 10.0f, 10.0f, height_y, -10.0f,
      };
      std::memcpy(verts, v, sizeof(verts));
    }
    b.vb = fx.MakeBuffer(sizeof(verts), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mv = nullptr;
    Check(SUCCEEDED(b.vb->Map(0, nullptr, &mv)), "RtSun DXR map blocker vb");
    std::memcpy(mv, verts, sizeof(verts));
    b.vb->Unmap(0, nullptr);

    D3D12_RAYTRACING_GEOMETRY_DESC g = {};
    g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    g.Flags = opaque_geom ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    g.Triangles.VertexBuffer = {b.vb->GetGPUVirtualAddress(), 12};
    g.Triangles.VertexCount = 6;
    g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi = {};
    bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    bi.NumDescs = 1;
    bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    bi.pGeometryDescs = &g;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bp = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&bi, &bp);
    b.blas = fx.MakeBuffer(bp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto scr = fx.MakeBuffer(bp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun DXR BLAS reset");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
    bd.DestAccelerationStructureData = b.blas->GetGPUVirtualAddress();
    bd.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    bd.Inputs = bi;
    fx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
    const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(b.blas.Get());
    fx.cmd->ResourceBarrier(1, &uav);
    Check(SUCCEEDED(fx.cmd->Close()), "RtSun DXR BLAS close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    erdlss::BlasGeomSrc src_geom = {};
    src_geom.vb_va = b.vb->GetGPUVirtualAddress();
    src_geom.vb_stride = 12;
    src_geom.is_static = true;
    hit_scene.RegisterNativeBlas(b.blas->GetGPUVirtualAddress(), &src_geom, 1);
    return b;
  };

  // Helper: build TLAS from instances, upload HitScene geometry + alpha tables, and bake empty albedo palette.
  auto BuildSceneAndTrace = [&](const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& insts,
                                const std::vector<erdlss::RtAlphaMeta>& alphas, uint64_t frame_num,
                                float er_mask_alpha, int debug_mode,
                                std::vector<float>* out_diff, std::vector<uint32_t>* out_dbg_rgba,
                                bool er_sun_skipped = false) {
    auto inst_buf = fx.MakeBuffer(insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mi = nullptr;
    Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun DXR map insts");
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
          "RtSun DXR BuildFrameGeometryTable");

    // Upload ER shadow mask value so we can prove RT traced vs fell back to ER!
    mask_px.assign(kW * kH, PackRgba8(1.0f, 1.0f, 1.0f, er_mask_alpha));
    UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun DXR trace reset");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
    td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
    td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    td.Inputs = ti;
    fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
    const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
    fx.cmd->ResourceBarrier(1, &uav);

    hit_scene.BakePendingMaterials(fx.cmd.Get(), frame_num);
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), frame_num), "RtSun DXR EmitGpuTableUpload");
    Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), alphas.data(), static_cast<uint32_t>(alphas.size()), frame_num),
          "RtSun DXR UploadAlphaMetasForTest");

    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);

    auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
    in.frame = frame_num;
    in.active_width = kW;
    in.active_height = kH;
    in.trace_visibility = true;
    in.er_sun_skipped = er_sun_skipped;
    in.max_ray_dist = 500.0f;
    in.debug_mode = debug_mode;
    in.tlas_va = tlas->GetGPUVirtualAddress();
    in.tlas_frame = frame_num;
    in.hit_scene = &hit_scene;
    Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun DXR Run succeeds");
    Check(rt_sun.last_was_traced.load(), "RtSun DXR used traced DXR 1.1 path");

    Check(SUCCEEDED(fx.cmd->Close()), "RtSun DXR trace close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, out_diff);

    if (out_dbg_rgba != nullptr) {
      ID3D12Resource* dbg_res = nullptr;
      DXGI_FORMAT dbg_fmt = DXGI_FORMAT_UNKNOWN;
      uint32_t dbg_w = 0, dbg_h = 0;
      Check(rt_sun.TryGetDebugOutput(frame_num, &dbg_res, &dbg_fmt, &dbg_w, &dbg_h) && dbg_res != nullptr &&
                dbg_w == kW && dbg_h == kH,
            "RtSun DXR TryGetDebugOutput returns valid fullscreen debug texture");
      const uint32_t row_bytes = kW * 4u;
      const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(row_bytes));
      auto rb = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * kH, D3D12_HEAP_TYPE_READBACK,
                              D3D12_RESOURCE_STATE_COPY_DEST);
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun dbg rb reset");
      const auto to_src = erdlss::Transition(dbg_res, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                             D3D12_RESOURCE_STATE_COPY_SOURCE);
      fx.cmd->ResourceBarrier(1, &to_src);
      D3D12_TEXTURE_COPY_LOCATION dloc = {};
      dloc.pResource = rb.Get();
      dloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dloc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      dloc.PlacedFootprint.Footprint.Width = kW;
      dloc.PlacedFootprint.Footprint.Height = kH;
      dloc.PlacedFootprint.Footprint.Depth = 1;
      dloc.PlacedFootprint.Footprint.RowPitch = aligned_pitch;
      D3D12_TEXTURE_COPY_LOCATION sloc = {};
      sloc.pResource = dbg_res;
      sloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      fx.cmd->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
      const auto to_back = erdlss::Transition(dbg_res, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
      fx.cmd->ResourceBarrier(1, &to_back);
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun dbg rb close");
      ID3D12CommandList* cl2 = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl2);
      fx.WaitQueue(fx.queue.Get());
      out_dbg_rgba->assign(kW * kH, 0u);
      uint8_t* mapped = nullptr;
      Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtSun dbg rb map");
      for (uint32_t y = 0; y < kH; ++y) {
        std::memcpy(out_dbg_rgba->data() + static_cast<size_t>(y) * kW,
                    mapped + static_cast<size_t>(y) * aligned_pitch, row_bytes);
      }
      rb->Unmap(0, nullptr);
    }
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

  // --- Test 5: AO-only opaque quad (mask 0x01) at y=20m must NOT shadow direct sun (mask 0x02) ---
  {
    auto blas_ao = MakeQuadBlas(20.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts = {MakeInst(blas_ao.blas.Get(), 0x01u)};
    std::vector<erdlss::RtAlphaMeta> alphas(1);
    BuildSceneAndTrace(insts, alphas, 10, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr);
    const float dd = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun DXR] Test5 AO-only blocker (mask 0x01) diffDelta=%.4f (expected ~0.96)\n", dd);
    Check(std::fabs(dd - 0.96f) < 0.02f, "RtSun DXR mask 0x02 ignores AO-only geometry (mask 0x01)");
  }

  // --- Test 6: Distant FLVER cutout at y=80m (beyond old 48m cutoff!) — transparent vs opaque texel ---
  {
    auto blas_far = MakeQuadBlas(80.0f, /*opaque_geom=*/false, /*front_to_up_ray=*/true);
    // 6-vertex non-indexed UV buffer: FLVER i16x2/2048 packed with UV=(0.5, 0.5) -> (1024, 1024)
    auto uv_buf = fx.MakeBuffer(256u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint32_t uvs[6];
    for (int i = 0; i < 6; ++i) uvs[i] = 1024u | (1024u << 16u);
    void* mu = nullptr;
    Check(SUCCEEDED(uv_buf->Map(0, nullptr, &mu)), "RtSun DXR map uv");
    std::memcpy(mu, uvs, sizeof(uvs));
    uv_buf->Unmap(0, nullptr);
    hit_scene.OnBufferCreated(uv_buf.Get(), uv_buf->GetGPUVirtualAddress(), 256u);
    uint64_t uv_off = 0, uv_sz = 0;
    const uint32_t uv_srv = hit_scene.RegisterRawBufForTest(uv_buf->GetGPUVirtualAddress(), &uv_off, &uv_sz);
    Check(uv_srv != 0xFFFFFFFFu, "RtSun DXR register UV buf");

    auto alpha_tex = CreateTex2D(fx.dev5.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> clear_tex(16, PackRgba8(1.0f, 1.0f, 1.0f, 0.0f));
    UploadTex2D(fx, alpha_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, clear_tex.data(), 16u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    const uint32_t tex_srv = hit_scene.RegisterAlphaTexForTest(alpha_tex.Get());
    Check(tex_srv < erdlss::RtHitScene::kMaxBindlessAlphaTexs, "RtSun DXR register alpha tex");

    erdlss::RtAlphaMeta am = {};
    am.packed0 = 2u | ((tex_srv & 0xFFFu) << 2u) | ((uv_srv & 0x3FFFu) << 14u);  // mode=2 FLVER, non-indexed
    am.packed1 = 0x3FFFu | (4u << 14u);  // uvStride = 4 bytes
    am.uv_offset = static_cast<uint32_t>(uv_off);
    am.uv_max_vert = 5u;
    am.alpha_ref = 0.5f;

    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts = {
        MakeInst(blas_far.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE)};
    std::vector<erdlss::RtAlphaMeta> alphas = {am};

    // 6a: transparent texel at 80 m -> LIT (er_mask_alpha=0 proves RT traced cleanly!)
    BuildSceneAndTrace(insts, alphas, 11, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr);
    const float dd_trans = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun DXR] Test6a FLVER transparent cutout at 80m diffDelta=%.4f (expected ~0.96)\n", dd_trans);
    Check(std::fabs(dd_trans - 0.96f) < 0.02f, "RtSun DXR distant 80m transparent FLVER cutout stays lit");

    // 6b: flip texel to opaque alpha=1.0 at 80 m -> SHADOWED (er_mask_alpha=1 proves RT shadowed it!)
    std::vector<uint32_t> solid_tex(16, PackRgba8(1.0f, 1.0f, 1.0f, 1.0f));
    UploadTex2D(fx, alpha_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, solid_tex.data(), 16u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    BuildSceneAndTrace(insts, alphas, 12, /*er_mask_alpha=*/1.0f, /*dbg=*/0, &diff, nullptr);
    const float dd_solid = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun DXR] Test6b FLVER opaque cutout at 80m diffDelta=%.4f (expected 0.00)\n", dd_solid);
    Check(std::fabs(dd_solid) < 1e-4f, "RtSun DXR distant 80m opaque FLVER cutout blocks sun");
  }

  // --- Test 7: 15 overlapping HitGroup_Ignore (mode=3) cards must NOT falsely commit opaque ---
  {
    std::vector<BlockerBlas> cards;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts;
    std::vector<erdlss::RtAlphaMeta> alphas;
    for (int k = 0; k < 15; ++k) {
      cards.push_back(MakeQuadBlas(10.0f + static_cast<float>(k), /*opaque_geom=*/false, /*front_to_up_ray=*/true));
      insts.push_back(MakeInst(cards.back().blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE));
      erdlss::RtAlphaMeta am = {};
      am.packed0 = 3u;  // HitGroup_Ignore
      alphas.push_back(am);
    }
    BuildSceneAndTrace(insts, alphas, 13, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr);
    const float dd = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun DXR] Test7 15 overlapping ignore cards diffDelta=%.4f (expected ~0.96)\n", dd);
    Check(std::fabs(dd - 0.96f) < 0.02f, "RtSun DXR passes through 15 overlapping HitGroup_Ignore cards");
  }

  // --- Test 8: Unresolved alpha record (kFlagUnresolved) falls back to ER t32.a + flags Yellow in Vis Diff ---
  {
    auto blas_unres = MakeQuadBlas(20.0f, /*opaque_geom=*/false, /*front_to_up_ray=*/true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts = {
        MakeInst(blas_unres.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE)};
    erdlss::RtAlphaMeta am = {};
    am.packed0 = erdlss::RtAlphaMeta::kFlagUnresolved;
    std::vector<erdlss::RtAlphaMeta> alphas = {am};
    std::vector<uint32_t> dbg_rgba;
    BuildSceneAndTrace(insts, alphas, 14, /*er_mask_alpha=*/0.75f, /*dbg=*/2, &diff, &dbg_rgba);
    const float dd = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    const uint32_t px = dbg_rgba[8 * kW + 8];
    const uint32_t r = px & 0xFFu;
    const uint32_t g = (px >> 8u) & 0xFFu;
    const uint32_t b = (px >> 16u) & 0xFFu;
    std::printf("  [RtSun DXR] Test8 unresolved fallback diffDelta=%.4f (exp ~0.72), dbg=(%u,%u,%u)\n", dd, r, g, b);
    Check(std::fabs(dd - 0.72f) < 0.02f, "RtSun DXR unresolved alpha record falls back cleanly to ER t32.a");
    Check(r >= 240u && g >= 220u && b <= 40u, "RtSun DXR Vis Diff debug view marks fallback pixels yellow");
  }

  // --- Test 9: Back-face culling on single-sided vs double-sided (TRIANGLE_CULL_DISABLE) blocker ---
  {
    auto blas_bf = MakeQuadBlas(20.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/false);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts_single = {MakeInst(blas_bf.blas.Get(), 0x02u)};
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts_double = {
        MakeInst(blas_bf.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE)};
    std::vector<erdlss::RtAlphaMeta> alphas(1);
    // 9a: single-sided back-facing blocker is hardware-culled -> LIT
    BuildSceneAndTrace(insts_single, alphas, 15, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr);
    const float dd_culled = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    // 9b: double-sided instance (TRIANGLE_CULL_DISABLE) overrides ray back-face culling -> SHADOWED
    BuildSceneAndTrace(insts_double, alphas, 16, /*er_mask_alpha=*/1.0f, /*dbg=*/0, &diff, nullptr);
    const float dd_double = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun DXR] Test9 back-face culling: singleSided=%.4f doubleSided=%.4f\n", dd_culled, dd_double);
    Check(std::fabs(dd_culled - 0.96f) < 0.02f && std::fabs(dd_double) < 1e-4f,
          "RtSun back-face culling culls single-sided back faces while respecting TRIANGLE_CULL_DISABLE");

    // Test 13 (PBRT §9.1): Opaque geometric surface (flat floor, geomN = (0, +1, 0)) with sun BEHIND the floor
    // (sunDir = (0.6, -0.8, 0) -> geomNoL = -0.8) and a normal-mapped bevel tilted toward the sun
    // (surf.N = (0.85, 0.5268, 0) -> NoL = +0.088 > 0, dot(geomN, surf.N) = +0.527 > 0.1).
    // Even with NO blocker below the floor and cull_backfaces = true, geometric eligibility must block the leak (0.00)!
    {
      auto gbuf0_tilt = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<uint32_t> tilt_px(kW * kH, PackRgba8(0.5f + 0.5f * 0.85f, 0.5f + 0.5f * 0.5268f, 0.5f, 1.0f));
      UploadTex2D(fx, gbuf0_tilt.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, tilt_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      ErDirLightSetCpu behind_cb[2] = {};
      behind_cb[0].vec[0][0] = 0.6f;
      behind_cb[0].vec[0][1] = -0.8f;  // behind the y=0 floor!
      behind_cb[0].vec[0][2] = 0.0f;
      behind_cb[0].col[0][0] = 4.0f;
      behind_cb[0].col[0][1] = 4.0f;
      behind_cb[0].col[0][2] = 4.0f;
      auto cb_behind = fx.MakeBuffer(512u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* mb = nullptr;
      Check(SUCCEEDED(cb_behind->Map(0, nullptr, &mb)), "RtSun Test13 map cb");
      std::memset(mb, 0, 512u);
      std::memcpy(mb, behind_cb, sizeof(behind_cb));
      cb_behind->Unmap(0, nullptr);

      auto inst_buf = fx.MakeBuffer(sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD,
                                    D3D12_RESOURCE_STATE_GENERIC_READ);
      void* mi = nullptr;
      Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun Test13 map inst");
      std::memcpy(mi, insts_single.data(), sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
      inst_buf->Unmap(0, nullptr);
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
      ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
      ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
      ti.NumDescs = 1;
      ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
      fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);
      auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      Check(hit_scene.BuildFrameGeometryTable(17, insts_single.data(), 1u, nullptr), "RtSun Test13 geom table");
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test13 reset");
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
      td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
      td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
      td.Inputs = ti;
      fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
      const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
      fx.cmd->ResourceBarrier(1, &uav);
      hit_scene.BakePendingMaterials(fx.cmd.Get(), 17);
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 17), "RtSun Test13 emit geom");
      Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), alphas.data(), 1u, 17), "RtSun Test13 alpha");
      fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
      fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
      auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
      // Use a narrow 1440p-equivalent world step (~0.001 m/px at 4 m) to ensure cross(dPdx, dPdy) never underflows!
      in.inv_proj[0] = 0.002f;
      in.inv_proj[5] = 0.002f;
      in.cb_light_va = cb_behind->GetGPUVirtualAddress();
      in.gbuf0 = gbuf0_tilt.Get();
      in.frame = 17;
      in.active_width = kW;
      in.active_height = kH;
      in.trace_visibility = true;
      in.er_sun_skipped = true;
      in.max_ray_dist = 500.0f;
      in.tlas_va = tlas->GetGPUVirtualAddress();
      in.tlas_frame = 17;
      in.hit_scene = &hit_scene;
      Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun Test13 Run");
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test13 close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
      const float dd_behind = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
      std::printf("  [RtSun Test13] normal-mapped bevel behind geometric wall: diffDelta=%.4f (expected 0.00)\n",
                  dd_behind);
      Check(std::fabs(dd_behind) < 1e-4f,
            "RtSun Test13 geometric normal eligibility blocks normal-map light leaks on shadowed walls");
    }

    // Test 14 (Culled tight shadow ray origin): A front-facing stone-seam overhang 1.5 cm above the receiver
    // (y = 0.015 m at camDist = 10 m) must occlude back-face-culled primary sun rays (old 4.3 cm nBias+lBias
    // teleported past it and leaked through culled far walls), while a co-planar back-facing receiver at y = 0
    // still produces zero self-shadowing.
    {
      auto blas_seam = MakeQuadBlas(0.015f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);
      std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts_seam = {MakeInst(blas_seam.blas.Get(), 0x02u)};
      std::vector<erdlss::RtAlphaMeta> alphas_seam(1);
      BuildSceneAndTrace(insts_seam, alphas_seam, 18, /*er_mask_alpha=*/1.0f, /*dbg=*/0, &diff, nullptr);
      const float dd_seam = diff[(8 * kW + 8) * 4] - kBaseDiff[0];

      auto blas_self = MakeQuadBlas(0.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/false);
      std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts_self = {MakeInst(blas_self.blas.Get(), 0x02u)};
      std::vector<erdlss::RtAlphaMeta> alphas_self(1);
      BuildSceneAndTrace(insts_self, alphas_self, 19, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr);
      const float dd_self = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
      std::printf("  [RtSun Test14] culled tight bias: seam1.5cm=%.4f (exp 0.00), coplanarSelf=%.4f (exp ~0.96)\n",
                  dd_seam, dd_self);
      Check(std::fabs(dd_seam) < 1e-4f && std::fabs(dd_self - 0.96f) < 0.02f,
            "RtSun Test14 culled tight ray bias catches 1.5 cm stone seams without coplanar self-shadowing");
    }

    // Test 15 (Back-facing wrap-SSS with cull_backfaces = true):
    // Receiver at y=0 faces away from the sun (N=(0.95, -0.31225, 0), sun=(0,+1,0) -> NoL=-0.312) with wrapRaw=0.05
    // (wrap=0.5 -> NoL+wrap=+0.188 > 0). Stepping +sunDir puts the ray inside a solid mesh (e.g. tree trunk):
    // - 15a: Back-facing far trunk wall at y=0.25 m MUST occlude even when cull_backfaces = true (diffDelta = 0.00).
    // - 15b: Coplanar thin 2D leaf card at y=0.0 m with open sky above MUST stay backlit (diffDelta > 0.05).
    {
      auto gbuf0_back = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<uint32_t> back_px(kW * kH, PackRgba8(0.5f + 0.5f * 0.95f, 0.5f - 0.5f * 0.31225f, 0.5f, 1.0f));
      UploadTex2D(fx, gbuf0_back.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, back_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      auto gbuf1_wrap = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<uint32_t> wrap_px(kW * kH, PackRgba8(0.0f, 0.5f, 0.05f, 1.0f));
      UploadTex2D(fx, gbuf1_wrap.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, wrap_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      auto run_wrap_case = [&](float quad_y, uint64_t frame_id) -> float {
        auto blas_q = MakeQuadBlas(quad_y, /*opaque_geom=*/true, /*front_to_up_ray=*/false);
        D3D12_RAYTRACING_INSTANCE_DESC inst_q = MakeInst(blas_q.blas.Get(), 0x02u);
        auto inst_buf = fx.MakeBuffer(sizeof(inst_q), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mi = nullptr;
        Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun Test15 map inst");
        std::memcpy(mi, &inst_q, sizeof(inst_q));
        inst_buf->Unmap(0, nullptr);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
        ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        ti.NumDescs = 1;
        ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
        fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);
        auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                  D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        Check(hit_scene.BuildFrameGeometryTable(frame_id, &inst_q, 1u, nullptr), "RtSun Test15 geom table");
        Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test15 reset");
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
        td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
        td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
        td.Inputs = ti;
        fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
        const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
        fx.cmd->ResourceBarrier(1, &uav);
        hit_scene.BakePendingMaterials(fx.cmd.Get(), frame_id);
        Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), frame_id), "RtSun Test15 emit geom");
        erdlss::RtAlphaMeta am = {};
        Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), &am, 1u, frame_id), "RtSun Test15 alpha");
        fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
        fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
        auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
        in.gbuf0 = gbuf0_back.Get();
        in.gbuf1 = gbuf1_wrap.Get();
        in.frame = frame_id;
        in.active_width = kW;
        in.active_height = kH;
        in.trace_visibility = true;
        in.er_sun_skipped = true;
        in.max_ray_dist = 500.0f;
        in.tlas_va = tlas->GetGPUVirtualAddress();
        in.tlas_frame = frame_id;
        in.hit_scene = &hit_scene;
        Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun Test15 Run");
        Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test15 close");
        ID3D12CommandList* cl = fx.cmd.Get();
        fx.queue->ExecuteCommandLists(1, &cl);
        fx.WaitQueue(fx.queue.Get());
        ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
        return diff[(8 * kW + 8) * 4] - kBaseDiff[0];
      };

      const float dd_trunk = run_wrap_case(0.25f, 20);
      const float dd_leaf = run_wrap_case(0.0f, 21);
      std::printf("  [RtSun Test15] back-facing wrap-SSS (cullOn): farTrunkWall=%.4f (exp 0.00), thinLeaf=%.4f (>0.05)\n",
                  dd_trunk, dd_leaf);
      Check(std::fabs(dd_trunk) < 1e-4f && dd_leaf > 0.05f,
            "RtSun Test15 back-facing wrap-SSS catches solid far trunk walls while preserving thin backlit leaves");

      // Test 15c/15d/15e (Physically based ray-traced Beer-Lambert thickness & directly backlit NoL = -1.0):
      // Skin-like sRGB albedo (0.70, 0.48, 0.38) -> linear ~(0.45, 0.20, 0.12), directly backlit (N = (0, -1, 0)).
      auto gbuf0_direct_back = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<uint32_t> dback_px(kW * kH, PackRgba8(0.5f, 0.0f, 0.5f, 1.0f));
      UploadTex2D(fx, gbuf0_direct_back.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, dback_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      auto gbuf2_skin = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<uint32_t> skin_px(kW * kH, PackRgba8(0.70f, 0.48f, 0.38f, 0.0f));
      UploadTex2D(fx, gbuf2_skin.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, skin_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      auto run_trans_rgb = [&](const std::vector<std::pair<float, bool>>& quads, uint64_t frame_id,
                               float out_rgb[3]) {
        std::vector<BlockerBlas> blases;
        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts;
        for (const auto& [qy, front_to_up] : quads) {
          blases.push_back(MakeQuadBlas(qy, /*opaque_geom=*/true, front_to_up));
          insts.push_back(MakeInst(blases.back().blas.Get(), 0x02u));
        }
        auto inst_buf = fx.MakeBuffer(insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mi = nullptr;
        Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun Test15c map inst");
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
        Check(hit_scene.BuildFrameGeometryTable(frame_id, insts.data(), static_cast<uint32_t>(insts.size()), nullptr),
              "RtSun Test15c geom table");
        Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test15c reset");
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
        td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
        td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
        td.Inputs = ti;
        fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
        const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
        fx.cmd->ResourceBarrier(1, &uav);
        hit_scene.BakePendingMaterials(fx.cmd.Get(), frame_id);
        Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), frame_id), "RtSun Test15c emit geom");
        std::vector<erdlss::RtAlphaMeta> ams(insts.size());
        Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), ams.data(), static_cast<uint32_t>(ams.size()), frame_id),
              "RtSun Test15c alpha");
        fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
        fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
        auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
        in.gbuf0 = gbuf0_direct_back.Get();
        in.gbuf1 = gbuf1_wrap.Get();
        in.gbuf2 = gbuf2_skin.Get();
        in.frame = frame_id;
        in.active_width = kW;
        in.active_height = kH;
        in.trace_visibility = true;
        in.er_sun_skipped = true;
        in.max_ray_dist = 500.0f;
        in.tlas_va = tlas->GetGPUVirtualAddress();
        in.tlas_frame = frame_id;
        in.hit_scene = &hit_scene;
        Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun Test15c Run");
        Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test15c close");
        ID3D12CommandList* cl = fx.cmd.Get();
        fx.queue->ExecuteCommandLists(1, &cl);
        fx.WaitQueue(fx.queue.Get());
        ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
        const size_t idx = (8 * kW + 8) * 4u;
        for (int c = 0; c < 3; ++c) out_rgb[c] = diff[idx + c] - kBaseDiff[c];
      };

      float thin_rgb[3]{}, ear_rgb[3]{}, occ_ear_rgb[3]{};
      run_trans_rgb({{0.0f, false}}, 22, thin_rgb);
      run_trans_rgb({{0.025f, false}}, 23, ear_rgb);
      run_trans_rgb({{0.025f, false}, {2.0f, true}}, 24, occ_ear_rgb);
      std::printf(
          "  [RtSun Test15c-e] NoL=-1.0 transmittance: thin=(%.3f,%.3f,%.3f) ear2.5cm=(%.3f,%.3f,%.3f) "
          "occEar=(%.3f,%.3f,%.3f)\n",
          thin_rgb[0], thin_rgb[1], thin_rgb[2], ear_rgb[0], ear_rgb[1], ear_rgb[2], occ_ear_rgb[0], occ_ear_rgb[1],
          occ_ear_rgb[2]);
      Check(thin_rgb[0] > 0.15f && std::fabs(thin_rgb[0] - thin_rgb[2]) < 1e-3f,
            "RtSun Test15e directly backlit thin sheet (NoL=-1.0) transmits bright achromatic irradiance");
      Check(ear_rgb[0] > 0.02f && ear_rgb[0] < thin_rgb[0] * 0.6f && ear_rgb[0] > ear_rgb[1] * 2.5f &&
                ear_rgb[1] > ear_rgb[2] * 1.5f,
            "RtSun Test15c thin 2.5 cm 3D skin exhibits spectral Beer-Lambert red-dominant subsurface transmittance");
      Check(std::fabs(occ_ear_rgb[0]) < 1e-4f,
            "RtSun Test15d shadowed 3D ear is occluded by exit shadow ray");

      // Test 15f: Foliage energy & chromaticity conservation:
      //   1) Transmittance OFF on grazing foliage (NoL = -0.10, wrap = 0.5) preserves ER soft wrap diffuse (no blackout).
      //   2) Front-lit foliage (NoL = +1.0, wrap = 0.5) scales specular by (1 - tau) when transmittance ON (no gray wash).
      {
        auto run_fol_case = [&](ID3D12Resource* g0_in, ID3D12Resource* g1_in, bool trans_on, uint64_t fid, float* out_d,
                                float* out_s) {
          Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test15f reset");
          fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
          fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
          auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
          in.gbuf0 = g0_in;
          in.gbuf1 = g1_in;
          in.frame = fid;
          in.active_width = kW;
          in.active_height = kH;
          in.trace_visibility = false;
          in.er_sun_skipped = true;
          in.enable_transmittance = trans_on;
          Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun Test15f Run");
          Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test15f close");
          ID3D12CommandList* cl = fx.cmd.Get();
          fx.queue->ExecuteCommandLists(1, &cl);
          fx.WaitQueue(fx.queue.Get());
          ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
          ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &spec);
          *out_d = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
          *out_s = spec[(8 * kW + 8) * 4] - kBaseSpec[0];
        };
        float graz_d = 0, graz_s = 0, opaq_d = 0, opaq_s = 0, front_off_d = 0, front_off_s = 0, front_on_d = 0,
              front_on_s = 0;
        run_fol_case(gbuf0_back.Get(), gbuf1_wrap.Get(), false, 25, &graz_d, &graz_s);
        run_fol_case(gbuf0.Get(), gbuf1.Get(), false, 26, &opaq_d, &opaq_s);
        run_fol_case(gbuf0.Get(), gbuf1_wrap.Get(), false, 27, &front_off_d, &front_off_s);
        run_fol_case(gbuf0.Get(), gbuf1_wrap.Get(), true, 28, &front_on_d, &front_on_s);

        // Also test high-wrap Limgrave grass (wrapRaw = 1.0 -> wrap = 10.0) with transmittance OFF:
        // Vanilla ER GXLightAcc_DDirLightShadowed1 uses (NoL + wrap) / (1 + 2 * wrap) = 11 / 21 = 0.5238!
        auto gbuf1_grass = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATE_COPY_DEST);
        std::vector<uint32_t> grass_px(kW * kH, PackRgba8(0.0f, 0.5f, 1.0f, 1.0f));
        UploadTex2D(fx, gbuf1_grass.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, grass_px.data(), kW * 4u,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        float grass_d = 0, grass_s = 0;
        run_fol_case(gbuf0.Get(), gbuf1_grass.Get(), false, 29, &grass_d, &grass_s);
        const float exp_grass_d = (1.0f + 10.0f) / (1.0f + 20.0f);  // col0 = pi -> * 1/pi cancels to 11/21 = 0.5238
        std::printf(
            "  [RtSun Test15f] foliage wrap(transOFF) grazD=%.4f front=(d=%.4f,s=%.4f) grass10=(d=%.4f exp=%.4f) | "
            "transON front=(d=%.4f,s=%.4f) | opaq s=%.4f\n",
            graz_d, front_off_d, front_off_s, grass_d, exp_grass_d, front_on_d, front_on_s, opaq_s);
        Check(graz_d > 0.07f && std::fabs(grass_d - exp_grass_d) < 0.02f && front_on_s < opaq_s * 0.72f &&
                  front_off_s < opaq_s * 0.85f && front_on_d > 0.50f,
              "RtSun Test15f matches vanilla ER grass/foliage wrap (1+2*wrap) when transmittance is OFF and scales "
              "specular by (1-tau) when ON");

        // Test 15g: Grass transmittance continuity across NoL = 0 (wrap = 4.0 -> g0 = 4/9 = 0.4444).
        // Grazing front (NoL = +0.02) and grazing back (NoL = -0.02) must meet smoothly with zero black crease!
        auto gbuf1_grass4 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                        D3D12_RESOURCE_STATE_COPY_DEST);
        std::vector<uint32_t> grass4_px(kW * kH, PackRgba8(0.0f, 0.4f, 0.4f, 1.0f));
        UploadTex2D(fx, gbuf1_grass4.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, grass4_px.data(), kW * 4u,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        auto gbuf0_gp = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        std::vector<uint32_t> gp_px(kW * kH, PackRgba8(0.5f + 0.5f * 0.9998f, 0.5f + 0.5f * 0.02f, 0.5f, 1.0f));
        UploadTex2D(fx, gbuf0_gp.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, gp_px.data(), kW * 4u,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        auto gbuf0_gm = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        std::vector<uint32_t> gm_px(kW * kH, PackRgba8(0.5f + 0.5f * 0.9998f, 0.5f - 0.5f * 0.02f, 0.5f, 1.0f));
        UploadTex2D(fx, gbuf0_gm.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, gm_px.data(), kW * 4u,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        float gp_d = 0, gp_s = 0, gm_d = 0, gm_s = 0;
        run_fol_case(gbuf0_gp.Get(), gbuf1_grass4.Get(), true, 30, &gp_d, &gp_s);
        run_fol_case(gbuf0_gm.Get(), gbuf1_grass4.Get(), true, 31, &gm_d, &gm_s);
        std::printf("  [RtSun Test15g] grass(wrap=4) transmittance NoL=0 continuity: +0.02=%.4f -0.02=%.4f (exp ~0.444)\n",
                    gp_d, gm_d);
        Check(gp_d > 0.40f && gm_d > 0.40f && std::fabs(gp_d - gm_d) < 0.025f,
              "RtSun Test15g grass transmittance is smooth across NoL=0 with zero black terminator crease");
      }
    }
  }

  // --- Test 10: RtTlasAdd sticky_native_ retention preserves InstanceMask & never forces non-opaque/ignore opaque ---
  {
    auto blas_anchor = MakeQuadBlas(-50.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);  // far below receiver
    auto blas_ao_only = MakeQuadBlas(20.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);
    auto blas_ignore = MakeQuadBlas(20.0f, /*opaque_geom=*/false, /*front_to_up_ray=*/true);
    auto blas_solid = MakeQuadBlas(20.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);

    D3D12_RAYTRACING_INSTANCE_DESC anchor = MakeInst(blas_anchor.blas.Get(), 0x03u,
                                                     D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE);
    const float cam[3] = {0.0f, 4.0f, 0.0f};

    auto RunStickyCase = [&](const char* label, const D3D12_RAYTRACING_INSTANCE_DESC& cand, bool mark_opaque_hs,
                             uint32_t expected_sticky, float expected_diff, uint64_t base_frame, bool native_only = false) {
      erdlss::RtTlasAdd tlas_add;
      auto result = fx.MakeBuffer(65536, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      const erdlss::RtTlasTarget target{result->GetGPUVirtualAddress(), result->GetDesc().Width};
      erdlss::RtPropBlas prop_blas;
      tlas_add.OnNativeBlasBuilt(cand.AccelerationStructure, /*is_static=*/true);
      hit_scene.SetOpaqueBlasForTest(cand.AccelerationStructure, mark_opaque_hs);

      const D3D12_RAYTRACING_INSTANCE_DESC f0[2] = {anchor, cand};
      erdlss::PreparedTlasBuild prep0;
      tlas_add.PrepareFromInstances(fx.dev5.Get(), f0, 2, base_frame, cam, true, &prep0, &prop_blas, &hit_scene, target);

      // ER drops `cand` on frame + 2 -> check what RtTlasAdd emits in its expanded TLAS and trace with RtSun!
      erdlss::PreparedTlasBuild prep1;
      const bool built = tlas_add.PrepareFromInstances(fx.dev5.Get(), &anchor, 1, base_frame + 2, cam, true, &prep1,
                                                       &prop_blas, &hit_scene, target);
      Check(tlas_add.last_sticky_count.load() == expected_sticky,
            (std::string("RtTlasAdd sticky_native count matches expected for ") + label).c_str());

      Check(built && prep1.has_tlas_change && prep1.tlas_desc.DestAccelerationStructureData == target.va &&
                prep1.total_count == 1 + expected_sticky && hit_scene.last_inst_count.load() == prep1.total_count,
            "shared TLAS and material table agree after ER culls the wall");
      {
        Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)),
              "RtSun Test10 sticky TLAS build reset");
        fx.cmd->BuildRaytracingAccelerationStructure(&prep1.tlas_desc, 0, nullptr);
        const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(result.Get());
        fx.cmd->ResourceBarrier(1, &uav);
        hit_scene.BakePendingMaterials(fx.cmd.Get(), base_frame + 2);
        Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), base_frame + 2), "RtSun Test10 EmitGpuTableUpload");
        std::vector<erdlss::RtAlphaMeta> alphas(prep1.total_count);
        Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), alphas.data(), prep1.total_count, base_frame + 2),
              "RtSun Test10 UploadAlphaMetasForTest");
        Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test10 sticky TLAS build close");
        ID3D12CommandList* cl = fx.cmd.Get();
        fx.queue->ExecuteCommandLists(1, &cl);
        fx.WaitQueue(fx.queue.Get());
      }

      // Upload ER shadow mask opposite to expected_diff to prove RtSun traced the retained TLAS directly.
      const float opp_er = expected_diff > 0.5f ? 0.0f : 1.0f;
      mask_px.assign(kW * kH, PackRgba8(1.0f, 1.0f, 1.0f, opp_er));
      UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)),
            "RtSun Test10 trace reset");
      fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
      fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
      auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
      in.frame = base_frame + 2;
      in.active_width = kW;
      in.active_height = kH;
      in.trace_visibility = true;
      in.max_ray_dist = 500.0f;
      in.tlas_va = target.va;
      in.native_instances_only = native_only;
      in.tlas_frame = base_frame + 2;
      in.hit_scene = &hit_scene;
      Check(rt_sun.Run(fx.cmd.Get(), in) && rt_sun.last_was_traced.load(), "RtSun Test10 trace Run succeeds");
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test10 trace close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);

      const float dd = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
      std::printf("  [RtSun Test10] %s (retained=%u) diffDelta=%.4f (expected %.2f)\n", label, expected_sticky, dd,
                  expected_diff);
      Check(std::fabs(dd - expected_diff) < 0.02f,
            (std::string("RtSun Test10 sun visibility matches for ") + label).c_str());
      prop_blas.Shutdown();
      tlas_add.Shutdown();
    };

    // 10a: AO-only (mask 0x01, FORCE_OPAQUE): retained as AO-only -> direct sun stays LIT!
    RunStickyCase("retained AO-only (0x01)",
                  MakeInst(blas_ao_only.blas.Get(), 0x01u, D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE),
                  /*mark_opaque_hs=*/true, /*expected_sticky=*/1u, /*expected_diff=*/0.96f, 30);

    // 10b: Non-opaque / HitGroup_Ignore (mask 0x02, Flags=NONE, not verified opaque): NEVER forced opaque -> LIT!
    RunStickyCase("unverified alpha-ignored (0x02)",
                  MakeInst(blas_ignore.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_NONE),
                  /*mark_opaque_hs=*/false, /*expected_sticky=*/0u, /*expected_diff=*/0.96f, 40);

    // 10c: Verified opaque sun-casting wall (mask 0x02, IsKnownOpaqueBlas=true): retained -> casts shadow (0.00)!
    RunStickyCase("retained opaque wall (0x02)",
                  MakeInst(blas_solid.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_NONE),
                  /*mark_opaque_hs=*/true, /*expected_sticky=*/1u, /*expected_diff=*/0.00f, 50);
    RunStickyCase("native-only rays skip retained wall",
                  MakeInst(blas_solid.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_NONE),
                  true, 1u, 0.96f, 55, /*native_only=*/true);
  }

  // --- Test 11: physical 0.53 deg solar-disk penumbra, R2 convergence, contact hardening & 0 deg parity ---
  {
    auto MakeHalfPlaneBlas = [&](float height_y) -> BlockerBlas {
      BlockerBlas b;
      // Front-facing to +Y sun ray, covering x in [0, +10] (sharp knife edge along x = 0).
      const float verts[18] = {
          0.0f, height_y, -10.0f, 10.0f, height_y, -10.0f, 10.0f, height_y, 10.0f,
          0.0f, height_y, -10.0f, 10.0f, height_y,  10.0f,  0.0f, height_y, 10.0f,
      };
      b.vb = fx.MakeBuffer(sizeof(verts), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* mv = nullptr;
      Check(SUCCEEDED(b.vb->Map(0, nullptr, &mv)), "RtSun Test11 map vb");
      std::memcpy(mv, verts, sizeof(verts));
      b.vb->Unmap(0, nullptr);

      D3D12_RAYTRACING_GEOMETRY_DESC g = {};
      g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
      g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
      g.Triangles.VertexBuffer = {b.vb->GetGPUVirtualAddress(), 12};
      g.Triangles.VertexCount = 6;
      g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;

      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi = {};
      bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
      bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
      bi.NumDescs = 1;
      bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      bi.pGeometryDescs = &g;
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bp = {};
      fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&bi, &bp);
      b.blas = fx.MakeBuffer(bp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto scr = fx.MakeBuffer(bp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test11 BLAS");
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
      bd.DestAccelerationStructureData = b.blas->GetGPUVirtualAddress();
      bd.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
      bd.Inputs = bi;
      fx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
      const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(b.blas.Get());
      fx.cmd->ResourceBarrier(1, &uav);
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test11 BLAS close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());

      erdlss::BlasGeomSrc src_geom = {};
      src_geom.vb_va = b.vb->GetGPUVirtualAddress();
      src_geom.vb_stride = 12;
      src_geom.is_static = true;
      hit_scene.RegisterNativeBlas(b.blas->GetGPUVirtualAddress(), &src_geom, 1);
      return b;
    };

    auto MeasurePenumbra = [&](ID3D12Resource* blas, float diam_deg, uint32_t num_frames, uint64_t base_frame,
                               float out_vis[16]) {
      D3D12_RAYTRACING_INSTANCE_DESC inst = MakeInst(blas, 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE);
      auto inst_buf = fx.MakeBuffer(sizeof(inst), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* mi = nullptr;
      Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun Test11 map inst");
      std::memcpy(mi, &inst, sizeof(inst));
      inst_buf->Unmap(0, nullptr);

      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
      ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
      ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
      ti.NumDescs = 1;
      ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
      fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);
      auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

      Check(hit_scene.BuildFrameGeometryTable(base_frame, &inst, 1u, nullptr), "RtSun Test11 BuildFrameGeometryTable");
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test11 TLAS");
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
      td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
      td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
      td.Inputs = ti;
      fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
      const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
      fx.cmd->ResourceBarrier(1, &uav);
      hit_scene.BakePendingMaterials(fx.cmd.Get(), base_frame);
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), base_frame), "RtSun Test11 EmitGpuTableUpload");
      erdlss::RtAlphaMeta am = {};
      Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), &am, 1u, base_frame), "RtSun Test11 UploadAlpha");
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test11 TLAS close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());

      for (int x = 0; x < 16; ++x) out_vis[x] = 0.0f;
      // Accumulate `num_frames` consecutive R2 frames in one additive clear-free RT[0] batch!
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test11 accum");
      const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      fx.cmd->ClearRenderTargetView(rtv0, zero, 0, nullptr);
      fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);
      for (uint32_t f = 0; f < num_frames; ++f) {
        auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
        in.inv_proj[0] = 0.10f;  // spans posWorld.x in [-0.40 m, +0.40 m] across 16 pixels
        in.frame = base_frame + f;
        in.active_width = kW;
        in.active_height = kH;
        in.angular_diameter_deg = diam_deg;
        in.trace_visibility = true;
        in.max_ray_dist = 500.0f;
        in.tlas_va = tlas->GetGPUVirtualAddress();
        in.tlas_frame = base_frame;
        in.hit_scene = &hit_scene;
        Check(rt_sun.Run(fx.cmd.Get(), in), "RtSun Test11 frame Run");
      }
      Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test11 accum close");
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
      const float inv_norm = 1.0f / (static_cast<float>(num_frames) * 0.96f);
      for (int x = 0; x < 16; ++x) {
        // Average rows 4..11 to smooth per-pixel Cranley-Patterson offsets cleanly.
        float sum = 0.0f;
        for (int y = 4; y < 12; ++y) sum += diff[(y * kW + x) * 4];
        out_vis[x] = (sum / 8.0f) * inv_norm;
      }
    };

    auto blas_far60 = MakeHalfPlaneBlas(60.0f);  // 0.53 deg half-penumbra = 0.2775 m (spans x in [-0.28, +0.28])
    auto blas_near3 = MakeHalfPlaneBlas(3.0f);   // 0.53 deg half-penumbra = 0.0139 m (contact hardened!)

    float vis_soft[16], vis_near[16], vis_hard[16];
    MeasurePenumbra(blas_far60.blas.Get(), 0.53f, 32u, 100, vis_soft);
    MeasurePenumbra(blas_near3.blas.Get(), 0.53f, 32u, 200, vis_near);
    MeasurePenumbra(blas_far60.blas.Get(), 0.00f, 1u, 300, vis_hard);

    std::printf("  [RtSun Penumbra] 0.53 deg @60m: x0=%.3f x5=%.3f x7=%.3f x8=%.3f x10=%.3f x15=%.3f\n",
                vis_soft[0], vis_soft[5], vis_soft[7], vis_soft[8], vis_soft[10], vis_soft[15]);
    std::printf("  [RtSun Penumbra] 0.53 deg @3m:  x0=%.3f x5=%.3f x10=%.3f x15=%.3f | 0.00 deg @60m: x7=%.3f x8=%.3f\n",
                vis_near[0], vis_near[5], vis_near[10], vis_near[15], vis_hard[7], vis_hard[8]);

    // Far 60 m with 0.53 deg sun: smooth monotonic penumbra from 1.00 (lit) -> ~0.75 -> ~0.25 -> 0.00 (shadow).
    Check(vis_soft[0] > 0.98f && vis_soft[15] < 0.02f,
          "RtSun penumbra 0.53 deg penumbra reaches full lit and full shadow outside cone");
    Check(vis_soft[5] > 0.60f && vis_soft[5] < 0.92f && vis_soft[10] > 0.08f && vis_soft[10] < 0.40f &&
              vis_soft[5] > vis_soft[7] && vis_soft[7] > vis_soft[8] && vis_soft[8] > vis_soft[10],
          "RtSun penumbra 0.53 deg @60m produces smooth monotonic physical penumbra");
    // Contact hardening at 3 m: x5 (-12.5 cm) and x10 (+12.5 cm) snap to crisp 1.00 / 0.00!
    Check(vis_near[5] > 0.98f && vis_near[10] < 0.02f,
          "RtSun penumbra 0.53 deg @3m naturally contact-hardens shadows");
    // 0.00 deg hard mode at 60 m: razor-sharp binary step right at x=0 (x7 lit, x8 shadowed).
    Check(vis_hard[7] > 0.98f && vis_hard[8] < 0.02f,
          "RtSun penumbra 0.00 deg produces exact hard shadow parity");
    Check(rt_sun.TracedRecently(300) && !rt_sun.TracedRecently(310),
          "RtSun::TracedRecently reports active within 3-frame window and expires cleanly");
  }

  // --- Test 12: er_sun_skipped=true edge cases (solid blocker behind unresolved card + stale t32.a fallback guard) ---
  {
    auto blas_unres = MakeQuadBlas(20.0f, /*opaque_geom=*/false, /*front_to_up_ray=*/true);
    auto blas_wall = MakeQuadBlas(40.0f, /*opaque_geom=*/true, /*front_to_up_ray=*/true);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts = {
        MakeInst(blas_unres.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE),
        MakeInst(blas_wall.blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE),
    };
    auto inst_buf = fx.MakeBuffer(insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mi = nullptr;
    Check(SUCCEEDED(inst_buf->Map(0, nullptr, &mi)), "RtSun Test12 map insts");
    std::memcpy(mi, insts.data(), insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    inst_buf->Unmap(0, nullptr);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
    ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    ti.NumDescs = 2;
    ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    ti.InstanceDescs = inst_buf->GetGPUVirtualAddress();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
    fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);
    auto tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto scr = fx.MakeBuffer(tp.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    Check(hit_scene.BuildFrameGeometryTable(400, insts.data(), 2u, nullptr), "RtSun Test12 BuildFrameGeometryTable");
    // Put stale 0.0 in t32.a so we verify stale t32.a is never read when er_sun_skipped=true.
    mask_px.assign(kW * kH, PackRgba8(0.0f, 0.0f, 0.0f, 0.0f));
    UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test12 reset");
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
    td.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
    td.ScratchAccelerationStructureData = scr->GetGPUVirtualAddress();
    td.Inputs = ti;
    fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
    const D3D12_RESOURCE_BARRIER uav = erdlss::UavBarrier(tlas.Get());
    fx.cmd->ResourceBarrier(1, &uav);
    hit_scene.BakePendingMaterials(fx.cmd.Get(), 400);
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 400), "RtSun Test12 EmitGpuTableUpload");
    erdlss::RtAlphaMeta ams[2] = {};
    ams[0].packed0 = erdlss::RtAlphaMeta::kFlagUnresolved;
    ams[1].packed0 = 0u;  // opaque wall behind unresolved card
    Check(hit_scene.UploadAlphaMetasForTest(fx.cmd.Get(), ams, 2u, 400), "RtSun Test12 UploadAlpha");

    // 12a: Unresolved card at y=20m in front of solid wall at y=40m -> continues tracing & shadows cleanly (0.00)!
    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
    auto in = MakeBaseInputs(/*drop_fill=*/true, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
    in.frame = 400;
    in.active_width = kW;
    in.active_height = kH;
    in.trace_visibility = true;
    in.er_sun_skipped = true;
    in.tlas_va = tlas->GetGPUVirtualAddress();
    in.tlas_frame = 400;
    in.hit_scene = &hit_scene;
    Check(rt_sun.Run(fx.cmd.Get(), in) && rt_sun.last_was_traced.load(), "RtSun Test12a Run");
    Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test12a close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
    const float dd_behind = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun Fallback] Test12a solid wall behind unresolved card diffDelta=%.4f (expected 0.00)\n", dd_behind);
    Check(std::fabs(dd_behind) < 1e-4f,
          "RtSun er_sun_skipped continues past unresolved card and catches solid blocker behind it");

    // 12b: Traced path unavailable (tlas_va=0) on a frame where er_sun_skipped=true -> ignores stale t32.a=0 (0.96)!
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test12b reset");
    fx.cmd->ClearRenderTargetView(rtv0, kBaseDiff, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, kBaseSpec, 0, nullptr);
    in.tlas_va = 0;
    in.frame = 401;
    Check(rt_sun.Run(fx.cmd.Get(), in) && !rt_sun.last_was_traced.load(), "RtSun Test12b fallback Run");
    Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test12b close");
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &diff);
    const float dd_stale = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun Fallback] Test12b non-traced fallback with er_sun_skipped diffDelta=%.4f (expected ~0.96)\n",
                dd_stale);
    Check(std::fabs(dd_stale - 0.96f) < 0.02f,
          "RtSun non-traced fallback ignores stale t32.a when ER sun raygen was skipped");
  }

  // --- Test 16: Full directional light-group routing (groups 0, 1, 2, 4 + out-of-range fallback + native fill parity) ---
  {
    ErDirLightSetCpu groups[5] = {};
    // Group 0 (World): white sun, no supplementary fill.
    groups[0].vec[0][1] = 1.0f;
    groups[0].col[0][0] = kPi;
    groups[0].col[0][1] = kPi;
    groups[0].col[0][2] = kPi;

    // Group 1 (Character): green sun + 0.05 RGB overhead fill (Light 2, bLocalLight.x = 1).
    groups[1].vec[0][1] = 1.0f;
    groups[1].col[0][0] = 0.5f * kPi;
    groups[1].col[0][1] = 1.5f * kPi;
    groups[1].col[0][2] = 0.5f * kPi;
    groups[1].vec[2][1] = 1.0f;
    groups[1].col[2][0] = 0.05f * kPi;
    groups[1].col[2][1] = 0.05f * kPi;
    groups[1].col[2][2] = 0.05f * kPi;
    groups[1].b_local_light[0] = 1u;

    // Group 2 (Player): red sun + 0.05 RGB overhead fill (Light 2) + 0.015 RGB camera-relative fill (Light 3).
    groups[2].vec[0][1] = 1.0f;
    groups[2].col[0][0] = 1.5f * kPi;
    groups[2].col[0][1] = 0.5f * kPi;
    groups[2].col[0][2] = 0.5f * kPi;
    groups[2].vec[2][1] = 1.0f;
    groups[2].col[2][0] = 0.05f * kPi;
    groups[2].col[2][1] = 0.05f * kPi;
    groups[2].col[2][2] = 0.05f * kPi;
    groups[2].vec[3][1] = 1.0f;
    groups[2].col[3][0] = 0.015f * kPi;
    groups[2].col[3][1] = 0.015f * kPi;
    groups[2].col[3][2] = 0.015f * kPi;
    groups[2].b_local_light[0] = 1u;
    groups[2].b_local_light[1] = 1u;

    // Group 4 (Active extra ER group): blue sun + distinct cyan fill (Light 2).
    groups[4].vec[0][1] = 1.0f;
    groups[4].col[0][0] = 0.25f * kPi;
    groups[4].col[0][1] = 0.50f * kPi;
    groups[4].col[0][2] = 2.00f * kPi;
    groups[4].vec[2][1] = 1.0f;
    groups[4].col[2][0] = 0.02f * kPi;
    groups[4].col[2][1] = 0.08f * kPi;
    groups[4].col[2][2] = 0.12f * kPi;
    groups[4].b_local_light[0] = 1u;

    constexpr uint32_t kMultiCbSize = 1280u;  // 5 * 224 = 1120 <= 1280 (exact 5 valid records)
    auto multi_cb = fx.MakeBuffer(kMultiCbSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mp = nullptr;
    Check(SUCCEEDED(multi_cb->Map(0, nullptr, &mp)), "RtSun Test16 map multi cbLight");
    std::memset(mp, 0, kMultiCbSize);
    std::memcpy(mp, groups, sizeof(groups));
    multi_cb->Unmap(0, nullptr);

    // Encode rows by light group ID in GBuffer2.a: y=2->0, y=4->1, y=6->2, y=8->4, y=10->7 (out-of-range).
    std::vector<uint32_t> g2_multi(kW * kH, PackRgba8(1.0f, 1.0f, 1.0f, 0.0f));
    for (uint32_t x = 0; x < kW; ++x) {
      g2_multi[2 * kW + x] = PackRgba8(1.0f, 1.0f, 1.0f, 0.0f / 255.0f);
      g2_multi[4 * kW + x] = PackRgba8(1.0f, 1.0f, 1.0f, 1.0f / 255.0f);
      g2_multi[6 * kW + x] = PackRgba8(1.0f, 1.0f, 1.0f, 2.0f / 255.0f);
      g2_multi[8 * kW + x] = PackRgba8(1.0f, 1.0f, 1.0f, 4.0f / 255.0f);
      g2_multi[10 * kW + x] = PackRgba8(1.0f, 1.0f, 1.0f, 7.0f / 255.0f);
    }
    auto gbuf2_multi = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
    UploadTex2D(fx, gbuf2_multi.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_multi.data(), kW * 4u,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    // 16a: Occluded sun (t32.a = 0), shadow_color = (1,1,1), drop_fake_fill = false -> exact native ER fill parity!
    mask_px.assign(kW * kH, PackRgba8(1.0f, 1.0f, 1.0f, 0.0f));
    UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto in = MakeBaseInputs(/*drop_fill=*/false, /*pre_exp=*/1.0f, 1.0f, 1.0f, kW, kH);
    in.cb_light_va = multi_cb->GetGPUVirtualAddress();
    in.cb_light_size = kMultiCbSize;
    in.gbuf2 = gbuf2_multi.Get();
    in.shadow_color[0] = 1.0f;
    in.shadow_color[1] = 1.0f;
    in.shadow_color[2] = 1.0f;
    in.frame = 420;
    RunPass(in, &diff, &spec);

    auto px_d = [&](uint32_t y, uint32_t c) { return diff[(y * kW + 8) * 4 + c] - kBaseDiff[c]; };
    std::printf(
        "  [RtSun Test16a] native fills (drop_fill=false): g0=%.4f g1=%.4f g2=%.4f g4=(%.3f,%.3f,%.3f) g7(oob)=%.4f\n",
        px_d(2, 0), px_d(4, 0), px_d(6, 0), px_d(8, 0), px_d(8, 1), px_d(8, 2), px_d(10, 0));
    Check(std::fabs(px_d(2, 0)) < 1e-4f, "RtSun group 0 (world) has zero supplementary fill");
    Check(std::fabs(px_d(4, 0) - 0.05f) < 1e-3f && std::fabs(px_d(4, 1) - 0.05f) < 1e-3f,
          "RtSun group 1 (character) preserves 0.05 RGB overhead fill");
    Check(std::fabs(px_d(6, 0) - 0.065f) < 1e-3f && std::fabs(px_d(6, 1) - 0.065f) < 1e-3f,
          "RtSun group 2 (player) preserves 0.05 overhead + 0.015 camera-relative fill");
    Check(std::fabs(px_d(8, 0) - 0.02f) < 1e-3f && std::fabs(px_d(8, 1) - 0.08f) < 1e-3f &&
              std::fabs(px_d(8, 2) - 0.12f) < 1e-3f,
          "RtSun group 4 preserves distinct supplementary directional fill");
    Check(std::fabs(px_d(10, 0)) < 1e-4f, "RtSun out-of-range group 7 safely falls back to group 0");

    // 16b: Lit sun (t32.a = 1), drop_fake_fill = true -> distinct group primary suns for 0, 1, 2, 4 & fallback for 7!
    mask_px.assign(kW * kH, PackRgba8(0.0f, 0.0f, 0.0f, 1.0f));
    UploadTex2D(fx, shadow_ao.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, mask_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    in.drop_fake_fill = true;
    in.frame = 421;
    RunPass(in, &diff, &spec);
    std::printf("  [RtSun Test16b] group suns (drop_fill=true): g2=(%.3f,%.3f,%.3f) g4=(%.3f,%.3f,%.3f) g7=(%.3f,%.3f,%.3f)\n",
                px_d(6, 0), px_d(6, 1), px_d(6, 2), px_d(8, 0), px_d(8, 1), px_d(8, 2),
                px_d(10, 0), px_d(10, 1), px_d(10, 2));
    Check(std::fabs(px_d(6, 0) - 1.44f) < 0.02f && std::fabs(px_d(6, 1) - 0.48f) < 0.02f,
          "RtSun routes group 2 primary sun to g_dirLight[2]");
    Check(std::fabs(px_d(8, 0) - 0.24f) < 0.02f && std::fabs(px_d(8, 2) - 1.92f) < 0.03f,
          "RtSun routes group 4 primary sun to g_dirLight[4]");
    Check(std::fabs(px_d(10, 0) - 0.96f) < 0.02f && std::fabs(px_d(10, 2) - 0.96f) < 0.02f,
          "RtSun out-of-range group 7 routes safely to group 0 primary sun");

    // 16c: Undersized cbLight (< 224 B) is rejected cleanly before dispatch.
    in.cb_light_size = 128u;
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtSun Test16c reset");
    Check(!rt_sun.Run(fx.cmd.Get(), in), "RtSun rejects undersized cb_light_size (< 224 B)");
    Check(SUCCEEDED(fx.cmd->Close()), "RtSun Test16c close");
  }

  // --- Test 17: Dense foliage canopy (>24 transparent non-opaque cards) must NOT abort and leak sunlight ---
  {
    std::vector<BlockerBlas> cards;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts;
    std::vector<erdlss::RtAlphaMeta> alphas;
    for (int k = 0; k < 30; ++k) {
      cards.push_back(MakeQuadBlas(10.0f + static_cast<float>(k), /*opaque_geom=*/false, /*front_to_up_ray=*/true));
      insts.push_back(MakeInst(cards.back().blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE));
      erdlss::RtAlphaMeta am = {};
      am.packed0 = 3u;  // transparent / HitGroup_Ignore
      alphas.push_back(am);
    }
    // 17a: 30 transparent cards alone -> stays unoccluded (diffDelta ~0.96).
    BuildSceneAndTrace(insts, alphas, 422, /*er_mask_alpha=*/0.0f, /*dbg=*/0, &diff, nullptr, /*er_sun_skipped=*/true);
    const float dd_open = diff[(8 * kW + 8) * 4] - kBaseDiff[0];

    // 17b: Add a solid non-opaque blocker at y = 45 m behind all 30 transparent cards -> MUST shadow (diffDelta = 0.00)!
    cards.push_back(MakeQuadBlas(45.0f, /*opaque_geom=*/false, /*front_to_up_ray=*/true));
    insts.push_back(MakeInst(cards.back().blas.Get(), 0x02u, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE));
    erdlss::RtAlphaMeta solid_am = {};
    alphas.push_back(solid_am);
    BuildSceneAndTrace(insts, alphas, 423, /*er_mask_alpha=*/1.0f, /*dbg=*/0, &diff, nullptr, /*er_sun_skipped=*/true);
    const float dd_blocked = diff[(8 * kW + 8) * 4] - kBaseDiff[0];
    std::printf("  [RtSun Test17] 30 transparent cards: open=%.4f (exp ~0.96), behindBlocker=%.4f (exp 0.00)\n",
                dd_open, dd_blocked);
    Check(std::fabs(dd_open - 0.96f) < 0.02f, "RtSun passes cleanly through 30 transparent foliage cards");
    Check(std::fabs(dd_blocked) < 1e-4f,
          "RtSun catches solid blocker behind 30 transparent foliage cards without aborting to lit");
  }

  hit_scene.Shutdown();
  rt_sun.Shutdown();
  fx.CheckNoD3dErrors("RtSun (ER visibility + DXR 1.1 sun + fallback)");
}

}  // namespace erdlss_test
