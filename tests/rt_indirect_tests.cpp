// DXR 1.1 GPU regression tests for Full-Res RTAO, RT GGX Reflections & Screen History (RtIndirect).
// Verifies: gold mirror sky reflection, matte roughness cutoff, DLSS-RR SpecularHitDistance,
// off-screen sunlit shared RT materials, off-screen torch-lit local lights, sealed-cave sky rejection,
// RtSurfaceCache metallic specular + t8 emission survival (and clean use_surface_cache=false bypass),
// Layer 1 Screen History reprojection across a +32 m floating-origin snap, and RrGuides::PatchSkyAlbedo.
// SPDX-License-Identifier: MIT

#include "rt_test_fixture.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "d3d12_util.hpp"
#include "rr_guides.hpp"
#include "rt_envmap.hpp"
#include "rt_hit_scene.hpp"
#include "rt_indirect.hpp"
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
        "RtIndirect test create tex2d");
  return res;
}

void UploadTex2D(RtTestFixture& fx, ID3D12Resource* dst, uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* src,
                 uint32_t src_row_pitch, D3D12_RESOURCE_STATES final_state) {
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(src_row_pitch));
  auto up = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(up->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtIndirect test map upload");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(mapped + static_cast<size_t>(y) * aligned_pitch,
                static_cast<const uint8_t*>(src) + static_cast<size_t>(y) * src_row_pitch, src_row_pitch);
  }
  up->Unmap(0, nullptr);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect test upload reset");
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
  const auto b = erdlss::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, final_state);
  fx.cmd->ResourceBarrier(1, &b);
  Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect test upload close");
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

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect test rb reset");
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
  Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect test rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h * 4u, 0.0f);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtIndirect test map rb");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(out->data() + static_cast<size_t>(y) * w * 4u, mapped + static_cast<size_t>(y) * aligned_pitch,
                row_bytes);
  }
  rb->Unmap(0, nullptr);
}

void ReadbackRgba8(RtTestFixture& fx, ID3D12Resource* src, uint32_t w, uint32_t h,
                   D3D12_RESOURCE_STATES cur_state, std::vector<uint8_t>* out) {
  const uint32_t row_bytes = w * 4u;
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(row_bytes));
  auto rb = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_READBACK,
                          D3D12_RESOURCE_STATE_COPY_DEST);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RrGuides RGBA8 rb reset");
  const auto to_src = erdlss::Transition(src, cur_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  fx.cmd->ResourceBarrier(1, &to_src);
  D3D12_TEXTURE_COPY_LOCATION dloc = {};
  dloc.pResource = rb.Get();
  dloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dloc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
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
  Check(SUCCEEDED(fx.cmd->Close()), "RrGuides RGBA8 rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h * 4u, 0u);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RrGuides RGBA8 map rb");
  for (uint32_t y = 0; y < h; ++y) {
    std::memcpy(out->data() + static_cast<size_t>(y) * row_bytes, mapped + static_cast<size_t>(y) * aligned_pitch,
                row_bytes);
  }
  rb->Unmap(0, nullptr);
}

float HalfToFloat(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x3FFu;
  uint32_t f = 0;
  if (e == 0) {
    if (m != 0) {
      float v = std::ldexp(static_cast<float>(m), -24);
      return (s != 0) ? -v : v;
    }
    f = s;
  } else if (e == 31) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + 112u) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

void ReadbackR16F(RtTestFixture& fx, ID3D12Resource* src, uint32_t w, uint32_t h,
                  D3D12_RESOURCE_STATES cur_state, std::vector<float>* out) {
  const uint32_t row_bytes = w * 2u;
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(row_bytes));
  auto rb = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_READBACK,
                          D3D12_RESOURCE_STATE_COPY_DEST);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect R16F rb reset");
  const auto to_src = erdlss::Transition(src, cur_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  fx.cmd->ResourceBarrier(1, &to_src);
  D3D12_TEXTURE_COPY_LOCATION dloc = {};
  dloc.pResource = rb.Get();
  dloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dloc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16_FLOAT;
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
  Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect R16F rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h, 0.0f);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtIndirect R16F map rb");
  for (uint32_t y = 0; y < h; ++y) {
    const auto* row = reinterpret_cast<const uint16_t*>(mapped + static_cast<size_t>(y) * aligned_pitch);
    for (uint32_t x = 0; x < w; ++x) (*out)[static_cast<size_t>(y) * w + x] = HalfToFloat(row[x]);
  }
  rb->Unmap(0, nullptr);
}

void ReadbackRgba16F(RtTestFixture& fx, ID3D12Resource* src, uint32_t w, uint32_t h,
                     D3D12_RESOURCE_STATES cur_state, std::vector<float>* out) {
  const uint32_t row_bytes = w * 8u;
  const uint32_t aligned_pitch = static_cast<uint32_t>(erdlss::AlignUp256(row_bytes));
  auto rb = fx.MakeBuffer(static_cast<UINT64>(aligned_pitch) * h, D3D12_HEAP_TYPE_READBACK,
                          D3D12_RESOURCE_STATE_COPY_DEST);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect RGBA16F rb reset");
  const auto to_src = erdlss::Transition(src, cur_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  fx.cmd->ResourceBarrier(1, &to_src);
  D3D12_TEXTURE_COPY_LOCATION dloc = {};
  dloc.pResource = rb.Get();
  dloc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dloc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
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
  Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect RGBA16F rb close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());

  out->assign(static_cast<size_t>(w) * h * 4u, 0.0f);
  uint8_t* mapped = nullptr;
  Check(SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped))), "RtIndirect RGBA16F map rb");
  for (uint32_t y = 0; y < h; ++y) {
    const auto* row = reinterpret_cast<const uint16_t*>(mapped + static_cast<size_t>(y) * aligned_pitch);
    for (uint32_t x = 0; x < w * 4u; ++x) (*out)[static_cast<size_t>(y) * w * 4u + x] = HalfToFloat(row[x]);
  }
  rb->Unmap(0, nullptr);
}

struct QuadTlas {
  ComPtr<ID3D12Resource> vb;
  ComPtr<ID3D12Resource> blas;
  ComPtr<ID3D12Resource> tlas;
  ComPtr<ID3D12Resource> inst_buf;
  D3D12_RAYTRACING_INSTANCE_DESC inst_desc = {};
};

QuadTlas BuildMeshTlas(RtTestFixture& fx, const float* verts, uint32_t vert_count, uint8_t extra_flags = 0u,
                       uint8_t instance_mask = 0x03u) {
  QuadTlas qt;
  const size_t bytes = static_cast<size_t>(vert_count) * 3u * sizeof(float);
  qt.vb = fx.MakeBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  void* mv = nullptr;
  Check(SUCCEEDED(qt.vb->Map(0, nullptr, &mv)), "RtIndirect map vb");
  std::memcpy(mv, verts, bytes);
  qt.vb->Unmap(0, nullptr);

  D3D12_RAYTRACING_GEOMETRY_DESC g = {};
  g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
  g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
  g.Triangles.VertexBuffer = {qt.vb->GetGPUVirtualAddress(), 12};
  g.Triangles.VertexCount = vert_count;
  g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi = {};
  bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  bi.NumDescs = 1;
  bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  bi.pGeometryDescs = &g;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bp = {};
  fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&bi, &bp);
  qt.blas = fx.MakeBuffer(bp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

  qt.inst_desc = {};
  qt.inst_desc.Transform[0][0] = 1.0f;
  qt.inst_desc.Transform[1][1] = 1.0f;
  qt.inst_desc.Transform[2][2] = 1.0f;
  qt.inst_desc.InstanceMask = instance_mask;
  qt.inst_desc.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE | extra_flags;
  qt.inst_desc.AccelerationStructure = qt.blas->GetGPUVirtualAddress();
  qt.inst_buf = fx.MakeBuffer(sizeof(qt.inst_desc), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  void* mi = nullptr;
  Check(SUCCEEDED(qt.inst_buf->Map(0, nullptr, &mi)), "RtIndirect map inst");
  std::memcpy(mi, &qt.inst_desc, sizeof(qt.inst_desc));
  qt.inst_buf->Unmap(0, nullptr);

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti = {};
  ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  ti.NumDescs = 1;
  ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  ti.InstanceDescs = qt.inst_buf->GetGPUVirtualAddress();
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tp = {};
  fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&ti, &tp);
  qt.tlas = fx.MakeBuffer(tp.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

  auto scratch = fx.MakeBuffer((std::max)(bp.ScratchDataSizeInBytes, tp.ScratchDataSizeInBytes) + 256u,
                               D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect build AS reset");
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
  bd.DestAccelerationStructureData = qt.blas->GetGPUVirtualAddress();
  bd.Inputs = bi;
  bd.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
  fx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
  const auto u1 = erdlss::UavBarrier(qt.blas.Get());
  fx.cmd->ResourceBarrier(1, &u1);
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td = {};
  td.DestAccelerationStructureData = qt.tlas->GetGPUVirtualAddress();
  td.Inputs = ti;
  td.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
  fx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
  const auto u2 = erdlss::UavBarrier(qt.tlas.Get());
  fx.cmd->ResourceBarrier(1, &u2);
  Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect build AS close");
  ID3D12CommandList* cl = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &cl);
  fx.WaitQueue(fx.queue.Get());
  return qt;
}

QuadTlas BuildQuadTlas(RtTestFixture& fx, float x0, float x1, float z0, float z1, float y) {
  const float verts[18] = {
      x0, y, z0, x1, y, z0, x1, y, z1,
      x0, y, z0, x1, y, z1, x0, y, z1,
  };
  return BuildMeshTlas(fx, verts, 6u);
}

QuadTlas BuildSealedBoxTlas(RtTestFixture& fx, float x0, float x1, float y0, float y1, float z0, float z1) {
  std::vector<float> v;
  auto push_quad = [&](float ax, float ay, float az, float bx, float by, float bz, float cx, float cy, float cz,
                       float dx, float dy, float dz) {
    const float q[18] = {ax, ay, az, bx, by, bz, cx, cy, cz, ax, ay, az, cx, cy, cz, dx, dy, dz};
    v.insert(v.end(), q, q + 18);
  };
  push_quad(x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1);  // ceiling
  push_quad(x0, y0, z0, x0, y0, z1, x1, y0, z1, x1, y0, z0);  // floor
  push_quad(x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0);  // -Z wall
  push_quad(x0, y0, z1, x0, y1, z1, x1, y1, z1, x1, y0, z1);  // +Z wall
  push_quad(x0, y0, z0, x0, y1, z0, x0, y1, z1, x0, y0, z1);  // -X wall
  push_quad(x1, y0, z0, x1, y0, z1, x1, y1, z1, x1, y1, z0);  // +X wall
  return BuildMeshTlas(fx, v.data(), static_cast<uint32_t>(v.size() / 3u),
                       D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE);
}

void ComputeMeanRect(const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1,
                     double* out_r, double* out_g, double* out_b) {
  double r = 0.0, g = 0.0, b = 0.0;
  const uint32_t count = (x1 - x0) * (y1 - y0);
  for (uint32_t y = y0; y < y1; ++y) {
    for (uint32_t x = x0; x < x1; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
      r += img[idx + 0];
      g += img[idx + 1];
      b += img[idx + 2];
    }
  }
  *out_r = r / count;
  *out_g = g / count;
  *out_b = b / count;
}

}  // namespace

void RunRtIndirectTests(RtTestFixture& fx) {
  erdlss::RtIndirect indirect;
  Check(indirect.Init(fx.dev5.Get()), "RtIndirect::Init succeeds on DXR 1.1 SM 6.6 device");

  erdlss::RtEnvMap envmap;
  Check(envmap.Init(fx.dev5.Get()), "RtIndirect test RtEnvMap::Init");

  erdlss::RtHitScene hit_scene;
  Check(hit_scene.Init(fx.dev5.Get()), "RtIndirect test RtHitScene::Init");

  // Bake uniform cyan sky (0.2, 0.5, 0.8) directly into RtEnvMap on demand for a given frame!
  ComPtr<ID3D12Resource> sky_cube;
  auto bake_env = [&](uint64_t frame) {
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtIndirect sky reset");
    if (!sky_cube) sky_cube = fx.MakeSky(fx.cmd.Get(), 0.2f, 0.5f, 0.8f);
    erdlss::RtEnvRegionInputs ein;
    ein.cube0 = sky_cube.Get();
    ein.color_scale = 1.0f;
    ein.blend_alpha = 1.0f;
    ein.frame = frame;
    Check(envmap.RecordRegion(fx.cmd.Get(), ein), "RtIndirect test envmap RecordRegion");
    Check(envmap.Finalize(fx.cmd.Get(), frame), "RtIndirect test envmap Finalize");
    Check(SUCCEEDED(fx.cmd->Close()), "RtIndirect sky close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
  };
  bake_env(10);

  // 64x64 G-buffer looking straight down at a floor at y=0 from camera (0, 4, 0):
  //   viewZ = 4.0 -> devZ = 0.25 -> world = (ndc.x * 4, 0, ndc.y * 4)
  constexpr uint32_t kW = 64, kH = 64;
  auto gbuf0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto gbuf0_down = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
  auto depth = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
  auto g1_split = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST);
  auto g1_chrome = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_COPY_DEST);
  auto g2_white = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST);
  auto g2_gold = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST);
  auto rt0 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                         D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto rt1 = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                         D3D12_RESOURCE_STATE_RENDER_TARGET);

  ComPtr<ID3D12DescriptorHeap> rtv_heap;
  D3D12_DESCRIPTOR_HEAP_DESC rhd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&rhd, IID_PPV_ARGS(&rtv_heap))), "RtIndirect RTV heap");
  const uint32_t rtv_inc = fx.dev5->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv1 = {rtv0.ptr + rtv_inc};
  fx.dev5->CreateRenderTargetView(rt0.Get(), nullptr, rtv0);
  fx.dev5->CreateRenderTargetView(rt1.Get(), nullptr, rtv1);

  std::vector<uint8_t> g0_up(kW * kH * 4u, 0), g0_dn(kW * kH * 4u, 0);
  std::vector<float> d_floor(kW * kH, 0.25f);  // viewZ = 4.0 m -> floor y = 0
  std::vector<uint8_t> g1_s(kW * kH * 4u, 0), g1_c(kW * kH * 4u, 0);
  std::vector<uint8_t> g2_w(kW * kH * 4u, 255), g2_g(kW * kH * 4u, 255);
  for (uint32_t y = 0; y < kH; ++y) {
    for (uint32_t x = 0; x < kW; ++x) {
      const size_t i = (static_cast<size_t>(y) * kW + x) * 4u;
      g0_up[i + 0] = 128;
      g0_up[i + 1] = 255;  // N = (0, +1, 0)
      g0_up[i + 2] = 128;
      g0_up[i + 3] = 255;
      g0_dn[i + 0] = 128;
      g0_dn[i + 1] = 0;  // N = (0, -1, 0) for ceiling observation
      g0_dn[i + 2] = 128;
      g0_dn[i + 3] = 255;

      const bool mirror = (y >= kH / 2);
      g1_s[i + 0] = mirror ? 255u : 0u;  // metalness
      g1_s[i + 1] = mirror ? 255u : 0u;  // smoothness
      g1_s[i + 3] = 255u;

      g1_c[i + 0] = 255u;  // metallic = 1.0
      g1_c[i + 1] = 255u;  // smoothness = 1.0
      g1_c[i + 3] = 255u;

      // Gold baseColor (sRGB ~(255, 228, 157) -> linear ~(1.0, 0.78, 0.34))
      g2_g[i + 0] = 255u;
      g2_g[i + 1] = 228u;
      g2_g[i + 2] = 157u;
      g2_g[i + 3] = 255u;
    }
  }
  d_floor[0] = 0.0f;  // pixel (0,0) = sky

  UploadTex2D(fx, gbuf0.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g0_up.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, gbuf0_down.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g0_dn.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, depth.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, d_floor.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, g1_split.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g1_s.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, g1_chrome.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g1_c.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, g2_white.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_w.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, g2_gold.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_g.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

  auto fill_cam = [](erdlss::RtDeferredInputs& in, float origin_x) {
    in.inv_proj[0] = 1.0f;
    in.inv_proj[5] = 1.0f;
    in.inv_proj[11] = 1.0f;
    in.inv_proj[14] = 1.0f;
    in.view_mat[0] = 1.0f;
    in.view_mat[6] = 1.0f;
    in.view_mat[9] = -1.0f;
    in.cam_mat[0] = 1.0f;
    in.cam_mat[3] = origin_x;
    in.cam_mat[6] = -1.0f;
    in.cam_mat[7] = 4.0f;
    in.cam_mat[9] = 1.0f;
    in.cam_mat[15] = 1.0f;
    in.origin_accum[0] = origin_x;
    in.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    in.active_width = kW;
    in.active_height = kH;
    in.rt0_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.rt1_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    in.refl_enabled = true;
  };

  // 1) Gold mirror sky reflection + matte roughness cutoff + SpecularHitDistance (miss=65504, matte=0, sky=65504).
  QuadTlas under_floor = BuildQuadTlas(fx, -20.0f, 20.0f, -20.0f, 20.0f, -5.0f);
  {
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl gold reset");
    const float bg1[4] = {3.0f, 4.0f, 5.0f, 1.0f};
    fx.cmd->ClearRenderTargetView(rtv1, bg1, 0, nullptr);

    erdlss::RtDeferredInputs in;
    in.tlas_va = under_floor.tlas->GetGPUVirtualAddress();
    in.tlas_frame = 10;
    in.frame = 10;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth.Get();
    in.gbuf1 = g1_split.Get();
    in.gbuf2 = g2_gold.Get();
    in.spec_rtv = rtv1;
    fill_cam(in, 0.0f);
    in.refl_blend = 1.0f;
    in.refl_max_roughness = 0.65f;
    in.use_alpha_test = false;
    in.use_screen_history = false;
    in.use_surface_cache = false;
    in.env_map = &envmap;
    Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl gold mirror RunReflections");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl gold close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    std::vector<float> out1;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &out1);
    Check(std::fabs(out1[0] - 3.0f) < 1e-4f && std::fabs(out1[1] - 4.0f) < 1e-4f && std::fabs(out1[2] - 5.0f) < 1e-4f,
          "RtRefl leaves sky pixel untouched in RT[1]");
    Check(std::fabs(out1[(16 * kW + 32) * 4 + 0] - 3.0f) < 1e-4f &&
              std::fabs(out1[(16 * kW + 32) * 4 + 1] - 4.0f) < 1e-4f &&
              std::fabs(out1[(16 * kW + 32) * 4 + 2] - 5.0f) < 1e-4f,
          "RtRefl roughness cutoff preserves matte ER RT[1] specular IBL untouched");

    double mr = 0, mg = 0, mb = 0;
    ComputeMeanRect(out1, kW, 24, 40, 40, 56, &mr, &mg, &mb);
    std::printf("  [RtRefl] gold mirror sky reflection mean = (%.3f, %.3f, %.3f) [expect ~(0.20, 0.39, 0.27)]\n",
                mr, mg, mb);
    Check(mr > 0.14 && mr < 0.28 && mg > 0.30 && mg < 0.50 && mb > 0.18 && mb < 0.42 && mg > mr && mg > mb,
          "RtRefl GGX gold mirror reflects physically F0-tinted sky into RT[1]");

    ID3D12Resource* refl_res = nullptr;
    DXGI_FORMAT refl_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t rw = 0, rh = 0;
    Check(indirect.TryGetReflOutput(10, &refl_res, &refl_fmt, &rw, &rh) && refl_res != nullptr && rw == kW && rh == kH,
          "RtIndirect::TryGetReflOutput exposes fullscreen reflection debug buffer");

    ID3D12Resource* spec_hd = nullptr;
    uint64_t spec_hd_frame = 0;
    Check(indirect.TryGetSpecularHitDistance(10, &spec_hd, kW, kH, &spec_hd_frame) && spec_hd != nullptr &&
              spec_hd_frame == 10,
          "RtIndirect::TryGetSpecularHitDistance exposes R16_FLOAT hit distance with matching dimensions & frame");
    ID3D12Resource* spec_hd_mismatch = nullptr;
    Check(!indirect.TryGetSpecularHitDistance(10, &spec_hd_mismatch, kW - 1, kH),
          "RtIndirect::TryGetSpecularHitDistance rejects mismatched active dimensions");

    std::vector<float> hd10;
    ReadbackR16F(fx, spec_hd, kW, kH, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &hd10);
    Check(hd10[16 * kW + 32] == 0.0f, "SpecularHitDistance is 0.0 on matte skipped surfaces");
    Check(hd10[48 * kW + 32] >= 65500.0f,
          "SpecularHitDistance outputs FP16_MAX (65504) when reflection ray escapes to sky");

    // Primary sky pixels (depth == 0) must output FP16_MAX (65504) per NVIDIA DLSS-RR 310.9.1 §3.4.9.
    auto depth_sky = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<float> zero_depth(kW * kH, 0.0f);
    UploadTex2D(fx, depth_sky.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, zero_depth.data(), kW * 4u,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl sky hd reset");
    erdlss::RtDeferredInputs sky_in;
    sky_in.tlas_va = under_floor.tlas->GetGPUVirtualAddress();
    sky_in.tlas_frame = 11;
    sky_in.frame = 11;
    sky_in.gbuf0 = gbuf0.Get();
    sky_in.depth = depth_sky.Get();
    sky_in.gbuf1 = g1_split.Get();
    sky_in.gbuf2 = g2_gold.Get();
    sky_in.spec_rtv = rtv1;
    fill_cam(sky_in, 0.0f);
    sky_in.use_alpha_test = false;
    sky_in.use_screen_history = false;
    sky_in.use_surface_cache = false;
    Check(indirect.RunDeferred(fx.cmd.Get(), sky_in), "RtRefl sky hd RunReflections");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl sky hd close");
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    std::vector<float> hd_sky;
    ReadbackR16F(fx, spec_hd, kW, kH, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &hd_sky);
    Check(hd_sky[32 * kW + 32] >= 65500.0f,
          "SpecularHitDistance outputs FP16_MAX (65504) on primary sky pixels (depth == 0)");
  }

  // Build shared off-screen red ceiling at y = 2.0 m registered in RtHitScene with an Astra shared material map.
  QuadTlas red_ceiling = BuildQuadTlas(fx, -20.0f, 20.0f, -20.0f, 20.0f, 2.0f);
  auto red_tex = CreateTex2D(fx.dev5.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST);
  std::vector<uint8_t> red_pixels(4 * 4 * 4u, 255);
  for (uint32_t i = 0; i < 16; ++i) {
    red_pixels[i * 4 + 0] = 240;
    red_pixels[i * 4 + 1] = 20;
    red_pixels[i * 4 + 2] = 20;
    red_pixels[i * 4 + 3] = 255;
  }
  UploadTex2D(fx, red_tex.Get(), 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, red_pixels.data(), 4 * 4u,
              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  const uint32_t red_mat = hit_scene.AcquireMaterialMap(red_tex.Get(), erdlss::RtMapType::kColor);
  Check(red_mat > 0u, "RtRefl registers red ceiling shared RT material map");

  hit_scene.OnBufferCreated(red_ceiling.vb.Get(), red_ceiling.vb->GetGPUVirtualAddress(), 18 * sizeof(float));
  erdlss::BlasGeomSrc gsrc;
  gsrc.vb_va = red_ceiling.vb->GetGPUVirtualAddress();
  gsrc.vb_stride = 12;
  gsrc.material.color = red_mat;
  gsrc.is_static = true;
  hit_scene.RegisterNativeBlas(red_ceiling.blas->GetGPUVirtualAddress(), &gsrc, 1);
  {
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl bake mat reset");
    hit_scene.BakePendingMaterials(fx.cmd.Get(), 19);
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl bake mat close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
  }

  // 2) Off-screen sunlit textured prop (SurfaceCache OFF): reflects shared red material + direct ER sun immediately.
  {
    const float sun_dir[3] = {0.0f, -1.0f, 0.0f};  // illuminates underside Ng=(0,-1,0) of ceiling unobstructed
    const float sun_col[3] = {3.0f, 3.0f, 3.0f};
    const float zero3[3] = {0.0f, 0.0f, 0.0f};
    hit_scene.RecordDirLightSun(sun_dir, sun_col, zero3, zero3, zero3, 1.0f);
    Check(hit_scene.BuildFrameGeometryTable(20, &red_ceiling.inst_desc, 1), "RtRefl sunlit geom table");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl sunlit reset");
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 20), "RtRefl sunlit geom upload");
    const float zero[4] = {0, 0, 0, 0};
    fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);

    erdlss::RtDeferredInputs in;
    in.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
    in.tlas_frame = 20;
    in.frame = 20;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth.Get();
    in.gbuf1 = g1_chrome.Get();
    in.gbuf2 = g2_white.Get();
    in.spec_rtv = rtv1;
    fill_cam(in, 0.0f);
    in.use_alpha_test = false;
    in.use_screen_history = false;
    in.use_surface_cache = false;
    in.drop_fake_fill = true;
    in.hit_scene = &hit_scene;
    in.env_map = nullptr;
    Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl sunlit prop RunDeferred");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl sunlit close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    std::vector<float> out1;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &out1);
    double r = 0, g = 0, b = 0;
    ComputeMeanRect(out1, kW, 24, 40, 24, 40, &r, &g, &b);
    std::printf("  [RtRefl] off-screen sunlit red prop (no SurfCache) = (%.4f, %.4f, %.4f)\n", r, g, b);
    Check(r > 0.40 && r > g * 5.0 && r > b * 5.0,
          "RtRefl shades off-screen sunlit textured prop via shared RT materials + ER sun");
  }

  // 2b) Perfect Mirror diagnostic mode (refl_debug_mode == 3):
  //     Turns rough matte dielectrics (which would normally be skipped by refl_max_roughness = 0.50) into
  //     bit-identical deterministic neutral mirrors (reflect(-V, N), F0=1) without polluting ER's RT[1].
  {
    auto g1_rough = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint8_t> rough_px(kW * kH * 4u, 0u);  // metal=0, smoothness=0 -> roughness=1.0
    UploadTex2D(fx, g1_rough.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, rough_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

    std::vector<float> mirror_f0, mirror_f1, rt1_check;
    for (uint64_t f = 21; f <= 22; ++f) {
      Check(hit_scene.BuildFrameGeometryTable(f, &red_ceiling.inst_desc, 1u), "RtRefl 2b BuildFrameGeometryTable");
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl 2b reset");
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), f), "RtRefl 2b EmitGpuTableUpload");
      const float clr0[4] = {0, 0, 0, 0};
      fx.cmd->ClearRenderTargetView(rtv1, clr0, 0, nullptr);

      erdlss::RtDeferredInputs min;
      min.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
      min.tlas_frame = f;
      min.frame = f;
      min.gbuf0 = gbuf0.Get();
      min.depth = depth.Get();
      min.gbuf1 = g1_rough.Get();
      min.gbuf2 = g2_white.Get();
      min.spec_rtv = rtv1;
      fill_cam(min, 0.0f);
      min.ao_enabled = false;
      min.refl_enabled = true;
      min.refl_max_roughness = 0.50f;  // would normally skip roughness=1.0!
      min.refl_debug_mode = 3;         // Perfect Mirror (fullscreen)
      min.use_alpha_test = false;
      min.use_screen_history = false;
      min.use_surface_cache = false;
      min.drop_fake_fill = true;
      min.hit_scene = &hit_scene;
      min.env_map = nullptr;
      Check(indirect.RunDeferred(fx.cmd.Get(), min), "RtRefl 2b RunDeferred");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl 2b close");
      ID3D12CommandList* icl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &icl);
      fx.WaitQueue(fx.queue.Get());

      ID3D12Resource* refl_tex = nullptr;
      DXGI_FORMAT refl_fmt = DXGI_FORMAT_UNKNOWN;
      uint32_t rw = 0, rh = 0;
      Check(indirect.TryGetReflOutput(f, &refl_tex, &refl_fmt, &rw, &rh) && refl_tex != nullptr &&
                refl_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT,
            "RtRefl 2b TryGetReflOutput returns valid FP16 mirror texture");
      ReadbackRgba16F(fx, refl_tex, kW, kH, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                      (f == 21) ? &mirror_f0 : &mirror_f1);
      if (f == 21) {
        ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &rt1_check);
      }
    }
    double mr = 0, mg = 0, mb = 0;
    ComputeMeanRect(mirror_f0, kW, 24, 40, 24, 40, &mr, &mg, &mb);
    double m_rt1_r = 0, m_rt1_g = 0, m_rt1_b = 0;
    ComputeMeanRect(rt1_check, kW, 24, 40, 24, 40, &m_rt1_r, &m_rt1_g, &m_rt1_b);
    double max_frame_diff = 0.0;
    for (uint32_t y = 24; y < 40; ++y) {
      for (uint32_t x = 24; x < 40; ++x) {
        for (uint32_t c = 0; c < 3; ++c) {
          const size_t idx = (static_cast<size_t>(y) * kW + x) * 4u + c;
          max_frame_diff = (std::max)(max_frame_diff, static_cast<double>(std::fabs(mirror_f0[idx] - mirror_f1[idx])));
        }
      }
    }
    std::printf("  [RtRefl] Perfect Mirror (matte rough=1.0, cutoff=0.50): (%.4f, %.4f, %.4f) frameDiff=%.6f rt1=%.5f\n",
                mr, mg, mb, max_frame_diff, m_rt1_r + m_rt1_g + m_rt1_b);
    Check(mr > 0.60 && mr > mg * 5.0 && max_frame_diff < 1e-6 && (m_rt1_r + m_rt1_g + m_rt1_b) < 1e-6,
          "RtRefl Perfect Mirror turns rough opaques into deterministic F0=1 mirrors without polluting RT[1]");
  }

  // 3) Off-screen torch-lit interior wall (SurfaceCache OFF, sun OFF, sky OFF): warm ER hero light reflection.
  {
    const float zero3[3] = {0.0f, 0.0f, 0.0f};
    hit_scene.RecordDirLightSun(zero3, zero3, zero3, zero3, zero3, 1.0f);  // sun off
    erdlss::RtHitLight torch = {};
    torch.pos_w[0] = 0.0f;
    torch.pos_w[1] = 1.0f;
    torch.pos_w[2] = 0.0f;
    torch.inv_r2 = 1.0f / (12.0f * 12.0f);
    torch.color[0] = 0.90f;
    torch.color[1] = 0.63f;
    torch.color[2] = 0.27f;
    torch.inv_a = 1.0f;
    torch.spec_color[0] = 0.90f;
    torch.spec_color[1] = 0.63f;
    torch.spec_color[2] = 0.27f;
    hit_scene.RecordHeroLight(25, torch);

    Check(hit_scene.BuildFrameGeometryTable(25, &red_ceiling.inst_desc, 1), "RtRefl torch geom table");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl torch reset");
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 25), "RtRefl torch geom upload");
    hit_scene.SyncHeroOnlyLights(fx.cmd.Get(), 25);
    const float zero[4] = {0, 0, 0, 0};
    fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);

    erdlss::RtDeferredInputs in;
    in.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
    in.tlas_frame = 25;
    in.frame = 25;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth.Get();
    in.gbuf1 = g1_chrome.Get();
    in.gbuf2 = g2_white.Get();
    in.spec_rtv = rtv1;
    fill_cam(in, 0.0f);
    in.use_alpha_test = false;
    in.use_screen_history = false;
    in.use_surface_cache = false;
    in.hit_scene = &hit_scene;
    in.env_map = nullptr;
    Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl torch-lit prop RunDeferred");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl torch close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    std::vector<float> out1;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &out1);
    double r = 0, g = 0, b = 0;
    ComputeMeanRect(out1, kW, 24, 40, 24, 40, &r, &g, &b);
    std::printf("  [RtRefl] off-screen torch-lit interior ceiling = (%.4f, %.4f, %.4f)\n", r, g, b);
    Check(r > 0.08 && r > g * 4.0 && r > b * 6.0,
          "RtRefl shades off-screen torch-lit interior surfaces via native ER local light RIS");
  }

  // 4) Sealed 6-sided cave rejection: bright cyan outdoor sky MUST NOT leak into an enclosed interior reflection!
  {
    indirect.RequestClearCaches();
    bake_env(35);
    QuadTlas sealed_cave = BuildSealedBoxTlas(fx, -4.0f, 4.0f, -1.0f, 3.0f, -4.0f, 4.0f);
    Check(hit_scene.BuildFrameGeometryTable(35, &sealed_cave.inst_desc, 1), "RtRefl cave geom table");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl cave reset");
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 35), "RtRefl cave geom upload");
    hit_scene.ExtractTileLights(fx.cmd.Get(), nullptr, nullptr, 0u, 0u, nullptr, 1.0f, 35);
    const float zero[4] = {0, 0, 0, 0};
    fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);

    erdlss::RtDeferredInputs in;
    in.tlas_va = sealed_cave.tlas->GetGPUVirtualAddress();
    in.tlas_frame = 35;
    in.frame = 35;
    in.gbuf0 = gbuf0.Get();
    in.depth = depth.Get();
    in.gbuf1 = g1_chrome.Get();
    in.gbuf2 = g2_white.Get();
    in.spec_rtv = rtv1;
    fill_cam(in, 0.0f);
    in.use_alpha_test = false;
    in.use_screen_history = false;
    in.use_surface_cache = false;
    in.hit_scene = &hit_scene;
    in.env_map = &envmap;  // bright outdoor cyan sky active!
    Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl sealed cave RunReflections");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl cave close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());

    std::vector<float> out1;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &out1);
    double r = 0, g = 0, b = 0;
    ComputeMeanRect(out1, kW, 24, 40, 24, 40, &r, &g, &b);
    const double luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    std::printf("  [RtRefl] sealed 6-sided cave (bright sky outside) = (%.5f, %.5f, %.5f) luma=%.5f\n", r, g, b, luma);
    Check(luma < 0.001, "RtRefl sky-visibility check prevents outdoor skylight from leaking into sealed caves");
  }

  // 5) Off-screen RtSurfaceCache: preserves observed metallic gold GGX specular + t8 self-emission in total darkness,
  //    and cleanly bypasses when use_surface_cache = false!
  auto depth_ceil = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
  std::vector<float> d_ceil(kW * kH, 0.50f);  // viewZ = 2.0 m -> ceiling y = 2.0 m
  UploadTex2D(fx, depth_ceil.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, d_ceil.data(), kW * 4u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

  auto comp_zero = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_COPY_DEST);
  auto comp_green_emis = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_COPY_DEST);
  std::vector<uint16_t> zero_fp16(kW * kH * 4u, 0u);
  std::vector<uint16_t> green_fp16(kW * kH * 4u, 0u);
  for (uint32_t i = 0; i < kW * kH; ++i) {
    green_fp16[i * 4 + 1] = 0x3E00u;  // 1.5f in fp16 green emission
    green_fp16[i * 4 + 3] = 0x3C00u;  // 1.0f
  }
  UploadTex2D(fx, comp_zero.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, zero_fp16.data(), kW * 8u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  UploadTex2D(fx, comp_green_emis.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, green_fp16.data(), kW * 8u,
              D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
  {
    indirect.RequestClearCaches();
    // Observe static metallic gold ceiling at y = 2.0 m with N=(0,-1,0) and green t8 emission from camera at (0,0,0)
    // looking UP (+Y) with narrow FOV ([-0.20, +0.20] m -> 5 cm per 8x8 tile) so every 5 cm SurfaceCache voxel over
    // [-0.15, +0.15] m promotes past its confirmation threshold.
    auto fill_obs_up_cam = [&](erdlss::RtDeferredInputs& in) {
      in.inv_proj[0] = 0.08f;
      in.inv_proj[5] = 0.08f;
      in.inv_proj[11] = 1.0f;
      in.inv_proj[14] = 1.0f;
      in.view_mat[0] = 1.0f;
      in.view_mat[6] = 1.0f;
      in.view_mat[9] = 1.0f;
      in.cam_mat[0] = 1.0f;
      in.cam_mat[6] = 1.0f;  // world.y = +view.z = +2.0 m
      in.cam_mat[9] = 1.0f;  // world.z = +view.y
      in.cam_mat[15] = 1.0f;
      in.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
      in.active_width = kW;
      in.active_height = kH;
      in.rt0_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
      in.rt1_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
      in.refl_enabled = true;
    };
    for (uint64_t f = 40; f < 56; ++f) {
      Check(hit_scene.BuildFrameGeometryTable(f, &red_ceiling.inst_desc, 1), "RtRefl surf observe geom table");
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl surf obs reset");
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), f), "RtRefl surf obs upload");
      erdlss::RtDeferredInputs in;
      in.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
      in.tlas_frame = f;
      in.frame = f;
      in.gbuf0 = gbuf0_down.Get();
      in.depth = depth_ceil.Get();
      in.gbuf1 = g1_chrome.Get();  // metallic=1.0, smoothness=1.0
      in.gbuf2 = g2_gold.Get();    // gold F0
      in.spec_rtv = rtv1;
      fill_obs_up_cam(in);
      in.use_alpha_test = false;
      in.use_screen_history = false;
      in.use_surface_cache = true;
      in.hit_scene = &hit_scene;
      Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl surf observe RunReflections");

      erdlss::RtIndirectCompositeInputs cin;
      cin.diff_post_albedo = comp_zero.Get();
      cin.emissive = comp_green_emis.Get();
      cin.active_width = kW;
      cin.active_height = kH;
      cin.pre_exposure = 1.0f;
      cin.use_surface_cache = true;
      cin.frame = f;
      Check(indirect.CaptureComposite(fx.cmd.Get(), cin), "RtRefl surf observe CaptureComposite");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl surf obs close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
    }

    // 5A: Total darkness (no sun, no env, no local light, no Screen History) — RtSurfaceCache ON preserves green t8
    // emission, while RtSurfaceCache OFF yields 0.0.
    auto eval_dark = [&](uint64_t f, bool use_surf, double* r, double* g, double* b) {
      Check(hit_scene.BuildFrameGeometryTable(f, &red_ceiling.inst_desc, 1), "RtRefl surf dark geom");
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl surf dark reset");
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), f), "RtRefl surf dark upload");
      const float zero[4] = {0, 0, 0, 0};
      fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);
      erdlss::RtDeferredInputs in;
      in.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
      in.tlas_frame = f;
      in.frame = f;
      in.gbuf0 = gbuf0.Get();
      in.depth = depth.Get();
      in.gbuf1 = g1_chrome.Get();
      in.gbuf2 = g2_white.Get();
      in.spec_rtv = rtv1;
      fill_cam(in, 0.0f);
      in.use_alpha_test = false;
      in.use_screen_history = false;
      in.use_surface_cache = use_surf;
      in.hit_scene = &hit_scene;
      in.env_map = nullptr;
      Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl surf dark RunReflections");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl surf dark close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
      std::vector<float> out1;
      ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &out1);
      ComputeMeanRect(out1, kW, 31, 33, 31, 33, r, g, b);
    };
    double er = 0, eg = 0, eb = 0, nr = 0, ng = 0, nb = 0;
    eval_dark(57, true, &er, &eg, &eb);
    eval_dark(58, false, &nr, &ng, &nb);
    std::printf("  [RtRefl] off-screen t8 emission: SurfCache ON=(%.3f, %.3f, %.3f) vs OFF=(%.4f, %.4f, %.4f)\n",
                er, eg, eb, nr, ng, nb);
    Check(eg > 1.0 && eg > er * 5.0 && eg > eb * 5.0,
          "RtRefl preserves off-screen t8 self-emission via RtSurfaceCache even in total darkness");
    Check(nr + ng + nb < 1e-4, "RtRefl cleanly bypasses RtSurfaceCache when use_surface_cache == false");

    // 5B: Directional sun specular on off-screen metallic gold ceiling (SurfCache ON -> strong gold GGX R > B peak).
    const float sun_dir[3] = {0.0f, -1.0f, 0.0f};
    const float sun_col[3] = {2.0f, 2.0f, 2.0f};
    const float zero3[3] = {0.0f, 0.0f, 0.0f};
    hit_scene.RecordDirLightSun(sun_dir, sun_col, zero3, zero3, zero3, 1.0f);
    Check(hit_scene.BuildFrameGeometryTable(59, &red_ceiling.inst_desc, 1), "RtRefl metal spec geom");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl metal spec reset");
    Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), 59), "RtRefl metal spec upload");
    const float zero[4] = {0, 0, 0, 0};
    fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);
    erdlss::RtDeferredInputs min;
    min.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
    min.tlas_frame = 59;
    min.frame = 59;
    min.gbuf0 = gbuf0.Get();
    min.depth = depth.Get();
    min.gbuf1 = g1_chrome.Get();
    min.gbuf2 = g2_white.Get();
    min.spec_rtv = rtv1;
    fill_cam(min, 0.0f);
    min.use_alpha_test = false;
    min.use_screen_history = false;
    min.use_surface_cache = true;
    min.drop_fake_fill = true;
    min.hit_scene = &hit_scene;
    min.env_map = nullptr;
    Check(indirect.RunDeferred(fx.cmd.Get(), min), "RtRefl metal spec RunReflections");
    Check(SUCCEEDED(fx.cmd->Close()), "RtRefl metal spec close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    std::vector<float> metal_out;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &metal_out);
    double mr = 0, mg = 0, mb = 0;
    ComputeMeanRect(metal_out, kW, 31, 33, 31, 33, &mr, &mg, &mb);
    std::printf("  [RtRefl] off-screen metallic gold GGX sun highlight = (%.2f, %.2f, %.2f)\n", mr, mg, mb);
    Check(mr > 2.0 && mr > mb * 2.0,
          "RtRefl evaluates directional GGX metallic specular on off-screen reflected metals");
  }

  // 6) Layer 1 Screen History reprojection across a +32 m floating-origin snap + SpecularHitDistance (~2.0 m ceiling).
  {
    auto comp_mag = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint16_t> mag_px(kW * kH * 4u);
    for (uint32_t i = 0; i < kW * kH; ++i) {
      mag_px[i * 4 + 0] = 0x4000u;  // 2.0
      mag_px[i * 4 + 1] = 0x2E66u;  // ~0.1
      mag_px[i * 4 + 2] = 0x4000u;  // 2.0
      mag_px[i * 4 + 3] = 0x3C00u;  // 1.0
    }
    UploadTex2D(fx, comp_mag.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, mag_px.data(), kW * 8u,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

    // Frame 70: snapshot depth_ceil (y = 2.0 m) + magenta Composite HDR at origin_x = 0.
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl snap f70 reset");
    {
      erdlss::RtDeferredInputs in;
      in.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
      in.tlas_frame = 70;
      in.frame = 70;
      in.gbuf0 = gbuf0.Get();
      in.depth = depth_ceil.Get();
      in.gbuf1 = g1_chrome.Get();
      in.gbuf2 = g2_white.Get();
      in.spec_rtv = rtv1;
      fill_cam(in, 0.0f);
      in.use_alpha_test = false;
      in.use_screen_history = false;
      in.use_surface_cache = false;
      Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl snap f70 depth");

      erdlss::RtIndirectCompositeInputs cin;
      cin.diff_post_albedo = comp_mag.Get();
      cin.active_width = kW;
      cin.active_height = kH;
      cin.pre_exposure = 1.0f;
      cin.use_surface_cache = false;
      cin.frame = 70;
      Check(indirect.CaptureComposite(fx.cmd.Get(), cin), "RtRefl snap f70 comp");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl snap f70 close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
    }

    // Frame 71: shift world & origin_accum by +32 m and reflect ceiling from floor y = 0.
    QuadTlas shifted_ceil = BuildQuadTlas(fx, 12.0f, 52.0f, -20.0f, 20.0f, 2.0f);
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl snap f71 reset");
    {
      const float zero[4] = {0, 0, 0, 0};
      fx.cmd->ClearRenderTargetView(rtv1, zero, 0, nullptr);
      erdlss::RtDeferredInputs in;
      in.tlas_va = shifted_ceil.tlas->GetGPUVirtualAddress();
      in.tlas_frame = 71;
      in.frame = 71;
      in.gbuf0 = gbuf0.Get();
      in.depth = depth.Get();
      in.gbuf1 = g1_chrome.Get();
      in.gbuf2 = g2_white.Get();
      in.spec_rtv = rtv1;
      fill_cam(in, 32.0f);
      in.refl_blend = 1.0f;
      in.use_alpha_test = false;
      in.use_screen_history = true;
      in.use_surface_cache = false;
      Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtRefl snap f71 RunReflections");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl snap f71 close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());
    }
    std::vector<float> snap_refl_out;
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &snap_refl_out);
    double hr = 0, hg = 0, hb = 0;
    ComputeMeanRect(snap_refl_out, kW, 24, 40, 24, 40, &hr, &hg, &hb);
    std::printf("  [RtRefl] chrome Layer 1 reflection across +32m snap mean = (%.3f, %.3f, %.3f)\n", hr, hg, hb);
    Check(hr > 1.2 && hb > 1.2 && hr > hg * 8.0 && hb > hg * 8.0,
          "RtRefl Layer 1 screen history reprojects crisply across +32 m floating-origin snap");

    ID3D12Resource* spec_hd_hit = nullptr;
    uint64_t hd_hit_frame = 0;
    Check(indirect.TryGetSpecularHitDistance(71, &spec_hd_hit, kW, kH, &hd_hit_frame) && spec_hd_hit != nullptr &&
              hd_hit_frame == 71,
          "RtIndirect::TryGetSpecularHitDistance returns frame 71 after ceiling reflection");
    std::vector<float> hd71;
    ReadbackR16F(fx, spec_hd_hit, kW, kH, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &hd71);
    const float ceil_hd = hd71[32 * kW + 32];
    std::printf("  [RtRefl] SpecularHitDistance: matte=0.00, sky=65504, miss=65504, ceiling=%.3f m\n", ceil_hd);
    Check(ceil_hd > 1.8f && ceil_hd < 2.2f,
          "SpecularHitDistance records world-space geometry hit distance (~2.0 m ceiling)");
  }

  // 7) RrGuides::PatchSkyAlbedo: preserves foreground diffuse albedo, bakes star/sky contrast into sky pixels.
  {
    erdlss::RrGuides guides;
    Check(guides.Init(fx.dev5.Get()), "RrGuides::Init succeeds for sky albedo patch test");
    constexpr uint32_t kGW = 16, kGH = 16;
    auto gg0 = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
    auto gg1 = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
    auto gg2 = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
    auto gdepth_d32s8 = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R32G8X24_TYPELESS,
                                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    ComPtr<ID3D12DescriptorHeap> dsv_heap;
    const D3D12_DESCRIPTOR_HEAP_DESC dsv_hd = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    Check(SUCCEEDED(fx.dev5->CreateDescriptorHeap(&dsv_hd, IID_PPV_ARGS(&dsv_heap))), "RrGuides test DSV heap");
    D3D12_DEPTH_STENCIL_VIEW_DESC dsvd = {};
    dsvd.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    fx.dev5->CreateDepthStencilView(gdepth_d32s8.Get(), &dsvd, dsv_heap->GetCPUDescriptorHandleForHeapStart());

    std::vector<uint32_t> nrm_up(kGW * kGH, (512u << 0) | (1023u << 10) | (512u << 20) | (3u << 30));
    std::vector<uint8_t> g1_matte(kGW * kGH * 4u, 0u);
    std::vector<uint8_t> g2_red(kGW * kGH * 4u, 255u);
    for (uint32_t i = 0; i < kGW * kGH; ++i) {
      g2_red[i * 4 + 0] = 255u;
      g2_red[i * 4 + 1] = 0u;
      g2_red[i * 4 + 2] = 0u;
    }
    UploadTex2D(fx, gg0.Get(), kGW, kGH, DXGI_FORMAT_R10G10B10A2_UNORM, nrm_up.data(), kGW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    UploadTex2D(fx, gg1.Get(), kGW, kGH, DXGI_FORMAT_R8G8B8A8_UNORM, g1_matte.data(), kGW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    UploadTex2D(fx, gg2.Get(), kGW, kGH, DXGI_FORMAT_R8G8B8A8_UNORM, g2_red.data(), kGW * 4u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RrGuides test reset");
    fx.cmd->ClearDepthStencilView(dsv_heap->GetCPUDescriptorHandleForHeapStart(), D3D12_CLEAR_FLAG_DEPTH, 0.25f, 0, 0,
                                  nullptr);
    const auto d_to_srv = erdlss::Transition(gdepth_d32s8.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    fx.cmd->ResourceBarrier(1, &d_to_srv);
    erdlss::GuideInputs gin;
    gin.gbuffer0 = gg0.Get();
    gin.gbuffer1 = gg1.Get();
    gin.gbuffer2 = gg2.Get();
    gin.depth = gdepth_d32s8.Get();
    gin.inv_proj[0] = 1.0f;
    gin.inv_proj[5] = 1.0f;
    gin.inv_proj[11] = 1.0f;
    gin.inv_proj[14] = 1.0f;
    gin.camera[0] = 1.0f;
    gin.camera[6] = -1.0f;
    gin.camera[9] = 1.0f;
    gin.width = kGW;
    gin.height = kGH;
    Check(guides.Run(fx.cmd.Get(), gin, kGW, kGH), "RrGuides::Run writes initial foreground diffuse albedo");
    Check(SUCCEEDED(fx.cmd->Close()), "RrGuides run close");
    ID3D12CommandList* gcl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &gcl);
    fx.WaitQueue(fx.queue.Get());

    auto taa_color = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    auto taa_depth = CreateTex2D(fx.dev5.Get(), kGW, kGH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<float> col_data(kGW * kGH * 4u, 0.0f);
    std::vector<float> dep_data(kGW * kGH, 0.25f);
    auto set_px = [&](uint32_t x, uint32_t y, float d, float r, float g, float b) {
      dep_data[y * kGW + x] = d;
      const size_t i = (y * kGW + x) * 4u;
      col_data[i + 0] = r;
      col_data[i + 1] = g;
      col_data[i + 2] = b;
      col_data[i + 3] = 1.0f;
    };
    set_px(0, 0, 0.25f, 0.0f, 1.0f, 0.0f);
    set_px(1, 0, 0.0f, 0.002f, 0.003f, 0.006f);
    set_px(2, 0, 0.0f, 0.10f, 0.10f, 0.12f);
    set_px(3, 0, 0.0f, 0.0f, 0.0f, 0.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    set_px(4, 0, 0.0f, qnan, qnan, qnan);
    UploadTex2D(fx, taa_color.Get(), kGW, kGH, DXGI_FORMAT_R32G32B32A32_FLOAT, col_data.data(), kGW * 16u,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    UploadTex2D(fx, taa_depth.Get(), kGW, kGH, DXGI_FORMAT_R32_FLOAT, dep_data.data(), kGW * 4u,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RrGuides patch reset");
    Check(guides.PatchSkyAlbedo(fx.cmd.Get(), taa_color.Get(), taa_depth.Get(), kGW, kGH, 35.0f),
          "RrGuides::PatchSkyAlbedo dispatches cleanly");
    Check(SUCCEEDED(fx.cmd->Close()), "RrGuides patch close");
    ID3D12CommandList* pcl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &pcl);
    fx.WaitQueue(fx.queue.Get());

    std::vector<uint8_t> alb;
    ReadbackRgba8(fx, guides.diffuse_albedo(), kGW, kGH, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &alb);
    Check(alb[0] > 230 && alb[1] < 10 && alb[2] < 10,
          "RrGuides::PatchSkyAlbedo preserves foreground G-buffer diffuse albedo");
    Check(alb[4 + 0] >= 10 && alb[4 + 0] <= 25 && alb[4 + 2] > alb[4 + 0] * 2,
          "RrGuides::PatchSkyAlbedo encodes dark night sky tonemapped color");
    Check(alb[8 + 0] > 180 && alb[8 + 1] > 180 && alb[8 + 2] > 190 && alb[8 + 0] > alb[4 + 0] * 8,
          "RrGuides::PatchSkyAlbedo preserves crisp star contrast in diffuse_albedo for DLSS-RR");
    Check(alb[12 + 0] >= 4 && alb[12 + 0] <= 8,
          "RrGuides::PatchSkyAlbedo enforces non-zero floor on pitch-black sky");
    Check(alb[16 + 0] >= 120 && alb[16 + 0] <= 136,
          "RrGuides::PatchSkyAlbedo falls back safely to 0.5 on NaN sky input");
    guides.Shutdown();
  }

  // 8) Vanilla+ Full-Res Closest-Hit RTAO + Combined RTAO/Reflections + Native ER Local Lights in Off-Screen Reflections!
  {
    auto er_ibl = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<float> ibl_px(kW * kH * 4u, 0.0f);
    for (uint32_t i = 0; i < kW * kH; ++i) {
      ibl_px[i * 4 + 0] = 0.40f;
      ibl_px[i * 4 + 1] = 0.60f;
      ibl_px[i * 4 + 2] = 0.80f;
      ibl_px[i * 4 + 3] = 1.0f;
    }
    UploadTex2D(fx, er_ibl.Get(), kW, kH, DXGI_FORMAT_R32G32B32A32_FLOAT, ibl_px.data(), kW * 16u,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    auto g1_matte = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint8_t> matte_px(kW * kH * 4u, 0u);
    for (uint32_t i = 0; i < kW * kH; ++i) matte_px[i * 4 + 3] = 255u;
    UploadTex2D(fx, g1_matte.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, matte_px.data(), kW * 4u,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

    auto run_ao = [&](uint64_t frame, const QuadTlas& tlas_obj, float ao_radius, float ao_strength,
                      double* out_r, double* out_g, double* out_b, float* out_sky_r = nullptr,
                      float* out_rt1_r = nullptr) {
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtAo reset");
      const float bg0[4] = {0.9f, 0.9f, 0.9f, 1.0f};
      const float bg1[4] = {6.0f, 7.0f, 8.0f, 1.0f};
      fx.cmd->ClearRenderTargetView(rtv0, bg0, 0, nullptr);
      fx.cmd->ClearRenderTargetView(rtv1, bg1, 0, nullptr);

      erdlss::RtDeferredInputs in;
      in.tlas_va = tlas_obj.tlas->GetGPUVirtualAddress();
      in.tlas_frame = frame;
      in.frame = frame;
      in.gbuf0 = gbuf0.Get();
      in.depth = depth.Get();
      in.gbuf1 = g1_matte.Get();
      in.gbuf2 = g2_white.Get();
      in.er_diffuse_ibl = er_ibl.Get();
      in.diff_rtv = rtv0;
      in.spec_rtv = rtv1;
      fill_cam(in, 0.0f);
      in.refl_enabled = false;
      in.ao_enabled = true;
      in.ao_radius = ao_radius;
      in.ao_strength = ao_strength;
      in.use_alpha_test = false;
      in.use_screen_history = false;
      in.use_surface_cache = false;
      Check(indirect.RunDeferred(fx.cmd.Get(), in), "RtAo RunDeferred");
      Check(SUCCEEDED(fx.cmd->Close()), "RtAo close");
      ID3D12CommandList* cl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &cl);
      fx.WaitQueue(fx.queue.Get());

      std::vector<float> o0, o1;
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &o0);
      ComputeMeanRect(o0, kW, 24, 40, 24, 40, out_r, out_g, out_b);
      if (out_sky_r != nullptr) *out_sky_r = o0[0];
      if (out_rt1_r != nullptr) {
        ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &o1);
        double rt1_r_mean = 0, rt1_g_mean = 0, rt1_b_mean = 0;
        ComputeMeanRect(o1, kW, 24, 40, 24, 40, &rt1_r_mean, &rt1_g_mean, &rt1_b_mean);
        *out_rt1_r = static_cast<float>(rt1_r_mean);
      }
    };

    // 8A: Open sky -> 100% unoccluded ER t6 (0.40, 0.60, 0.80), sky pixels untouched (0.9), RT[1]=6.0.
    double r = 0, g = 0, b = 0;
    float sky_r = 0.0f, rt1_r = 0.0f;
    run_ao(80, under_floor, 4.0f, 1.0f, &r, &g, &b, &sky_r, &rt1_r);
    std::printf("  [RtAo] open sky ER t6 mean = (%.3f, %.3f, %.3f) [expect (0.40, 0.60, 0.80)]\n", r, g, b);
    Check(std::fabs(r - 0.40) < 0.01 && std::fabs(g - 0.60) < 0.01 && std::fabs(b - 0.80) < 0.01,
          "RtAo preserves 100% unoccluded ER t6 diffuse IBL on open sky");
    Check(std::fabs(sky_r - 0.9f) < 1e-4f, "RtAo leaves sky pixels (depth == 0) untouched in RT[0]");
    Check(std::fabs(rt1_r - 6.0f) < 1e-3f, "RtAo preserves unoccluded ER RT[1] specular on open sky");

    // 8B: First-hit binary RTAO occludes cleanly across the full radius (both 0.5 m and 2.0 m ceilings),
    //     clears cleanly when the ceiling is beyond ao_radius, respects ao_strength, and scales radius on far landmarks.
    const float dual_verts[36] = {
        -20.0f, 3.5f, -20.0f, 20.0f, 3.5f, -20.0f, 20.0f, 3.5f, 20.0f,
        -20.0f, 3.5f, -20.0f, 20.0f, 3.5f, 20.0f, -20.0f, 3.5f, 20.0f,
        -20.0f, 0.5f, -20.0f, 20.0f, 0.5f, -20.0f, 20.0f, 0.5f, 20.0f,
        -20.0f, 0.5f, -20.0f, 20.0f, 0.5f, 20.0f, -20.0f, 0.5f, 20.0f,
    };
    QuadTlas stacked_ceil = BuildMeshTlas(fx, dual_verts, 12u);
    double near_r = 0, near_g = 0, near_b = 0;
    float rt1_near = 0.0f;
    run_ao(81, stacked_ceil, 4.0f, 1.0f, &near_r, &near_g, &near_b, nullptr, &rt1_near);
    const double near_ao = near_r / 0.40;

    // Mid ceiling at y=2.0 m within radius 4.0 m -> full binary occlusion (no quadratic wash-out!).
    double mid_r = 0, mid_g = 0, mid_b = 0;
    float rt1_mid = 0.0f;
    run_ao(82, red_ceiling, 4.0f, 1.0f, &mid_r, &mid_g, &mid_b, nullptr, &rt1_mid);
    const double mid_ao = mid_r / 0.40;

    // Same ceiling at y=2.0 m with radius 1.5 m -> unoccluded (1.0)!
    double out_range_r = 0, out_range_g = 0, out_range_b = 0;
    run_ao(83, red_ceiling, 1.5f, 1.0f, &out_range_r, &out_range_g, &out_range_b);
    const double out_range_ao = out_range_r / 0.40;

    // 8C: Gentle ao_strength = 0.80 keeps occluded areas at 0.20 instead of pitch black.
    double soft_r = 0, soft_g = 0, soft_b = 0;
    run_ao(84, stacked_ceil, 4.0f, 0.80f, &soft_r, &soft_g, &soft_b);
    const double soft_ao = soft_r / 0.40;

    std::printf("  [RtAo] first-hit binary AO: near_0.5m=%.3f mid_2.0m=%.3f (soft80=%.3f) out_1.5m=%.3f open=1.000 (RT[1] mid=%.2f/6.00)\n",
                near_ao, mid_ao, soft_ao, out_range_ao, rt1_mid);
    // Analytic cosine-weighted hemisphere miss fraction under an infinite ceiling at height h with ray length R
    // is (h/R)^2: ~0.015 for h=0.5m/R=4m, ~0.245 for h=2.0m/R=4m, and 1.000 for h=2.0m/R=1.5m.
    Check(near_ao < 0.05 && mid_ao > 0.15 && mid_ao < 0.30 && out_range_ao > 0.98,
          "RtAo matches exact cosine-weighted first-hit binary sky visibility ~(h/R)^2 and misses cleanly beyond aoRadius");
    Check(soft_ao > 0.18 && soft_ao < 0.26,
          "RtAo strength slider preserves an exact non-black occlusion floor");
    Check(rt1_near < 6.0f * 0.10f && rt1_mid > 6.0f * 0.15f && rt1_mid < 6.0f * 0.30f,
          "RtAo applies full-res RTAO multiplicatively to ER fallback RT[1] specular IBL");

    // 8C2: Distant landmark radius scaling: floor at camDist = 1000 m with cliff/overhang 45 m above and baseRadius = 6.0 m
    //      expands effRadius to 6.0 + (1000 - 20) * 0.08 = 84.4 m (far past old 32 m cap), so the 45 m overhang occludes!
    {
      auto depth_far = CreateTex2D(fx.dev5.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
      std::vector<float> d_far(kW * kH, 1.0f / 1000.0f);  // viewZ = 1000 m -> world y = 4 - 1000 = -996 m
      d_far[0] = 0.0f;
      UploadTex2D(fx, depth_far.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, d_far.data(), kW * 4u,
                  D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
      QuadTlas far_overhang = BuildQuadTlas(fx, -600.0f, 600.0f, -600.0f, 600.0f, -951.0f);  // 45 m above floor y=-996
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtAo far reset");
      const float bg0[4] = {0.9f, 0.9f, 0.9f, 1.0f};
      const float bg1[4] = {6.0f, 7.0f, 8.0f, 1.0f};
      fx.cmd->ClearRenderTargetView(rtv0, bg0, 0, nullptr);
      fx.cmd->ClearRenderTargetView(rtv1, bg1, 0, nullptr);
      erdlss::RtDeferredInputs fin;
      fin.tlas_va = far_overhang.tlas->GetGPUVirtualAddress();
      fin.tlas_frame = 85;
      fin.frame = 85;
      fin.gbuf0 = gbuf0.Get();
      fin.depth = depth_far.Get();
      fin.gbuf1 = g1_matte.Get();
      fin.gbuf2 = g2_white.Get();
      fin.er_diffuse_ibl = er_ibl.Get();
      fin.diff_rtv = rtv0;
      fin.spec_rtv = rtv1;
      fill_cam(fin, 0.0f);
      fin.refl_enabled = false;
      fin.ao_enabled = true;
      fin.ao_radius = 6.0f;
      fin.ao_strength = 1.0f;
      fin.use_alpha_test = false;
      fin.use_screen_history = false;
      fin.use_surface_cache = false;
      Check(indirect.RunDeferred(fx.cmd.Get(), fin), "RtAo far overhang RunDeferred");
      Check(SUCCEEDED(fx.cmd->Close()), "RtAo far close");
      ID3D12CommandList* fcl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &fcl);
      fx.WaitQueue(fx.queue.Get());
      std::vector<float> fo0;
      ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &fo0);
      double fr = 0, fg = 0, fb = 0;
      ComputeMeanRect(fo0, kW, 24, 40, 24, 40, &fr, &fg, &fb);
      const double far_ao = fr / 0.40;
      std::printf("  [RtAo] distant landmark scaling (cam=1000m, baseR=6m -> effR=84.4m, overhang=45m): ao=%.3f [expect ~0.27]\n",
                  far_ao);
      Check(far_ao > 0.18 && far_ao < 0.40,
            "RtAo expands ray length up to 150 m on distant cliffs/castles to preserve 3D large-scale occlusion");
    }

    // Same geometry as 8B, varying only the native or expanded instance visibility bit.
    uint64_t mask_frame = 86;
    for (const uint8_t mask : std::array<uint8_t, 4>{0x01, 0x02, 0x40, 0x80}) {
      const auto blocker = BuildMeshTlas(fx, dual_verts, 12u, 0u, mask);
      double mr = 0, mg = 0, mb = 0;
      run_ao(mask_frame++, blocker, 4.0f, 1.0f, &mr, &mg, &mb);
      if (mask == 0x01 || mask == 0x40) {
        Check(mr / 0.40 < 0.12, "RtAo includes native and expanded AO-only blockers");
      } else {
        Check(std::fabs(mr - 0.40) < 0.01, "RtAo ignores native and expanded sun-only blockers");
      }
    }

    // 8D: Combined Full-Res RTAO (RT[0]) + GGX Reflections (RT[1]) in a single RunDeferred call + AoRanRecently / TryGetAoOutput.
    bake_env(120);
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtAo+Refl reset");
    const float zero4[4] = {0, 0, 0, 0};
    fx.cmd->ClearRenderTargetView(rtv0, zero4, 0, nullptr);
    fx.cmd->ClearRenderTargetView(rtv1, zero4, 0, nullptr);
    erdlss::RtDeferredInputs both;
    both.tlas_va = under_floor.tlas->GetGPUVirtualAddress();
    both.tlas_frame = 120;
    both.frame = 120;
    both.gbuf0 = gbuf0.Get();
    both.depth = depth.Get();
    both.gbuf1 = g1_chrome.Get();
    both.gbuf2 = g2_gold.Get();
    both.er_diffuse_ibl = er_ibl.Get();
    both.diff_rtv = rtv0;
    both.spec_rtv = rtv1;
    fill_cam(both, 0.0f);
    both.ao_enabled = true;
    both.refl_enabled = true;
    both.env_map = &envmap;
    both.use_alpha_test = false;
    both.use_screen_history = false;
    both.use_surface_cache = false;
    Check(indirect.RunDeferred(fx.cmd.Get(), both), "RtIndirect combined RTAO + Reflections RunDeferred");
    Check(SUCCEEDED(fx.cmd->Close()), "RtAo+Refl close");
    ID3D12CommandList* cl = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &cl);
    fx.WaitQueue(fx.queue.Get());
    std::vector<float> b0, b1;
    ReadbackRgba32F(fx, rt0.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &b0);
    ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &b1);
    double b0r = 0, b0g = 0, b0b = 0, b1r = 0, b1g = 0, b1b = 0;
    ComputeMeanRect(b0, kW, 24, 40, 24, 40, &b0r, &b0g, &b0b);
    ComputeMeanRect(b1, kW, 24, 40, 24, 40, &b1r, &b1g, &b1b);
    Check(std::fabs(b0r - 0.40) < 0.02 && b0b > b0g && b0g > b0r && b1g > 0.30 && b1g > b1r,
          "RtIndirect combined RunDeferred writes ER-t6 RTAO to RT[0] and GGX Reflections to RT[1] in one pass");
    ID3D12Resource* ao_res = nullptr;
    DXGI_FORMAT ao_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t aw = 0, ah = 0;
    Check(indirect.AoRanRecently(120) && indirect.TryGetAoOutput(120, &ao_res, &ao_fmt, &aw, &ah) &&
              ao_res != nullptr && aw == kW && ah == kH,
          "RtIndirect::AoRanRecently & TryGetAoOutput expose active RTAO buffer");

    // Native ER tiled + hero local lights extracted by RtHitScene::ExtractTileLights directly illuminate
    //     off-screen GGX reflection hits (ShadeOffscreenReflectionHit) while filtering inactive pool slots!
    {
      const float zero3[3] = {0.0f, 0.0f, 0.0f};
      hit_scene.RecordDirLightSun(zero3, zero3, zero3, zero3, zero3, 1.0f);

      struct ErPt {
        float pos_and_inv_r2[4] = {};
        float diff_and_inv_a[4] = {};
        float spec_color[4] = {};
        float trans_param[4] = {};
        float extra[36] = {};
      };
      static_assert(sizeof(ErPt) == 208);

      // Camera at (0, 4, 0) looking down (-Y): view (0, 0, 3.0) -> world (0, 1.0, 0), directly beneath red ceiling y=2.0 m.
      ErPt pts[2] = {};
      // Slot 0 (INACTIVE — omitted from t59): bright blue light that MUST be filtered out and NOT leave a hole!
      pts[0].pos_and_inv_r2[2] = 3.0f;
      pts[0].pos_and_inv_r2[3] = 1.0f / (12.0f * 12.0f);
      pts[0].diff_and_inv_a[2] = 40.0f;
      pts[0].diff_and_inv_a[3] = 0.5f;
      // Slot 1 (ACTIVE in tile): warm amber torch at world (0, 1.0, 0), compacted into g_outLights[16]
      pts[1].pos_and_inv_r2[2] = 3.0f;
      pts[1].pos_and_inv_r2[3] = 1.0f / (12.0f * 12.0f);
      pts[1].diff_and_inv_a[0] = 6.0f;
      pts[1].diff_and_inv_a[1] = 2.0f;
      pts[1].diff_and_inv_a[2] = 0.2f;
      pts[1].diff_and_inv_a[3] = 0.7f;

      auto up_buf = [&](const void* src, size_t bytes) {
        auto b = fx.MakeBuffer((std::max)(bytes, size_t{256}), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mp = nullptr;
        Check(SUCCEEDED(b->Map(0, nullptr, &mp)), "RtRefl tiled+hero map upload");
        std::memset(mp, 0, (std::max)(bytes, size_t{256}));
        if (src != nullptr && bytes > 0) std::memcpy(mp, src, bytes);
        b->Unmap(0, nullptr);
        return b;
      };
      const uint32_t idx_data[2] = {0x80000000u | 1u, 0u};
      const uint32_t lk_data[3] = {0u, 1u, 1u};
      auto b_pts = up_buf(pts, sizeof(pts));
      auto b_sps = up_buf(nullptr, 192);
      auto b_idx = up_buf(idx_data, sizeof(idx_data));
      auto b_lk = up_buf(lk_data, sizeof(lk_data));

      float cam_down[16] = {};
      cam_down[0] = 1.0f;
      cam_down[6] = -1.0f;
      cam_down[7] = 4.0f;
      cam_down[9] = 1.0f;
      cam_down[15] = 1.0f;

      erdlss::RtHitLight hero = {};
      hero.pos_w[0] = 0.0f;
      hero.pos_w[1] = 1.2f;
      hero.pos_w[2] = 0.0f;
      hero.inv_r2 = 1.0f / 64.0f;
      hero.color[0] = 1.5f;
      hero.color[1] = 0.4f;
      hero.color[2] = 0.05f;
      hero.inv_a = 1.0f;

      constexpr uint64_t f = 140;
      Check(hit_scene.BuildFrameGeometryTable(f, &red_ceiling.inst_desc, 1u, nullptr), "RtRefl tiled+hero BuildFrameGeometryTable");
      hit_scene.RecordHeroLight(f, hero);
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl tiled+hero reset");
      Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), f), "RtRefl tiled+hero EmitGpuTableUpload");
      hit_scene.ExtractTileLights(fx.cmd.Get(), b_pts.Get(), b_sps.Get(), 2u, 0u, cam_down, 1.0f, f,
                                  b_idx.Get(), b_lk.Get(), 1u);
      fx.cmd->ClearRenderTargetView(rtv1, zero4, 0, nullptr);
      erdlss::RtDeferredInputs ein;
      ein.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
      ein.tlas_frame = f;
      ein.frame = f;
      ein.gbuf0 = gbuf0.Get();
      ein.depth = depth.Get();
      ein.gbuf1 = g1_chrome.Get();
      ein.gbuf2 = g2_white.Get();
      ein.spec_rtv = rtv1;
      fill_cam(ein, 0.0f);
      ein.ao_enabled = false;
      ein.refl_enabled = true;
      ein.use_alpha_test = false;
      ein.use_screen_history = false;
      ein.use_surface_cache = false;
      ein.hit_scene = &hit_scene;
      Check(indirect.RunDeferred(fx.cmd.Get(), ein), "RtRefl tiled+hero RunDeferred");
      Check(SUCCEEDED(fx.cmd->Close()), "RtRefl tiled+hero close");
      ID3D12CommandList* icl = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &icl);
      fx.WaitQueue(fx.queue.Get());

      std::vector<float> er_out;
      ReadbackRgba32F(fx, rt1.Get(), kW, kH, D3D12_RESOURCE_STATE_RENDER_TARGET, &er_out);
      double er_r = 0, er_g = 0, er_b = 0;
      ComputeMeanRect(er_out, kW, 24, 40, 24, 40, &er_r, &er_g, &er_b);
      std::printf("  [RtRefl] native ER tiled+hero torch off-screen reflection = (%.3f, %.3f, %.3f)\n",
                  er_r, er_g, er_b);
      Check(er_r > 0.30 && er_r > er_g * 3.0 && er_b < 0.08,
            "RtRefl tiled+hero native ER tiled+hero lights extracted via RtHitScene illuminate off-screen reflections while filtering inactive pool slots");

      // SyncHeroOnlyLights tiled-light preservation + hero anti-strobe + deterministic Top-2 local shading:
      // Right after extracting a tiled torch at frame 140, simulate async g_frame ticking to 141 before
      //     RecordHeroLight(141, ...) and kDeferredAo calling SyncHeroOnlyLights(141). Slots 16..63 (tiled torch!)
      //     MUST survive untouched instead of wiping to black, hero lights MUST survive mid-frame races with
      //     0.000000 temporal diff, and past TTL (frame 146) both tiled and hero lights MUST expire to 0.
      {
        erdlss::RtHitLight grace = {};
        grace.pos_w[0] = 0.0f;
        grace.pos_w[1] = 1.2f;
        grace.pos_w[2] = 0.0f;
        grace.inv_r2 = 1.0f / 64.0f;
        grace.color[0] = 3.0f;
        grace.color[1] = 1.0f;
        grace.color[2] = 0.2f;
        grace.inv_a = 1.0f;

        erdlss::RtHitLight sconce = {};
        sconce.pos_w[0] = 3.0f;
        sconce.pos_w[1] = 1.2f;
        sconce.pos_w[2] = 0.0f;
        sconce.inv_r2 = 1.0f / 64.0f;
        sconce.color[0] = 0.4f;
        sconce.color[1] = 0.2f;
        sconce.color[2] = 0.05f;
        sconce.inv_a = 1.0f;

        auto run_mirror_hero = [&](uint64_t mf, bool use_sync_hero, std::vector<float>* out_rgba) {
          Check(hit_scene.BuildFrameGeometryTable(mf, &red_ceiling.inst_desc, 1u, nullptr),
                "RtRefl hero-sync BuildFrameGeometryTable");
          Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), "RtRefl hero-sync reset");
          Check(hit_scene.EmitGpuTableUpload(fx.cmd.Get(), mf), "RtRefl hero-sync EmitGpuTableUpload");
          if (use_sync_hero) {
            hit_scene.SyncHeroOnlyLights(fx.cmd.Get(), mf);
          } else {
            hit_scene.ExtractTileLights(fx.cmd.Get(), nullptr, nullptr, 0u, 0u, cam_down, 1.0f, mf);
          }
          erdlss::RtDeferredInputs min;
          min.tlas_va = red_ceiling.tlas->GetGPUVirtualAddress();
          min.tlas_frame = mf;
          min.frame = mf;
          min.gbuf0 = gbuf0.Get();
          min.depth = depth.Get();
          min.gbuf1 = g1_chrome.Get();
          min.gbuf2 = g2_white.Get();
          min.spec_rtv = rtv1;
          fill_cam(min, 0.0f);
          min.ao_enabled = false;
          min.refl_enabled = true;
          min.refl_debug_mode = 3;  // Perfect Mirror
          min.use_alpha_test = false;
          min.use_screen_history = false;
          min.use_surface_cache = false;
          min.hit_scene = &hit_scene;
          Check(indirect.RunDeferred(fx.cmd.Get(), min), "RtRefl hero-sync RunDeferred");
          Check(SUCCEEDED(fx.cmd->Close()), "RtRefl hero-sync close");
          ID3D12CommandList* mcl = fx.cmd.Get();
          fx.queue->ExecuteCommandLists(1, &mcl);
          fx.WaitQueue(fx.queue.Get());
          ID3D12Resource* rtex = nullptr;
          DXGI_FORMAT rfmt = DXGI_FORMAT_UNKNOWN;
          uint32_t rw = 0, rh = 0;
          Check(indirect.TryGetReflOutput(mf, &rtex, &rfmt, &rw, &rh) && rtex != nullptr, "RtRefl hero-sync TryGetReflOutput");
          ReadbackRgba16F(fx, rtex, kW, kH, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, out_rgba);
        };

        std::vector<float> m_full, m_raced, m_expired;
        hit_scene.RecordHeroLight(141, grace);
        hit_scene.RecordHeroLight(141, sconce);
        // SyncHeroOnlyLights(141) triggers because last_extract_frame_ (140) < hero_frame_ (141)!
        // Must preserve the bright tiled torch in slot 16 (so r_full > 2.0, NOT ~0.68 hero-only!).
        run_mirror_hero(141, true, &m_full);

        // Simulate ExtractTileLights(142) racing when ONLY the dim sconce has recorded on frame 142.
        hit_scene.RecordHeroLight(142, sconce);
        run_mirror_hero(142, true, &m_raced);

        // Advance past 4-frame tile TTL and 3-frame hero TTL (frame 146) -> both expire cleanly.
        run_mirror_hero(146, false, &m_expired);

        double r_full = 0, g_full = 0, b_full = 0;
        double r_raced = 0, g_raced = 0, b_raced = 0;
        double r_exp = 0, g_exp = 0, b_exp = 0;
        ComputeMeanRect(m_full, kW, 24, 40, 24, 40, &r_full, &g_full, &b_full);
        ComputeMeanRect(m_raced, kW, 24, 40, 24, 40, &r_raced, &g_raced, &b_raced);
        ComputeMeanRect(m_expired, kW, 24, 40, 24, 40, &r_exp, &g_exp, &b_exp);
        double max_diff = 0.0;
        for (uint32_t y = 24; y < 40; ++y) {
          for (uint32_t x = 24; x < 40; ++x) {
            for (uint32_t c = 0; c < 3; ++c) {
              const size_t idx = (static_cast<size_t>(y) * kW + x) * 4u + c;
              max_diff = (std::max)(max_diff, static_cast<double>(std::fabs(m_full[idx] - m_raced[idx])));
            }
          }
        }
        std::printf("  [RtRefl] SyncHeroOnlyLights tile-preserve + anti-strobe: full=%.4f raced=%.4f maxDiff=%.6f expired=%.5f\n",
                    r_full, r_raced, max_diff, r_exp + g_exp + b_exp);
        Check(r_full > 2.00 && max_diff < 1e-5 && (r_exp + g_exp + b_exp) < 1e-5,
              "RtRefl hero-sync SyncHeroOnlyLights preserves tiled lights (slots 16..63) and hero lights across async g_frame ticks");
      }
    }
  }

  hit_scene.Shutdown();
  envmap.Shutdown();
  indirect.Shutdown();
  fx.CheckNoD3dErrors("RtIndirect Vanilla+ Full-Res RTAO & GGX reflections");
}

}  // namespace erdlss_test
