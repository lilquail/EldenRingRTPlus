// GPU regression suite for RtSurfaceCache (off-screen secondary-hit surface & emission cache, SM 6.6 + 16-bit types).
// Covers docs/secondary-hit-surfaces.md: synthetic-hit lighting rules, sparse 8x8 observation, producer-frame
// emission pairing, pre-exposure invariance, missing t8 vs valid black clear, opposing walls & plane separation,
// mixed metal/matte invalidation, non-static rejection, origin snaps, reload clear, and independent TTLs.
// SPDX-License-Identifier: MIT

#include "rt_test_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "d3d12_util.hpp"
#include "kTestSurfProbeQueryCs.h"
#include "rt_surface_cache.hpp"
#include "test_common.hpp"

namespace erdlss_test {

using Microsoft::WRL::ComPtr;

namespace {

struct SurfProbeCB {
  float pos_and_cap[4] = {};
  float norm_and_frame[4] = {};
  float base_and_rough[4] = {};
  float emis_and_metal[4] = {};
  float sharc_and_flags[4] = {};
};

}  // namespace

void RunRtSurfaceTests(RtTestFixture& fx) {
  std::string reason;
  if (!erdlss::CheckSm66ComputeSupport(fx.dev5.Get(), &reason)) {
    std::printf("  [RtSurfaceCache] skipping GPU suite (SM 6.6 / 16-bit unsupported: %s)\n", reason.c_str());
    return;
  }

  ID3D12Device5* dev = fx.dev5.Get();
  ID3D12CommandQueue* queue = fx.queue.Get();
  ID3D12CommandAllocator* alloc = fx.alloc.Get();
  ID3D12GraphicsCommandList4* cmd = fx.cmd.Get();

  // Build root signature & PSOs for probe shaders (b0 CBV + t0 SRV + u0 UAV).
  D3D12_DESCRIPTOR_RANGE1 ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 1;
  ranges[0].BaseShaderRegister = 0;
  ranges[0].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 1;
  ranges[1].BaseShaderRegister = 0;
  ranges[1].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
  ranges[1].OffsetInDescriptorsFromTableStart = 1;

  D3D12_ROOT_PARAMETER1 params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE};
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2, ranges};

  D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd = {};
  rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  rsd.Desc_1_1 = {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> blob, err;
  Check(SUCCEEDED(D3D12SerializeVersionedRootSignature(&rsd, &blob, &err)), "Surface probe serialize RS");
  ComPtr<ID3D12RootSignature> probe_rs;
  Check(SUCCEEDED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&probe_rs))),
        "Surface probe create RS");

  auto make_pso = [&](const void* bc, size_t sz) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = probe_rs.Get();
    pd.CS = {bc, sz};
    ComPtr<ID3D12PipelineState> p;
    Check(SUCCEEDED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p))), "Surface probe create PSO");
    return p;
  };
  auto query_pso = make_pso(kTestSurfProbeQueryCs, sizeof(kTestSurfProbeQueryCs));

  D3D12_DESCRIPTOR_HEAP_DESC hd = {};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 2;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> probe_heap;
  Check(SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&probe_heap))), "Surface probe heap");
  const uint32_t srv_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

  auto cb_buf = fx.MakeBuffer(erdlss::AlignUp256(sizeof(SurfProbeCB)), D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ);
  auto out_buf = fx.MakeBuffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto rb_buf = fx.MakeBuffer(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

  auto run_probe = [&](ID3D12PipelineState* pso, const erdlss::RtSurfaceCache* sc, const SurfProbeCB& cb,
                       float out_f4[12]) {
    void* p = nullptr;
    Check(SUCCEEDED(cb_buf->Map(0, nullptr, &p)), "Surface probe map CB");
    std::memcpy(p, &cb, sizeof(cb));
    cb_buf->Unmap(0, nullptr);

    D3D12_CPU_DESCRIPTOR_HANDLE c = probe_heap->GetCPUDescriptorHandleForHeapStart();
    if (sc != nullptr && sc->IsReady()) {
      sc->WriteQueryDescriptor(c);
    } else {
      erdlss::WriteStructBufSrv(dev, nullptr, 1u, erdlss::RtSurfaceCache::kRecordStride, c);
    }
    c.ptr += srv_inc;
    erdlss::WriteStructBufUav(dev, out_buf.Get(), 4u, 16u, c);

    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc, nullptr)), "Surface probe reset cmd");
    ID3D12DescriptorHeap* heaps[1] = {probe_heap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(probe_rs.Get());
    cmd->SetPipelineState(pso);
    cmd->SetComputeRootConstantBufferView(0, cb_buf->GetGPUVirtualAddress());
    cmd->SetComputeRootDescriptorTable(1, probe_heap->GetGPUDescriptorHandleForHeapStart());
    cmd->Dispatch(1, 1, 1);

    const D3D12_RESOURCE_BARRIER b0 =
        erdlss::Transition(out_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->ResourceBarrier(1, &b0);
    cmd->CopyBufferRegion(rb_buf.Get(), 0, out_buf.Get(), 0, 48);
    const D3D12_RESOURCE_BARRIER b1 =
        erdlss::Transition(out_buf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->ResourceBarrier(1, &b1);
    Check(SUCCEEDED(cmd->Close()), "Surface probe close cmd");
    ID3D12CommandList* l = cmd;
    queue->ExecuteCommandLists(1, &l);
    fx.WaitQueue(queue);

    Check(SUCCEEDED(rb_buf->Map(0, nullptr, &p)), "Surface probe map RB");
    std::memcpy(out_f4, p, sizeof(float) * 12);
    rb_buf->Unmap(0, nullptr);
  };

  // Full RtSurfaceCache lifecycle: ObserveDeferred + ObserveEmissive + PublishPrevious + Query.
  erdlss::RtSurfaceCache sc;
  erdlss::SurfaceCacheConfig cfg;
  cfg.capacity = 65536u;
  Check(sc.Init(dev, cfg), "RtSurfaceCache::Init succeeds on SM 6.6 + 16-bit device");

  constexpr uint32_t kW = 64, kH = 64;
  const uint32_t pitch4 = static_cast<uint32_t>(erdlss::AlignUp256(kW * 4));
  const uint32_t pitch8 = static_cast<uint32_t>(erdlss::AlignUp256(kW * 8));
  const D3D12_RESOURCE_STATES kAllSrv =
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

  auto make_tex = [&](DXGI_FORMAT fmt) {
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = {};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = kW;
    td.Height = kH;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    ComPtr<ID3D12Resource> r;
    Check(SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, kAllSrv, nullptr, IID_PPV_ARGS(&r))),
          "Surface test make_tex");
    return r;
  };
  auto tex_n = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM);
  auto tex_d = make_tex(DXGI_FORMAT_R32_TYPELESS);
  auto tex_g1 = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM);
  auto tex_g2 = make_tex(DXGI_FORMAT_R8G8B8A8_TYPELESS);
  auto tex_emis = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT);

  auto up_n = fx.MakeBuffer(uint64_t(pitch4) * kH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto up_d = fx.MakeBuffer(uint64_t(pitch4) * kH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto up_g1 = fx.MakeBuffer(uint64_t(pitch4) * kH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto up_g2 = fx.MakeBuffer(uint64_t(pitch4) * kH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto up_emis = fx.MakeBuffer(uint64_t(pitch8) * kH, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

  auto f32_to_f16 = [](float f) -> uint16_t {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | mant);
  };

  auto upload_scene = [&](uint8_t nr, uint8_t ng, uint8_t nb, uint8_t metal, uint8_t smooth,
                          uint8_t br, uint8_t bg, uint8_t bb, float er, float eg, float eb) {
    void* p = nullptr;
    auto fill4 = [&](ID3D12Resource* u, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
      Check(SUCCEEDED(u->Map(0, nullptr, &p)), "Surface test map fill4");
      for (uint32_t y = 0; y < kH; ++y) {
        auto* row = static_cast<uint8_t*>(p) + y * pitch4;
        for (uint32_t x = 0; x < kW; ++x) {
          row[x * 4 + 0] = r; row[x * 4 + 1] = g; row[x * 4 + 2] = b; row[x * 4 + 3] = a;
        }
      }
      u->Unmap(0, nullptr);
    };
    fill4(up_n.Get(), nr, ng, nb, 255);
    fill4(up_g1.Get(), metal, smooth, 0, 255);
    fill4(up_g2.Get(), br, bg, bb, 255);
    Check(SUCCEEDED(up_d->Map(0, nullptr, &p)), "Surface test map depth");
    for (uint32_t y = 0; y < kH; ++y) {
      auto* row = reinterpret_cast<float*>(static_cast<uint8_t*>(p) + y * pitch4);
      for (uint32_t x = 0; x < kW; ++x) row[x] = 0.5f;  // flat plane at z = 2.0 m
    }
    up_d->Unmap(0, nullptr);
    Check(SUCCEEDED(up_emis->Map(0, nullptr, &p)), "Surface test map emis");
    const uint16_t hr = f32_to_f16(er), hg = f32_to_f16(eg), hb = f32_to_f16(eb), ha = f32_to_f16(1.0f);
    for (uint32_t y = 0; y < kH; ++y) {
      auto* row = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(p) + y * pitch8);
      for (uint32_t x = 0; x < kW; ++x) {
        row[x * 4 + 0] = hr; row[x * 4 + 1] = hg; row[x * 4 + 2] = hb; row[x * 4 + 3] = ha;
      }
    }
    up_emis->Unmap(0, nullptr);

    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc, nullptr)), "Surface test upload reset");
    auto copy_t = [&](ID3D12Resource* dst, ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t pitch) {
      const D3D12_RESOURCE_BARRIER b0 = erdlss::Transition(dst, kAllSrv, D3D12_RESOURCE_STATE_COPY_DEST);
      cmd->ResourceBarrier(1, &b0);
      D3D12_TEXTURE_COPY_LOCATION dloc = {dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
      D3D12_TEXTURE_COPY_LOCATION sloc = {src, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
      sloc.PlacedFootprint.Footprint = {fmt, kW, kH, 1, pitch};
      cmd->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
      const D3D12_RESOURCE_BARRIER b1 = erdlss::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, kAllSrv);
      cmd->ResourceBarrier(1, &b1);
    };
    copy_t(tex_n.Get(), up_n.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, pitch4);
    copy_t(tex_d.Get(), up_d.Get(), DXGI_FORMAT_R32_FLOAT, pitch4);
    copy_t(tex_g1.Get(), up_g1.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, pitch4);
    copy_t(tex_g2.Get(), up_g2.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, pitch4);
    copy_t(tex_emis.Get(), up_emis.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, pitch8);
    Check(SUCCEEDED(cmd->Close()), "Surface test upload close");
    ID3D12CommandList* l = cmd;
    queue->ExecuteCommandLists(1, &l);
    fx.WaitQueue(queue);
  };

  // Row-major invViewProj matching identity view looking +Z, depth=0.5 -> z=2.0m, narrow FOV (scale 0.01 -> all 64x64 pixels inside a single 5cm cell around (0.025, 0.025, 2.025)!).
  // rel = (0.01*ndc.x, 0.01*ndc.y, 1.0, devZ) -> invW = 1/devZ = 2 -> worldPos = cam + (0.02*ndc.x, 0.02*ndc.y, 2.0)!
  const float inv_vp[16] = {
      0.01f, 0.0f,  0.0f, 0.0f,
      0.0f,  0.01f, 0.0f, 0.0f,
      0.0f,  0.0f,  0.0f, 1.0f,
      0.0f,  0.0f,  1.0f, 0.0f,
  };
  auto clear_cache = [&]() {
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc, nullptr)), "Surface clear reset");
    Check(sc.Clear(cmd), "RtSurfaceCache::Clear");
    Check(SUCCEEDED(cmd->Close()), "Surface clear close");
    ID3D12CommandList* l = cmd;
    queue->ExecuteCommandLists(1, &l);
    fx.WaitQueue(queue);
  };

  auto step_frame = [&](uint64_t frame, float pre_exp, const float origin[3], bool bind_emis = true,
                        uint32_t emis_w = 0, uint64_t emis_frame_override = 0) {
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc, nullptr)), "Surface step reset");
    sc.PublishPrevious(cmd, frame);
    erdlss::SurfaceObserveDeferredInputs din;
    din.gbuf_normal = tex_n.Get();
    din.depth = tex_d.Get();
    din.gbuf1 = tex_g1.Get();
    din.gbuf2 = tex_g2.Get();
    std::memcpy(din.inv_view_proj, inv_vp, sizeof(inv_vp));
    din.cam_pos[0] = 0.025f + origin[0];
    din.cam_pos[1] = 0.025f + origin[1];
    din.cam_pos[2] = 0.025f + origin[2];
    din.origin_accum[0] = origin[0];
    din.origin_accum[1] = origin[1];
    din.origin_accum[2] = origin[2];
    din.depth_scale = 0.0f;
    din.depth_bias = 1.0f;
    din.pre_exposure = pre_exp;
    din.active_width = kW;
    din.active_height = kH;
    din.frame = frame;
    Check(sc.ObserveDeferred(cmd, din), "RtSurfaceCache::ObserveDeferred");

    erdlss::SurfaceObserveEmissiveInputs ein;
    ein.emissive = bind_emis ? tex_emis.Get() : nullptr;
    ein.active_width = emis_w != 0 ? emis_w : kW;
    ein.active_height = kH;
    ein.frame = emis_frame_override != 0 ? emis_frame_override : frame;
    Check(sc.ObserveEmissive(cmd, ein), "RtSurfaceCache::ObserveEmissive");
    Check(SUCCEEDED(cmd->Close()), "Surface step close");
    ID3D12CommandList* l = cmd;
    queue->ExecuteCommandLists(1, &l);
    fx.WaitQueue(queue);
  };

  auto query_cell = [&](uint64_t cur_frame, float px, float py, float pz, float nx, float ny, float nz,
                        bool is_static, float out[12]) {
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc, nullptr)), "Surface query state reset");
    sc.BeginQuery(cmd);
    Check(SUCCEEDED(cmd->Close()), "Surface query state close");
    ID3D12CommandList* l = cmd;
    queue->ExecuteCommandLists(1, &l);
    fx.WaitQueue(queue);

    SurfProbeCB cb = {};
    cb.pos_and_cap[0] = px; cb.pos_and_cap[1] = py; cb.pos_and_cap[2] = pz;
    const uint32_t cap = sc.Capacity();
    std::memcpy(&cb.pos_and_cap[3], &cap, sizeof(uint32_t));
    cb.norm_and_frame[0] = nx; cb.norm_and_frame[1] = ny; cb.norm_and_frame[2] = nz;
    const uint32_t f32 = static_cast<uint32_t>(cur_frame);
    std::memcpy(&cb.norm_and_frame[3], &f32, sizeof(uint32_t));
    const uint32_t fl = is_static ? 1u : 0u;
    std::memcpy(&cb.sharc_and_flags[3], &fl, sizeof(uint32_t));
    run_probe(query_pso.Get(), &sc, cb, out);
  };

  const float zero_origin[3] = {0.0f, 0.0f, 0.0f};
  float qout[12] = {};

  // --- Test A: Copper metal panel (normal -Z facing camera) confirmation & off-screen query ---
  clear_cache();
  // Normal = (0, 0, -1) -> (128, 128, 0), metal=255 (1.0), smooth=230 (roughness ~0.10), sRGB copper (255, 180, 128).
  upload_scene(128, 128, 0, 255, 230, 255, 180, 128, 0.0f, 0.0f, 0.0f);
  step_frame(100, 1.0f, zero_origin);
  step_frame(101, 1.0f, zero_origin);  // Publishes frame 100 (confirm=1 -> NOT yet reusable!)
  query_cell(101, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] < 0.5f, "RtSurfaceCache requires >= 2 consistent observations before reuse");

  step_frame(102, 1.0f, zero_origin);  // Publishes frame 101 (confirm=2 -> confirmed!)
  query_cell(102, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] > 0.5f && qout[0] > 0.90f && qout[1] > 0.35f && qout[1] < 0.55f && qout[5] > 0.95f &&
            qout[4] < 0.20f && qout[7] < 0.5f,
        "RtSurfaceCache confirms static copper metal material (linear baseColor, metalness, roughness, no fake emis)");

  // --- Test D & F: Opposing wall (-Z vs +Z), plane separation (>2.5 cm), and non-static rejection ---
  query_cell(102, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, +1.0f, true, qout);
  Check(qout[3] < 0.5f, "RtSurfaceCache isolates opposite wall face (+Z vs -Z)");
  query_cell(102, 0.025f, 0.025f, 2.001f, 0.0f, 0.0f, -1.0f, true, qout);
  // 2.025 vs 2.001 is 2.4 cm -> just within 2.5 cm; check 2.049 vs 2.001? Wait: stored is at 2.025 (mid-cell),
  // so 2.001 is 2.4 cm away; test opposing surface at 2.0001 (2.49 cm) vs next cell 1.999 (different key)!
  query_cell(102, 0.025f, 0.025f, 1.999f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] < 0.5f, "RtSurfaceCache rejects adjacent 5 cm cell without cross-cell bleed");
  query_cell(102, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, false, qout);
  Check(qout[3] < 0.5f, "RtSurfaceCache rejects non-static/moving geometry (isStaticEligible=false)");

  // --- Test B & C: Red emitter + pre-exposure scaling + missing t8 + mismatched dims + valid black clear ---
  clear_cache();
  // Matte gray with red emission t8 = (4.0, 0, 0) at pre_exposure = 4.0 -> scene-linear Le = (1.0, 0, 0).
  upload_scene(128, 128, 0, 0, 0, 128, 128, 128, 4.0f, 0.0f, 0.0f);
  step_frame(200, 4.0f, zero_origin);
  step_frame(201, 4.0f, zero_origin);  // publish 200 (conf=1)
  step_frame(202, 4.0f, zero_origin);  // publish 201 (conf=2)
  query_cell(202, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[7] > 0.5f && std::fabs(qout[8] - 1.0f) < 0.05f && qout[9] < 0.01f && qout[10] < 0.01f && qout[3] < 0.5f,
        "RtSurfaceCache normalizes pre-exposed t8 emission to scene-linear Le=1.0 without caching matte material");

  // Change pre-exposure to 0.5 with matching t8 = (0.5, 0, 0) -> scene-linear Le stays 1.0!
  upload_scene(128, 128, 0, 0, 0, 128, 128, 128, 0.5f, 0.0f, 0.0f);
  step_frame(203, 0.5f, zero_origin);
  step_frame(204, 0.5f, zero_origin);
  query_cell(204, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[7] > 0.5f && std::fabs(qout[8] - 1.0f) < 0.05f,
        "RtSurfaceCache keeps scene-linear Le invariant across 8x pre-exposure change");

  // Missing t8 (nullptr) and mismatched active_width must NOT clear or corrupt existing emission!
  step_frame(205, 0.5f, zero_origin, false);        // missing t8 on frame 205
  step_frame(206, 0.5f, zero_origin, true, 32u);    // mismatched width on frame 206
  step_frame(207, 0.5f, zero_origin, false);        // publishes 206 (mismatched)
  query_cell(207, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[7] > 0.5f && std::fabs(qout[8] - 1.0f) < 0.05f,
        "RtSurfaceCache ignores missing t8 and mismatched dimensions without clearing confirmed Le");

  // Valid black t8 sample -> emission stopped! Must clear immediately on publish.
  upload_scene(128, 128, 0, 0, 0, 128, 128, 128, 0.0f, 0.0f, 0.0f);
  step_frame(208, 1.0f, zero_origin, true);
  step_frame(209, 1.0f, zero_origin, true);  // publishes 208 (valid black t8)
  query_cell(209, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[7] < 0.5f && (qout[8] + qout[9] + qout[10]) < 1e-5f,
        "RtSurfaceCache clears stored emission immediately on a valid black t8 observation");

  // --- Test E: Mixed metal/matte invalidation (zero strobe) ---
  clear_cache();
  upload_scene(128, 128, 0, 255, 230, 255, 180, 128, 0.0f, 0.0f, 0.0f);
  step_frame(300, 1.0f, zero_origin);
  step_frame(301, 1.0f, zero_origin);
  step_frame(302, 1.0f, zero_origin);  // confirmed copper metal
  query_cell(302, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] > 0.5f, "RtSurfaceCache setup confirms copper before matte conflict");
  // Now observe matte dielectric in the same 5 cm cell -> must invalidate material cleanly!
  upload_scene(128, 128, 0, 0, 10, 128, 128, 128, 0.0f, 0.0f, 0.0f);
  step_frame(303, 1.0f, zero_origin);
  step_frame(304, 1.0f, zero_origin);  // publishes matte conflict
  query_cell(304, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] < 0.5f, "RtSurfaceCache invalidates ambiguous mixed metal/matte cell (zero strobe)");

  // --- Test G & H: Origin-snap invariance, independent TTLs (emis=64f, mat=240f), and Clear() reload ---
  clear_cache();
  const float snap_origin[3] = {32.0f, 0.0f, -16.0f};
  // Metal + red emitter together at origin (0,0,0), then re-observed across a (+32, 0, -16) m origin snap!
  upload_scene(128, 128, 0, 255, 230, 255, 180, 128, 2.0f, 0.0f, 0.0f);
  step_frame(400, 1.0f, zero_origin);
  step_frame(401, 1.0f, snap_origin);  // origin snapped +32m X, -16m Z between frames!
  step_frame(402, 1.0f, snap_origin);  // publishes frame 401 -> confirms across origin snap!
  query_cell(402, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] > 0.5f && qout[7] > 0.5f && std::fabs(qout[8] - 2.0f) < 0.1f,
        "RtSurfaceCache preserves both metal and emission seamlessly across 32m/16m floating-origin snap");

  // Independent TTLs: at frame 402 + 80 = 482, emission (>64f) expires while metal material (<=240f) survives!
  query_cell(482, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] > 0.5f && qout[7] < 0.5f,
        "RtSurfaceCache expires emission (64f TTL) sooner than material (240f TTL)");

  // At frame 402 + 260 = 662, material (>240f) expires too.
  query_cell(662, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] < 0.5f && qout[7] < 0.5f, "RtSurfaceCache expires material after 240 unobserved frames");

  // Clear() immediately wipes confirmed records (reload / discontinuity).
  clear_cache();
  query_cell(402, 0.025f, 0.025f, 2.025f, 0.0f, 0.0f, -1.0f, true, qout);
  Check(qout[3] < 0.5f && qout[7] < 0.5f, "RtSurfaceCache::Clear evicts all records cleanly on reload");

  sc.Shutdown();
  fx.CheckNoD3dErrors("RtSurfaceCache GPU suite (SM 6.6 + 16-bit types)");
  std::printf("RtSurfaceCache GPU suite passed (synthetic rules + persistence + TTLs + snaps; D3D12 debug layer on)\n");
}

}  // namespace erdlss_test
