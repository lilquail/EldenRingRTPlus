// GPU regression checks for RT auxiliary features (RtTimer, RtDebugDisplay, DiagCapture) and --rt suite entry point.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "d3d12_util.hpp"
#include "diag_capture.hpp"
#include "kRtDebugDisplayVs.h"
#include "kTestPbrCs.h"
#include "rt_debug_display.hpp"
#include "rt_timer.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>

namespace erdlss_test {

using BatchMode = erdlss::RtBlasBatch::Mode;
using Microsoft::WRL::ComPtr;

static void CheckPbr(RtTestFixture& fx) {
  ComPtr<ID3D12RootSignature> root;
  Check(SUCCEEDED(fx.dev5->CreateRootSignature(0, kTestPbrCs, sizeof(kTestPbrCs), IID_PPV_ARGS(&root))),
        "PBR probe root signature");
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root.Get();
  desc.CS = {kTestPbrCs, sizeof(kTestPbrCs)};
  ComPtr<ID3D12PipelineState> pso;
  Check(SUCCEEDED(fx.dev5->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso))), "PBR probe pipeline");
  constexpr UINT64 bytes = 33 * 4 * sizeof(float);
  auto output = fx.MakeBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto readback = fx.MakeBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), pso.Get())), "Reset PBR probe");
  fx.cmd->SetComputeRootSignature(root.Get());
  fx.cmd->SetComputeRootUnorderedAccessView(0, output->GetGPUVirtualAddress());
  fx.cmd->Dispatch(1, 1, 1);
  const auto barrier = erdlss::Transition(output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                          D3D12_RESOURCE_STATE_COPY_SOURCE);
  fx.cmd->ResourceBarrier(1, &barrier);
  fx.cmd->CopyResource(readback.Get(), output.Get());
  Check(SUCCEEDED(fx.cmd->Close()), "Close PBR probe");
  ID3D12CommandList* list = fx.cmd.Get();
  fx.queue->ExecuteCommandLists(1, &list);
  fx.WaitQueue(fx.queue.Get());
  void* data = nullptr;
  Check(SUCCEEDED(readback->Map(0, nullptr, &data)), "Read PBR probe");
  const auto* samples = static_cast<const float*>(data);
  for (int i = 0; i < 30; ++i) {
    const float* p = samples + 4 * i;
    Check(p[0] >= 0 && p[1] >= 0.7999f && p[1] <= 1.0001f && p[2] <= 1.00001f &&
              std::fabs(p[1] - (0.8f + 0.2f * p[0])) < 0.0003f,
          "White furnace preserves GGX and bounds gray, saturated and metallic materials");
    if (i == 7 || i == 8) {
      std::printf("  [PBR] NoV %.1f additive %.5f shared %.5f\n", i == 7 ? 0.2 : 0.1, 0.8 + p[0], p[1]);
      Check(std::fabs(p[0] - (i == 7 ? 0.352f : 0.595f)) < 0.004f, "Grazing GGX reproduces reference");
    }
  }
  const float* one = samples + 4 * 30;
  const float* three = one + 4;
  const float* eight = three + 4;
  Check(one[0] == 1 && std::fabs(one[1] - 36) < 1e-4f && one[3] >= 1 && one[3] <= 8,
        "One shadow ray represents the full light reservoir");
  Check(three[0] == 3 && std::fabs(three[1] - 36) < 1e-4f && three[2] == 384 && three[3] >= 1 && three[3] <= 6,
        "Three rays keep lights 7 and 8 and sample one of the six remaining lights");
  Check(eight[0] == 8 && eight[1] == 36 && eight[2] == 510 && eight[3] == 0,
        "A full shadow budget retains every contributing light exactly once");
  readback->Unmap(0, nullptr);
}

void RunRtFeatureTests(RtTestFixture& fx) {
  CheckPbr(fx);
  auto& batch = fx.batch;
  auto& alloc = fx.alloc;
  auto& cmd = fx.cmd;
  auto& queue = fx.queue;
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  (void)kNumObjects;

  // 7) Live RT GPU timer (RtTimer): measure anim + BLAS + TLAS across multiple frames (native & batched) with D3D12 debug layer,
  // and verify rttime on produces identical batching counters to rttime off (no EndQuery flush distortion).
  {
    erdlss::RtTimer timer;
    Check(timer.Init(fx.dev5.Get()), "init RtTimer");
    batch.SetMaxScratchBytes(16ull * 1024ull * 1024ull);
    batch.SetGroupCap(4);
    batch.SetMode(BatchMode::kGroupBarriers);
    batch.SetTimer(&timer);

    auto run_batched_frame = [&]() {
      batch.ResetCounters();
      Check(SUCCEEDED(alloc->Reset()), "reset alloc for RtTimer invariance");
      Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for RtTimer invariance");
      for (uint32_t i = 0; i < kNumObjects; ++i) {
        fx.RecordAnim(cmd.Get(), i, 0.0f, 0.0f, 0.0f);
        fx.RecordBlasRefit(cmd.Get(), i);
      }
      Check(SUCCEEDED(cmd->Close()), "close RtTimer invariance cmd");
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());
      return batch.GetStats();
    };

    timer.SetEnabled(false);
    const auto st_off = run_batched_frame();
    timer.SetEnabled(true);
    const auto st_on = run_batched_frame();
    timer.OnFrameEnd(queue.Get());
    Check(st_on.refits_intercepted == st_off.refits_intercepted && st_on.refits_grouped == st_off.refits_grouped &&
              st_on.groups_flushed == st_off.groups_flushed && st_on.flushes_cap == st_off.flushes_cap &&
              st_on.flushes_close == st_off.flushes_close && st_on.flushes_hazard == st_off.flushes_hazard &&
              st_on.flushes_boundary == st_off.flushes_boundary && st_on.early_flushes == 0 &&
              st_on.read_to_uav_hoisted == st_off.read_to_uav_hoisted &&
              st_on.read_to_uav_hoisted == kNumObjects - 1,
          "rttime on must not change BLAS batching or READ->UAV hoisting counters");

    for (int f = 0; f < 6; ++f) {
      batch.SetMode(f < 3 ? BatchMode::kNative : BatchMode::kGroupBarriers);
      Check(SUCCEEDED(alloc->Reset()), "reset alloc for RtTimer");
      Check(SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for RtTimer");
      for (uint32_t i = 0; i < kNumObjects; ++i) {
        fx.RecordAnim(cmd.Get(), i, 0.0f, 0.0f, 0.0f);
        fx.RecordBlasRefit(cmd.Get(), i);
      }
      fx.RecordTlasBuild(cmd.Get());
      Check(SUCCEEDED(cmd->Close()), "close RtTimer cmd");
      ID3D12CommandList* list = cmd.Get();
      queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(queue.Get());
      timer.OnFrameEnd(queue.Get());
    }
    // Pump 2 extra OnFrameEnd calls after GPU idle so the last recorded slots resolve and read back.
    for (int p = 0; p < 2; ++p) {
      fx.WaitQueue(queue.Get());
      timer.OnFrameEnd(queue.Get());
    }
    const erdlss::RtTimer::Timings tm = timer.GetTimings();
    Check(tm.samples >= 3 && tm.total_ms > 0.0 &&
              tm.stage_ms[static_cast<size_t>(erdlss::RtStage::kAnim)] > 0.0 &&
              tm.stage_ms[static_cast<size_t>(erdlss::RtStage::kBlas)] > 0.0 &&
              tm.stage_ms[static_cast<size_t>(erdlss::RtStage::kTlas)] > 0.0,
          "RtTimer must report positive GPU ms for anim, BLAS, and TLAS");
    Check(tm.measured_union_ms > 0.0 && tm.measured_union_ms <= tm.total_ms + 1e-6,
          "RtTimer measured_union_ms must be positive and <= total_ms");
    Check(tm.category_ms[static_cast<size_t>(erdlss::RtStageCategory::kAsGeom)] > 0.0,
          "RtTimer category_ms[kAsGeom] must accumulate AS & geometry GPU time");
    Check(tm.stage_calls[static_cast<size_t>(erdlss::RtStage::kBlas)] >= 1.0f &&
              tm.stage_max_ms[static_cast<size_t>(erdlss::RtStage::kBlas)] >=
                  tm.stage_p95_ms[static_cast<size_t>(erdlss::RtStage::kBlas)] &&
              tm.stage_p95_ms[static_cast<size_t>(erdlss::RtStage::kBlas)] > 0.0,
          "RtTimer must compute per-stage call counts, P95, and peak ms");
    Check(tm.frame_gpu_ms > 0.0 && tm.history_count >= 2,
          "RtTimer must measure Present-to-Present GPU frame time and sparkline history");
    const std::string report = timer.FormatReport(16.67);
    Check(report.find("GPU Frame:") != std::string::npos && report.find("ER BLAS Refit/Build") != std::string::npos,
          "RtTimer::FormatReport must include GPU frame summary and per-stage breakdown");
    timer.ResetStats();
    Check(timer.GetTimings().samples == 0 && timer.GetTimings().history_count == 0,
          "RtTimer::ResetStats must clear rolling samples and frame history");
    // Drain resolved, waiting and partially recorded frames from the previous comparison.
    for (int f = 0; f < 3; ++f) {
      fx.WaitQueue(queue.Get());
      timer.OnFrameEnd(queue.Get());
    }
    Check(timer.GetTimings().samples == 0, "In-flight samples must not cross an RT+ comparison reset");
    fx.WaitQueue(queue.Get());
    timer.OnFrameEnd(queue.Get());
    Check(timer.GetTimings().samples == 1, "Fresh GPU timing samples resume after the comparison reset");
    timer.SetEnabled(false);
    Check(timer.GetTimings().samples == 0, "disabling RtTimer must reset samples");
    // Verify Reset(alloc, initial_pso) preserves the initial PSO for animation classification.
    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), fx.anim_pso.Get())),
          "reset cmd with initial anim PSO");
    Check(batch.ClassifyCurrentPso(cmd.Get()) == erdlss::RtStage::kAnim,
          "HookReset must preserve non-null initial PSO");
    Check(SUCCEEDED(cmd->Close()), "close initial-PSO cmd");
    batch.SetTimer(nullptr);
    fx.WaitQueue(queue.Get());
    timer.Shutdown();
    fx.CheckNoD3dErrors("RtTimer live GPU timings");
  }

  // 8) Full-screen RT debug display pass (SDR + HDR10 PQ back buffers, all channel modes, D3D12 debug layer on).
  {
    erdlss::RtDebugDisplay dbg;
    Check(dbg.Init(fx.dev5.Get()), "init RtDebugDisplay");
    erdlss::RtDebugView parsed = erdlss::RtDebugView::kOff;
    Check(erdlss::RtDebugDisplay::ParseView("sun-raw", &parsed) && parsed == erdlss::RtDebugView::kSunRaw &&
              erdlss::RtDebugDisplay::ParseView("ao-raw", &parsed) && parsed == erdlss::RtDebugView::kAoRaw &&
              erdlss::RtDebugDisplay::ParseView("mask", &parsed) && parsed == erdlss::RtDebugView::kMask &&
              erdlss::RtDebugDisplay::ParseView("instances", &parsed) && parsed == erdlss::RtDebugView::kInstances &&
              erdlss::RtDebugDisplay::ParseView("hitdist", &parsed) && parsed == erdlss::RtDebugView::kHitDist &&
              erdlss::RtDebugDisplay::ParseView("alpha", &parsed) && parsed == erdlss::RtDebugView::kAlpha &&
              erdlss::RtDebugDisplay::ParseView("off", &parsed) && parsed == erdlss::RtDebugView::kOff,
          "RtDebugDisplay view name parsing");

    auto make_tex = [&](DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES init_state) {
      D3D12_HEAP_PROPERTIES hp = {};
      hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC td = {};
      td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      td.Width = 64;
      td.Height = 64;
      td.DepthOrArraySize = 1;
      td.MipLevels = 1;
      td.Format = fmt;
      td.SampleDesc.Count = 1;
      td.Flags = flags;
      ComPtr<ID3D12Resource> res;
      Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, init_state, nullptr,
                                                       IID_PPV_ARGS(&res))),
            "create RtDebugDisplay test texture");
      return res;
    };
    const auto src_tex = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    const auto bb_sdr = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                 D3D12_RESOURCE_STATE_PRESENT);
    const auto bb_hdr = make_tex(DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                 D3D12_RESOURCE_STATE_PRESENT);

    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for RtDebugDisplay");
    const auto run_draw = [&](ID3D12Resource* bb, uint32_t cs, erdlss::RtDebugChannelMode mode) {
      Check(dbg.Draw(cmd.Get(), bb, src_tex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 32, 32, cs, mode),
            "RtDebugDisplay::Draw");
      const D3D12_RESOURCE_BARRIER back =
          erdlss::Transition(bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
      cmd->ResourceBarrier(1, &back);
    };
    run_draw(bb_sdr.Get(), 1u, erdlss::RtDebugChannelMode::kRedGray);
    run_draw(bb_sdr.Get(), 1u, erdlss::RtDebugChannelMode::kAlphaGray);
    run_draw(bb_hdr.Get(), 3u, erdlss::RtDebugChannelMode::kMask);
    Check(SUCCEEDED(cmd->Close()), "close RtDebugDisplay cmd");
    ID3D12CommandList* list = cmd.Get();
    queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(queue.Get());
    dbg.Shutdown();
    fx.CheckNoD3dErrors("RtDebugDisplay draw");
  }


  // 14) General-purpose DiagCapture multi-frame burst + PNG encoder + event timeline test (D3D12 debug layer on).
  {
    erdlss::DiagCapture diag;
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "erdlss_diag_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    diag.RecordEvent(erdlss::DiagCategory::kTlas, "BuildAS_Top", 500, 0x1234ull, 42u);
    diag.RecordEvent(erdlss::DiagCategory::kRays, "DispatchRays", 500, 1ull, 500u, 18.5f);
    Check(diag.StartBurst(tmp_dir, 500, 2,
                          erdlss::kChanFinal | erdlss::kChanAlbedo | erdlss::kChanMaterial, true),
          "DiagCapture::StartBurst arms 2-frame burst");
    Check(diag.WantChannel(erdlss::kChanFinal, 500) && !diag.WantChannel(erdlss::kChanFinal, 502),
          "DiagCapture::WantChannel matches burst frame window");
    Check(diag.WantFirstFrameChannel(erdlss::kChanAlbedo, 500) && !diag.WantFirstFrameChannel(erdlss::kChanAlbedo, 501),
          "DiagCapture::WantFirstFrameChannel restricts G-buffer snapshot to f00");

    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC ad = {};
    ad.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    ad.Width = 32;
    ad.Height = 32;
    ad.DepthOrArraySize = 1;
    ad.MipLevels = 1;
    ad.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    ad.SampleDesc.Count = 1;
    ComPtr<ID3D12Resource> albedo_tex;
    Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &ad,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                     IID_PPV_ARGS(&albedo_tex))),
          "create DiagCapture albedo test texture");
    ad.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    ComPtr<ID3D12Resource> mat_tex;
    Check(SUCCEEDED(fx.dev5->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &ad,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                     IID_PPV_ARGS(&mat_tex))),
          "create DiagCapture material test texture");

    Check(SUCCEEDED(alloc->Reset()) && SUCCEEDED(cmd->Reset(alloc.Get(), nullptr)), "reset cmd for DiagCapture");
    Check(diag.CaptureGpuTexture(fx.dev5.Get(), cmd.Get(), erdlss::kChanAlbedo, "albedo", 500, albedo_tex.Get(),
                                 D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, erdlss::DiagDecodeMode::kUnormDirect, 1.0f,
                                 32, 32),
          "DiagCapture::CaptureGpuTexture records albedo SRGB readback");
    Check(diag.CaptureGpuTexture(fx.dev5.Get(), cmd.Get(), erdlss::kChanMaterial, "material", 500, mat_tex.Get(),
                                 D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, erdlss::DiagDecodeMode::kUnormDirect, 1.0f,
                                 32, 32),
          "DiagCapture::CaptureGpuTexture records material readback");
    Check(SUCCEEDED(cmd->Close()), "close DiagCapture cmd");
    ID3D12CommandList* glist = cmd.Get();
    queue->ExecuteCommandLists(1, &glist);
    fx.WaitQueue(queue.Get());

    std::vector<uint8_t> fake_bb(32u * 32u * 4u, 180u);
    Check(diag.CaptureCpuPixels(erdlss::kChanFinal, "final", 500, fake_bb.data(), 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM,
                                erdlss::DiagDecodeMode::kUnormDirect),
          "DiagCapture::CaptureCpuPixels stores backbuffer image");
    erdlss::DiagFrameMeta meta;
    meta.frame = 500;
    meta.tlas_seq = 1;
    meta.tlas_frame = 500;
    diag.RecordFrameMeta(meta);

    Check(diag.TickPresent(502).empty(), "DiagCapture waits 3 frames after burst end before flushing");
    const std::string done = diag.TickPresent(505);
    Check(!done.empty() && !diag.BurstActive(), "DiagCapture flushes burst PNGs + timeline + summary after drain");

    bool found_png = false, found_timeline = false, found_summary = false, found_albedo_hist = false;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(tmp_dir, ec)) {
      const std::string fn = entry.path().filename().string();
      if (fn == "f00_albedo.png") {
        std::ifstream f(entry.path(), std::ios::binary);
        uint8_t sig[8] = {};
        f.read(reinterpret_cast<char*>(sig), 8);
        found_png = (sig[0] == 137 && sig[1] == 80 && sig[2] == 78 && sig[3] == 71);
      } else if (fn == "timeline.txt") {
        found_timeline = std::filesystem::file_size(entry.path(), ec) > 64;
      } else if (fn == "summary.txt") {
        found_summary = std::filesystem::file_size(entry.path(), ec) > 64;
        std::ifstream sf(entry.path());
        const std::string text((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        found_albedo_hist = text.find("dielectric_linear_albedo:") != std::string::npos &&
                            text.find("dielectric_roughness:") != std::string::npos;
      }
    }
    Check(found_png && found_timeline && found_summary && found_albedo_hist,
          "DiagCapture wrote valid PNG signature, timeline.txt, summary.txt, and albedo/material histogram");

    diag.Shutdown();
    std::filesystem::remove_all(tmp_dir, ec);
    fx.CheckNoD3dErrors("DiagCapture (multi-frame burst readback + PNG + timeline)");
  }

}

void CheckRtGpuSuite() {
  RtTestFixture fx;
  if (!fx.Init()) return;
  RunRtBlasTests(fx);
  RunRtFeatureTests(fx);
  RunRtPipelineTlasTests(fx);
  RunRtD3d12HooksTests(fx);
  RunRtHitSceneTests(fx);
  RunRtPropBlasTests(fx);
  RunRtSurfaceTests(fx);
  RunRtIndirectTests(fx);
  RunRtSunTests(fx);
  RunRtLocalTests(fx);
  fx.Shutdown();
  std::printf("BLAS batcher checked (native/groupbarriers parity, hazards, replay, fence recycling; D3D12 debug layer on)\n");
}

}  // namespace erdlss_test
