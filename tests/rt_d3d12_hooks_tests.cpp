// GPU regression checks for native ID3D12Device Descriptors hook and CmdStateTracker vtable hooks.
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "cmd_state.hpp"
#include "d3d12_util.hpp"
#include "descriptors.hpp"
#include "test_common.hpp"
#include <cstring>

namespace erdlss_test {

using BatchMode = erdlss::RtBlasBatch::Mode;
using Microsoft::WRL::ComPtr;

void RunRtD3d12HooksTests(RtTestFixture& fx) {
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

  // 15) Native ID3D12Device descriptor vtable hook (Descriptors): verify CBV/SRV/UAV creation,
  // CopyDescriptorsSimple (cross-heap + same-heap), CopyDescriptors (unaligned multi-range,
  // null range-size pointers, zero-size ranges), overlapping CopySlots memmove safety,
  // sampler-heap bypass, lazy CBV buffer VA tracking/untracking, and clean vtable teardown
  // with D3D12 debug layer active.
  {
    ID3D12Device* const dev = fx.dev5.Get();
    void** const vtable = *reinterpret_cast<void***>(dev);
    void* const orig_copy_simple = vtable[24];

    auto desc_ptr = std::make_unique<erdlss::Descriptors>();
    erdlss::Descriptors& desc = *desc_ptr;
    Check(desc.InstallNativeHook(dev), "Descriptors::InstallNativeHook succeeds on D3D12 device");
    Check(vtable[24] != orig_copy_simple, "Descriptors::InstallNativeHook patches ID3D12Device::CopyDescriptorsSimple");

    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const UINT samp_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    D3D12_DESCRIPTOR_HEAP_DESC cpu_hd = {};
    cpu_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    cpu_hd.NumDescriptors = 32;
    cpu_hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    ComPtr<ID3D12DescriptorHeap> cpu_heap;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&cpu_hd, IID_PPV_ARGS(&cpu_heap))), "create CPU CBV_SRV_UAV heap");

    D3D12_DESCRIPTOR_HEAP_DESC gpu_hd = cpu_hd;
    gpu_hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> gpu_heap;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&gpu_hd, IID_PPV_ARGS(&gpu_heap))), "create GPU CBV_SRV_UAV heap");

    D3D12_DESCRIPTOR_HEAP_DESC samp_hd = {};
    samp_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    samp_hd.NumDescriptors = 8;
    samp_hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    ComPtr<ID3D12DescriptorHeap> samp_heap;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&samp_hd, IID_PPV_ARGS(&samp_heap))), "create CPU SAMPLER heap");

    D3D12_HEAP_PROPERTIES up_hp = {};
    up_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC buf_a_desc = {};
    buf_a_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf_a_desc.Width = 4096;
    buf_a_desc.Height = 1;
    buf_a_desc.DepthOrArraySize = 1;
    buf_a_desc.MipLevels = 1;
    buf_a_desc.SampleDesc.Count = 1;
    buf_a_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> buf_a;
    Check(SUCCEEDED(dev->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &buf_a_desc,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&buf_a))),
          "create upload buffer A for Descriptors hook test");

    D3D12_HEAP_PROPERTIES def_hp = {};
    def_hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC buf_b_desc = buf_a_desc;
    buf_b_desc.Width = 2048;
    buf_b_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> buf_b;
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &buf_b_desc,
                                                 D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buf_b))),
          "create default UAV buffer B for Descriptors hook test");

    const uint64_t handle_a = reinterpret_cast<uint64_t>(buf_a.Get());
    const uint64_t handle_b = reinterpret_cast<uint64_t>(buf_b.Get());
    const uint64_t va_a = buf_a->GetGPUVirtualAddress();
    const uint64_t va_b = buf_b->GetGPUVirtualAddress();
    desc.TrackBuffer(handle_a, va_a, 4096);
    desc.TrackBuffer(handle_b, va_b, 2048);

    const D3D12_CPU_DESCRIPTOR_HANDLE cpu_base = cpu_heap->GetCPUDescriptorHandleForHeapStart();
    const D3D12_CPU_DESCRIPTOR_HANDLE gpu_base = gpu_heap->GetCPUDescriptorHandleForHeapStart();
    auto cpu_at = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE { return {cpu_base.ptr + static_cast<SIZE_T>(i) * inc}; };
    auto gpu_at = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE { return {gpu_base.ptr + static_cast<SIZE_T>(i) * inc}; };

    // Populate CBVs, SRVs (buffer + AS), UAV, and null CBV on cpu_heap[0..6].
    const D3D12_CONSTANT_BUFFER_VIEW_DESC cbv0 = {va_a + 0u, 256u};
    const D3D12_CONSTANT_BUFFER_VIEW_DESC cbv1 = {va_a + 512u, 512u};
    dev->CreateConstantBufferView(&cbv0, cpu_at(0));
    dev->CreateConstantBufferView(&cbv1, cpu_at(1));
    dev->CreateConstantBufferView(nullptr, cpu_at(2));

    D3D12_SHADER_RESOURCE_VIEW_DESC srv_buf = {};
    srv_buf.Format = DXGI_FORMAT_R32_TYPELESS;
    srv_buf.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srv_buf.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv_buf.Buffer.FirstElement = 0;
    srv_buf.Buffer.NumElements = 64;
    srv_buf.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    dev->CreateShaderResourceView(buf_a.Get(), &srv_buf, cpu_at(3));
    dev->CreateShaderResourceView(buf_b.Get(), &srv_buf, cpu_at(4));

    D3D12_SHADER_RESOURCE_VIEW_DESC srv_as = {};
    srv_as.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    srv_as.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv_as.RaytracingAccelerationStructure.Location = fx.tlas->GetGPUVirtualAddress();
    dev->CreateShaderResourceView(nullptr, &srv_as, cpu_at(5));

    D3D12_UNORDERED_ACCESS_VIEW_DESC uav_buf = {};
    uav_buf.Format = DXGI_FORMAT_R32_TYPELESS;
    uav_buf.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav_buf.Buffer.FirstElement = 0;
    uav_buf.Buffer.NumElements = 64;
    uav_buf.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev->CreateUnorderedAccessView(buf_b.Get(), nullptr, &uav_buf, cpu_at(6));

    // Sampler heap writes & copies must be ignored cleanly.
    D3D12_SAMPLER_DESC sdesc = {};
    sdesc.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    sdesc.AddressU = sdesc.AddressV = sdesc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    const D3D12_CPU_DESCRIPTOR_HANDLE samp_base = samp_heap->GetCPUDescriptorHandleForHeapStart();
    dev->CreateSampler(&sdesc, samp_base);
    dev->CopyDescriptorsSimple(1, {samp_base.ptr + samp_inc}, samp_base, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    const reshade::api::descriptor_heap cpu_rh{reinterpret_cast<uint64_t>(cpu_heap.Get())};
    const reshade::api::descriptor_heap gpu_rh{reinterpret_cast<uint64_t>(gpu_heap.Get())};
    const reshade::api::descriptor_heap samp_rh{reinterpret_cast<uint64_t>(samp_heap.Get())};

    Check(desc.Buffer(cpu_rh, 0).buffer.handle == handle_a && desc.Buffer(cpu_rh, 0).offset == 0u &&
              desc.Buffer(cpu_rh, 0).size == 256u,
          "native CreateConstantBufferView tracks CBV 0 lazily via buffer VA");
    Check(desc.Buffer(cpu_rh, 1).buffer.handle == handle_a && desc.Buffer(cpu_rh, 1).offset == 512u &&
              desc.Buffer(cpu_rh, 1).size == 512u,
          "native CreateConstantBufferView tracks CBV 1 non-zero offset and size");
    Check(desc.Buffer(cpu_rh, 2).buffer.handle == 0u, "null CBV clears descriptor slot");
    Check(desc.View(cpu_rh, 3).handle == cpu_at(3).ptr && desc.View(cpu_rh, 4).handle == cpu_at(4).ptr &&
              desc.View(cpu_rh, 5).handle == cpu_at(5).ptr && desc.View(cpu_rh, 6).handle == cpu_at(6).ptr,
          "native CreateSRV/AS/UAV record exact CPU descriptor handle pointers");
    Check(desc.View(samp_rh, 0).handle == 0u && desc.Buffer(samp_rh, 0).buffer.handle == 0u,
          "sampler heap is ignored cleanly");

    // Cross-heap CopyDescriptorsSimple: cpu_heap[0..6] -> gpu_heap[10..16].
    dev->CopyDescriptorsSimple(7, gpu_at(10), cpu_at(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Check(desc.Buffer(gpu_rh, 10).buffer.handle == handle_a && desc.Buffer(gpu_rh, 10).offset == 0u &&
              desc.Buffer(gpu_rh, 11).buffer.handle == handle_a && desc.Buffer(gpu_rh, 11).offset == 512u &&
              desc.Buffer(gpu_rh, 12).buffer.handle == 0u && desc.View(gpu_rh, 13).handle == cpu_at(3).ptr &&
              desc.View(gpu_rh, 14).handle == cpu_at(4).ptr && desc.View(gpu_rh, 15).handle == cpu_at(5).ptr &&
              desc.View(gpu_rh, 16).handle == cpu_at(6).ptr,
          "CopyDescriptorsSimple mirrors cross-heap CBV/SRV/AS/UAV descriptors verbatim");

    // Unaligned multi-range CopyDescriptors: 1 dest range of 4 (gpu[20..23]) from 3 src ranges {0, 2, 2} (cpu[0..1], cpu[5..6]).
    const D3D12_CPU_DESCRIPTOR_HANDLE d_starts1[1] = {gpu_at(20)};
    const UINT d_sizes1[1] = {4};
    const D3D12_CPU_DESCRIPTOR_HANDLE s_starts1[3] = {cpu_at(2), cpu_at(0), cpu_at(5)};
    const UINT s_sizes1[3] = {0, 2, 2};
    dev->CopyDescriptors(1, d_starts1, d_sizes1, 3, s_starts1, s_sizes1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Check(desc.Buffer(gpu_rh, 20).offset == 0u && desc.Buffer(gpu_rh, 20).size == 256u &&
              desc.Buffer(gpu_rh, 21).offset == 512u && desc.Buffer(gpu_rh, 21).size == 512u &&
              desc.View(gpu_rh, 22).handle == cpu_at(5).ptr && desc.View(gpu_rh, 23).handle == cpu_at(6).ptr,
          "CopyDescriptors handles unaligned multi-range + zero-size src ranges cleanly");

    // CopyDescriptors with nullptr range-size pointers (each range defaults to size 1).
    const D3D12_CPU_DESCRIPTOR_HANDLE d_starts2[2] = {gpu_at(28), gpu_at(29)};
    const D3D12_CPU_DESCRIPTOR_HANDLE s_starts2[2] = {cpu_at(4), cpu_at(1)};
    dev->CopyDescriptors(2, d_starts2, nullptr, 2, s_starts2, nullptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Check(desc.View(gpu_rh, 28).handle == cpu_at(4).ptr && desc.Buffer(gpu_rh, 29).offset == 512u &&
              desc.Buffer(gpu_rh, 29).size == 512u,
          "CopyDescriptors handles nullptr range-size pointers (implicit size 1)");

    // Non-overlapping same-heap CopyDescriptorsSimple (cpu_heap[0..3] -> cpu_heap[16..19]) via D3D12,
    // followed by overlapping mirror check via OnNativeCopyDescriptorsSimple (verifies memmove without triggering D3D12 overlap error).
    dev->CopyDescriptorsSimple(4, cpu_at(16), cpu_at(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Check(desc.Buffer(cpu_rh, 16).offset == 0u && desc.Buffer(cpu_rh, 17).offset == 512u &&
              desc.Buffer(cpu_rh, 18).buffer.handle == 0u && desc.View(cpu_rh, 19).handle == cpu_at(3).ptr,
          "same-heap CopyDescriptorsSimple mirrors non-overlapping ranges cleanly");
    desc.OnNativeCopyDescriptorsSimple(4, cpu_at(17), cpu_at(16));
    Check(desc.Buffer(cpu_rh, 17).offset == 0u && desc.Buffer(cpu_rh, 17).size == 256u &&
              desc.Buffer(cpu_rh, 18).offset == 512u && desc.Buffer(cpu_rh, 18).size == 512u &&
              desc.Buffer(cpu_rh, 19).buffer.handle == 0u && desc.View(cpu_rh, 20).handle == cpu_at(3).ptr,
          "overlapping CopySlots preserves source order via memmove");

    // UntrackBuffer invalidates TLS VA cache immediately.
    desc.UntrackBuffer(handle_a, va_a);
    Check(desc.Buffer(gpu_rh, 10).buffer.handle == 0u, "UntrackBuffer invalidates lazy CBV resolution and TLS cache");

    desc.RemoveNativeHook();
    Check(vtable[24] == orig_copy_simple, "Descriptors::RemoveNativeHook cleanly restores native ID3D12Device vtable");
    fx.CheckNoD3dErrors("native ID3D12Device Descriptors vtable hook");
  }

  // 16) Native ID3D12GraphicsCommandList CmdStateTracker vtable hooks: verify flat zero-alloc tracking of all 15
  // hooked command-list methods, ScopedSuppressCmdState immunity, Reset/ClearState clearing, barrier callback, and
  // chain-safe restoration on top of RtBlasBatch with D3D12 debug layer active.
  {
    ID3D12Device* const dev = fx.dev5.Get();
    ComPtr<ID3D12CommandAllocator> cs_alloc;
    ComPtr<ID3D12GraphicsCommandList> cs_cmd;
    Check(SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cs_alloc))),
          "CmdState create allocator");
    Check(SUCCEEDED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cs_alloc.Get(), nullptr,
                                           IID_PPV_ARGS(&cs_cmd))),
          "CmdState create command list");

    void** const cl_vtable = *reinterpret_cast<void***>(cs_cmd.Get());
    void* const pre_reset = cl_vtable[10];
    void* const pre_barrier = cl_vtable[26];
    void* const pre_om_rt = cl_vtable[46];

    static uint32_t s_bar_calls = 0;
    static ID3D12Resource* s_bar_res = nullptr;
    static D3D12_RESOURCE_STATES s_bar_after = D3D12_RESOURCE_STATE_COMMON;
    s_bar_calls = 0;
    s_bar_res = nullptr;
    s_bar_after = D3D12_RESOURCE_STATE_COMMON;
    auto bar_cb = [](uint32_t n, const D3D12_RESOURCE_BARRIER* bars) {
      ++s_bar_calls;
      if (n > 0 && bars != nullptr && bars[0].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
        s_bar_res = bars[0].Transition.pResource;
        s_bar_after = bars[0].Transition.StateAfter;
      }
    };

    auto tracker = std::make_unique<erdlss::CmdStateTracker>();
    tracker->Init(dev, bar_cb);
    tracker->AttachCommandList(cs_cmd.Get());
    Check(cl_vtable[46] != pre_om_rt, "CmdStateTracker patches ID3D12GraphicsCommandList vtable");

    erdlss::CmdState* const st = tracker->Find(cs_cmd.Get());
    Check(st != nullptr, "CmdStateTracker::Find returns attached CmdState");

    // Create valid D3D12 RTV/DSV/shader-visible heaps, root signatures, textures, and buffers.
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = 2;
    ComPtr<ID3D12DescriptorHeap> rtv_heap, dsv_heap, srv_heap, samp_heap;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap))), "CmdState RTV heap");
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    hd.NumDescriptors = 1;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsv_heap))), "CmdState DSV heap");
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 8;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv_heap))), "CmdState SRV heap");
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    hd.NumDescriptors = 4;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    Check(SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&samp_heap))), "CmdState SAMPLER heap");

    D3D12_HEAP_PROPERTIES def_hp = {};
    def_hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = 64;
    td.Height = 64;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    ComPtr<ID3D12Resource> rt0, rt1, ds0, vb0, vb1, ib0;
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                 nullptr, IID_PPV_ARGS(&rt0))),
          "CmdState RT0");
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                 nullptr, IID_PPV_ARGS(&rt1))),
          "CmdState RT1");
    td.Format = DXGI_FORMAT_D32_FLOAT;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                                 nullptr, IID_PPV_ARGS(&ds0))),
          "CmdState DS0");

    D3D12_RESOURCE_DESC bd = {};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = 1024;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&vb0))),
          "CmdState VB0");
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&vb1))),
          "CmdState VB1");
    Check(SUCCEEDED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&ib0))),
          "CmdState IB0");

    const UINT rtv_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv_h0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv_h1 = {rtv_h0.ptr + rtv_inc};
    const D3D12_CPU_DESCRIPTOR_HANDLE dsv_h0 = dsv_heap->GetCPUDescriptorHandleForHeapStart();
    dev->CreateRenderTargetView(rt0.Get(), nullptr, rtv_h0);
    dev->CreateRenderTargetView(rt1.Get(), nullptr, rtv_h1);
    dev->CreateDepthStencilView(ds0.Get(), nullptr, dsv_h0);

    // Build 2 distinct graphics root signatures + 1 compute root signature with 2 descriptor table params each.
    auto make_rs = [&](D3D12_SHADER_VISIBILITY vis, UINT base_reg) -> ComPtr<ID3D12RootSignature> {
      D3D12_DESCRIPTOR_RANGE r0 = {};
      r0.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      r0.NumDescriptors = 2;
      r0.BaseShaderRegister = base_reg;
      D3D12_DESCRIPTOR_RANGE r1 = {};
      r1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      r1.NumDescriptors = 2;
      r1.BaseShaderRegister = base_reg + 2;
      D3D12_ROOT_PARAMETER params[2] = {};
      params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[0].DescriptorTable = {1, &r0};
      params[0].ShaderVisibility = vis;
      params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[1].DescriptorTable = {1, &r1};
      params[1].ShaderVisibility = vis;
      D3D12_ROOT_SIGNATURE_DESC rsd = {};
      rsd.NumParameters = 2;
      rsd.pParameters = params;
      ComPtr<ID3DBlob> blob, err;
      Check(SUCCEEDED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)),
            "CmdState serialize RS");
      ComPtr<ID3D12RootSignature> rs;
      Check(SUCCEEDED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs))),
            "CmdState create RS");
      return rs;
    };
    ComPtr<ID3D12RootSignature> gfx_rs_a = make_rs(D3D12_SHADER_VISIBILITY_PIXEL, 0);
    ComPtr<ID3D12RootSignature> gfx_rs_b = make_rs(D3D12_SHADER_VISIBILITY_PIXEL, 4);
    ComPtr<ID3D12RootSignature> cmp_rs = make_rs(D3D12_SHADER_VISIBILITY_ALL, 0);

    // OMSetRenderTargets (array & single-handle range).
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv_arr[2] = {rtv_h0, rtv_h1};
    cs_cmd->OMSetRenderTargets(2, rtv_arr, FALSE, &dsv_h0);
    Check(st->rt_count == 2 && st->render_targets[0].handle == rtv_h0.ptr &&
              st->render_targets[1].handle == rtv_h1.ptr && st->depth_stencil.handle == dsv_h0.ptr && st->rt_dirty,
          "CmdState tracks OMSetRenderTargets (array + DSV)");
    st->rt_dirty = false;
    cs_cmd->OMSetRenderTargets(2, &rtv_h0, TRUE, nullptr);
    Check(st->rt_count == 2 && st->render_targets[0].handle == rtv_h0.ptr &&
              st->render_targets[1].handle == rtv_h1.ptr && st->depth_stencil == 0 && st->rt_dirty,
          "CmdState tracks OMSetRenderTargets (contiguous single-handle range + null DSV)");

    // Viewports, scissors, topology, stencil ref.
    const D3D12_VIEWPORT vps[2] = {{0, 0, 1280, 720, 0, 1}, {10, 20, 640, 360, 0.1f, 0.9f}};
    const D3D12_RECT scs[2] = {{0, 0, 1280, 720}, {10, 20, 650, 380}};
    cs_cmd->RSSetViewports(2, vps);
    cs_cmd->RSSetScissorRects(2, scs);
    cs_cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    cs_cmd->OMSetStencilRef(0x90);
    Check(st->viewport_count == 2 && st->viewports[0].width == 1280.0f && st->viewports[1].height == 360.0f &&
              st->scissor_count == 2 && st->scissor_rects[1].right == 650 &&
              st->primitive_topology == reshade::api::primitive_topology::triangle_strip && st->stencil_ref == 0x90,
          "CmdState tracks viewports, scissors, topology, and stencil ref");

    // Descriptor heaps + root signatures + descriptor tables (including gap zero-fill and RS-change clear).
    ID3D12DescriptorHeap* heaps[2] = {srv_heap.Get(), samp_heap.Get()};
    cs_cmd->SetDescriptorHeaps(2, heaps);
    Check(st->descriptor_heap_count == 2 && st->descriptor_heaps[0] == srv_heap.Get() &&
              st->descriptor_heaps[1] == samp_heap.Get(),
          "CmdState tracks SetDescriptorHeaps");

    const UINT srv_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu0 = srv_heap->GetGPUDescriptorHandleForHeapStart();
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu1 = {gpu0.ptr + UINT64{2} * srv_inc};
    cs_cmd->SetGraphicsRootSignature(gfx_rs_a.Get());
    cs_cmd->SetGraphicsRootDescriptorTable(1, gpu1);
    Check(st->gfx_layout.handle == reinterpret_cast<uint64_t>(gfx_rs_a.Get()) && st->gfx_table_count == 2 &&
              st->gfx_tables[0] == 0 && st->gfx_tables[1].handle == gpu1.ptr,
          "CmdState tracks SetGraphicsRootDescriptorTable with zero-filled gap");
    cs_cmd->SetGraphicsRootSignature(gfx_rs_b.Get());
    Check(st->gfx_layout.handle == reinterpret_cast<uint64_t>(gfx_rs_b.Get()) && st->gfx_table_count == 0,
          "CmdState resets gfx_table_count on root signature change");
    cs_cmd->SetGraphicsRootDescriptorTable(0, gpu0);
    Check(st->gfx_table_count == 1 && st->gfx_tables[0].handle == gpu0.ptr,
          "CmdState tracks new graphics table after root signature change");
    cs_cmd->SetGraphicsRootSignature(gfx_rs_a.Get());
    cs_cmd->SetGraphicsRootDescriptorTable(1, gpu1);
    Check(st->gfx_table_count == 2 && st->gfx_tables[0] == 0 && st->gfx_tables[1].handle == gpu1.ptr,
          "CmdState zero-fills stale slot 0 when setting slot 1 after root signature change");

    cs_cmd->SetComputeRootSignature(cmp_rs.Get());
    cs_cmd->SetComputeRootDescriptorTable(0, gpu0);
    Check(st->cmp_layout.handle == reinterpret_cast<uint64_t>(cmp_rs.Get()) && st->cmp_table_count == 1 &&
              st->cmp_tables[0].handle == gpu0.ptr,
          "CmdState tracks compute root signature and descriptor table");

    // Index & vertex buffers.
    D3D12_INDEX_BUFFER_VIEW ibv = {ib0->GetGPUVirtualAddress() + 16, 256, DXGI_FORMAT_R16_UINT};
    cs_cmd->IASetIndexBuffer(&ibv);
    Check(st->index_va == ibv.BufferLocation && st->index_size_bytes == 256 && st->index_stride == 2,
          "CmdState tracks IASetIndexBuffer (R16)");
    ibv.Format = DXGI_FORMAT_R32_UINT;
    cs_cmd->IASetIndexBuffer(&ibv);
    Check(st->index_stride == 4, "CmdState tracks IASetIndexBuffer (R32)");
    cs_cmd->IASetIndexBuffer(nullptr);
    Check(st->index_va == 0 && st->index_size_bytes == 0 && st->index_stride == 0,
          "CmdState clears index buffer on nullptr");

    const D3D12_VERTEX_BUFFER_VIEW vbvs[2] = {
        {vb0->GetGPUVirtualAddress() + 32, 512, 24},
        {vb1->GetGPUVirtualAddress(), 1024, 12},
    };
    cs_cmd->IASetVertexBuffers(0, 2, vbvs);
    Check(st->vbs[0].va == vbvs[0].BufferLocation && st->vbs[0].size == 512 && st->vbs[0].stride == 24 &&
              st->vbs[1].va == vbvs[1].BufferLocation && st->vbs[1].size == 1024 && st->vbs[1].stride == 12,
          "CmdState tracks IASetVertexBuffers slots 0..1");
    cs_cmd->IASetVertexBuffers(1, 1, nullptr);
    Check(st->vbs[0].va == vbvs[0].BufferLocation && st->vbs[1].va == 0 && st->vbs[1].stride == 0,
          "CmdState clears specified VB slot on nullptr while keeping slot 0");

    // ResourceBarrier callback + D3D12 state conversion.
    D3D12_RESOURCE_BARRIER tb = {};
    tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    tb.Transition.pResource = vb0.Get();
    tb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    cs_cmd->ResourceBarrier(1, &tb);
    Check(s_bar_calls == 1 && s_bar_res == vb0.Get() && s_bar_after == D3D12_RESOURCE_STATE_COPY_DEST &&
              erdlss::FromD3d12ResourceState(D3D12_RESOURCE_STATE_COPY_DEST) == reshade::api::resource_usage::copy_dest,
          "CmdState invokes ResourceBarrier callback and converts D3D12 state");

    // ScopedSuppressCmdState: internal add-on native calls must never clobber tracked game state or fire barrier cb.
    {
      erdlss::ScopedSuppressCmdState suppress;
      cs_cmd->OMSetStencilRef(0xFF);
      cs_cmd->IASetIndexBuffer(&ibv);
      const D3D12_VIEWPORT inner_vp = {0, 0, 16, 16, 0, 1};
      cs_cmd->RSSetViewports(1, &inner_vp);
      tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
      tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
      cs_cmd->ResourceBarrier(1, &tb);
    }
    Check(st->stencil_ref == 0x90 && st->index_va == 0 && st->viewport_count == 2 && st->viewports[0].width == 1280.0f &&
              s_bar_calls == 1,
          "ScopedSuppressCmdState blocks all native state mutations and barrier callbacks");

    // ClearState clears all tracked state.
    cs_cmd->ClearState(nullptr);
    Check(st->rt_count == 0 && st->depth_stencil == 0 && st->viewport_count == 0 && st->scissor_count == 0 &&
              st->gfx_layout == 0 && st->cmp_layout == 0 && st->descriptor_heap_count == 0 && st->stencil_ref == 0 &&
              st->vbs[0].va == 0,
          "CmdState clears all fields on ClearState");

    // Close + Reset clears tracked state cleanly.
    cs_cmd->OMSetStencilRef(0x50);
    Check(st->stencil_ref == 0x50, "CmdState tracks state after ClearState");
    Check(SUCCEEDED(cs_cmd->Close()), "CmdState close cmd");
    Check(SUCCEEDED(cs_alloc->Reset()), "CmdState reset alloc");
    Check(SUCCEEDED(cs_cmd->Reset(cs_alloc.Get(), nullptr)), "CmdState reset cmd");
    Check(st->stencil_ref == 0 && st->rt_count == 0 && st->gfx_layout == 0, "CmdState clears state on Reset");
    Check(SUCCEEDED(cs_cmd->Close()), "CmdState final close");

    tracker->DetachCommandList(cs_cmd.Get());
    Check(tracker->Find(cs_cmd.Get()) == nullptr, "DetachCommandList removes tracked CmdState");

    tracker->Shutdown();
    erdlss::CmdStateTracker::RemoveHooks();
    Check(cl_vtable[10] == pre_reset && cl_vtable[26] == pre_barrier && cl_vtable[46] == pre_om_rt,
          "CmdStateTracker::RemoveHooks chain-safely restores vtable (preserving RtBlasBatch)");
    fx.CheckNoD3dErrors("CmdState native ID3D12GraphicsCommandList CmdStateTracker");
  }

}

}  // namespace erdlss_test
