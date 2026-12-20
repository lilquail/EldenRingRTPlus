// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_surface_cache.hpp"

#include <algorithm>
#include <cstring>

#include "d3d12_util.hpp"
#include "kRtSurfClearCs.h"
#include "kRtSurfObserveDefCs.h"
#include "kRtSurfObserveEmisCs.h"
#include "kRtSurfPublishCs.h"
#include "kRtSurfVoteCs.h"

namespace erdlss {
namespace {

constexpr uint32_t kCbStride = 256u;

struct alignas(16) SurfCB {
  float inv_view_proj[16];
  float cam_pos_and_inv_pre_exp[4];
  float origin_and_depth[4];
  float depth_bias_and_pad[4];
  uint32_t dims_and_frame[4];
  uint32_t tile_dims[4];
};
static_assert(sizeof(SurfCB) <= kCbStride, "SurfCB exceeds 256-byte CBV alignment slot");

}  // namespace

RtSurfaceCache::~RtSurfaceCache() { Shutdown(); }

bool RtSurfaceCache::Init(ID3D12Device* device, const SurfaceCacheConfig& cfg) {
  if (device == nullptr) return false;
  Shutdown();
  if (!CheckSm66ComputeSupport(device)) return false;

  device_ = device;
  capacity_ = (std::max)(cfg.capacity, 1024u);

  D3D12_DESCRIPTOR_RANGE1 ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = kSrvCount;
  ranges[0].BaseShaderRegister = 0;
  ranges[0].RegisterSpace = 0;
  ranges[0].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
  ranges[0].OffsetInDescriptorsFromTableStart = 0;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = kUavCount;
  ranges[1].BaseShaderRegister = 0;
  ranges[1].RegisterSpace = 0;
  ranges[1].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
  ranges[1].OffsetInDescriptorsFromTableStart = kSrvCount;

  D3D12_ROOT_PARAMETER1 params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2u, ranges};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  rs_ = CreateRootSignature11(device_, {2u, params, 0u, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
  if (!rs_) {
    Shutdown();
    return false;
  }

  clear_pso_ = CreateComputePso(device_, rs_, kRtSurfClearCs, sizeof(kRtSurfClearCs));
  observe_def_pso_ = CreateComputePso(device_, rs_, kRtSurfObserveDefCs, sizeof(kRtSurfObserveDefCs));
  observe_emis_pso_ = CreateComputePso(device_, rs_, kRtSurfObserveEmisCs, sizeof(kRtSurfObserveEmisCs));
  vote_pso_ = CreateComputePso(device_, rs_, kRtSurfVoteCs, sizeof(kRtSurfVoteCs));
  publish_pso_ = CreateComputePso(device_, rs_, kRtSurfPublishCs, sizeof(kRtSurfPublishCs));
  if (!clear_pso_ || !observe_def_pso_ || !observe_emis_pso_ || !vote_pso_ || !publish_pso_) {
    Shutdown();
    return false;
  }

  D3D12_DESCRIPTOR_HEAP_DESC hd = {};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = kRingSlots * kDescriptorsPerSlot;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_))) || heap_ == nullptr) {
    Shutdown();
    return false;
  }
  srv_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

  cb_ring_ = CreateBuffer(device_, AlignUp256(static_cast<uint64_t>(kRingSlots) * kCbStride), D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
  if (cb_ring_ == nullptr || FAILED(cb_ring_->Map(0, nullptr, reinterpret_cast<void**>(&cb_mapped_)))) {
    Shutdown();
    return false;
  }

  table_ = CreateBuffer(device_, (std::max)(static_cast<uint64_t>(capacity_) * kRecordStride, 256ull),
                        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"EldenRingDLSS RtSurfaceCache Table");
  winner_rank_ = CreateBuffer(device_, (std::max)(static_cast<uint64_t>(capacity_) * sizeof(uint32_t), 256ull),
                              D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"EldenRingDLSS RtSurfaceCache WinnerRank");
  if (table_ == nullptr || winner_rank_ == nullptr) {
    Shutdown();
    return false;
  }

  // Initial staging capacity for 2560x1440 (320 x 180 = 57,600 tiles); grows cleanly for 4K+.
  if (!EnsureStagingCapacity(320u, 180u, 0)) {
    Shutdown();
    return false;
  }

  table_state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  last_published_producer_ = 0;
  publishes_ = 0;
  deferred_slot_[0] = {};
  deferred_slot_[1] = {};
  ready_ = true;
  return true;
}

void RtSurfaceCache::Shutdown() {
  ready_ = false;
  retired_.Clear();
  if (cb_ring_ != nullptr && cb_mapped_ != nullptr) {
    cb_ring_->Unmap(0, nullptr);
    cb_mapped_ = nullptr;
  }
  Release(cb_ring_);
  Release(staging_surf_[0]);
  Release(staging_surf_[1]);
  Release(staging_emis_[0]);
  Release(staging_emis_[1]);
  Release(winner_rank_);
  Release(table_);
  Release(heap_);
  Release(publish_pso_);
  Release(vote_pso_);
  Release(observe_emis_pso_);
  Release(observe_def_pso_);
  Release(clear_pso_);
  Release(rs_);
  device_ = nullptr;
  capacity_ = 0;
  staging_tile_cap_ = 0;
  ring_next_ = 0;
  last_published_producer_ = 0;
  publishes_ = 0;
  deferred_slot_[0] = {};
  deferred_slot_[1] = {};
}

bool RtSurfaceCache::EnsureStagingCapacity(uint32_t tiles_w, uint32_t tiles_h, uint64_t frame,
                                           std::vector<IUnknown*>* out_release) {
  const uint32_t needed = (std::max)(tiles_w * tiles_h, 64u);
  if (needed <= staging_tile_cap_ && staging_surf_[0] != nullptr && staging_emis_[0] != nullptr) return true;

  const uint32_t next_cap = (std::max)(needed, staging_tile_cap_ * 2u);
  ID3D12Resource* new_s[2] = {};
  ID3D12Resource* new_e[2] = {};
  for (uint32_t i = 0; i < 2; ++i) {
    new_s[i] = CreateBuffer(device_, (std::max)(static_cast<uint64_t>(next_cap) * kSurfSampleStride, 256ull),
                            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"EldenRingDLSS RtSurfaceCache StagingSurf");
    new_e[i] = CreateBuffer(device_, (std::max)(static_cast<uint64_t>(next_cap) * kEmisSampleStride, 256ull),
                            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"EldenRingDLSS RtSurfaceCache StagingEmis");
    if (new_s[i] == nullptr || new_e[i] == nullptr) {
      for (uint32_t j = 0; j < 2; ++j) {
        if (out_release != nullptr) {
          if (new_s[j] != nullptr) out_release->push_back(new_s[j]);
          if (new_e[j] != nullptr) out_release->push_back(new_e[j]);
        } else {
          Release(new_s[j]);
          Release(new_e[j]);
        }
      }
      return false;
    }
  }
  for (uint32_t i = 0; i < 2; ++i) {
    if (staging_surf_[i] != nullptr) retired_.Push(frame, staging_surf_[i]);
    if (staging_emis_[i] != nullptr) retired_.Push(frame, staging_emis_[i]);
    staging_surf_[i] = new_s[i];
    staging_emis_[i] = new_e[i];
    staging_surf_state_[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    staging_emis_state_[i] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    deferred_slot_[i] = {};
  }
  staging_tile_cap_ = next_cap;
  return true;
}

uint32_t RtSurfaceCache::AllocRingSlot() {
  const uint32_t s = ring_next_;
  ring_next_ = (ring_next_ + 1u) % kRingSlots;
  return s;
}

void RtSurfaceCache::EnsureTableState(ID3D12GraphicsCommandList* cmd, D3D12_RESOURCE_STATES want) {
  if (table_ == nullptr || table_state_ == want) return;
  const D3D12_RESOURCE_BARRIER b = Transition(table_, table_state_, want);
  cmd->ResourceBarrier(1u, &b);
  table_state_ = want;
}

void RtSurfaceCache::EnsureSurfStagingState(ID3D12GraphicsCommandList* cmd, uint32_t idx, D3D12_RESOURCE_STATES want) {
  if (staging_surf_[idx] == nullptr || staging_surf_state_[idx] == want) return;
  const D3D12_RESOURCE_BARRIER b = Transition(staging_surf_[idx], staging_surf_state_[idx], want);
  cmd->ResourceBarrier(1u, &b);
  staging_surf_state_[idx] = want;
}

void RtSurfaceCache::EnsureEmisStagingState(ID3D12GraphicsCommandList* cmd, uint32_t idx, D3D12_RESOURCE_STATES want) {
  if (staging_emis_[idx] == nullptr || staging_emis_state_[idx] == want) return;
  const D3D12_RESOURCE_BARRIER b = Transition(staging_emis_[idx], staging_emis_state_[idx], want);
  cmd->ResourceBarrier(1u, &b);
  staging_emis_state_[idx] = want;
}

bool RtSurfaceCache::Clear(ID3D12GraphicsCommandList* cmd) {
  if (!ready_ || cmd == nullptr) return false;

  EnsureTableState(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  for (uint32_t i = 0; i < 2; ++i) {
    EnsureSurfStagingState(cmd, i, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    EnsureEmisStagingState(cmd, i, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    deferred_slot_[i] = {};
  }
  last_published_producer_ = 0;

  for (uint32_t pass = 0; pass < 2; ++pass) {
    const uint32_t slot = AllocRingSlot();
    SurfCB cb = {};
    const uint32_t cap_pass = (pass == 0u) ? capacity_ : 0u;
    std::memcpy(&cb.depth_bias_and_pad[3], &cap_pass, sizeof(uint32_t));
    cb.tile_dims[2] = staging_tile_cap_;
    std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));

    D3D12_CPU_DESCRIPTOR_HANDLE c = heap_->GetCPUDescriptorHandleForHeapStart();
    c.ptr += static_cast<SIZE_T>(slot * kDescriptorsPerSlot) * srv_inc_;
    D3D12_GPU_DESCRIPTOR_HANDLE g = heap_->GetGPUDescriptorHandleForHeapStart();
    g.ptr += static_cast<UINT64>(slot * kDescriptorsPerSlot) * srv_inc_;

    for (uint32_t t = 0; t < 5; ++t) {
      WriteNullSrv(device_, c);
      c.ptr += srv_inc_;
    }
    WriteStructBufSrv(device_, nullptr, 1u, kSurfSampleStride, c);  // t5
    c.ptr += srv_inc_;
    WriteStructBufSrv(device_, nullptr, 1u, kEmisSampleStride, c);  // t6
    c.ptr += srv_inc_;
    WriteStructBufUav(device_, table_, capacity_, kRecordStride, c);  // u0
    c.ptr += srv_inc_;
    WriteStructBufUav(device_, winner_rank_, capacity_, sizeof(uint32_t), c);  // u1
    c.ptr += srv_inc_;
    WriteStructBufUav(device_, staging_surf_[pass], staging_tile_cap_, kSurfSampleStride, c);  // u2
    c.ptr += srv_inc_;
    WriteStructBufUav(device_, staging_emis_[pass], staging_tile_cap_, kEmisSampleStride, c);  // u3

    ID3D12DescriptorHeap* heaps[1] = {heap_};
    cmd->SetDescriptorHeaps(1u, heaps);
    cmd->SetComputeRootSignature(rs_);
    cmd->SetPipelineState(clear_pso_);
    cmd->SetComputeRootConstantBufferView(0u, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride);
    cmd->SetComputeRootDescriptorTable(1u, g);
    const uint32_t count = (std::max)(cap_pass, staging_tile_cap_);
    cmd->Dispatch((count + 255u) / 256u, 1u, 1u);
  }

  const D3D12_RESOURCE_BARRIER uavs[6] = {
      UavBarrier(table_),          UavBarrier(winner_rank_),
      UavBarrier(staging_surf_[0]), UavBarrier(staging_surf_[1]),
      UavBarrier(staging_emis_[0]), UavBarrier(staging_emis_[1]),
  };
  cmd->ResourceBarrier(6u, uavs);
  return true;
}

bool RtSurfaceCache::ObserveDeferred(ID3D12GraphicsCommandList* cmd, const SurfaceObserveDeferredInputs& in,
                                     std::vector<IUnknown*>* out_release) {
  if (!ready_ || cmd == nullptr || in.gbuf_normal == nullptr || in.depth == nullptr || in.gbuf2 == nullptr ||
      in.active_width == 0 || in.active_height == 0 || in.frame == 0) {
    return false;
  }

  if (out_release != nullptr) {
    retired_.CollectInto(in.frame, kRetireFrames, out_release);
  } else {
    retired_.Collect(in.frame, kRetireFrames);
  }
  const DXGI_FORMAT norm_srv = ColorSrvFormat(in.gbuf_normal->GetDesc().Format);
  const DXGI_FORMAT depth_srv = DepthSrvFormat(in.depth->GetDesc().Format);
  const DXGI_FORMAT gbuf2_srv = SrgbColorSrvFormat(in.gbuf2->GetDesc().Format);
  const DXGI_FORMAT gbuf1_srv =
      in.gbuf1 != nullptr ? ColorSrvFormat(in.gbuf1->GetDesc().Format) : DXGI_FORMAT_UNKNOWN;
  if (norm_srv == DXGI_FORMAT_UNKNOWN || depth_srv == DXGI_FORMAT_UNKNOWN || gbuf2_srv == DXGI_FORMAT_UNKNOWN)
    return false;

  const uint32_t tiles_w = (in.active_width + 7u) / 8u;
  const uint32_t tiles_h = (in.active_height + 7u) / 8u;
  if (!EnsureStagingCapacity(tiles_w, tiles_h, in.frame, out_release)) return false;

  const uint32_t idx = static_cast<uint32_t>(in.frame & 1ull);
  EnsureSurfStagingState(cmd, idx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  const uint32_t slot = AllocRingSlot();
  SurfCB cb = {};
  std::memcpy(cb.inv_view_proj, in.inv_view_proj, sizeof(cb.inv_view_proj));
  cb.cam_pos_and_inv_pre_exp[0] = in.cam_pos[0];
  cb.cam_pos_and_inv_pre_exp[1] = in.cam_pos[1];
  cb.cam_pos_and_inv_pre_exp[2] = in.cam_pos[2];
  cb.cam_pos_and_inv_pre_exp[3] = 1.0f / (std::max)(in.pre_exposure, 1e-6f);
  cb.origin_and_depth[0] = in.origin_accum[0];
  cb.origin_and_depth[1] = in.origin_accum[1];
  cb.origin_and_depth[2] = in.origin_accum[2];
  cb.origin_and_depth[3] = in.depth_scale;
  cb.depth_bias_and_pad[0] = in.depth_bias;
  const uint32_t has_g1 = (in.gbuf1 != nullptr && gbuf1_srv != DXGI_FORMAT_UNKNOWN) ? 1u : 0u;
  std::memcpy(&cb.depth_bias_and_pad[1], &has_g1, sizeof(uint32_t));
  std::memcpy(&cb.depth_bias_and_pad[3], &capacity_, sizeof(uint32_t));
  cb.dims_and_frame[0] = in.active_width;
  cb.dims_and_frame[1] = in.active_height;
  cb.dims_and_frame[2] = static_cast<uint32_t>(in.frame);
  cb.dims_and_frame[3] = static_cast<uint32_t>(in.frame);
  cb.tile_dims[0] = tiles_w;
  cb.tile_dims[1] = tiles_h;
  cb.tile_dims[2] = tiles_w * tiles_h;
  std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));

  D3D12_CPU_DESCRIPTOR_HANDLE c = heap_->GetCPUDescriptorHandleForHeapStart();
  c.ptr += static_cast<SIZE_T>(slot * kDescriptorsPerSlot) * srv_inc_;
  D3D12_GPU_DESCRIPTOR_HANDLE g = heap_->GetGPUDescriptorHandleForHeapStart();
  g.ptr += static_cast<UINT64>(slot * kDescriptorsPerSlot) * srv_inc_;

  WriteTex2DSrv(device_, in.gbuf_normal, norm_srv, c);  // t0
  c.ptr += srv_inc_;
  WriteTex2DSrv(device_, in.depth, depth_srv, c);  // t1
  c.ptr += srv_inc_;
  if (has_g1 != 0u)
    WriteTex2DSrv(device_, in.gbuf1, gbuf1_srv, c);  // t2
  else
    WriteNullSrv(device_, c);
  c.ptr += srv_inc_;
  WriteTex2DSrv(device_, in.gbuf2, gbuf2_srv, c);  // t3
  c.ptr += srv_inc_;
  WriteNullSrv(device_, c);  // t4
  c.ptr += srv_inc_;
  WriteStructBufSrv(device_, nullptr, 1u, kSurfSampleStride, c);  // t5
  c.ptr += srv_inc_;
  WriteStructBufSrv(device_, nullptr, 1u, kEmisSampleStride, c);  // t6
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kRecordStride, c);  // u0
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, sizeof(uint32_t), c);  // u1
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, staging_surf_[idx], staging_tile_cap_, kSurfSampleStride, c);  // u2
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kEmisSampleStride, c);  // u3

  ID3D12DescriptorHeap* heaps[1] = {heap_};
  cmd->SetDescriptorHeaps(1u, heaps);
  cmd->SetComputeRootSignature(rs_);
  cmd->SetPipelineState(observe_def_pso_);
  cmd->SetComputeRootConstantBufferView(0u, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride);
  cmd->SetComputeRootDescriptorTable(1u, g);
  cmd->Dispatch((tiles_w + 7u) / 8u, (tiles_h + 7u) / 8u, 1u);

  const D3D12_RESOURCE_BARRIER uav_b = UavBarrier(staging_surf_[idx]);
  cmd->ResourceBarrier(1u, &uav_b);

  ProducerSlot& ps = deferred_slot_[idx];
  ps.frame = in.frame;
  ps.active_w = in.active_width;
  ps.active_h = in.active_height;
  ps.tiles_w = tiles_w;
  ps.tiles_h = tiles_h;
  ps.inv_pre_exposure = 1.0f / (std::max)(in.pre_exposure, 1e-6f);
  return true;
}

bool RtSurfaceCache::ObserveEmissive(ID3D12GraphicsCommandList* cmd, const SurfaceObserveEmissiveInputs& in,
                                     std::vector<IUnknown*>* out_release) {
  if (!ready_ || cmd == nullptr || in.active_width == 0 || in.active_height == 0 || in.frame == 0) return false;

  const uint32_t tiles_w = (in.active_width + 7u) / 8u;
  const uint32_t tiles_h = (in.active_height + 7u) / 8u;
  if (!EnsureStagingCapacity(tiles_w, tiles_h, in.frame, out_release)) return false;

  const DXGI_FORMAT emis_srv =
      in.emissive != nullptr ? ColorSrvFormat(in.emissive->GetDesc().Format) : DXGI_FORMAT_UNKNOWN;
  const uint32_t has_emis = (in.emissive != nullptr && emis_srv != DXGI_FORMAT_UNKNOWN) ? 1u : 0u;

  const uint32_t idx = static_cast<uint32_t>(in.frame & 1ull);
  EnsureEmisStagingState(cmd, idx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  const uint32_t slot = AllocRingSlot();
  SurfCB cb = {};
  std::memcpy(&cb.depth_bias_and_pad[2], &has_emis, sizeof(uint32_t));
  std::memcpy(&cb.depth_bias_and_pad[3], &capacity_, sizeof(uint32_t));
  cb.dims_and_frame[0] = in.active_width;
  cb.dims_and_frame[1] = in.active_height;
  cb.dims_and_frame[2] = static_cast<uint32_t>(in.frame);
  cb.dims_and_frame[3] = static_cast<uint32_t>(in.frame);
  cb.tile_dims[0] = tiles_w;
  cb.tile_dims[1] = tiles_h;
  cb.tile_dims[2] = tiles_w * tiles_h;
  std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));

  D3D12_CPU_DESCRIPTOR_HANDLE c = heap_->GetCPUDescriptorHandleForHeapStart();
  c.ptr += static_cast<SIZE_T>(slot * kDescriptorsPerSlot) * srv_inc_;
  D3D12_GPU_DESCRIPTOR_HANDLE g = heap_->GetGPUDescriptorHandleForHeapStart();
  g.ptr += static_cast<UINT64>(slot * kDescriptorsPerSlot) * srv_inc_;

  for (uint32_t t = 0; t < 4; ++t) {
    WriteNullSrv(device_, c);
    c.ptr += srv_inc_;
  }
  if (has_emis != 0u)
    WriteTex2DSrv(device_, in.emissive, emis_srv, c);  // t4
  else
    WriteNullSrv(device_, c);
  c.ptr += srv_inc_;
  WriteStructBufSrv(device_, nullptr, 1u, kSurfSampleStride, c);  // t5
  c.ptr += srv_inc_;
  WriteStructBufSrv(device_, nullptr, 1u, kEmisSampleStride, c);  // t6
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kRecordStride, c);  // u0
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, sizeof(uint32_t), c);  // u1
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kSurfSampleStride, c);  // u2
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, staging_emis_[idx], staging_tile_cap_, kEmisSampleStride, c);  // u3

  ID3D12DescriptorHeap* heaps[1] = {heap_};
  cmd->SetDescriptorHeaps(1u, heaps);
  cmd->SetComputeRootSignature(rs_);
  cmd->SetPipelineState(observe_emis_pso_);
  cmd->SetComputeRootConstantBufferView(0u, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride);
  cmd->SetComputeRootDescriptorTable(1u, g);
  cmd->Dispatch((tiles_w + 7u) / 8u, (tiles_h + 7u) / 8u, 1u);

  const D3D12_RESOURCE_BARRIER uav_b = UavBarrier(staging_emis_[idx]);
  cmd->ResourceBarrier(1u, &uav_b);
  return true;
}

bool RtSurfaceCache::PublishPrevious(ID3D12GraphicsCommandList* cmd, uint64_t cur_frame) {
  if (!ready_ || cmd == nullptr || cur_frame == 0) return false;

  const uint32_t prev_idx = static_cast<uint32_t>((cur_frame ^ 1ull) & 1ull);
  const ProducerSlot& ps = deferred_slot_[prev_idx];
  const bool has_prev = ps.frame != 0 && ps.frame < cur_frame && cur_frame <= ps.frame + 2 &&
                        ps.frame != last_published_producer_ && ps.tiles_w > 0 && ps.tiles_h > 0;
  if (!has_prev) {
    BeginQuery(cmd);
    return false;
  }

  EnsureTableState(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  EnsureSurfStagingState(cmd, prev_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  EnsureEmisStagingState(cmd, prev_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

  const uint32_t total_tiles = ps.tiles_w * ps.tiles_h;
  const uint32_t slot = AllocRingSlot();
  SurfCB cb = {};
  cb.cam_pos_and_inv_pre_exp[3] = ps.inv_pre_exposure;
  std::memcpy(&cb.depth_bias_and_pad[3], &capacity_, sizeof(uint32_t));
  cb.dims_and_frame[0] = ps.active_w;
  cb.dims_and_frame[1] = ps.active_h;
  cb.dims_and_frame[2] = static_cast<uint32_t>(ps.frame);
  cb.dims_and_frame[3] = static_cast<uint32_t>(cur_frame);
  cb.tile_dims[0] = ps.tiles_w;
  cb.tile_dims[1] = ps.tiles_h;
  cb.tile_dims[2] = total_tiles;
  std::memcpy(cb_mapped_ + static_cast<size_t>(slot) * kCbStride, &cb, sizeof(cb));

  D3D12_CPU_DESCRIPTOR_HANDLE c = heap_->GetCPUDescriptorHandleForHeapStart();
  c.ptr += static_cast<SIZE_T>(slot * kDescriptorsPerSlot) * srv_inc_;
  D3D12_GPU_DESCRIPTOR_HANDLE g = heap_->GetGPUDescriptorHandleForHeapStart();
  g.ptr += static_cast<UINT64>(slot * kDescriptorsPerSlot) * srv_inc_;

  for (uint32_t t = 0; t < 5; ++t) {
    WriteNullSrv(device_, c);
    c.ptr += srv_inc_;
  }
  WriteStructBufSrv(device_, staging_surf_[prev_idx], staging_tile_cap_, kSurfSampleStride, c);  // t5
  c.ptr += srv_inc_;
  WriteStructBufSrv(device_, staging_emis_[prev_idx], staging_tile_cap_, kEmisSampleStride, c);  // t6
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, table_, capacity_, kRecordStride, c);  // u0
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, winner_rank_, capacity_, sizeof(uint32_t), c);  // u1
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kSurfSampleStride, c);  // u2
  c.ptr += srv_inc_;
  WriteStructBufUav(device_, nullptr, 1u, kEmisSampleStride, c);  // u3

  ID3D12DescriptorHeap* heaps[1] = {heap_};
  cmd->SetDescriptorHeaps(1u, heaps);
  cmd->SetComputeRootSignature(rs_);
  cmd->SetComputeRootConstantBufferView(0u, cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(slot) * kCbStride);
  cmd->SetComputeRootDescriptorTable(1u, g);

  const uint32_t groups = (total_tiles + 63u) / 64u;
  // Pass 1: Vote (InterlockedMax winner rank per hash slot).
  cmd->SetPipelineState(vote_pso_);
  cmd->Dispatch(groups, 1u, 1u);
  const D3D12_RESOURCE_BARRIER mid_bar = UavBarrier(winner_rank_);
  cmd->ResourceBarrier(1u, &mid_bar);

  // Pass 2: Publish (single winning tile commits 32-byte record and resets rank to 0).
  cmd->SetPipelineState(publish_pso_);
  cmd->Dispatch(groups, 1u, 1u);
  const D3D12_RESOURCE_BARRIER post_bars[2] = {UavBarrier(table_), UavBarrier(winner_rank_)};
  cmd->ResourceBarrier(2u, post_bars);

  // Restore staging buffers to their resting UNORDERED_ACCESS state on the same command list so
  // parallel DefAO / Composite CPU recording never faces a cross-thread resource-state race.
  EnsureSurfStagingState(cmd, prev_idx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  EnsureEmisStagingState(cmd, prev_idx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  BeginQuery(cmd);
  last_published_producer_ = ps.frame;
  ++publishes_;
  return true;
}

void RtSurfaceCache::BeginQuery(ID3D12GraphicsCommandList* cmd) {
  if (!ready_ || cmd == nullptr) return;
  EnsureTableState(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

void RtSurfaceCache::WriteQueryDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE srv_table) const {
  if (!ready_ || table_ == nullptr) {
    WriteStructBufSrv(device_, nullptr, 1u, kRecordStride, srv_table);
    return;
  }
  WriteStructBufSrv(device_, table_, capacity_, kRecordStride, srv_table);
}

SurfaceCacheView RtSurfaceCache::View() const {
  SurfaceCacheView v;
  v.table = table_;
  v.capacity = capacity_;
  v.valid = ready_ && table_ != nullptr && capacity_ > 0u;
  return v;
}

}  // namespace erdlss
