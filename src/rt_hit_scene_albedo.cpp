// Bindless material snapshots and foliage coverage, using only pixel reads of game textures.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_hit_scene_internal.hpp"

#include <algorithm>
#include <vector>

namespace erdlss {
using namespace hit_scene_internal;

uint32_t RtHitScene::AcquireMaterialMap(ID3D12Resource* tex, RtMapType type) {
  if (!tex || !ready_.load(std::memory_order_acquire)) return 0;
  const size_t channel = static_cast<size_t>(type);
  {
    std::shared_lock lock(mat_mutex_);
    const auto it = texture_handles_.find(tex);
    if (it != texture_handles_.end() && it->second[channel]) return it->second[channel];
  }
  const auto d = tex->GetDesc();
  if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.DepthOrArraySize != 1 || d.SampleDesc.Count != 1 ||
      (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) return 0;
  PendingMaterialMap pb;
  if (type == RtMapType::kColor) {
    if (!ResolvePropTexSrvFormat(d.Format, &pb.format, &pb.manual_srgb)) return 0;
  } else if (IsSrgb(d.Format) || !ResolveAlphaTexSrvFormat(d.Format, &pb.format)) {
    return 0;
  }

  std::unique_lock lock(mat_mutex_);
  if (!ready_.load(std::memory_order_acquire)) return 0;
  const auto it = texture_handles_.find(tex);
  if (it != texture_handles_.end() && it->second[channel]) return it->second[channel];
  const uint64_t build = tables_built.load(std::memory_order_relaxed);
  if (!retired_maps_.empty() && build >= retired_maps_.front().frame + kRetireFrames) {
    pb.handle = retired_maps_.front().slot + kMaterialSlots;
    retired_maps_.pop_front();
  } else if (next_map_slot_ < kMaterialSlots) {
    pb.handle = next_map_slot_++;
  } else {
    return 0;
  }
  texture_handles_[tex][channel] = pb.handle;
  pb.tex = tex;
  tex->AddRef();
  pending_bakes_.push_back(pb);
  material_map_count.fetch_add(1, std::memory_order_relaxed);
  return pb.handle;
}

void RtHitScene::BakePendingMaterials(ID3D12GraphicsCommandList* cmd, uint64_t frame) {
  if (cmd == nullptr || !ready_.load(std::memory_order_acquire)) return;

  std::vector<PendingMaterialMap> batch;
  {
    std::unique_lock ml(mat_mutex_);
    if (!pending_bakes_.empty()) {
      const size_t take = (std::min)(pending_bakes_.size(), size_t{64});
      batch.assign(pending_bakes_.begin(), pending_bakes_.begin() + take);
      pending_bakes_.erase(pending_bakes_.begin(), pending_bakes_.begin() + take);
    }
  }

  DeferredReleaseList deferred;
  std::lock_guard lock(gpu_mutex_);
  CollectRetiredLocked(frame, &deferred.items);

  std::vector<PendingAlphaCovBake> alpha_batch;
  if (!pending_alpha_bakes_.empty()) {
    const size_t take = (std::min)(pending_alpha_bakes_.size(), size_t{64});
    alpha_batch.assign(pending_alpha_bakes_.begin(), pending_alpha_bakes_.begin() + take);
    pending_alpha_bakes_.erase(pending_alpha_bakes_.begin(), pending_alpha_bakes_.begin() + take);
  }
  if (batch.empty() && alpha_batch.empty() && palette_initialized_) return;

  if (palette_initialized_) {
    const D3D12_RESOURCE_BARRIER to_rt =
        Transition(albedo_palette_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    cmd->ResourceBarrier(1, &to_rt);
  } else {
    // Zero alpha marks a palette entry with no coverage or color yet.
    const float clear_col[4] = {};
    cmd->ClearRenderTargetView(palette_rtv_heap_->GetCPUDescriptorHandleForHeapStart(), clear_col, 0, nullptr);
  }

  if (!batch.empty() || !alpha_batch.empty()) {
    ID3D12DescriptorHeap* heaps[1] = {shared_heap_};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetGraphicsRootSignature(bake_rs_);
    cmd->SetPipelineState(bake_pso_);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv = palette_rtv_heap_->GetCPUDescriptorHandleForHeapStart();
    const UINT rtv_inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    constexpr auto fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    constexpr auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    constexpr auto write = D3D12_RESOURCE_STATE_RENDER_TARGET;

    auto retry = [&](PendingMaterialMap& pb) {
      std::unique_lock ml(mat_mutex_);
      pending_bakes_.push_back(pb);
      pb.tex = nullptr;  // queued reference stays alive
    };
    for (auto& pb : batch) {
      const uint32_t slot = pb.handle % kMaterialSlots;
      const D3D12_CPU_DESCRIPTOR_HANDLE dst = {rtv.ptr + static_cast<SIZE_T>(slot) * rtv_inc};
      D3D12_CPU_DESCRIPTOR_HANDLE cpu = {};
      D3D12_GPU_DESCRIPTOR_HANDLE gpu = {};
      if (!AllocPassDescriptors(1, &cpu, &gpu)) {
        retry(pb);
        continue;
      }
      auto*& map = material_maps_[slot];
      if (!map) {
        map = CreateRenderTarget(device_, kMapResolution, kMapResolution, fmt);
        if (!map) {
          retry(pb);
          continue;
        }
        device_->CreateRenderTargetView(map, nullptr, dst);
        const auto base = shared_heap_->GetCPUDescriptorHandleForHeapStart();
        WriteTex2DSrv(device_, map, fmt, {base.ptr + static_cast<SIZE_T>(kMaterialBase + slot) * srv_inc_});
      } else {
        const auto to_write = Transition(map, read, write);
        cmd->ResourceBarrier(1, &to_write);
      }

      WriteTex2DSrv(device_, pb.tex, pb.format, cpu, 0, pb.tex->GetDesc().MipLevels);
      constexpr D3D12_VIEWPORT vp = {0, 0, kMapResolution, kMapResolution, 0, 1};
      constexpr D3D12_RECT sc = {0, 0, kMapResolution, kMapResolution};
      cmd->OMSetRenderTargets(1, &dst, FALSE, nullptr);
      cmd->RSSetViewports(1, &vp);
      cmd->RSSetScissorRects(1, &sc);
      cmd->SetGraphicsRoot32BitConstant(0, pb.manual_srgb ? kDecodeSrgb : kLinear, 0);
      cmd->SetGraphicsRootDescriptorTable(1, gpu);
      cmd->DrawInstanced(3, 1, 0, 0);
      const auto to_read = Transition(map, write, read);
      cmd->ResourceBarrier(1, &to_read);
      published_maps_[slot].store(pb.handle, std::memory_order_release);
      material_bakes.fetch_add(1, std::memory_order_relaxed);
    }

    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    for (const PendingAlphaCovBake& ab : alpha_batch) {
      if (ab.tex == nullptr || ab.alpha_slot >= kMaxBindlessAlphaTexs) continue;
      const D3D12_RESOURCE_DESC td = ab.tex->GetDesc();
      DXGI_FORMAT srv_fmt = DXGI_FORMAT_UNKNOWN;
      if (!ResolveAlphaTexSrvFormat(td.Format, &srv_fmt)) continue;

      D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu = {};
      D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu = {};
      if (!AllocPassDescriptors(1, &srv_cpu, &srv_gpu)) break;

      WriteTex2DSrv(device_, ab.tex, srv_fmt, srv_cpu, 0, td.MipLevels);
      const D3D12_VIEWPORT vp = {static_cast<float>(ab.alpha_slot), 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
      const D3D12_RECT sc = {static_cast<LONG>(ab.alpha_slot), 0, static_cast<LONG>(ab.alpha_slot + 1), 1};
      cmd->RSSetViewports(1, &vp);
      cmd->RSSetScissorRects(1, &sc);
      cmd->SetGraphicsRoot32BitConstant(0, kCoverage, 0);
      cmd->SetGraphicsRootDescriptorTable(1, srv_gpu);
      cmd->DrawInstanced(3, 1, 0, 0);

      // Row y=1: alpha-weighted mip-0 linear diffuse RGB (skip single-channel R8 alpha-only textures).
      if (td.Format != DXGI_FORMAT_R8_UNORM && td.Format != DXGI_FORMAT_R8_TYPELESS) {
        const bool srgb = !IsSrgb(srv_fmt) && td.Format != DXGI_FORMAT_R16G16B16A16_FLOAT;
        const D3D12_VIEWPORT vp2 = {static_cast<float>(ab.alpha_slot), 1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
        const D3D12_RECT sc2 = {static_cast<LONG>(ab.alpha_slot), 1, static_cast<LONG>(ab.alpha_slot + 1), 2};
        cmd->RSSetViewports(1, &vp2);
        cmd->RSSetScissorRects(1, &sc2);
        cmd->SetGraphicsRoot32BitConstant(0, srgb ? kFoliageDecodeSrgb : kFoliage, 0);
        cmd->SetGraphicsRootDescriptorTable(1, srv_gpu);
        cmd->DrawInstanced(3, 1, 0, 0);
      }
    }

    // Keep baked source textures alive until the GPU finishes PSBakeAlbedo.
    for (PendingMaterialMap& pb : batch) {
      if (pb.tex != nullptr) retired_res_.push_back({pb.tex, frame});
    }
    for (PendingAlphaCovBake& ab : alpha_batch) {
      if (ab.tex != nullptr) retired_res_.push_back({ab.tex, frame});
    }
  }

  const D3D12_RESOURCE_BARRIER to_srv =
      Transition(albedo_palette_, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  cmd->ResourceBarrier(1, &to_srv);
  palette_initialized_ = true;
}

}  // namespace erdlss
