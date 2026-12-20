// RtHitScene sun, hero, and tiled local-light extraction for secondary-hit shading.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_hit_scene_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace erdlss {
using namespace hit_scene_internal;

void RtHitScene::RecordRtSceneSun(const float dir[3], const float diff_col[3], float pre_exposure) {
  if (dir == nullptr || diff_col == nullptr) return;
  std::lock_guard lock(light_mutex_);
  // Only populate from g_sceneCB if we haven't yet received exact GXLightAcc_DDirLightShadowed1 cbLight params.
  if ((sun_params_.flags & 2u) != 0u) return;
  const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  if (len > 1e-4f) {
    sun_params_.sun_dir0[0] = dir[0] / len;
    sun_params_.sun_dir0[1] = dir[1] / len;
    sun_params_.sun_dir0[2] = dir[2] / len;
  }
  sun_params_.sun_col0[0] = (std::max)(diff_col[0], 0.0f);
  sun_params_.sun_col0[1] = (std::max)(diff_col[1], 0.0f);
  sun_params_.sun_col0[2] = (std::max)(diff_col[2], 0.0f);
  sun_params_.pre_exposure = pre_exposure > 1e-4f ? pre_exposure : 1.0f;
  sun_params_.flags |= 1u;
}

void RtHitScene::RecordDirLightSun(const float dir0[3], const float col0[3], const float dir1[3], const float col1[3],
                                   const float shadow_color[3], float pre_exposure) {
  std::lock_guard lock(light_mutex_);
  auto norm3 = [](const float in[3], float out[3]) {
    const float l = std::sqrt(in[0] * in[0] + in[1] * in[1] + in[2] * in[2]);
    if (l > 1e-5f) {
      out[0] = in[0] / l;
      out[1] = in[1] / l;
      out[2] = in[2] / l;
    } else {
      out[0] = 0.0f; out[1] = 1.0f; out[2] = 0.0f;
    }
  };
  norm3(dir0, sun_params_.sun_dir0);
  norm3(dir1, sun_params_.sun_dir1);
  for (int i = 0; i < 3; ++i) {
    sun_params_.sun_col0[i] = (std::max)(col0[i], 0.0f);
    sun_params_.sun_col1[i] = (std::max)(col1[i], 0.0f);
    sun_params_.shadow_color[i] = std::clamp(shadow_color[i], 0.0f, 1.0f);
  }
  sun_params_.pre_exposure = pre_exposure > 1e-4f ? pre_exposure : 1.0f;
  sun_params_.flags = 3u;  // valid + exact cbLight
}

bool RtHitScene::CaptureDirLightGpu(ID3D12GraphicsCommandList* cmd, D3D12_GPU_VIRTUAL_ADDRESS cb_light_va,
                                    const float shadow_color[3], float pre_exposure, uint64_t frame) {
  if (cmd == nullptr || cb_light_va == 0 || !ready_.load(std::memory_order_acquire)) return false;

  std::lock_guard gl(gpu_mutex_);
  if (sun_cap_rs_ == nullptr || sun_cap_pso_ == nullptr || sun_uav_buf_ == nullptr) return false;

  // 1. Harvest the newest completed readback slot (>= 3 frames old so GPU copy is guaranteed retired).
  const SunReadbackSlot* newest = nullptr;
  for (SunReadbackSlot& s : sun_rb_ring_) {
    if (s.pending && s.mapped != nullptr && frame >= s.frame + 3ull) {
      if (newest == nullptr || s.frame > newest->frame) newest = &s;
    }
  }
  if (newest != nullptr) {
    const float* d = newest->mapped;  // [0..3]=Vec0, [4..7]=Vec1, [8..11]=Col0, [12..15]=Col1
    if (std::isfinite(d[0]) && std::isfinite(d[1]) && std::isfinite(d[2]) &&
        std::isfinite(d[8]) && std::isfinite(d[9]) && std::isfinite(d[10])) {
      RecordDirLightSun(d + 0, d + 8, d + 4, d + 12, newest->shadow_color, newest->pre_exposure);
    }
    for (SunReadbackSlot& s : sun_rb_ring_) {
      if (s.pending && frame >= s.frame + 3ull) s.pending = false;
    }
  }

  // 2. Emit 1x1 zero-RTV pixel draw reading ER's DEFAULT-heap cbLight (b0) -> sun_uav_buf_ -> readback ring.
  const uint32_t slot = sun_rb_cursor_++ % kUploadRingSlots;
  SunReadbackSlot& dst = sun_rb_ring_[slot];
  if (dst.buf == nullptr) return false;

  const D3D12_RESOURCE_BARRIER to_uav =
      Transition(sun_uav_buf_, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd->ResourceBarrier(1, &to_uav);

  cmd->SetGraphicsRootSignature(sun_cap_rs_);
  cmd->SetPipelineState(sun_cap_pso_);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  cmd->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
  const D3D12_VIEWPORT vp = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
  const D3D12_RECT sc = {0, 0, 1, 1};
  cmd->RSSetViewports(1, &vp);
  cmd->RSSetScissorRects(1, &sc);
  cmd->SetGraphicsRootConstantBufferView(0, cb_light_va);
  cmd->SetGraphicsRootUnorderedAccessView(1, sun_uav_buf_->GetGPUVirtualAddress());
  cmd->DrawInstanced(3, 1, 0, 0);

  const D3D12_RESOURCE_BARRIER to_copy =
      Transition(sun_uav_buf_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  cmd->ResourceBarrier(1, &to_copy);
  cmd->CopyBufferRegion(dst.buf, 0, sun_uav_buf_, 0, 64);

  dst.frame = frame;
  dst.shadow_color[0] = shadow_color != nullptr ? shadow_color[0] : 1.0f;
  dst.shadow_color[1] = shadow_color != nullptr ? shadow_color[1] : 1.0f;
  dst.shadow_color[2] = shadow_color != nullptr ? shadow_color[2] : 1.0f;
  dst.pre_exposure = pre_exposure > 1e-4f ? pre_exposure : 1.0f;
  dst.pending = true;
  return true;
}

namespace {

struct alignas(16) ExtractLightsCbData {
  float cam_mat[16];
  uint32_t counts[4];      // pointCount, spotCount, heroCount (<=16), flags
  float scale_params[4];   // localGain, asfloat(tileCount), asfloat(maxIndices), 0
  RtHitLight hero_lights[RtHitScene::kMaxHeroLights];
};
static_assert(sizeof(ExtractLightsCbData) <= RtHitScene::kExtractCbStride,
              "ExtractLightsCbData must fit in kExtractCbStride");

}  // namespace

void RtHitScene::RecordHeroLight(uint64_t frame, const RtHitLight& light) {
  std::lock_guard lock(light_mutex_);
  if (frame > hero_frame_) hero_frame_ = frame;

  // Upsert by (is_spot, world position within 0.75 m) instead of clearing on frame boundary.
  // ER records kHeroPointLight1/kHeroSpotLight1 and kTileLighting across concurrent worker threads while
  // OnPresent advances g_frame asynchronously; wiping on frame change dropped hero lights mid-pass (~38% strobe).
  constexpr float kMatchDist2 = 0.75f * 0.75f;
  size_t best_idx = hero_cache_.size();
  float best_d2 = kMatchDist2;
  for (size_t i = 0; i < hero_cache_.size(); ++i) {
    const RtHitLight& cur = hero_cache_[i].light;
    if (cur.is_spot != light.is_spot) continue;
    const float dx = cur.pos_w[0] - light.pos_w[0];
    const float dy = cur.pos_w[1] - light.pos_w[1];
    const float dz = cur.pos_w[2] - light.pos_w[2];
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) {
      best_d2 = d2;
      best_idx = i;
    }
  }
  if (best_idx < hero_cache_.size()) {
    hero_cache_[best_idx].light = light;
    hero_cache_[best_idx].last_seen_frame = frame;
    return;
  }
  if (hero_cache_.size() < kMaxHeroLights) {
    hero_cache_.push_back({light, frame});
    return;
  }
  // Cache full: evict the oldest entry (tie-break by lowest color energy).
  auto light_energy = [](const RtHitLight& l) {
    return l.color[0] + l.color[1] + l.color[2] + l.spec_color[0] + l.spec_color[1] + l.spec_color[2];
  };
  size_t evict_idx = 0;
  for (size_t i = 1; i < hero_cache_.size(); ++i) {
    const bool older = hero_cache_[i].last_seen_frame < hero_cache_[evict_idx].last_seen_frame;
    const bool same_age_dimmer = hero_cache_[i].last_seen_frame == hero_cache_[evict_idx].last_seen_frame &&
                                 light_energy(hero_cache_[i].light) < light_energy(hero_cache_[evict_idx].light);
    if (older || same_age_dimmer) evict_idx = i;
  }
  hero_cache_[evict_idx] = {light, frame};
}

void RtHitScene::ExtractTileLights(ID3D12GraphicsCommandList* cmd, ID3D12Resource* point_lights,
                                   ID3D12Resource* spot_lights, uint32_t point_count, uint32_t spot_count,
                                   const float cam_mat[16], float local_gain, uint64_t frame,
                                   ID3D12Resource* light_indices, ID3D12Resource* light_lookup, uint32_t tile_count) {
  if (cmd == nullptr || !ready_.load(std::memory_order_acquire)) return;

  const bool has_tiles = point_lights != nullptr && spot_lights != nullptr;
  const uint32_t p_elems = has_tiles ? static_cast<uint32_t>(point_lights->GetDesc().Width / 208ull) : 0u;
  const uint32_t s_elems = has_tiles ? static_cast<uint32_t>(spot_lights->GetDesc().Width / 192ull) : 0u;
  const uint32_t eff_p = has_tiles ? (std::min)(point_count, p_elems) : 0u;
  const uint32_t eff_s = has_tiles ? (std::min)(spot_count, s_elems) : 0u;
  const bool has_lookup = has_tiles && light_indices != nullptr && light_lookup != nullptr && tile_count > 0u;
  const uint32_t idx_elems = has_lookup ? static_cast<uint32_t>(light_indices->GetDesc().Width / 4ull) : 0u;
  const uint32_t lk_elems = has_lookup ? static_cast<uint32_t>(light_lookup->GetDesc().Width / 12ull) : 0u;
  const uint32_t eff_tiles = has_lookup ? (std::min)(tile_count, lk_elems) : 0u;

  ExtractLightsCbData cb = {};
  if (cam_mat != nullptr) std::memcpy(cb.cam_mat, cam_mat, sizeof(cb.cam_mat));
  cb.counts[0] = eff_p;
  cb.counts[1] = eff_s;
  cb.scale_params[0] = local_gain > 1e-4f ? local_gain : 1.0f;
  std::memcpy(&cb.scale_params[1], &eff_tiles, sizeof(uint32_t));
  std::memcpy(&cb.scale_params[2], &idx_elems, sizeof(uint32_t));

  bool preserve_tiles = false;
  {
    std::lock_guard ll(light_mutex_);
    // Prune hero lights unseen for > 3 frames (~50 ms); preserves complete hero set across parallel command lists
    // and asynchronous g_frame ticks while cleanly dropping extinguished or out-of-range lights.
    constexpr uint64_t kHeroTtlFrames = 3ull;
    hero_cache_.erase(std::remove_if(hero_cache_.begin(), hero_cache_.end(),
                                     [frame](const HeroLightEntry& e) {
                                       return frame > e.last_seen_frame + kHeroTtlFrames;
                                     }),
                      hero_cache_.end());
    uint32_t hc = 0u;
    for (const HeroLightEntry& e : hero_cache_) {
      if (hc >= kMaxHeroLights) break;
      cb.hero_lights[hc++] = e.light;
    }
    cb.counts[2] = hc;
    if (has_tiles) {
      const uint32_t tile_n = (std::min)(eff_p + eff_s, 48u);
      active_hit_lights_ = (tile_n > 0u) ? (16u + tile_n) : hc;
      last_tile_extract_frame_ = frame;
      last_light_count.store(hc + tile_n, std::memory_order_relaxed);
    } else if (last_tile_extract_frame_ != 0 && frame <= last_tile_extract_frame_ + 4ull && active_hit_lights_ > 16u) {
      // Hero-only refresh while tiled lights are still live: update slots 0..15 ONLY and preserve slots 16..63!
      // Otherwise async g_frame ticks between kTileLighting and kHeroPointLight1 wipe all 48 tiled lights to black.
      preserve_tiles = true;
    } else {
      active_hit_lights_ = hc;
      last_light_count.store(hc, std::memory_order_relaxed);
    }
    last_extract_frame_ = frame;
  }
  cb.counts[3] = (has_tiles ? 1u : 0u) | ((has_lookup && eff_tiles > 0u && idx_elems > 0u) ? 2u : 0u) |
                 (preserve_tiles ? 4u : 0u);

  std::lock_guard gl(gpu_mutex_);
  if (hit_lights_buf_ == nullptr || active_mask_buf_ == nullptr || active_mask_cpu_heap_ == nullptr ||
      extract_rs_ == nullptr || extract_pso_ == nullptr || extract_mask_pso_ == nullptr ||
      extract_cb_ring_ == nullptr || extract_cb_mapped_ == nullptr) {
    return;
  }

  D3D12_CPU_DESCRIPTOR_HANDLE desc_cpu = {};
  D3D12_GPU_DESCRIPTOR_HANDLE desc_gpu = {};
  if (!AllocPassDescriptors(6, &desc_cpu, &desc_gpu)) return;

  WriteStructBufSrv(device_, has_tiles ? point_lights : nullptr, (std::max)(p_elems, 1u), 208u,
                    {desc_cpu.ptr + static_cast<SIZE_T>(0) * srv_inc_});
  WriteStructBufSrv(device_, has_tiles ? spot_lights : nullptr, (std::max)(s_elems, 1u), 192u,
                    {desc_cpu.ptr + static_cast<SIZE_T>(1) * srv_inc_});
  WriteStructBufSrv(device_, has_lookup ? light_indices : nullptr, (std::max)(idx_elems, 1u), 4u,
                    {desc_cpu.ptr + static_cast<SIZE_T>(2) * srv_inc_});
  WriteStructBufSrv(device_, has_lookup ? light_lookup : nullptr, (std::max)(lk_elems, 1u), 12u,
                    {desc_cpu.ptr + static_cast<SIZE_T>(3) * srv_inc_});
  WriteStructBufUav(device_, hit_lights_buf_, kMaxHitLights, sizeof(RtHitLight),
                    {desc_cpu.ptr + static_cast<SIZE_T>(4) * srv_inc_});
  {
    D3D12_UNORDERED_ACCESS_VIEW_DESC muv = {};
    muv.Format = DXGI_FORMAT_R32_UINT;
    muv.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    muv.Buffer.FirstElement = 0;
    muv.Buffer.NumElements = 4;
    muv.Buffer.StructureByteStride = 0;
    muv.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;
    device_->CreateUnorderedAccessView(active_mask_buf_, nullptr, &muv,
                                       {desc_cpu.ptr + static_cast<SIZE_T>(5) * srv_inc_});
  }

  const uint32_t cslot = extract_cb_cursor_++ % kExtractCbRingSlots;
  std::memcpy(extract_cb_mapped_ + static_cast<size_t>(cslot) * kExtractCbStride, &cb, sizeof(cb));

  const D3D12_RESOURCE_BARRIER to_uav = Transition(hit_lights_buf_, kAllShaderResource,
                                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd->ResourceBarrier(1, &to_uav);

  ID3D12DescriptorHeap* heaps[1] = {shared_heap_};
  cmd->SetDescriptorHeaps(1, heaps);
  cmd->SetGraphicsRootSignature(extract_rs_);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  cmd->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
  const D3D12_GPU_VIRTUAL_ADDRESS cb_va =
      extract_cb_ring_->GetGPUVirtualAddress() + static_cast<UINT64>(cslot) * kExtractCbStride;
  cmd->SetGraphicsRootConstantBufferView(0, cb_va);
  cmd->SetGraphicsRootDescriptorTable(1, desc_gpu);

  // Fast parallel tile-mask scan (4,096 threads across all SMs) -> O(1) lookup in PSExtractHitLights.
  if ((cb.counts[3] & 2u) != 0u) {
    const UINT zeros[4] = {0u, 0u, 0u, 0u};
    const D3D12_GPU_DESCRIPTOR_HANDLE mask_gpu = {desc_gpu.ptr + static_cast<UINT64>(5) * srv_inc_};
    cmd->ClearUnorderedAccessViewUint(mask_gpu, active_mask_cpu_heap_->GetCPUDescriptorHandleForHeapStart(),
                                      active_mask_buf_, zeros, 0, nullptr);
    const D3D12_RESOURCE_BARRIER clr_uav = UavBarrier(active_mask_buf_);
    cmd->ResourceBarrier(1, &clr_uav);

    cmd->SetPipelineState(extract_mask_pso_);
    const D3D12_VIEWPORT mvp = {0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
    const D3D12_RECT msc = {0, 0, 64, 64};
    cmd->RSSetViewports(1, &mvp);
    cmd->RSSetScissorRects(1, &msc);
    cmd->DrawInstanced(3, 1, 0, 0);

    const D3D12_RESOURCE_BARRIER scan_uav = UavBarrier(active_mask_buf_);
    cmd->ResourceBarrier(1, &scan_uav);
  }

  cmd->SetPipelineState(extract_pso_);
  const D3D12_VIEWPORT vp = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
  const D3D12_RECT sc = {0, 0, 1, 1};
  cmd->RSSetViewports(1, &vp);
  cmd->RSSetScissorRects(1, &sc);
  cmd->DrawInstanced(3, 1, 0, 0);

  const D3D12_RESOURCE_BARRIER to_srv = Transition(hit_lights_buf_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                   kAllShaderResource);
  cmd->ResourceBarrier(1, &to_srv);
}

void RtHitScene::SyncHeroOnlyLights(ID3D12GraphicsCommandList* cmd, uint64_t frame) {
  if (cmd == nullptr || !ready_.load(std::memory_order_acquire)) return;
  bool need = false;
  {
    std::lock_guard ll(light_mutex_);
    if (!hero_cache_.empty() && last_extract_frame_ < hero_frame_) need = true;
  }
  if (!need) return;
  ExtractTileLights(cmd, nullptr, nullptr, 0, 0, nullptr, 1.0f, frame);
}

}  // namespace erdlss
