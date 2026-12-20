// General-purpose multi-frame diagnostics & burst capture:
// - Lock-free 2048-entry event timeline ring buffer (any pass can emit 1-line QPC/thread/frame events, zero allocs)
// - Channel-based multi-frame GPU texture + backbuffer burst recorder writing standard .png + timeline.txt + summary.txt
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace erdlss {

enum class DiagCategory : uint8_t {
  kPresent = 0,
  kTlas = 1,
  kRays = 2,
  kDlss = 3,
  kResource = 4,
  kCustom = 5,
};

enum DiagChannel : uint32_t {
  kChanNone = 0u,
  kChanFinal = 1u << 0,     // presented backbuffer
  kChanAlbedo = 1u << 1,    // f00 G-buffer diffuse albedo (gbuf2, sRGB R8G8B8A8)
  kChanMaterial = 1u << 2,  // f00 G-buffer material (gbuf1: metalness, smoothness)
};

enum class DiagDecodeMode : uint8_t {
  kAuto = 0,          // infer from DXGI_FORMAT (HDR formats use Reinhard + exposure)
  kHdrReinhard = 1,   // float HDR * exposure -> Reinhard -> sRGB gamma
  kUnormDirect = 2,   // direct [0,1] RGB (SDR backbuffer / normals / masks)
  kHdr10Pq = 3,       // R10G10B10A2 HDR10 PQ backbuffer -> viewable SDR
};

struct DiagEvent {
  int64_t qpc = 0;
  uint64_t frame = 0;
  uint64_t u64 = 0;
  uint32_t tid = 0;
  uint32_t u32 = 0;
  float f32 = 0.0f;
  DiagCategory cat = DiagCategory::kCustom;
  char tag[24] = {};
};

struct DiagFrameMeta {
  uint64_t frame = 0;
  uint64_t tlas_seq = 0;
  uint64_t tlas_frame = 0;
  uint64_t tlas_va = 0;
  uint64_t dlss_frames = 0;
  float exposure = 1.0f;
  float cam[3] = {};
  float origin_accum[3] = {};
  bool rt_active = false;
};

class DiagCapture {
 public:
  static constexpr uint32_t kEventRingSize = 4096;
  static constexpr uint32_t kDefaultChannels = kChanFinal | kChanAlbedo | kChanMaterial;

  DiagCapture();
  ~DiagCapture();

  void Shutdown();

  // Lock-free, allocation-free timeline event logger (safe from any render worker thread).
  void RecordEvent(DiagCategory cat, const char* tag, uint64_t frame, uint64_t u64 = 0, uint32_t u32 = 0,
                   float f32 = 0.0f);

  // Writes the current rolling event timeline immediately to <out_dir>/<prefix>_<timestamp>.txt.
  std::string DumpTimelineNow(const std::filesystem::path& shots_dir, const char* prefix = "timeline");

  // Arms a multi-frame burst capture over `frame_count` consecutive frames starting at `start_frame`.
  bool StartBurst(const std::filesystem::path& shots_dir, uint64_t start_frame, uint32_t frame_count = 8,
                  uint32_t channel_mask = kDefaultChannels, bool full_res = false);

  // Fast lock-free check used on hot paths (1 relaxed atomic load when idle).
  bool WantChannel(DiagChannel ch, uint64_t frame) const {
    if (!burst_active_.load(std::memory_order_relaxed)) return false;
    if ((active_mask_.load(std::memory_order_relaxed) & static_cast<uint32_t>(ch)) == 0u) return false;
    const uint64_t start = burst_start_frame_.load(std::memory_order_relaxed);
    const uint64_t end = burst_end_frame_.load(std::memory_order_relaxed);
    return frame >= start && frame < end;
  }

  // Fast lock-free check for single-frame diagnostic snapshots (only frame == burst_start_frame_).
  bool WantFirstFrameChannel(DiagChannel ch, uint64_t frame) const {
    if (!burst_active_.load(std::memory_order_relaxed)) return false;
    if ((active_mask_.load(std::memory_order_relaxed) & static_cast<uint32_t>(ch)) == 0u) return false;
    return frame == burst_start_frame_.load(std::memory_order_relaxed);
  }

  // Schedules an async GPU readback copy of `src` (plane 0) for a burst frame. Restores `src` back to `src_state`.
  bool CaptureGpuTexture(ID3D12Device* dev, ID3D12GraphicsCommandList* cmd, DiagChannel ch, const char* name,
                         uint64_t frame, ID3D12Resource* src, D3D12_RESOURCE_STATES src_state, DiagDecodeMode mode,
                         float exposure = 1.0f, uint32_t active_w = 0, uint32_t active_h = 0);

  // Stores an already-CPU-resident image (e.g. swapchain backbuffer captured in OnReshadePresent).
  bool CaptureCpuPixels(DiagChannel ch, const char* name, uint64_t frame, const uint8_t* data, uint32_t width,
                        uint32_t height, DXGI_FORMAT fmt, DiagDecodeMode mode, float exposure = 1.0f);

  // Records per-frame summary metadata (called once per Present while a burst is active).
  void RecordFrameMeta(const DiagFrameMeta& meta);

  // Checks if the active burst has completed + drained on the GPU (>= 3 frames after end); if so, writes all PNGs,
  // timeline.txt, and summary.txt to disk and frees staging memory. Returns non-empty status message when flushed.
  std::string TickPresent(uint64_t frame);

  bool BurstActive() const { return burst_active_.load(std::memory_order_acquire); }
  std::string Status() const;

  static const char* ChannelName(DiagChannel ch);
  static bool WriteRgbPng(const std::filesystem::path& path, uint32_t width, uint32_t height, const uint8_t* rgb);

  // User-configurable burst settings (persisted in memory for overlay/remote).
  std::atomic<uint32_t> ui_burst_frames{8};
  std::atomic<bool> ui_full_res{false};
  std::atomic<bool> ui_hotkey_enabled{false};
  std::atomic<bool> ui_show_tile_grid{false};

 private:
  struct StagedGpu {
    uint64_t frame = 0;
    DiagChannel ch = kChanNone;
    std::string name;
    ID3D12Resource* readback = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    DiagDecodeMode mode = DiagDecodeMode::kAuto;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t row_pitch = 0;
    float exposure = 1.0f;
  };

  struct StagedCpu {
    uint64_t frame = 0;
    DiagChannel ch = kChanNone;
    std::string name;
    std::vector<uint8_t> raw;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    DiagDecodeMode mode = DiagDecodeMode::kAuto;
    uint32_t width = 0;
    uint32_t height = 0;
    float exposure = 1.0f;
  };

  struct RingSlot {
    std::atomic<uint64_t> seq{0};
    DiagEvent ev;
  };

  std::vector<DiagEvent> SnapshotEvents() const;
  bool WriteTimelineFile(const std::filesystem::path& path, const std::vector<DiagEvent>& events) const;
  void ClearStagedLocked(std::vector<IUnknown*>* to_release);

  int64_t qpc_freq_ = 1;
  int64_t qpc_origin_ = 0;
  std::vector<RingSlot> ring_;
  std::atomic<uint64_t> write_cursor_{0};

  std::atomic<bool> burst_active_{false};
  std::atomic<uint32_t> active_mask_{0};
  std::atomic<uint64_t> burst_start_frame_{0};
  std::atomic<uint64_t> burst_end_frame_{0};

  mutable std::mutex burst_mutex_;
  bool burst_full_res_ = false;
  bool burst_flushing_ = false;
  std::filesystem::path burst_dir_;
  std::vector<StagedGpu> staged_gpu_;
  std::vector<StagedCpu> staged_cpu_;
  std::vector<DiagFrameMeta> frame_metas_;
  std::string last_status_ = "idle";
};

}  // namespace erdlss
