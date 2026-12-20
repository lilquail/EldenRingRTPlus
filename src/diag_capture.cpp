// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "diag_capture.hpp"

#include <Windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>

#include "d3d12_util.hpp"

namespace erdlss {
namespace {

int64_t NowQpc() {
  LARGE_INTEGER v = {};
  QueryPerformanceCounter(&v);
  return v.QuadPart;
}

const char* CategoryName(DiagCategory c) {
  switch (c) {
    case DiagCategory::kPresent: return "PRES";
    case DiagCategory::kTlas: return "TLAS";
    case DiagCategory::kRays: return "RAYS";
    case DiagCategory::kDlss: return "DLSS";
    case DiagCategory::kResource: return "RES ";
    default: return "MISC";
  }
}

std::string TimestampString() {
  std::time_t now = std::time(nullptr);
  std::tm tm_local = {};
  localtime_s(&tm_local, &now);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d%02d%02d-%02d%02d%02d", tm_local.tm_year + 1900, tm_local.tm_mon + 1,
                tm_local.tm_mday, tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec);
  return buf;
}

uint32_t Crc32Update(uint32_t crc, const uint8_t* data, size_t len) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
      table[i] = c;
    }
    init = true;
  }
  crc = ~crc;
  for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
  return ~crc;
}

void PushBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void PushChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
  PushBe32(out, static_cast<uint32_t>(len));
  const size_t type_pos = out.size();
  out.insert(out.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
  if (len > 0 && data != nullptr) out.insert(out.end(), data, data + len);
  const uint32_t crc = Crc32Update(0u, out.data() + type_pos, 4 + len);
  PushBe32(out, crc);
}

float HalfToFloat(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t bits = 0;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      float f = static_cast<float>(m) / 1024.0f * (1.0f / 16384.0f);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (e == 31) {
    return 0.0f;  // clamp NaN/Inf to 0 for safe visualization
  } else {
    bits = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float Float11ToFloat(uint32_t v) {
  const uint32_t e = (v >> 6) & 0x1Fu;
  const uint32_t m = v & 0x3Fu;
  if (e == 0) return static_cast<float>(m) / 64.0f * (1.0f / 16384.0f);
  if (e == 31) return 0.0f;
  const uint32_t bits = ((e + 112u) << 23) | (m << 17);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float Float10ToFloat(uint32_t v) {
  const uint32_t e = (v >> 5) & 0x1Fu;
  const uint32_t m = v & 0x1Fu;
  if (e == 0) return static_cast<float>(m) / 32.0f * (1.0f / 16384.0f);
  if (e == 31) return 0.0f;
  const uint32_t bits = ((e + 112u) << 23) | (m << 18);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint8_t ToByte(float x) {
  if (!std::isfinite(x) || x <= 0.0f) return 0;
  if (x >= 1.0f) return 255;
  return static_cast<uint8_t>(x * 255.0f + 0.5f);
}

void ToneMapHdr(float r, float g, float b, float exposure, uint8_t out[3]) {
  const float e = exposure > 0.0f ? exposure : 1.0f;
  auto map1 = [e](float c) -> uint8_t {
    if (!std::isfinite(c) || c <= 0.0f) return 0;
    const float h = c * e;
    const float tm = h / (1.0f + h);
    return ToByte(std::pow(tm, 1.0f / 2.2f));
  };
  out[0] = map1(r);
  out[1] = map1(g);
  out[2] = map1(b);
}

void PqToSdr(float r, float g, float b, uint8_t out[3]) {
  // Approximate ST.2084 PQ -> nits -> SDR Reinhard (400-nit reference) for viewable diagnostic PNGs.
  constexpr float m1 = 0.1593017578125f;
  constexpr float m2 = 78.84375f;
  constexpr float c1 = 0.8359375f;
  constexpr float c2 = 18.8515625f;
  constexpr float c3 = 18.6875f;
  auto dec = [](float n) -> uint8_t {
    const float np = std::pow(std::clamp(n, 0.0f, 1.0f), 1.0f / m2);
    const float num = (std::max)(np - c1, 0.0f);
    const float den = (std::max)(c2 - c3 * np, 1e-6f);
    const float lin = std::pow(num / den, 1.0f / m1) * 50.0f;  // 200 nit -> 1.0
    const float tm = lin / (1.0f + lin);
    return ToByte(std::pow(tm, 1.0f / 2.2f));
  };
  out[0] = dec(r);
  out[1] = dec(g);
  out[2] = dec(b);
}

DXGI_FORMAT CopyableFormat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    default: return fmt;
  }
}

void DecodePixel(const uint8_t* row, uint32_t x, DXGI_FORMAT fmt, DiagDecodeMode mode, float exposure, uint8_t out[3]) {
  const DXGI_FORMAT cf = CopyableFormat(fmt);
  const bool hdr_auto =
      (mode == DiagDecodeMode::kAuto) &&
      (cf == DXGI_FORMAT_R16G16B16A16_FLOAT || cf == DXGI_FORMAT_R11G11B10_FLOAT || cf == DXGI_FORMAT_R32G32B32A32_FLOAT);
  const bool use_reinhard = (mode == DiagDecodeMode::kHdrReinhard) || hdr_auto;

  float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
  switch (cf) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT: {
      const auto* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(x) * 8u);
      r = HalfToFloat(p[0]);
      g = HalfToFloat(p[1]);
      b = HalfToFloat(p[2]);
      a = HalfToFloat(p[3]);
      break;
    }
    case DXGI_FORMAT_R11G11B10_FLOAT: {
      uint32_t packed = 0;
      std::memcpy(&packed, row + static_cast<size_t>(x) * 4u, 4);
      r = Float11ToFloat(packed & 0x7FFu);
      g = Float11ToFloat((packed >> 11) & 0x7FFu);
      b = Float10ToFloat((packed >> 22) & 0x3FFu);
      break;
    }
    case DXGI_FORMAT_R10G10B10A2_UNORM: {
      uint32_t packed = 0;
      std::memcpy(&packed, row + static_cast<size_t>(x) * 4u, 4);
      r = static_cast<float>(packed & 0x3FFu) / 1023.0f;
      g = static_cast<float>((packed >> 10) & 0x3FFu) / 1023.0f;
      b = static_cast<float>((packed >> 20) & 0x3FFu) / 1023.0f;
      a = static_cast<float>((packed >> 30) & 0x3u) / 3.0f;
      break;
    }
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: {
      const uint8_t* p = row + static_cast<size_t>(x) * 4u;
      r = p[0] / 255.0f;
      g = p[1] / 255.0f;
      b = p[2] / 255.0f;
      a = p[3] / 255.0f;
      break;
    }
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: {
      const uint8_t* p = row + static_cast<size_t>(x) * 4u;
      b = p[0] / 255.0f;
      g = p[1] / 255.0f;
      r = p[2] / 255.0f;
      a = p[3] / 255.0f;
      break;
    }
    case DXGI_FORMAT_R32_FLOAT: {
      float z = 0.0f;
      std::memcpy(&z, row + static_cast<size_t>(x) * 4u, 4);
      if (mode == DiagDecodeMode::kAuto) {
        if (!std::isfinite(z) || z <= 0.0f) {
          out[0] = 8;
          out[1] = 16;
          out[2] = 42;
          return;
        }
        // Reversed-Z log ramp (near = bright warm, far = deep cyan/blue).
        const float v = std::clamp((std::log2((std::max)(z, 1e-6f)) + 16.0f) / 16.0f, 0.0f, 1.0f);
        out[0] = ToByte(v);
        out[1] = ToByte(std::sqrt(v));
        out[2] = ToByte(1.0f - 0.5f * v);
        return;
      }
      r = g = b = z;
      break;
    }
    default: break;
  }

  if (mode == DiagDecodeMode::kHdr10Pq) {
    PqToSdr(r, g, b, out);
    return;
  }
  if (use_reinhard) {
    ToneMapHdr(r, g, b, exposure, out);
    return;
  }
  out[0] = ToByte(r);
  out[1] = ToByte(g);
  out[2] = ToByte(b);
}

std::vector<uint8_t> DecodeToRgb24(const uint8_t* src, uint32_t width, uint32_t height, uint32_t row_pitch,
                                   DXGI_FORMAT fmt, DiagDecodeMode mode, float exposure, bool downsample_2x,
                                   uint32_t* out_w, uint32_t* out_h) {
  const bool half = downsample_2x && width > 1280u && height > 720u;
  const uint32_t dw = half ? (width / 2u) : width;
  const uint32_t dh = half ? (height / 2u) : height;
  *out_w = dw;
  *out_h = dh;
  std::vector<uint8_t> rgb(static_cast<size_t>(dw) * dh * 3u);
  for (uint32_t y = 0; y < dh; ++y) {
    uint8_t* dst_row = rgb.data() + static_cast<size_t>(y) * dw * 3u;
    if (!half) {
      const uint8_t* srow = src + static_cast<size_t>(y) * row_pitch;
      for (uint32_t x = 0; x < dw; ++x) DecodePixel(srow, x, fmt, mode, exposure, dst_row + static_cast<size_t>(x) * 3u);
    } else {
      const uint8_t* r0 = src + static_cast<size_t>(y * 2u) * row_pitch;
      const uint8_t* r1 = src + static_cast<size_t>(y * 2u + 1u) * row_pitch;
      for (uint32_t x = 0; x < dw; ++x) {
        uint8_t c00[3], c10[3], c01[3], c11[3];
        DecodePixel(r0, x * 2u, fmt, mode, exposure, c00);
        DecodePixel(r0, x * 2u + 1u, fmt, mode, exposure, c10);
        DecodePixel(r1, x * 2u, fmt, mode, exposure, c01);
        DecodePixel(r1, x * 2u + 1u, fmt, mode, exposure, c11);
        uint8_t* d = dst_row + static_cast<size_t>(x) * 3u;
        d[0] = static_cast<uint8_t>((int(c00[0]) + c10[0] + c01[0] + c11[0] + 2) >> 2);
        d[1] = static_cast<uint8_t>((int(c00[1]) + c10[1] + c01[1] + c11[1] + 2) >> 2);
        d[2] = static_cast<uint8_t>((int(c00[2]) + c10[2] + c01[2] + c11[2] + 2) >> 2);
      }
    }
  }
  return rgb;
}

uint32_t BytesPerPixel(DXGI_FORMAT fmt) {
  switch (CopyableFormat(fmt)) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return 8;
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_R32_FLOAT: return 4;
    default: return 0;
  }
}

}  // namespace

DiagCapture::DiagCapture() : ring_(kEventRingSize) {
  LARGE_INTEGER f = {};
  QueryPerformanceFrequency(&f);
  qpc_freq_ = f.QuadPart > 0 ? f.QuadPart : 1;
  qpc_origin_ = NowQpc();
}

DiagCapture::~DiagCapture() { Shutdown(); }

void DiagCapture::Shutdown() {
  burst_active_.store(false, std::memory_order_release);
  active_mask_.store(0u, std::memory_order_release);
  std::vector<IUnknown*> to_release;
  {
    std::lock_guard lock(burst_mutex_);
    ClearStagedLocked(&to_release);
    frame_metas_.clear();
    burst_flushing_ = false;
  }
  for (IUnknown* p : to_release) p->Release();
}

void DiagCapture::ClearStagedLocked(std::vector<IUnknown*>* to_release) {
  for (StagedGpu& s : staged_gpu_) {
    if (s.readback != nullptr) {
      to_release->push_back(s.readback);
      s.readback = nullptr;
    }
  }
  staged_gpu_.clear();
  staged_cpu_.clear();
}

const char* DiagCapture::ChannelName(DiagChannel ch) {
  switch (ch) {
    case kChanFinal: return "final";
    case kChanAlbedo: return "albedo";
    case kChanMaterial: return "material";
    default: return "unknown";
  }
}

bool DiagCapture::WriteRgbPng(const std::filesystem::path& path, uint32_t width, uint32_t height, const uint8_t* rgb) {
  if (width == 0 || height == 0 || rgb == nullptr) return false;
  const size_t row_bytes = static_cast<size_t>(width) * 3u;
  const size_t raw_size = static_cast<size_t>(height) * (1u + row_bytes);

  // Build uncompressed zlib stream (CMF=0x78, FLG=0x01 + stored deflate blocks <= 65535 B + Adler-32).
  std::vector<uint8_t> zlib;
  zlib.reserve(raw_size + (raw_size / 65535u + 2u) * 5u + 8u);
  zlib.push_back(0x78u);
  zlib.push_back(0x01u);

  // Prepare filtered scanlines (filter byte 0 per row) while computing Adler-32.
  uint32_t s1 = 1u, s2 = 0u;
  constexpr uint32_t kAdlerMod = 65521u;
  auto adler_step = [&](const uint8_t* ptr, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      s1 += ptr[i];
      if (s1 >= kAdlerMod) s1 -= kAdlerMod;
      s2 += s1;
      if (s2 >= kAdlerMod) s2 -= kAdlerMod;
    }
  };

  std::vector<uint8_t> raw(raw_size);
  for (uint32_t y = 0; y < height; ++y) {
    uint8_t* dst = raw.data() + static_cast<size_t>(y) * (1u + row_bytes);
    dst[0] = 0u;  // filter type: None
    std::memcpy(dst + 1, rgb + static_cast<size_t>(y) * row_bytes, row_bytes);
  }
  adler_step(raw.data(), raw.size());

  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t chunk = (std::min)(raw.size() - pos, size_t{65535u});
    const bool last = (pos + chunk >= raw.size());
    zlib.push_back(last ? 0x01u : 0x00u);
    const uint16_t len = static_cast<uint16_t>(chunk);
    const uint16_t nlen = static_cast<uint16_t>(~len);
    zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
    zlib.insert(zlib.end(), raw.data() + pos, raw.data() + pos + chunk);
    pos += chunk;
  }
  PushBe32(zlib, (s2 << 16) | s1);

  std::vector<uint8_t> png;
  png.reserve(zlib.size() + 64u);
  static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), kSig, kSig + 8);

  uint8_t ihdr[13] = {};
  ihdr[0] = static_cast<uint8_t>((width >> 24) & 0xFFu);
  ihdr[1] = static_cast<uint8_t>((width >> 16) & 0xFFu);
  ihdr[2] = static_cast<uint8_t>((width >> 8) & 0xFFu);
  ihdr[3] = static_cast<uint8_t>(width & 0xFFu);
  ihdr[4] = static_cast<uint8_t>((height >> 24) & 0xFFu);
  ihdr[5] = static_cast<uint8_t>((height >> 16) & 0xFFu);
  ihdr[6] = static_cast<uint8_t>((height >> 8) & 0xFFu);
  ihdr[7] = static_cast<uint8_t>(height & 0xFFu);
  ihdr[8] = 8u;  // bit depth
  ihdr[9] = 2u;  // color type: RGB
  PushChunk(png, "IHDR", ihdr, sizeof(ihdr));
  PushChunk(png, "IDAT", zlib.data(), zlib.size());
  PushChunk(png, "IEND", nullptr, 0);

  std::ofstream f(path, std::ios::binary);
  if (!f.good()) return false;
  f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return f.good();
}

void DiagCapture::RecordEvent(DiagCategory cat, const char* tag, uint64_t frame, uint64_t u64, uint32_t u32,
                              float f32) {
  const uint64_t idx = write_cursor_.fetch_add(1, std::memory_order_relaxed);
  RingSlot& slot = ring_[idx & (kEventRingSize - 1u)];
  const uint64_t s = slot.seq.load(std::memory_order_relaxed);
  slot.seq.store((s + 1u) | 1u, std::memory_order_release);
  slot.ev.qpc = NowQpc();
  slot.ev.frame = frame;
  slot.ev.u64 = u64;
  slot.ev.tid = GetCurrentThreadId();
  slot.ev.u32 = u32;
  slot.ev.f32 = f32;
  slot.ev.cat = cat;
  if (tag != nullptr) {
    size_t i = 0;
    for (; i + 1 < sizeof(slot.ev.tag) && tag[i] != '\0'; ++i) slot.ev.tag[i] = tag[i];
    slot.ev.tag[i] = '\0';
  } else {
    slot.ev.tag[0] = '\0';
  }
  slot.seq.store((s + 2u) & ~uint64_t{1u}, std::memory_order_release);
}

std::vector<DiagEvent> DiagCapture::SnapshotEvents() const {
  const uint64_t end = write_cursor_.load(std::memory_order_acquire);
  const uint64_t count = (std::min)(end, static_cast<uint64_t>(kEventRingSize));
  const uint64_t start = end - count;
  std::vector<DiagEvent> out;
  out.reserve(static_cast<size_t>(count));
  for (uint64_t i = start; i < end; ++i) {
    const RingSlot& slot = ring_[i & (kEventRingSize - 1u)];
    const uint64_t s0 = slot.seq.load(std::memory_order_acquire);
    if ((s0 & 1u) != 0u) continue;
    const DiagEvent copy = slot.ev;
    const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
    if (s0 == s1 && copy.qpc != 0) out.push_back(copy);
  }
  std::sort(out.begin(), out.end(), [](const DiagEvent& a, const DiagEvent& b) { return a.qpc < b.qpc; });
  return out;
}

bool DiagCapture::WriteTimelineFile(const std::filesystem::path& path, const std::vector<DiagEvent>& events) const {
  std::ofstream out(path);
  if (!out.good()) return false;
  out << "# ERDLSS Multi-Thread Event Timeline (" << events.size() << " events)\n";
  out << "# rel_ms      dt_ms   frame    tid     cat  tag                      u32          u64                 f32\n";
  const double inv_freq_ms = 1000.0 / static_cast<double>(qpc_freq_);
  const int64_t t0 = events.empty() ? qpc_origin_ : events.front().qpc;
  int64_t prev_t = t0;
  char line[256];
  for (const DiagEvent& e : events) {
    const double rel_ms = static_cast<double>(e.qpc - t0) * inv_freq_ms;
    const double dt_ms = static_cast<double>(e.qpc - prev_t) * inv_freq_ms;
    prev_t = e.qpc;
    std::snprintf(line, sizeof(line), "%10.3f  %7.3f  %6llu  %6u  %s  %-23s  %10u  0x%016llx  %.4f\n", rel_ms, dt_ms,
                  static_cast<unsigned long long>(e.frame), e.tid, CategoryName(e.cat), e.tag, e.u32,
                  static_cast<unsigned long long>(e.u64), e.f32);
    out << line;
  }
  return out.good();
}

std::string DiagCapture::DumpTimelineNow(const std::filesystem::path& shots_dir, const char* prefix) {
  std::error_code ec;
  std::filesystem::create_directories(shots_dir, ec);
  const std::string pfx = (prefix != nullptr && prefix[0] != '\0') ? prefix : "timeline";
  const std::string name = pfx + "_" + TimestampString() + ".txt";
  const std::filesystem::path path = shots_dir / name;
  const auto events = SnapshotEvents();
  if (!WriteTimelineFile(path, events)) return "failed to write " + path.string();
  std::lock_guard lock(burst_mutex_);
  last_status_ = "saved shots/" + name + " (" + std::to_string(events.size()) + " events)";
  return last_status_;
}

bool DiagCapture::StartBurst(const std::filesystem::path& shots_dir, uint64_t start_frame, uint32_t frame_count,
                             uint32_t channel_mask, bool full_res) {
  if (burst_active_.load(std::memory_order_acquire)) return false;
  frame_count = std::clamp(frame_count, 1u, 16u);
  if (channel_mask == 0u) channel_mask = kDefaultChannels;
  std::vector<IUnknown*> to_release;
  {
    std::lock_guard lock(burst_mutex_);
    if (burst_flushing_) return false;
    ClearStagedLocked(&to_release);
    frame_metas_.clear();
    burst_dir_ = shots_dir / ("burst_" + TimestampString());
    burst_full_res_ = full_res;
    burst_start_frame_.store(start_frame, std::memory_order_release);
    burst_end_frame_.store(start_frame + frame_count, std::memory_order_release);
    active_mask_.store(channel_mask, std::memory_order_release);
    burst_active_.store(true, std::memory_order_release);
    last_status_ = "capturing " + std::to_string(frame_count) + " frames...";
  }
  for (IUnknown* p : to_release) p->Release();
  return true;
}

bool DiagCapture::CaptureGpuTexture(ID3D12Device* dev, ID3D12GraphicsCommandList* cmd, DiagChannel ch, const char* name,
                                    uint64_t frame, ID3D12Resource* src, D3D12_RESOURCE_STATES src_state,
                                    DiagDecodeMode mode, float exposure, uint32_t active_w, uint32_t active_h) {
  if (!WantChannel(ch, frame) || dev == nullptr || cmd == nullptr || src == nullptr) return false;
  const D3D12_RESOURCE_DESC rd = src->GetDesc();
  if (rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.Width == 0 || rd.Height == 0) return false;
  const DXGI_FORMAT cf = CopyableFormat(rd.Format);
  if (BytesPerPixel(cf) == 0) return false;

  const uint32_t w = active_w > 0 ? (std::min)(active_w, static_cast<uint32_t>(rd.Width)) : static_cast<uint32_t>(rd.Width);
  const uint32_t h = active_h > 0 ? (std::min)(active_h, rd.Height) : rd.Height;

  D3D12_RESOURCE_DESC box_desc = rd;
  box_desc.Width = w;
  box_desc.Height = h;
  box_desc.DepthOrArraySize = 1;
  box_desc.MipLevels = 1;
  box_desc.Format = cf;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
  UINT num_rows = 0;
  UINT64 row_sz = 0, total_bytes = 0;
  dev->GetCopyableFootprints(&box_desc, 0, 1, 0, &fp, &num_rows, &row_sz, &total_bytes);
  if (total_bytes == 0 || fp.Footprint.RowPitch == 0) return false;

  // Allocate at least RowPitch * height so Map({0, row_pitch * height}) and whole-stride reads stay in bounds
  // even when width * bpp is not a multiple of D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (e.g. 2534x1426).
  const UINT64 alloc_bytes = (std::max)(total_bytes, static_cast<UINT64>(fp.Footprint.RowPitch) * h);
  ID3D12Resource* rb = CreateBuffer(dev, alloc_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  if (rb == nullptr) return false;

  bool accepted = false;
  {
    std::lock_guard lock(burst_mutex_);
    if (burst_active_.load(std::memory_order_relaxed)) {
      bool duplicate = false;
      for (const StagedGpu& existing : staged_gpu_) {
        if (existing.frame == frame && existing.ch == ch) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) {
        StagedGpu entry;
        entry.frame = frame;
        entry.ch = ch;
        entry.name = name != nullptr ? name : ChannelName(ch);
        entry.readback = rb;
        entry.format = cf;
        entry.mode = mode;
        entry.width = w;
        entry.height = h;
        entry.row_pitch = fp.Footprint.RowPitch;
        entry.exposure = exposure;
        staged_gpu_.push_back(std::move(entry));
        accepted = true;
      }
    }
  }
  if (!accepted) {
    Release(rb);
    return false;
  }

  if (src_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
    const D3D12_RESOURCE_BARRIER b0 = Transition(src, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->ResourceBarrier(1, &b0);
  }
  D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
  dst_loc.pResource = rb;
  dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dst_loc.PlacedFootprint = fp;
  D3D12_TEXTURE_COPY_LOCATION src_loc = {};
  src_loc.pResource = src;
  src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  src_loc.SubresourceIndex = 0;
  const D3D12_BOX box = {0, 0, 0, w, h, 1};
  cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, &box);
  if (src_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
    const D3D12_RESOURCE_BARRIER b1 = Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, src_state);
    cmd->ResourceBarrier(1, &b1);
  }
  return true;
}

bool DiagCapture::CaptureCpuPixels(DiagChannel ch, const char* name, uint64_t frame, const uint8_t* data,
                                   uint32_t width, uint32_t height, DXGI_FORMAT fmt, DiagDecodeMode mode,
                                   float exposure) {
  if (!WantChannel(ch, frame) || data == nullptr || width == 0 || height == 0) return false;
  const uint32_t bpp = BytesPerPixel(fmt);
  if (bpp == 0) return false;
  std::lock_guard lock(burst_mutex_);
  if (!burst_active_.load(std::memory_order_relaxed)) return false;
  for (const StagedCpu& existing : staged_cpu_) {
    if (existing.frame == frame && existing.ch == ch) return false;
  }
  StagedCpu entry;
  entry.frame = frame;
  entry.ch = ch;
  entry.name = name != nullptr ? name : ChannelName(ch);
  entry.format = CopyableFormat(fmt);
  entry.mode = mode;
  entry.width = width;
  entry.height = height;
  entry.exposure = exposure;
  const size_t bytes = static_cast<size_t>(width) * height * bpp;
  entry.raw.assign(data, data + bytes);
  staged_cpu_.push_back(std::move(entry));
  return true;
}

void DiagCapture::RecordFrameMeta(const DiagFrameMeta& meta) {
  if (!burst_active_.load(std::memory_order_relaxed)) return;
  const uint64_t start = burst_start_frame_.load(std::memory_order_relaxed);
  const uint64_t end = burst_end_frame_.load(std::memory_order_relaxed);
  if (meta.frame < start || meta.frame >= end) return;
  std::lock_guard lock(burst_mutex_);
  frame_metas_.push_back(meta);
}

std::string DiagCapture::TickPresent(uint64_t frame) {
  if (!burst_active_.load(std::memory_order_acquire)) return {};
  const uint64_t start = burst_start_frame_.load(std::memory_order_acquire);
  const uint64_t end = burst_end_frame_.load(std::memory_order_acquire);
  // Wait 3 frames past the last captured frame so all async GPU CopyTextureRegion commands have completed.
  if (frame < end + 3u) return {};

  std::vector<StagedGpu> gpu_items;
  std::vector<StagedCpu> cpu_items;
  std::vector<DiagFrameMeta> metas;
  std::filesystem::path dir;
  bool full_res = false;
  {
    std::lock_guard lock(burst_mutex_);
    if (!burst_active_.load(std::memory_order_relaxed)) return {};
    burst_flushing_ = true;
    burst_active_.store(false, std::memory_order_release);
    active_mask_.store(0u, std::memory_order_release);
    gpu_items.swap(staged_gpu_);
    cpu_items.swap(staged_cpu_);
    metas.swap(frame_metas_);
    dir = burst_dir_;
    full_res = burst_full_res_;
  }

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  const auto events = SnapshotEvents();
  WriteTimelineFile(dir / "timeline.txt", events);

  // Write per-frame summary table.
  {
    std::ofstream sf(dir / "summary.txt");
    if (sf.good()) {
      sf << "# ERDLSS Multi-Frame Burst Summary (frames " << start << ".." << (end > 0 ? end - 1 : 0) << ")\n";
      sf << "# idx  frame  rt  tlas_seq  tlas_f  dlss  exp  cam_xyz  origin_xyz\n";
      char line[384];
      for (const DiagFrameMeta& m : metas) {
        const uint64_t idx = m.frame >= start ? (m.frame - start) : 0;
        std::snprintf(line, sizeof(line),
                      "f%02llu  %6llu  %d   %8llu  %6llu  %6llu  %5.1f  (%7.1f,%6.1f,%7.1f)  (%6.0f,%5.0f,%6.0f)\n",
                      static_cast<unsigned long long>(idx), static_cast<unsigned long long>(m.frame),
                      m.rt_active ? 1 : 0, static_cast<unsigned long long>(m.tlas_seq),
                      static_cast<unsigned long long>(m.tlas_frame), static_cast<unsigned long long>(m.dlss_frames),
                      m.exposure, m.cam[0], m.cam[1], m.cam[2], m.origin_accum[0], m.origin_accum[1], m.origin_accum[2]);
        sf << line;
      }
    }
  }

  // Optional single-frame G-buffer albedo + material distribution summary (f00).
  struct SnapshotBuf {
    std::vector<uint8_t> bytes;
    uint32_t width = 0, height = 0, row_pitch = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
  };
  SnapshotBuf snap_albedo, snap_mat;

  uint32_t saved_images = 0;
  for (StagedGpu& s : gpu_items) {
    if (s.readback != nullptr) {
      void* mapped = nullptr;
      const D3D12_RANGE range = {0, static_cast<SIZE_T>(s.row_pitch) * s.height};
      if (SUCCEEDED(s.readback->Map(0, &range, &mapped)) && mapped != nullptr) {
        const auto* raw_ptr = static_cast<const uint8_t*>(mapped);
        if (s.frame == start && (s.ch == kChanAlbedo || s.ch == kChanMaterial)) {
          SnapshotBuf* dst = (s.ch == kChanAlbedo) ? &snap_albedo : &snap_mat;
          dst->width = s.width;
          dst->height = s.height;
          dst->row_pitch = s.row_pitch;
          dst->format = s.format;
          dst->bytes.assign(raw_ptr, raw_ptr + static_cast<size_t>(s.row_pitch) * s.height);
        }
        uint32_t out_w = 0, out_h = 0;
        const auto rgb = DecodeToRgb24(raw_ptr, s.width, s.height, s.row_pitch, s.format,
                                       s.mode, s.exposure, !full_res, &out_w, &out_h);
        const D3D12_RANGE none = {0, 0};
        s.readback->Unmap(0, &none);
        const uint64_t idx = s.frame >= start ? (s.frame - start) : 0;
        char fname[96];
        std::snprintf(fname, sizeof(fname), "f%02llu_%s.png", static_cast<unsigned long long>(idx), s.name.c_str());
        if (WriteRgbPng(dir / fname, out_w, out_h, rgb.data())) ++saved_images;
      }
      Release(s.readback);
    }
  }

  auto is_rgba8 = [](DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM || fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  };
  if (!snap_albedo.bytes.empty() && is_rgba8(snap_albedo.format)) {
    const bool has_mat = !snap_mat.bytes.empty() && is_rgba8(snap_mat.format) &&
                         snap_mat.width == snap_albedo.width && snap_mat.height == snap_albedo.height;
    auto srgb_to_lin = [](uint8_t b) -> float {
      const float s = static_cast<float>(b) / 255.0f;
      return (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
    };
    std::vector<float> dielec_rho, dielec_rough, metal_base;
    const size_t est = (static_cast<size_t>(snap_albedo.width) / 2u) * (static_cast<size_t>(snap_albedo.height) / 2u);
    dielec_rho.reserve(est);
    dielec_rough.reserve(est);
    uint64_t total_px = 0, metal_px = 0;
    double rho_sum = 0.0;
    for (uint32_t y = 0; y < snap_albedo.height; y += 2u) {
      const uint8_t* arow = snap_albedo.bytes.data() + static_cast<size_t>(y) * snap_albedo.row_pitch;
      const uint8_t* mrow = has_mat ? (snap_mat.bytes.data() + static_cast<size_t>(y) * snap_mat.row_pitch) : nullptr;
      for (uint32_t x = 0; x < snap_albedo.width; x += 2u) {
        ++total_px;
        const float lr = srgb_to_lin(arow[x * 4u + 0u]);
        const float lg = srgb_to_lin(arow[x * 4u + 1u]);
        const float lb = srgb_to_lin(arow[x * 4u + 2u]);
        const float base_y = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
        const float metal = mrow != nullptr ? (static_cast<float>(mrow[x * 4u + 0u]) / 255.0f) : 0.0f;
        const float smooth = mrow != nullptr ? (static_cast<float>(mrow[x * 4u + 1u]) / 255.0f) : 0.0f;
        const float rough = 1.0f - 0.95f * std::sqrt(std::clamp(smooth, 0.0f, 1.0f));
        if (metal >= 0.5f) {
          ++metal_px;
          metal_base.push_back(base_y);
        } else {
          const float rho = base_y * (1.0f - metal);
          dielec_rho.push_back(rho);
          dielec_rough.push_back(rough);
          rho_sum += rho;
        }
      }
    }
    auto pct = [](std::vector<float>& v, double p) -> float {
      if (v.empty()) return 0.0f;
      const size_t idx = (std::min)(static_cast<size_t>(p * static_cast<double>(v.size() - 1)), v.size() - 1);
      return v[idx];
    };
    std::sort(dielec_rho.begin(), dielec_rho.end());
    std::sort(dielec_rough.begin(), dielec_rough.end());
    std::sort(metal_base.begin(), metal_base.end());

    const uint64_t geom_px = (std::max<uint64_t>)(total_px, 1u);
    std::ofstream sf(dir / "summary.txt", std::ios::app);
    if (sf.good()) {
      char buf[512];
      sf << "\n# G-Buffer Albedo & Material Distribution (f00, 2x2 sampled)\n";
      std::snprintf(buf, sizeof(buf),
                    "pixels: sampled=%llu | dielectric=%zu (%.1f%%) metallic=%llu (%.1f%%)\n",
                    static_cast<unsigned long long>(geom_px),
                    dielec_rho.size(), 100.0 * static_cast<double>(dielec_rho.size()) / static_cast<double>(geom_px),
                    static_cast<unsigned long long>(metal_px),
                    100.0 * static_cast<double>(metal_px) / static_cast<double>(geom_px));
      sf << buf;
      const double rho_mean = dielec_rho.empty() ? 0.0 : (rho_sum / static_cast<double>(dielec_rho.size()));
      std::snprintf(buf, sizeof(buf),
                    "dielectric_linear_albedo: mean=%.4f  p05=%.4f  p10=%.4f  p25=%.4f  p50=%.4f  p75=%.4f  p90=%.4f  p95=%.4f\n",
                    rho_mean, pct(dielec_rho, 0.05), pct(dielec_rho, 0.10), pct(dielec_rho, 0.25),
                    pct(dielec_rho, 0.50), pct(dielec_rho, 0.75), pct(dielec_rho, 0.90), pct(dielec_rho, 0.95));
      sf << buf;
      std::snprintf(buf, sizeof(buf),
                    "dielectric_roughness:     p25=%.3f  p50=%.3f  p75=%.3f | metallic_base_p50=%.4f\n",
                    pct(dielec_rough, 0.25), pct(dielec_rough, 0.50), pct(dielec_rough, 0.75), pct(metal_base, 0.50));
      sf << buf;
    }
  }

  for (const StagedCpu& s : cpu_items) {
    const uint32_t bpp = BytesPerPixel(s.format);
    if (bpp > 0 && !s.raw.empty()) {
      uint32_t out_w = 0, out_h = 0;
      const auto rgb = DecodeToRgb24(s.raw.data(), s.width, s.height, s.width * bpp, s.format, s.mode, s.exposure,
                                     !full_res, &out_w, &out_h);
      const uint64_t idx = s.frame >= start ? (s.frame - start) : 0;
      char fname[96];
      std::snprintf(fname, sizeof(fname), "f%02llu_%s.png", static_cast<unsigned long long>(idx), s.name.c_str());
      if (WriteRgbPng(dir / fname, out_w, out_h, rgb.data())) ++saved_images;
    }
  }

  const std::string status = "saved shots/" + dir.filename().string() + "/ (" + std::to_string(end - start) +
                             " frames, " + std::to_string(saved_images) + " PNGs, " + std::to_string(events.size()) +
                             " events)";
  {
    std::lock_guard lock(burst_mutex_);
    burst_flushing_ = false;
    last_status_ = status;
  }
  return status;
}

std::string DiagCapture::Status() const {
  std::lock_guard lock(burst_mutex_);
  return last_status_;
}

}  // namespace erdlss
