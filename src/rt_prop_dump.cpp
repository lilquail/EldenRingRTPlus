// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "rt_prop_dump.hpp"

#include <d3d12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "cmd_state.hpp"
#include "descriptors.hpp"
#include "rt_category_map.hpp"
#include "rt_prop_blas.hpp"

namespace erdlss {

namespace {

using namespace reshade::api;

bool ReadBoundT25(command_list* cmd_list, int64_t elem, uint32_t* out_val, uint32_t* out_heap) {
  if (elem < 0 || out_val == nullptr) return false;
  device* const dev = cmd_list->get_device();
  CmdState* const state = GetCmdState(cmd_list);
  auto* const descriptors = dev->get_private_data<Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->gfx_layout == 0 || state->gfx_table_count == 0) return false;
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  if (!descriptors->Find(dev, state->gfx_layout, state->gfx_tables, state->gfx_table_count, shader_stage::vertex,
                         RegisterKind::kShaderResource, 25, 0, &heap, &slot))
    return false;
  const resource_view view = descriptors->View(heap, slot);
  const resource t25_res = view != 0 ? dev->get_resource_from_view(view) : resource{0};
  if (t25_res == 0) return false;
  const resource_desc rd = dev->get_resource_desc(t25_res);
  if (out_heap != nullptr) *out_heap = static_cast<uint32_t>(rd.heap);
  if (rd.type != resource_type::buffer || (rd.heap != memory_heap::upload && rd.heap != memory_heap::readback))
    return false;
  const resource_view_desc rvd = dev->get_resource_view_desc(view);
  const uint64_t byte_off = rvd.buffer.offset + static_cast<uint64_t>(elem) * 4u;
  if (byte_off + 4u > rd.buffer.size) return false;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(t25_res, byte_off, 4, map_access::read_only, &mapped)) return false;
  std::memcpy(out_val, mapped, 4);
  dev->unmap_buffer_region(t25_res);
  return true;
}

}  // namespace

void RtPropDump::Arm(uint64_t next_frame, const char* status_text) {
  {
    std::lock_guard lock(mutex_);
    samples_.clear();
    tlas_pos_.clear();
    if (status_text != nullptr) status_ = status_text;
  }
  dump_frame_.store(next_frame, std::memory_order_relaxed);
}

std::string RtPropDump::StatusText() const {
  std::lock_guard lock(mutex_);
  return status_;
}

void RtPropDump::CaptureDraw(command_list* cmd_list, const RtPropDumpDrawInput& in, const RtPropBlas& prop_blas,
                             const ReadCbFn& read_cb) {
  if (cmd_list == nullptr || in.main_depth == 0) return;
  CmdState* const state = GetCmdState(cmd_list);
  if (state == nullptr || state->depth_stencil == 0) return;
  device* const dev = cmd_list->get_device();
  if (dev->get_resource_from_view(state->depth_stencil).handle != in.main_depth) return;

  const auto cat = RtCategoryMap::ClassifyMaterial(in.material);
  if (cat != RtDrawCategory::kProp && cat != RtDrawCategory::kTerrain) return;

  DrawSample s{in};
  s.cat = RtCategoryMap::CategoryName(cat);
  s.rt_count = state->rt_count;

  int32_t idx_offset = 0;
  const bool got_b10 = read_cb(cmd_list, shader_stage::vertex, 10, 0, &idx_offset, sizeof(idx_offset), nullptr);
  s.idx_offset = idx_offset;
  uint32_t indirect = in.first_instance;
  if (got_b10) {
    s.has_t25 = ReadBoundT25(cmd_list, static_cast<int64_t>(idx_offset) + static_cast<int64_t>(in.first_instance),
                             &indirect, &s.t25_heap);
  }
  s.indirect_idx = indirect;

  auto mat3x3_det = [](const float m[12]) -> float {
    return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
           m[2] * (m[4] * m[9] - m[5] * m[8]);
  };
  auto classify_mat3x4 = [](const float m[12]) -> int {
    bool all_zero = true;
    for (int i = 0; i < 12; ++i) {
      if (m[i] != 0.0f) all_zero = false;
      if (!std::isfinite(m[i])) return -1;
    }
    if (all_zero) return 0;
    for (int r = 0; r < 3; ++r) {
      const float rsq = m[r * 4] * m[r * 4] + m[r * 4 + 1] * m[r * 4 + 1] + m[r * 4 + 2] * m[r * 4 + 2];
      if (rsq < 0.01f || rsq > 100.0f) return -1;
    }
    return 1;
  };

  float b4[29] = {};
  if (read_cb(cmd_list, shader_stage::vertex, 4, in.first_instance * 208u, b4, sizeof(b4), &s.b4_size)) {
    s.has_b4 = true;
    s.dither_alpha = b4[28];
    s.b4_pos[0] = b4[3];
    s.b4_pos[1] = b4[7];
    s.b4_pos[2] = b4[11];
    s.b4_det = mat3x3_det(b4);
    for (int r = 0; r < 3; ++r)
      s.b4_scale[r] = std::sqrt(b4[r * 4] * b4[r * 4] + b4[r * 4 + 1] * b4[r * 4 + 1] + b4[r * 4 + 2] * b4[r * 4 + 2]);
    if (in.first_instance == 0 && in.instance_count == 1 && s.b4_size >= 416u) {
      float b4_1[20] = {};
      if (read_cb(cmd_list, shader_stage::vertex, 4, 208u, b4_1, sizeof(b4_1), nullptr)) {
        const int cls = classify_mat3x4(b4_1);
        if (cls == 0) {
          s.b4_extra = "Z";
        } else if (cls == 1) {
          int32_t base1 = -1;
          std::memcpy(&base1, &b4_1[16], sizeof(base1));
          char buf[96];
          std::snprintf(buf, sizeof(buf), "V(%.2f,%.2f,%.2f base=%d)", b4_1[3], b4_1[7], b4_1[11], base1);
          s.b4_extra = buf;
        } else {
          s.b4_extra = "G";
        }
      }
    }
  }
  int32_t obj_base = -1;
  float b4_ind_row4[4] = {};
  if (indirect < 300u && read_cb(cmd_list, shader_stage::vertex, 4, indirect * 208u + 64u, b4_ind_row4,
                                 sizeof(b4_ind_row4), nullptr)) {
    std::memcpy(&obj_base, &b4_ind_row4[0], sizeof(obj_base));
  } else if (s.has_b4) {
    std::memcpy(&obj_base, &b4[16], sizeof(obj_base));
  }
  s.obj_base = obj_base;

  float b5[12] = {};
  if (obj_base >= 0 && obj_base < 1365 &&
      read_cb(cmd_list, shader_stage::vertex, 5, static_cast<uint32_t>(obj_base) * 48u, b5, sizeof(b5), &s.b5_size)) {
    s.has_b5 = true;
    s.b5_pos[0] = b5[3];
    s.b5_pos[1] = b5[7];
    s.b5_pos[2] = b5[11];
    s.b5_det = mat3x3_det(b5);
    for (int r = 0; r < 3; ++r)
      s.b5_scale[r] = std::sqrt(b5[r * 4] * b5[r * 4] + b5[r * 4 + 1] * b5[r * 4 + 1] + b5[r * 4 + 2] * b5[r * 4 + 2]);
    if (s.has_b4) {
      float md = 0.0f;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) md = (std::max)(md, std::fabs(b5[r * 4 + c] - b4[r * 4 + c]));
      }
      s.b4_b5_d3x3 = md;
    }
    const uint64_t next_off = static_cast<uint64_t>(obj_base + 1) * 48u;
    if (s.b5_size > next_off) {
      const uint32_t extra_slots = static_cast<uint32_t>((std::min)((s.b5_size - next_off) / 48u, uint64_t{4}));
      float b5_next[4 * 12] = {};
      if (extra_slots > 0 &&
          read_cb(cmd_list, shader_stage::vertex, 5, static_cast<uint32_t>(next_off), b5_next, extra_slots * 48u,
                  nullptr)) {
        for (uint32_t k = 0; k < extra_slots; ++k) {
          if (k > 0) s.b5_extra += ' ';
          const float* m = &b5_next[k * 12];
          const int cls = classify_mat3x4(m);
          char buf[96];
          if (cls == 0) {
            std::snprintf(buf, sizeof(buf), "%u:Z", k + 1);
          } else if (cls == 1) {
            float d3 = 0.0f;
            for (int r = 0; r < 3; ++r) {
              for (int c = 0; c < 3; ++c) d3 = (std::max)(d3, std::fabs(m[r * 4 + c] - b5[r * 4 + c]));
            }
            std::snprintf(buf, sizeof(buf), "%u:V(%.2f,%.2f,%.2f d3=%.2f)", k + 1, m[3], m[7], m[11], d3);
          } else {
            std::snprintf(buf, sizeof(buf), "%u:G", k + 1);
          }
          s.b5_extra += buf;
        }
      }
    }
  }
  s.is_dyn_ib = prop_blas.IsDynamicIb(s.ib_va);

  if (in.cam_ok && (s.has_b5 || s.has_b4)) {
    const float* p = s.has_b5 ? s.b5_pos : s.b4_pos;
    const float dx = p[0] - in.cam[0], dy = p[1] - in.cam[1], dz = p[2] - in.cam[2];
    s.cam_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
  }

  std::lock_guard lock(mutex_);
  if (samples_.size() < 4096) samples_.push_back(std::move(s));
}

void RtPropDump::CaptureTlasInstances(std::span<const D3D12_RAYTRACING_INSTANCE_DESC> instances) {
  std::vector<TlasSample> pos;
  pos.reserve(instances.size());
  for (const auto& inst : instances) {
    pos.push_back({{inst.Transform[0][3], inst.Transform[1][3], inst.Transform[2][3]},
                   inst.AccelerationStructure, inst.InstanceMask});
  }
  std::lock_guard lock(mutex_);
  tlas_pos_ = std::move(pos);
}

void RtPropDump::FlushIfReady(uint64_t frame, const std::filesystem::path& addon_dir, const float cam[3], bool cam_ok,
                              const RtPropBlas& prop_blas, const LogFn& log_info) {
  const uint64_t prop_dump = dump_frame_.load(std::memory_order_relaxed);
  if (prop_dump == 0 || frame <= prop_dump) return;
  dump_frame_.store(0, std::memory_order_relaxed);

  std::vector<DrawSample> samples;
  std::vector<TlasSample> tlas_pos;
  {
    std::lock_guard lock(mutex_);
    samples.swap(samples_);
    tlas_pos.swap(tlas_pos_);
  }
  std::sort(samples.begin(), samples.end(),
            [](const DrawSample& a, const DrawSample& b) { return a.cam_dist < b.cam_dist; });

  const std::filesystem::path dir = addon_dir / L"shots";
  std::error_code dir_ec;
  std::filesystem::create_directories(dir, dir_ec);
  std::ofstream out(dir / L"rtprop.txt");
  char hdr[192];
  std::snprintf(hdr, sizeof(hdr),
                "rtprop frame %llu: %zu depth-writing Prop/Terr draws, %zu ER TLAS instances, cam=(%.2f, %.2f, %.2f)",
                static_cast<unsigned long long>(prop_dump), samples.size(), tlas_pos.size(), cam[0], cam[1], cam[2]);
  out << hdr << "\n";
  out << "  " << prop_blas.Status() << "\n";
  if (log_info) log_info(hdr);

  size_t near_count = 0, logged = 0;
  for (const DrawSample& s : samples) {
    float tlas_dist = 999.0f;
    uint32_t tlas_mask = 0;
    uint32_t tlas_matches = 0;
    uint64_t tlas_blas = 0;
    if (s.has_b5 || s.has_b4) {
      const float* p = s.has_b5 ? s.b5_pos : s.b4_pos;
      for (const auto& tp : tlas_pos) {
        const float dx = p[0] - tp.pos[0], dy = p[1] - tp.pos[1], dz = p[2] - tp.pos[2];
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 0.25f) ++tlas_matches;
        if (d < tlas_dist) {
          tlas_dist = d;
          tlas_mask = tp.mask;
          tlas_blas = tp.blas_va;
        }
      }
    }
    char tlas_extra[48] = "";
    if (tlas_dist < 0.25f) {
      std::snprintf(tlas_extra, sizeof(tlas_extra), "(m=%x n=%u)", tlas_mask, tlas_matches);
    }
    char line[832];
    std::snprintf(
        line, sizeof(line),
        "d=%.1fm tlas=%.2fm%s [%s rt=%u inst=%u idx=%u/%u voff=%d el=%d/%d(t%d f%d df%d da=%.2f)] %s | POS(slot=%u "
        "fmt=%u off=%u str=%u heap=%u vb=%llx/%llu) IB(sz=%u %llx/%llu dynIB=%d) | b4=%d[sz=%llu](%.2f,%.2f,%.2f "
        "s=%.2f) b5=%d[sz=%llu base=%d b10=%d ind=%u t25=%d/h=%u](%.2f,%.2f,%.2f s=%.2f) | d3x3=%.2f det=(%.2f,%.2f) "
        "b5x=[%s] b4_1=%s",
        s.cam_dist, tlas_dist, tlas_extra, s.cat, s.rt_count, s.instance_count, s.first_index, s.index_count,
        s.vertex_offset, s.el_base ? 1 : 0, s.el_terr ? 1 : 0, s.reads_time ? 1 : 0, s.reads_forces ? 1 : 0,
        s.has_dither_fade ? 1 : 0, std::isfinite(s.dither_alpha) ? s.dither_alpha : -1.0f, s.material.c_str(),
        s.pos_slot, s.pos_format, s.pos_offset, s.vb_stride, s.vb_heap, static_cast<unsigned long long>(s.vb_va),
        static_cast<unsigned long long>(s.vb_avail), s.ib_size, static_cast<unsigned long long>(s.ib_va),
        static_cast<unsigned long long>(s.ib_avail), s.is_dyn_ib ? 1 : 0, s.has_b4 ? 1 : 0,
        static_cast<unsigned long long>(s.b4_size), s.b4_pos[0], s.b4_pos[1], s.b4_pos[2], s.b4_scale[0],
        s.has_b5 ? 1 : 0, static_cast<unsigned long long>(s.b5_size), s.obj_base, s.idx_offset, s.indirect_idx,
        s.has_t25 ? 1 : 0, s.t25_heap, s.b5_pos[0], s.b5_pos[1], s.b5_pos[2], s.b5_scale[0], s.b4_b5_d3x3, s.b4_det,
        s.b5_det, s.b5_extra.c_str(), s.b4_extra.empty() ? "-" : s.b4_extra.c_str());
    (void)tlas_blas;
    out << line << "\n";
    if (s.cam_dist <= 25.0f) ++near_count;
    if (logged < 35 && log_info) {
      log_info(std::string("  rtprop: ") + line);
      ++logged;
    }
  }
  const auto active_props = prop_blas.DumpDebugPlacements(cam, cam_ok, 100, 50);
  if (!active_props.empty()) {
    out << "=== Active RtPropBlas confirmed placements (nearest " << active_props.size() << ") ===\n";
    for (const std::string& row : active_props) out << "  " << row << "\n";
  }
  if (!tlas_pos.empty() && cam_ok) {
    std::sort(tlas_pos.begin(), tlas_pos.end(), [&](const TlasSample& a, const TlasSample& b) {
      const float da = (a.pos[0] - cam[0]) * (a.pos[0] - cam[0]) + (a.pos[1] - cam[1]) * (a.pos[1] - cam[1]) +
                       (a.pos[2] - cam[2]) * (a.pos[2] - cam[2]);
      const float db = (b.pos[0] - cam[0]) * (b.pos[0] - cam[0]) + (b.pos[1] - cam[1]) * (b.pos[1] - cam[1]) +
                       (b.pos[2] - cam[2]) * (b.pos[2] - cam[2]);
      return da < db;
    });
    const size_t tn = (std::min)(tlas_pos.size(), size_t{25});
    out << "=== Nearest ER TLAS instances (" << tn << " of " << tlas_pos.size() << ") ===\n";
    for (size_t i = 0; i < tn; ++i) {
      const auto& tp = tlas_pos[i];
      const float dx = tp.pos[0] - cam[0], dy = tp.pos[1] - cam[1], dz = tp.pos[2] - cam[2];
      char tline[160];
      std::snprintf(tline, sizeof(tline), "  d=%.1fm pos=(%.2f,%.2f,%.2f) mask=%x blas=%llx",
                    std::sqrt(dx * dx + dy * dy + dz * dz), tp.pos[0], tp.pos[1], tp.pos[2], tp.mask,
                    static_cast<unsigned long long>(tp.blas_va));
      out << tline << "\n";
    }
  }
  char status[160];
  std::snprintf(status, sizeof(status), "Dumped %zu draws (%zu <=25m) -> shots/rtprop.txt & ReShade.log",
                samples.size(), near_count);
  std::lock_guard lock(mutex_);
  status_ = status;
}

}  // namespace erdlss
