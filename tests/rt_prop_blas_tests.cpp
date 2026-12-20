// GPU regression checks for RtPropBlas (filtering, floating-origin snaps, off-screen retention, 3-tier dynamic spatial
// clustering, BlasArena streaming, Plan B -> Plan A overflow, and 6000 m horizon deduplication).
// SPDX-License-Identifier: MIT
#include "rt_test_fixture.hpp"

#include "rt_category_map.hpp"
#include "rt_prop_blas.hpp"
#include "rt_tlas_add.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace erdlss_test {

using Microsoft::WRL::ComPtr;

namespace {

ComPtr<ID3D12Resource> CreatePackedPropBuffer(ID3D12Device5* dev5) {
  D3D12_HEAP_PROPERTIES p_up = {};
  p_up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC p_bd = {};
  p_bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  p_bd.Width = 4096;
  p_bd.Height = 1;
  p_bd.DepthOrArraySize = 1;
  p_bd.MipLevels = 1;
  p_bd.SampleDesc.Count = 1;
  p_bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ComPtr<ID3D12Resource> prop_buf;
  Check(SUCCEEDED(dev5->CreateCommittedResource(&p_up, D3D12_HEAP_FLAG_NONE, &p_bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                nullptr, IID_PPV_ARGS(&prop_buf))),
        "create packed prop IB+VB test buffer (prop suite)");
  void* mp = nullptr;
  Check(SUCCEEDED(prop_buf->Map(0, nullptr, &mp)), "map packed prop buffer (prop suite)");
  std::memset(mp, 0, 4096);
  auto* bytes = static_cast<uint8_t*>(mp);
  const uint16_t idx[3] = {0, 1, 2};
  std::memcpy(bytes, idx, sizeof(idx));
  const float verts[3][3] = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
  for (int v = 0; v < 3; ++v) std::memcpy(bytes + 256 + v * 28, verts[v], 12);
  prop_buf->Unmap(0, nullptr);
  return prop_buf;
}

erdlss::PropDrawRecord MakePropRec(uint64_t buf_va, float tx, float ty, float tz) {
  erdlss::PropDrawRecord r;
  r.key.vb_va = buf_va + 256;
  r.key.ib_va = buf_va;
  r.key.first_index = 0;
  r.key.index_count = 3;
  r.key.vertex_offset = 0;
  r.key.vb_stride = 28;
  r.key.ib_size = 2;
  r.key.pos_offset = 0;
  r.vb_avail = 1024 - 256;
  r.ib_avail = 1024;
  r.transform[0][0] = 1.0f;
  r.transform[1][1] = 1.0f;
  r.transform[2][2] = 1.0f;
  r.transform[0][3] = tx;
  r.transform[1][3] = ty;
  r.transform[2][3] = tz;
  return r;
}

void CheckMaterialAndMultiBoneFilters() {
  // DLC grass has a static G-buffer VS. AEG050_003 even shares the asset with rigid rock meshes.
  for (const char* name : {"M[directional_grass]_Gbuf", "M[directional_grass]_Gbuf@[cl]",
                           "M[directional_grass][Far_ColorAdjust]]_Gbuf",
                           "M[directional_grass][Far_ColorAdjust]]_Gbuf@[cl]"}) {
    Check(erdlss::RtCategoryMap::ClassifyMaterial(name) == erdlss::RtDrawCategory::kGrass &&
              !erdlss::RtPropBlas::IsEligibleMaterial(name, false) &&
              !erdlss::RtPropBlas::IsEligibleMaterial(name, true),
          "DLC directional grass stays out of static BLAS capture at both LODs, even with terrain enabled");
  }
  Check(erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN][Mb2]_Gbuf@[cl]") &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb2][Ov_AN]_Gbuf@[cl]") &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Ov_N]_Gbuf@[cl]") &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Ov_N][Snow]_Gbuf@[cl]") &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb2][Ov_N][Snow_VtxMask]_Gbuf@[cl]") &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][cheap_A]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V]_Grass2_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("SpeedTree_50f1f_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("C[DetailBlend]_Gbuf_Skin") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[Clouds5]_Fwd@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[Birds]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][cheap_A]_Edge_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4_Ch2][3Mask][Ov_AN]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4][3Mask][Far_AN]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4][3Mask][Snow]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN][Mb2][Ov_N_AlbedoMask_MetallicMask]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Ov_N]_Edge_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V]_Alpha_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[WorldTree_Trunk2]_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[WorldTree_Twig]_Emissive_Glow_Gbuf@[cl]") &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN][XZ_BillBoard]_Edge_Gbuf@[cl]"),
        "RtPropBlas::IsEligibleMaterial selects static props & opaque Snow/cheap LODs and excludes foliage/erdtree/birds/cutouts/alpha/terrain/sky");
  Check(erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4_Ch2][3Mask][Ov_AN]_Gbuf@[cl]", true) &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4][3Mask][Far_AN]_Gbuf@[cl]", true) &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4][3Mask][Far_AN][cheap_A]_Gbuf@[cl]", true) &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][Mb4][3Mask][Snow]_Gbuf@[cl]", true) &&
            erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN][Mb2][Ov_N_AlbedoMask_MetallicMask]_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[Birds]_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V][cheap_A]_Edge_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN_V]_Alpha_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[WorldTree_Trunk2]_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[AMSN][XZ_BillBoard]_Edge_Gbuf@[cl]", true) &&
            !erdlss::RtPropBlas::IsEligibleMaterial("M[Water]_Gbuf@[cl]", true),
        "RtPropBlas::IsEligibleMaterial(include_terrain=true) admits blended cliffs/towers/snow while excluding erdtree/birds/billboards/cutouts/alpha");

  const int32_t single_1[1] = {0};
  const int32_t single_2[2] = {0, 1};
  const int32_t single_5[5] = {0, 1, 2, 3, 4};
  const int32_t multi_2[2] = {0, 2};
  const int32_t multi_3[3] = {0, 8, 16};
  Check(erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(1, 512, 256, single_1, 1) &&
            erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(2, 512, 256, single_2, 2) &&
            erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(5, 2048, 512, single_5, 5) &&
            erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(16, 4096, 768, nullptr, 0),
        "IsSingleBoneObjMatrixLayout accepts ER's single-bone b5 buckets");
  Check(!erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(1, 512, 512, single_1, 1) &&
            !erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(2, 512, 256, multi_2, 2) &&
            !erdlss::RtPropBlas::IsSingleBoneObjMatrixLayout(3, 1024, 768, multi_3, 3),
        "IsSingleBoneObjMatrixLayout rejects multi-bone breakable/articulated props");

  auto make_rigid = [](float tx, float ty, float tz, float yaw_rad = 0.0f) {
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    return std::array<float, 12>{c, 0.0f, s, tx, 0.0f, 1.0f, 0.0f, ty, -s, 0.0f, c, tz};
  };
  float vm_door[5 * 12] = {};
  const auto vm_b0 = make_rigid(-1.10f, 1.54f, -8.14f, 0.0f);
  const auto vm_b1 = make_rigid(-3.14f, 1.54f, -9.57f, 1.57f);
  const auto vm_b2 = make_rigid(-2.11f, -1.27f, -8.87f, 0.78f);
  std::memcpy(vm_door + 0, vm_b0.data(), 48);
  std::memcpy(vm_door + 12, vm_b1.data(), 48);
  std::memcpy(vm_door + 24, vm_b2.data(), 48);
  Check(erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(vm_door, 5, nullptr, -1),
        "HasMultiBoneSingleInstanceLayout rejects Volcano Manor 3-bone double door inside b5[sz=256]");

  float hinge_door[5 * 12] = {};
  const auto hd_b1 = make_rigid(-1.10f, 1.54f, -8.14f, 1.57f);
  std::memcpy(hinge_door + 0, vm_b0.data(), 48);
  std::memcpy(hinge_door + 12, hd_b1.data(), 48);
  Check(erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(hinge_door, 5, nullptr, -1),
        "HasMultiBoneSingleInstanceLayout rejects 2-bone hinged prop rotated at same pivot");

  float helper_bone[5 * 12] = {};
  std::memcpy(helper_bone + 0, vm_b0.data(), 48);
  std::memcpy(helper_bone + 12, vm_b0.data(), 48);
  std::memcpy(helper_bone + 24, vm_b2.data(), 48);
  Check(erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(helper_bone, 5, nullptr, -1),
        "HasMultiBoneSingleInstanceLayout advances past identical helper bone to catch offset bone 2");

  Check(!erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(hinge_door, 5, hd_b1.data(), 1),
        "HasMultiBoneSingleInstanceLayout accepts 2-instance single-bone CB when b4[1] matches b5[1]");

  float single_zero[5 * 12] = {};
  std::memcpy(single_zero + 0, vm_b0.data(), 48);
  float single_stale_far[5 * 12] = {};
  const auto far_stale = make_rigid(-1.10f, 1.54f, -26.25f, 1.2f);
  std::memcpy(single_stale_far + 0, vm_b0.data(), 48);
  std::memcpy(single_stale_far + 12, far_stale.data(), 48);
  float single_non_ortho[5 * 12] = {};
  const std::array<float, 12> shear = {1.0f, 0.9f, 0.0f, -1.10f, 0.9f, 1.0f, 0.0f, 1.54f, 0.0f, 0.0f, 1.0f, -8.14f};
  std::memcpy(single_non_ortho + 0, vm_b0.data(), 48);
  std::memcpy(single_non_ortho + 12, shear.data(), 48);
  float single_dup[5 * 12] = {};
  std::memcpy(single_dup + 0, vm_b0.data(), 48);
  std::memcpy(single_dup + 12, vm_b0.data(), 48);
  std::memcpy(single_dup + 24, vm_b0.data(), 48);
  Check(!erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(single_zero, 5, nullptr, -1) &&
            !erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(single_stale_far, 5, nullptr, -1) &&
            !erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(single_non_ortho, 5, nullptr, -1) &&
            !erdlss::RtPropBlas::HasMultiBoneSingleInstanceLayout(single_dup, 5, nullptr, -1),
        "HasMultiBoneSingleInstanceLayout accepts genuine 1-bone props with zero, stale far, non-ortho, or identical b5 slots");
}

void CheckRetentionOriginSnapsAndDynamicEviction(RtTestFixture& fx, ID3D12Resource* prop_buf,
                                                 const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& er_insts,
                                                 const float cam[3]) {
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  const uint64_t buf_va = prop_buf->GetGPUVirtualAddress();
  auto make_prop_rec = [&](float tx, float ty, float tz) { return MakePropRec(buf_va, tx, ty, tz); };

  erdlss::RtTlasAdd tlas_add;
  erdlss::RtPropBlas prop_blas;
  prop_blas.SetMaxDistance(50.0f);

  // Confirm initial prop at (0, 0, 2) across 2 frames.
  erdlss::PreparedTlasBuild warm;
  prop_blas.RecordDraw(111, make_prop_rec(0.0f, 0.0f, 2.0f));
  tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 111, cam, true, &warm, &prop_blas);
  prop_blas.RecordDraw(112, make_prop_rec(0.0f, 0.0f, 2.0f));
  tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 112, cam, true, &warm, &prop_blas);

  // Off-screen retention: tilt camera down (~30 deg, past ER's ~21.5 deg vertical half-FOV -> dot ~0.866 < 0.95)
  // and stop recording draws for 50 frames -> prop MUST stay retained so its shadow does not pop out!
  const float fwd_tilted[3] = {0.0f, -0.5f, 0.8660254f};
  prop_blas.UpdateCameraForward(fwd_tilted);
  erdlss::PreparedTlasBuild prop_prep_off;
  for (uint64_t frame = 113; frame < 162; ++frame) {
    tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, frame, cam, true, &prop_prep_off,
                                  &prop_blas);
  }
  Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 162, cam, true, &prop_prep_off,
                                      &prop_blas) &&
            prop_prep_off.has_tlas_change && prop_prep_off.total_count == kNumObjects + 1u &&
            prop_blas.last_offscreen_count.load() == 1u,
        "RtPropBlas retains off-screen prop past top/bottom screen edge so its shadow does not pop out");

  // In-front expiration: look dead-center TOWARD (+Z, dot = 1.0 > 0.95) without drawing -> expires cleanly.
  const float fwd_toward[3] = {0.0f, 0.0f, 1.0f};
  prop_blas.UpdateCameraForward(fwd_toward);
  erdlss::PreparedTlasBuild prop_prep_exp;
  Check(!tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 163, cam, true, &prop_prep_exp,
                                       &prop_blas) &&
            prop_blas.last_injected_count.load() == 0u,
        "RtPropBlas expires unseen prop dead-center in view cone to prevent ghost shadows");

  // Same-origin LOD handoff + index cap checks.
  auto lod1_rec = make_prop_rec(0.0f, 0.0f, 2.0f);
  lod1_rec.key.vb_va = buf_va + 312;
  lod1_rec.vb_avail = 1024 - 312;
  prop_blas.RecordDraw(163, make_prop_rec(0.0f, 0.0f, 2.0f));
  prop_blas.RecordDraw(164, make_prop_rec(0.0f, 0.0f, 2.0f));
  auto giant_rec = make_prop_rec(0.0f, 0.0f, 2.0f);
  giant_rec.key.index_count = 600003;
  prop_blas.RecordDraw(163, giant_rec);
  prop_blas.RecordDraw(164, giant_rec);
  auto castle_rec = make_prop_rec(0.0f, 0.0f, 5.0f);
  castle_rec.key.index_count = 93000;
  prop_blas.RecordDraw(163, castle_rec);
  prop_blas.RecordDraw(164, castle_rec);
  prop_blas.UpdateCameraForward(fwd_tilted);
  erdlss::PreparedTlasBuild prop_prep_lod0;
  Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 164, cam, true, &prop_prep_lod0,
                                      &prop_blas) &&
            prop_prep_lod0.total_count == kNumObjects + 1u,
        "RtPropBlas rejects >600k-index landscape meshes while keeping normal prop");
  {
    bool saw_castle = false;
    bool saw_giant = false;
    for (const std::string& row : prop_blas.DumpDebugPlacements(cam, true, 16)) {
      if (row.find("idx=0/93000 ") != std::string::npos) saw_castle = true;
      if (row.find("idx=0/600003 ") != std::string::npos) saw_giant = true;
    }
    Check(saw_castle && !saw_giant, "RtPropBlas accepts 93k-index castle submeshes and drops >600k-index chunks");
  }
  prop_blas.RecordDraw(167, lod1_rec);
  prop_blas.RecordDraw(168, lod1_rec);
  erdlss::PreparedTlasBuild prop_prep_lod1;
  Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 168, cam, true, &prop_prep_lod1,
                                      &prop_blas) &&
            prop_prep_lod1.total_count == kNumObjects + 1u,
        "RtPropBlas expires stale same-origin LOD immediately when active LOD replaces it");

  // Far tiny clutter (> kOffscreenRetainDist = 60 m, < 36 indices) expires quickly after 3 unseen frames.
  prop_blas.SetMaxDistance(150.0f);
  prop_blas.RecordDraw(169, make_prop_rec(0.0f, 0.0f, 90.0f));
  prop_blas.RecordDraw(170, make_prop_rec(0.0f, 0.0f, 90.0f));
  erdlss::PreparedTlasBuild prop_prep_far0;
  Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 170, cam, true, &prop_prep_far0,
                                      &prop_blas) &&
            prop_blas.last_injected_count.load() >= 1u,
        "RtPropBlas injects visible far prop within 150 m range");
  erdlss::PreparedTlasBuild prop_prep_far_exp;
  tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 174, cam, true, &prop_prep_far_exp,
                                &prop_blas);
  Check(prop_blas.last_injected_count.load() <= 1u,
        "RtPropBlas expires unseen >60 m tiny clutter (<36 indices) after 3 frames");

  // Teleport / world-origin shift guard clears retained placements immediately.
  const float cam_tele[3] = {0.0f, 0.0f, 200.0f};
  erdlss::PreparedTlasBuild prop_prep_tele;
  Check(!tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 175, cam_tele, true,
                                       &prop_prep_tele, &prop_blas) &&
            prop_blas.last_injected_count.load() == 0u,
        "RtPropBlas clears world placements immediately on >64 m teleport / origin shift");

  const auto travel_prop = make_prop_rec(0.0f, 0.0f, 160.0f);
  const float cam_after_jump[3] = {0.0f, 0.0f, 120.0f};
  auto travel_count = [&](uint64_t frame, const float* position) {
    tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, frame, position, true, &prop_prep_tele,
                                  &prop_blas);
    return prop_blas.last_injected_count.load();
  };
  prop_blas.RecordDraw(176, travel_prop);
  prop_blas.RecordDraw(177, travel_prop);
  Check(travel_count(177, cam_tele) == 1, "pre-travel prop is confirmed within range");
  Check(travel_count(178, cam_after_jump) == 0, "teleport cannot reimport the previous scene's two draw buckets");
  prop_blas.RecordDraw(177, travel_prop);
  prop_blas.RecordDraw(178, travel_prop);
  Check(travel_count(178, cam_after_jump) == 0, "late draw callbacks cannot restore a discarded placement");
  prop_blas.RecordDraw(179, travel_prop);
  Check(travel_count(179, cam_after_jump) == 0, "one new draw after travel cannot use old confirmation");
  prop_blas.RecordDraw(180, travel_prop);
  Check(travel_count(180, cam_after_jump) == 1, "two fresh observations restore a genuine prop after travel");
  prop_blas.UpdateCameraForward(fwd_tilted);
  Check(travel_count(240, cam_after_jump) == 0, "resuming TLAS builds after loading drops old local placements");

  // Floating world-origin snap (+16, 0, +32).
  {
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> er_snap(4);
    for (uint32_t i = 0; i < 4; ++i) {
      er_snap[i] = er_insts[0];
      er_snap[i].AccelerationStructure = 0x100000000ull + static_cast<uint64_t>(i) * 0x10000ull;
      er_snap[i].Transform[0][3] = 10.0f + static_cast<float>(i) * 5.0f;
      er_snap[i].Transform[1][3] = 0.0f;
      er_snap[i].Transform[2][3] = 10.0f;
    }
    prop_blas.SetMaxDistance(100.0f);
    prop_blas.UpdateCameraForward(fwd_tilted);
    const auto missing_p = make_prop_rec(0.0f, 0.0f, 2.0f);
    const auto covered_p =
        make_prop_rec(er_snap[0].Transform[0][3], er_snap[0].Transform[1][3], er_snap[0].Transform[2][3]);
    erdlss::PreparedTlasBuild snap_prep;
    tlas_add.PrepareFromInstances(fx.dev5.Get(), er_snap.data(), 4, 241, cam, true, &snap_prep, &prop_blas);
    prop_blas.RecordDraw(242, missing_p);
    prop_blas.RecordDraw(242, covered_p);
    tlas_add.PrepareFromInstances(fx.dev5.Get(), er_snap.data(), 4, 242, cam, true, &snap_prep, &prop_blas);
    prop_blas.RecordDraw(243, missing_p);
    prop_blas.RecordDraw(243, covered_p);
    Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_snap.data(), 4, 243, cam, true, &snap_prep, &prop_blas) &&
              prop_blas.last_injected_count.load() == 1u,
          "pre-snap frame confirms missing prop and excludes ER-covered structure");

    for (uint32_t i = 0; i < 4; ++i) {
      er_snap[i].Transform[0][3] += 16.0f;
      er_snap[i].Transform[2][3] += 32.0f;
    }
    erdlss::PreTlasPropOps snap_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> snap_out;
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_snap.data(), 4, 244, cam, true, &snap_ops, &snap_out);
    Check(prop_blas.origin_snaps.load() == 1u && snap_out.size() == 1u &&
              std::fabs(snap_out[0].Transform[0][3] - 16.0f) < 0.01f &&
              std::fabs(snap_out[0].Transform[2][3] - 34.0f) < 0.01f,
          "ER (+16,0,+32) floating-origin snap shifts off-screen props in lockstep with zero ghost copies");

    const float cam_snapped[3] = {cam[0] + 16.0f, cam[1], cam[2] + 32.0f};
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_snap.data(), 4, 245, cam_snapped, true, &snap_ops, &snap_out);
    Check(snap_out.size() == 1u && std::fabs(snap_out[0].Transform[0][3] - 16.0f) < 0.01f &&
              std::fabs(snap_out[0].Transform[2][3] - 34.0f) < 0.01f,
          "1-frame delayed camera catch-up after origin snap keeps off-screen prop seamlessly retained");

    const float cam_unexplained[3] = {cam_snapped[0] + 20.0f, cam_snapped[1], cam_snapped[2]};
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_snap.data(), 4, 246, cam_unexplained, true, &snap_ops, &snap_out);
    Check(snap_out.empty(), "unexplained >12 m camera jump without ER BLAS shift clears placements immediately");
  }

  prop_blas.OnBufferDestroyed(buf_va, buf_va + 1024);
  Check(prop_blas.cached_blas_count.load() == 0 && prop_blas.evictions.load() >= 1,
        "RtPropBlas::OnBufferDestroyed evicts cached BLAS when ER frees a FLVER buffer");

  // Tight VB with pos_offset > 0.
  {
    auto off_rec = make_prop_rec(0.0f, 0.0f, 2.0f);
    off_rec.key.pos_offset = 4;
    off_rec.vb_avail = 3 * 28;
    off_rec.material.color = 17;
    auto tinted = off_rec;
    tinted.transform[0][3] = 4;
    tinted.material.tint_rg = 0x3c003800;
    std::vector<erdlss::RtMaterialBinding> materials;
    erdlss::PreTlasPropOps off_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> off_out;
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 247, cam, true, &off_ops, &off_out);
    prop_blas.RecordDraw(248, off_rec);
    prop_blas.RecordDraw(248, tinted);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 248, cam, true, &off_ops, &off_out);
    std::vector<erdlss::PropDrawRecord> batch = {off_rec, {}, tinted};
    prop_blas.RecordDrawsMove(249, batch, true);
    Check(batch.empty(), "Batched prop capture consumes the worker's records");
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 249, cam, true,
                            &off_ops, &off_out, &materials);
    Check(off_out.size() == 2 && materials.size() == 2 &&
              off_out[0].AccelerationStructure == off_out[1].AccelerationStructure,
          "Differently tinted instances share the same BLAS");
    for (size_t i = 0; i < off_out.size(); ++i)
      Check(materials[i] == (off_out[i].Transform[0][3] == 4 ? tinted.material : off_rec.material),
            "Emitted instance order preserves each placement's material");
    Check(off_ops.builds.size() == 1u && off_ops.geoms.at(0).Triangles.VertexCount == 3u,
          "RtPropBlas::BuildGeomDesc preserves last vertex when pos_offset > 0");
  }

  // Native dynamic-BLAS FLVER IB tracking & moving 1-bone prop ghost eviction.
  {
    erdlss::PreTlasPropOps dyn_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> dyn_out;
    prop_blas.RegisterDynamicIbRange(buf_va, buf_va + 1024);
    Check(prop_blas.IsDynamicIb(buf_va) && prop_blas.IsDynamicIb(buf_va + 256) && !prop_blas.IsDynamicIb(buf_va + 1024),
          "RegisterDynamicIbRange matches FLVER buffer base and sub-offsets");
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 250, cam, true, &dyn_ops, &dyn_out);
    Check(dyn_out.empty(), "RegisterDynamicIbRange immediately evicts already-confirmed placements from that IB");
    prop_blas.RecordDraw(251, make_prop_rec(0.0f, 0.0f, 2.0f));
    prop_blas.RecordDraw(252, make_prop_rec(0.0f, 0.0f, 2.0f));
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 252, cam, true, &dyn_ops, &dyn_out);
    Check(dyn_out.empty(), "RecordDraw drops draws referencing a native dynamic-BLAS FLVER IB");
    prop_blas.OnBufferDestroyed(buf_va, buf_va + 1024);
    Check(!prop_blas.IsDynamicIb(buf_va) && prop_blas.dynamic_ib_count.load() == 0u,
          "OnBufferDestroyed clears freed dynamic IB VA ranges so reused VAs are not blocked");

    // Adjacent dynamic resources may occupy one merged interval. Destroy the middle resource first.
    prop_blas.RegisterDynamicIbRange(buf_va, buf_va + 1024);
    prop_blas.RegisterDynamicIbRange(buf_va + 1024, buf_va + 2048);
    prop_blas.RegisterDynamicIbRange(buf_va + 2048, buf_va + 3072);
    prop_blas.OnBufferDestroyed(buf_va + 1024, buf_va + 2048);
    Check(prop_blas.IsDynamicIb(buf_va + 1023) && !prop_blas.IsDynamicIb(buf_va + 1024) &&
              !prop_blas.IsDynamicIb(buf_va + 2047) && prop_blas.IsDynamicIb(buf_va + 2048),
          "Freeing an adjacent dynamic IB preserves both neighbors");
    prop_blas.OnBufferDestroyed(buf_va, buf_va + 3072);

    prop_blas.UpdateCameraForward(fwd_tilted);
    const auto moving_a = make_prop_rec(0.0f, 0.0f, -0.5f);
    const auto static_b = make_prop_rec(5.5f, 0.0f, -0.5f);
    prop_blas.RecordDraw(253, moving_a);
    prop_blas.RecordDraw(253, static_b);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 253, cam, true, &dyn_ops, &dyn_out);
    prop_blas.RecordDraw(254, moving_a);
    prop_blas.RecordDraw(254, static_b);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 254, cam, true, &dyn_ops, &dyn_out);
    Check(dyn_out.size() == 2u, "both close moving prop and 5.5 m static twin confirm before motion");
    const auto moving_a2 = make_prop_rec(0.0f, 0.5f, -0.5f);
    prop_blas.RecordDraw(255, moving_a2);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 255, cam, true, &dyn_ops, &dyn_out);
    Check(dyn_out.size() == 1u && std::fabs(dyn_out[0].Transform[0][3] - 5.5f) < 0.01f,
          "moving 1-bone prop evicts its old pose immediately without evicting a static twin 5.5 m away");
    const float fwd_z[3] = {0.0f, 0.0f, 1.0f};
    prop_blas.RecordDraw(256, moving_a);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 256, cam, true, &dyn_ops, &dyn_out);
    prop_blas.RecordDraw(257, moving_a);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 257, cam, true, &dyn_ops, &dyn_out);
    prop_blas.UpdateCameraForward(fwd_z);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_insts.data(), kNumObjects, 274, cam, true, &dyn_ops, &dyn_out);
    Check(dyn_out.size() == 1u && std::fabs(dyn_out[0].Transform[0][3] - 5.5f) < 0.01f,
          "smashed close prop (1.5 m) dead-center in view expires quickly while off-screen twin stays retained");
  }

  // Rotation-aware same-origin dedup.
  {
    prop_blas.Shutdown();
    prop_blas.SetMaxDistance(100.0f);
    D3D12_RAYTRACING_INSTANCE_DESC er_anchor = er_insts[0];
    const auto crown_0 = make_prop_rec(0.0f, 0.0f, 0.0f);
    auto crown_90 = make_prop_rec(0.0f, 0.0f, 0.0f);
    crown_90.transform[0][0] = 0.0f;
    crown_90.transform[0][2] = 1.0f;
    crown_90.transform[2][0] = -1.0f;
    crown_90.transform[2][2] = 0.0f;

    erdlss::PreTlasPropOps mod_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> mod_out;
    for (uint64_t f : {uint64_t{290}, uint64_t{291}}) {
      prop_blas.RecordDraw(f, crown_0);
      prop_blas.RecordDraw(f, crown_90);
      prop_blas.PrepareForTlas(fx.dev5.Get(), &er_anchor, 1, f, cam, true, &mod_ops, &mod_out);
    }
    Check(mod_out.size() == 1u && std::fabs(mod_out[0].Transform[0][2] - 1.0f) < 0.01f,
          "RtPropBlas deduplicates matching origin+rotation while preserving 90-deg rotated twin at same origin");
  }

  // Distant off-screen shadow caster retention, sibling preservation, 120-frame HLOD expiry, and on-screen priority.
  {
    prop_blas.Shutdown();
    prop_blas.SetMaxDistance(1000.0f);
    const float fwd_away[3] = {0.0f, 0.0f, -1.0f};
    const float fwd_towards[3] = {0.0f, 0.0f, 1.0f};
    prop_blas.UpdateCameraForward(fwd_away);

    auto far_clutter = make_prop_rec(0.0f, 0.0f, 90.0f);
    auto spire_left = make_prop_rec(0.0f, 0.0f, 500.0f);
    spire_left.key.index_count = 36;
    auto spire_right = spire_left;
    spire_right.key.first_index = 36;
    auto close_top = make_prop_rec(0.0f, 0.0f, 4.0f);
    auto close_base = close_top;
    close_base.key.first_index = 3;

    erdlss::PreTlasPropOps far_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> far_out;
    for (uint64_t f : {uint64_t{300}, uint64_t{301}}) {
      prop_blas.RecordDraw(f, far_clutter);
      prop_blas.RecordDraw(f, spire_left);
      prop_blas.RecordDraw(f, spire_right);
      prop_blas.RecordDraw(f, close_top);
      prop_blas.RecordDraw(f, close_base);
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, cam, true, &far_ops, &far_out);
    }
    Check(far_out.size() == 5u, "all far clutter, castle spires, and close sibling submeshes confirm and build");

    for (uint64_t f = 302; f <= 305; ++f) {
      prop_blas.RecordDraw(f, spire_right);
      prop_blas.RecordDraw(f, close_base);
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, cam, true, &far_ops, &far_out);
    }
    Check(far_out.size() == 4u && prop_blas.last_offscreen_count.load() == 2u,
          "partially-visible multi-submesh castle & close prop retain off-screen siblings while tiny far clutter expires");

    uint64_t f_cur = 305;
    for (int step = 0; step < 105; ++step) {
      f_cur += 20;
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur, cam, true, &far_ops, &far_out);
    }
    Check(far_out.size() == 4u && prop_blas.last_offscreen_count.load() == 4u,
          "RtPropBlas retains in-range distant landmarks off-screen past 2000 frames while VB/IB stays live");

    const uint64_t f_seen = f_cur + 1;
    prop_blas.RecordDraw(f_seen, spire_left);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_seen, cam, true, &far_ops, &far_out);
    prop_blas.UpdateCameraForward(fwd_towards);
    f_cur = f_seen;
    for (int step = 0; step < 3; ++step) {
      f_cur += 20;
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur, cam, true, &far_ops, &far_out);
    }
    Check(far_out.size() == 1u && std::fabs(far_out[0].Transform[2][3] - 500.0f) < 0.01f,
          "distant landmark tolerates 60-frame dead-center occlusion without flickering");
    for (int step = 0; step < 4; ++step) {
      f_cur += 20;
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur, cam, true, &far_ops, &far_out);
    }
    Check(far_out.empty(), "distant landmark unseen dead-center for >120 frames expires as retired far HLOD");

    prop_blas.UpdateCameraForward(fwd_away);
    const auto near_off = make_prop_rec(0.0f, 0.0f, 10.0f);
    auto far_on = make_prop_rec(0.0f, 0.0f, 400.0f);
    far_on.key.index_count = 36;
    prop_blas.RecordDraw(f_cur + 1, near_off);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur + 1, cam, true, &far_ops, &far_out);
    prop_blas.RecordDraw(f_cur + 2, near_off);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur + 2, cam, true, &far_ops, &far_out);
    prop_blas.RecordDraw(f_cur + 5, far_on);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur + 5, cam, true, &far_ops, &far_out);
    prop_blas.RecordDraw(f_cur + 6, far_on);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_cur + 6, cam, true, &far_ops, &far_out);
    Check(far_out.size() == 2u && std::fabs(far_out[0].Transform[2][3] - 400.0f) < 0.01f &&
              std::fabs(far_out[1].Transform[2][3] - 10.0f) < 0.01f && prop_blas.last_offscreen_count.load() == 1u,
          "RtPropBlas prioritizes on-screen placements ahead of closer off-screen placements");
  }

  prop_blas.Shutdown();
  tlas_add.Shutdown();
}

void CheckSpatialClustering(RtTestFixture& fx, ID3D12Resource* prop_buf,
                            const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& er_insts, const float cam[3]) {
  auto submit = [&](erdlss::PreTlasPropOps& ops, const char* label) {
    if (ops.empty()) return;
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)), label);
    fx.batch.SetNextTlasBuild(fx.cmd.Get(), std::move(ops));
    fx.RecordTlasBuild(fx.cmd.Get());
    Check(SUCCEEDED(fx.cmd->Close()), label);
    ID3D12CommandList* list = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(fx.queue.Get());
    fx.CheckNoD3dErrors(label);
  };
  const uint64_t buf_va = prop_buf->GetGPUVirtualAddress();
  auto make_prop_rec = [&](float tx, float ty, float tz) { return MakePropRec(buf_va, tx, ty, tz); };

  erdlss::RtPropBlas prop_blas;

  // Merged 256 m x 256 m distant chunk BLASes (GPU build + compaction + origin-snap + retirement + LOD handoff).
  {
    prop_blas.SetMaxDistance(1500.0f);
    const float ch_fwd[3] = {0.0f, 0.0f, -1.0f};
    prop_blas.UpdateCameraForward(ch_fwd);

    auto make_chunk_prop = [&](int idx) {
      auto r = make_prop_rec(20.0f + static_cast<float>(idx) * 10.0f, 100.0f, 300.0f + static_cast<float>(idx) * 4.0f);
      r.key.index_count = 36;
      r.material.color = 1u + static_cast<uint32_t>(idx);
      auto layers = std::make_shared<erdlss::RtLayerSet>();
      layers->mask.handle = 20u + static_cast<uint32_t>(idx);
      r.material.layers = std::move(layers);
      return r;
    };
    erdlss::PreTlasPropOps ch_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> ch_out;
    for (uint64_t f : {uint64_t{500}, uint64_t{501}}) {
      for (int i = 0; i < 10; ++i) prop_blas.RecordDraw(f, make_chunk_prop(i));
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, cam, true, &ch_ops, &ch_out);
    }
    Check(ch_out.size() == 10u && prop_blas.chunk_blas_count.load() == 0u,
          "distant cell emits individual instances while waiting to settle");

    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 517, cam, true, &ch_ops, &ch_out);
    Check(ch_ops.builds.size() == 1u && ch_ops.geoms.size() == 10u &&
              prop_blas.chunk_blas_count.load() == 1u && prop_blas.chunk_baked_members.load() == 10u &&
              prop_blas.last_chunk_emitted.load() == 1u && ch_out.size() == 1u,
          "10 settled distant placements collapse into 1 multi-geometry chunk BLAS and 1 TLAS instance");

    submit(ch_ops, "multi-geom chunk BLAS GPU build");

    const uint64_t chunk_bytes_before = prop_blas.chunk_blas_bytes.load();
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 521, cam, true, &ch_ops, &ch_out);
    submit(ch_ops, "chunk BLAS compaction");
    Check(prop_blas.chunk_blas_bytes.load() <= chunk_bytes_before && ch_out.size() == 1u,
          "multi-geometry chunk BLAS builds and compacts cleanly on D3D12 with zero debug-layer errors");

    auto chunk_maps = [&]() {
      erdlss::RtPropBlas::ScopedGeomLookup lookup(&prop_blas);
      const erdlss::BlasGeomSrc* geoms = nullptr;
      uint32_t count = 0;
      Check(ch_out.size() == 1 && lookup.Lookup(ch_out[0].AccelerationStructure, &geoms, &count) && count == 10,
            "The compacted chunk retains one binding per geometry");
      std::vector<erdlss::RtMaterialBinding> maps;
      for (uint32_t i = 0; i < count; ++i) maps.push_back(geoms[i].material);
      return maps;
    };
    auto expected = chunk_maps();
    auto replacement = make_chunk_prop(3);
    const auto member = std::find(expected.begin(), expected.end(), replacement.material);
    Check(member != expected.end(), "Layer sets compare by value across separately captured draws");
    auto changed = std::make_shared<erdlss::RtLayerSet>(*replacement.material.layers);
    changed->mask.handle = 71;
    replacement.material.layers = std::move(changed);
    *member = replacement.material;
    prop_blas.RecordDraw(522, replacement);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 522, cam, true, &ch_ops, &ch_out);
    Check(ch_ops.builds.empty() && chunk_maps() == expected,
          "Replacing just a mask preserves chunk geometry order without another BLAS build");

    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> er_ch(4);
    for (uint32_t i = 0; i < 4; ++i) {
      er_ch[i] = er_insts[0];
      er_ch[i].AccelerationStructure = 0x200000000ull + static_cast<uint64_t>(i) * 0x10000ull;
      er_ch[i].Transform[0][3] = 5.0f + static_cast<float>(i) * 4.0f;
      er_ch[i].Transform[2][3] = 5.0f;
    }
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, 523, cam, true, &ch_ops, &ch_out);
    const float orig_chunk_x = ch_out.empty() ? 0.0f : ch_out[0].Transform[0][3];
    const float orig_chunk_z = ch_out.empty() ? 0.0f : ch_out[0].Transform[2][3];
    for (uint32_t i = 0; i < 4; ++i) {
      er_ch[i].Transform[0][3] += 16.0f;
      er_ch[i].Transform[2][3] += 32.0f;
    }
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, 524, cam, true, &ch_ops, &ch_out);
    Check(ch_out.size() == 1u && ch_ops.builds.empty() &&
              std::fabs(ch_out[0].Transform[0][3] - (orig_chunk_x + 16.0f)) < 0.01f &&
              std::fabs(ch_out[0].Transform[2][3] - (orig_chunk_z + 32.0f)) < 0.01f,
          "floating-origin (+16,0,+32) snap shifts baked chunk TLAS instance in lockstep with 0 rebuilds");
    Check(chunk_maps() == expected, "Origin snaps preserve the material of each baked member");

    float walk_cam[3] = {cam[0] + 16.0f, cam[1], cam[2] + 32.0f};
    uint64_t f_walk = 525;
    for (int step = 0; step < 25; ++step) {
      walk_cam[2] += 10.0f;
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f_walk++, walk_cam, true, &ch_ops, &ch_out);
    }
    Check(prop_blas.chunk_blas_count.load() == 0u && ch_out.size() == 10u,
          "walking within 80 m of a baked chunk retires it cleanly back to individual per-prop instances");

    prop_blas.SetKeepOffscreen(false);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f_walk++, walk_cam, true, &ch_ops, &ch_out);
    Check(ch_out.empty() && prop_blas.last_offscreen_count.load() == 0u,
          "SetKeepOffscreen(false) immediately drops unseen off-screen props");

    prop_blas.SetKeepOffscreen(true);
    prop_blas.SetMergeChunks(false);
    for (uint64_t f : {f_walk, f_walk + 1}) {
      for (int i = 0; i < 10; ++i) {
        auto r = make_prop_rec(40.0f + static_cast<float>(i) * 2.0f, 0.0f, 600.0f);
        r.key.index_count = 36;
        prop_blas.RecordDraw(f, r);
      }
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f, walk_cam, true, &ch_ops, &ch_out);
    }
    f_walk += 2;
    for (int s = 0; s < 5; ++s) {
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f_walk++, walk_cam, true, &ch_ops, &ch_out);
    }
    Check(prop_blas.chunk_blas_count.load() == 0u && ch_out.size() == 10u &&
              prop_blas.last_offscreen_count.load() == 10u &&
              (ch_out[0].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE) != 0 &&
              (ch_out[0].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE) == 0,
          "SetMergeChunks(false) keeps off-screen distant props as per-prop instances with ER's CCW culling flag");

    prop_blas.SetMergeChunks(true);
    for (int s = 0; s < 16; ++s) {
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f_walk++, walk_cam, true, &ch_ops, &ch_out);
    }
    Check(prop_blas.chunk_blas_count.load() == 1u && ch_out.size() == 1u &&
              (ch_out[0].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE) != 0 &&
              (ch_out[0].Flags & D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE) == 0,
          "re-enabling chunking bakes distant cell with ER's CCW culling flag");
    auto lod_finer = make_prop_rec(40.0f, 0.0f, 600.0f);
    lod_finer.key.first_index = 36;
    lod_finer.key.index_count = 72;
    for (uint64_t f : {f_walk, f_walk + 1}) {
      prop_blas.RecordDraw(f, lod_finer);
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_ch.data(), 4, f, walk_cam, true, &ch_ops, &ch_out);
    }
    f_walk += 2;
    Check(prop_blas.chunk_blas_count.load() == 0u && ch_out.size() == 10u,
          "distant same-origin LOD handoff retires superseded baked chunk and keeps 10 total instances (9 old + 1 finer)");
  }

  // 3-tier nested dynamic spatial clustering (32 m near -> 128 m mid -> 256 m far, ER handoff, dead-center expiry).
  {
    prop_blas.Shutdown();
    prop_blas.SetMaxDistance(1000.0f);
    prop_blas.SetKeepOffscreen(true);
    prop_blas.SetMergeChunks(true);
    const float near_cam[3] = {3.0f, 0.0f, 0.0f};
    const float look_away[3] = {0.0f, 0.0f, -1.0f};
    prop_blas.UpdateCameraForward(look_away);

    auto make_near_prop = [&](int idx, uint32_t idx_count) {
      auto r = make_prop_rec(1.0f + static_cast<float>(idx) * 0.8f, 0.0f, 20.0f);
      r.key.index_count = idx_count;
      return r;
    };
    erdlss::PreTlasPropOps n_ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> n_out;
    for (uint64_t f = 700; f < 704; ++f) {
      for (int i = 0; i < 6; ++i) prop_blas.RecordDraw(f, make_near_prop(i, 18));
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, near_cam, true, &n_ops, &n_out);
      submit(n_ops, "near-cluster single prop builds");
    }
    Check(n_out.size() == 6u && prop_blas.chunk_blas_count.load() == 0u,
          "near 32 m cell emits individual cached instances while settling");

    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 719, near_cam, true, &n_ops, &n_out);
    Check(n_ops.builds.size() == 1u && n_ops.geoms.size() == 6u &&
              prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 1u &&
              prop_blas.last_far_chunk_emitted.load() == 0u && n_out.size() == 1u,
          "6 settled near props collapse into 1 near 32 m dynamic cluster BLAS and 1 TLAS instance");

    submit(n_ops, "near 32 m cluster BLAS build");

    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 723, near_cam, true, &n_ops, &n_out);
    submit(n_ops, "near 32 m cluster compaction");
    Check(prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 1u &&
              n_out.size() == 1u,
          "near 32 m cluster BLAS builds and compacts cleanly on D3D12 with zero debug-layer errors");

    D3D12_RAYTRACING_INSTANCE_DESC er_handoff = er_insts[0];
    er_handoff.AccelerationStructure = 0x300000000ull;
    er_handoff.Transform[0][3] = 1.0f;
    er_handoff.Transform[1][3] = 0.0f;
    er_handoff.Transform[2][3] = 20.0f;
    for (int i = 0; i < 6; ++i) prop_blas.RecordDraw(724, make_near_prop(i, 18));
    prop_blas.PrepareForTlas(fx.dev5.Get(), &er_handoff, 1, 724, near_cam, true, &n_ops, &n_out);
    Check(prop_blas.chunk_blas_count.load() == 0u && n_out.size() == 5u,
          "live ER handoff retires near 32 m cluster immediately and emits remaining 5 non-ER props");

    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 740, near_cam, true, &n_ops, &n_out);
    Check(prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 1u,
          "5 remaining non-ER near props re-cluster into 1 near 32 m cluster after settle cooldown");
    submit(n_ops, "re-clustered near 32 m BLAS");
    const float look_at_props[3] = {0.0f, 0.0f, 1.0f};
    prop_blas.UpdateCameraForward(look_at_props);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 756, near_cam, true, &n_ops, &n_out);
    Check(prop_blas.chunk_blas_count.load() == 0u && n_out.empty(),
          "dead-center unseen expiry retires near 32 m cluster and removes smashed/gone near props");

    prop_blas.UpdateCameraForward(look_away);
    for (uint64_t f = 760; f < 764; ++f) {
      for (int i = 0; i < 6; ++i) prop_blas.RecordDraw(f, make_near_prop(i, 36));
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, near_cam, true, &n_ops, &n_out);
      submit(n_ops, "hysteresis near props");
    }
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 779, near_cam, true, &n_ops, &n_out);
    Check(prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 1u,
          "near 32 m cluster baked before walking past 140 m hysteresis boundary");
    submit(n_ops, "hysteresis near cluster build");
    float walk_away[3] = {3.0f, 0.0f, 0.0f};
    uint64_t f_away = 780;
    for (int step = 0; step < 9; ++step) {
      walk_away[2] -= 10.0f;
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_away++, walk_away, true, &n_ops, &n_out);
      submit(n_ops, "hysteresis mid roll-up");
    }
    Check(prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 0u &&
              prop_blas.last_mid_chunk_emitted.load() == 1u && prop_blas.last_far_chunk_emitted.load() == 0u &&
              n_out.size() == 1u,
          "walking to 90 m rolls near 32 m cluster seamlessly into mid 128 m cluster with zero dead zone");
    for (int step = 0; step < 7; ++step) {
      walk_away[2] -= 10.0f;
      prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f_away++, walk_away, true, &n_ops, &n_out);
      submit(n_ops, "hysteresis far roll-up");
    }
    Check(prop_blas.chunk_blas_count.load() == 1u && prop_blas.last_near_chunk_emitted.load() == 0u &&
              prop_blas.last_mid_chunk_emitted.load() == 0u && prop_blas.last_far_chunk_emitted.load() == 1u &&
              n_out.size() == 1u,
          "walking past 140 m rolls mid 128 m cluster seamlessly into far 256 m cluster");
  }

  prop_blas.Shutdown();
}

void CheckOverflowArenaAndHorizon(RtTestFixture& fx, ID3D12Resource* prop_buf,
                                  const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& er_insts, const float cam[3]) {
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  const uint64_t buf_va = prop_buf->GetGPUVirtualAddress();
  auto make_prop_rec = [&](float tx, float ty, float tz) { return MakePropRec(buf_va, tx, ty, tz); };

  erdlss::RtTlasAdd tlas_add;
  erdlss::RtPropBlas prop_blas;

  // Unified persistent TLAS with 32 props and zero-ER-instance standalone build at the exact same GPU VA.
  {
    prop_blas.SetMaxDistance(1000.0f);

    auto standalone = [&](const erdlss::PreparedTlasBuild& build) {
      Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)),
            "reset for standalone TLAS");
      Check(fx.batch.EmitStandaloneTlasBuild(fx.cmd.Get(), build), "emit standalone prop ops and TLAS");
      Check(SUCCEEDED(fx.cmd->Close()), "close standalone TLAS");
      ID3D12CommandList* list = fx.cmd.Get();
      fx.queue->ExecuteCommandLists(1, &list);
      fx.WaitQueue(fx.queue.Get());
      fx.CheckNoD3dErrors("standalone TLAS submission");
    };
    constexpr uint32_t kManyProps = 32;
    for (uint64_t f : {uint64_t{300}, uint64_t{301}}) {
      for (uint32_t i = 0; i < kManyProps; ++i) {
        prop_blas.RecordDraw(f, make_prop_rec(0.0f, 0.0f, 1.0f + static_cast<float>(i) * 2.0f));
      }
      erdlss::PreparedTlasBuild warm_prep;
      tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, f, cam, true, &warm_prep, &prop_blas);
      if (!warm_prep.pre_tlas_prop_ops.empty()) standalone(warm_prep);
    }
    Check(prop_blas.last_injected_count.load() == kManyProps,
          "RtPropBlas confirms 32 distant static prop placements before unified TLAS test");

    erdlss::PreparedTlasBuild combined_prep;
    Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 302, cam, true, &combined_prep,
                                        &prop_blas) &&
              combined_prep.has_tlas_change && combined_prep.tlas_res != nullptr &&
              combined_prep.tlas_desc.Inputs.NumDescs == kNumObjects + kManyProps &&
              combined_prep.tlas_desc.DestAccelerationStructureData != 0 && tlas_add.last_added_count.load() == kManyProps,
          "RtTlasAdd builds unified persistent TLAS containing all ER + 32 prop instances with zero trimming");

    erdlss::PreparedTlasBuild zero_er_prep;
    Check(!tlas_add.WasPreparedOnFrame(303) &&
              tlas_add.PrepareFromInstances(fx.dev5.Get(), nullptr, 0, 303, cam, true, &zero_er_prep, &prop_blas) &&
              tlas_add.WasPreparedOnFrame(303) && zero_er_prep.has_tlas_change && zero_er_prep.tlas_res != nullptr &&
              zero_er_prep.tlas_desc.Inputs.NumDescs == kManyProps &&
              zero_er_prep.tlas_desc.DestAccelerationStructureData ==
                  combined_prep.tlas_desc.DestAccelerationStructureData &&
              zero_er_prep.tlas_desc.DestAccelerationStructureData != 0 && tlas_add.last_er_count.load() == 0u &&
              tlas_add.last_added_count.load() == kManyProps,
          "RtTlasAdd builds standalone 0-ER TLAS at the exact same persistent GPU VA across consecutive frames");

    standalone(zero_er_prep);

    // Ask this driver how many descriptors fit. Sizes can be rounded to whole pages.
    auto bytes_for = [&](uint32_t count) {
      auto inputs = combined_prep.tlas_desc.Inputs;
      inputs.NumDescs = count;
      inputs.InstanceDescs = 0;
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
      fx.dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &pre);
      return pre.ResultDataMaxSizeInBytes;
    };
    const uint64_t budget = bytes_for(kNumObjects + kManyProps / 2);
    uint32_t expected = kNumObjects;
    while (expected < kNumObjects + kManyProps && bytes_for(expected + 1) <= budget) ++expected;
    erdlss::PreparedTlasBuild limited;
    Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, 304, cam, true,
                                        &limited, &prop_blas, nullptr, {fx.tlas->GetGPUVirtualAddress(), budget}) &&
              limited.total_count == expected && limited.tlas_desc.Inputs.NumDescs == expected &&
              tlas_add.last_omitted_count.load() == kNumObjects + kManyProps - expected,
          "shared TLAS keeps the largest optional tail that fits the driver-reported budget");
  }

  // ReleaseWhenIdle frees cached BLAS VRAM once >= kRetireFrames have passed without PrepareForTlas.
  prop_blas.ReleaseWhenIdle(304);
  Check(prop_blas.cached_blas_count.load() > 0, "ReleaseWhenIdle keeps BLAS cache warm while recently active");
  prop_blas.ReleaseWhenIdle(314);
  Check(prop_blas.cached_blas_count.load() == 0 && prop_blas.cached_blas_bytes.load() == 0 &&
            prop_blas.ArenaSlabCount() == 0,
        "ReleaseWhenIdle frees all cached BLAS VRAM and arena slabs once idle past retire window");

  // BlasArena sub-allocation + per-frame streaming cap (kMaxBuildsPerFrame = 8).
  {
    prop_blas.Shutdown();
    prop_blas.SetMaxDistance(500.0f);
    std::vector<erdlss::PropDrawRecord> distinct_props;
    for (uint32_t i = 0; i < 16; ++i) {
      auto r = make_prop_rec(5.0f + static_cast<float>(i) * 2.0f, 0.0f, 10.0f);
      r.key.first_index = i * 3u;
      r.key.index_count = 3u;
      distinct_props.push_back(r);
    }
    erdlss::PreTlasPropOps ops;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> out;
    for (const auto& r : distinct_props) prop_blas.RecordDraw(600, r);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 600, cam, true, &ops, &out);
    for (const auto& r : distinct_props) prop_blas.RecordDraw(601, r);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 601, cam, true, &ops, &out);
    Check(ops.builds.size() == 8u && prop_blas.ArenaSlabCount() == 1u,
          "RtPropBlas caps new single-prop builds to 8/frame and sub-allocates them in 1 arena slab");
    for (const auto& r : distinct_props) prop_blas.RecordDraw(602, r);
    prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, 602, cam, true, &ops, &out);
    Check(ops.builds.size() == 8u && prop_blas.cached_blas_count.load() == 16u && prop_blas.ArenaSlabCount() == 1u,
          "remaining 8 distinct prop meshes stream cleanly on next frame in the same 16 MB arena slab");
  }
  prop_blas.Shutdown();

  // Unlimited horizon range (>= 6000 m -> All / 0.0f), large merged m60 landmark submeshes (up to 600k indices), and shared m60 tile dedup.
  {
    prop_blas.SetMaxDistance(6000.0f);
    Check(prop_blas.MaxDistance() == 0.0f, "RtPropBlas maps >= 6000 m to unlimited (All) for horizon landmarks");

    {
      erdlss::PropDrawRecord big = make_prop_rec(368.0f, -216.0f, 3160.0f);
      big.key.index_count = 297390u;
      big.ib_avail = static_cast<uint64_t>(big.key.index_count) * 2ull;
      erdlss::PropDrawRecord ultra_far = make_prop_rec(0.0f, 0.0f, 12000.0f);
      erdlss::PropDrawRecord huge = make_prop_rec(368.0f, -216.0f, 3160.0f);
      huge.key.index_count = 600003u;
      huge.ib_avail = static_cast<uint64_t>(huge.key.index_count) * 2ull;
      for (uint64_t f : {uint64_t{400}, uint64_t{401}}) {
        prop_blas.RecordDraw(f, big);
        prop_blas.RecordDraw(f, ultra_far);
        prop_blas.RecordDraw(f, huge);
        erdlss::PreTlasPropOps ops;
        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> out;
        prop_blas.PrepareForTlas(fx.dev5.Get(), nullptr, 0, f, cam, true, &ops, &out);
      }
      const auto dbg = prop_blas.DumpDebugPlacements(cam, true, 16, 16);
      bool saw_big = false, saw_ultra_far = false, saw_huge = false;
      for (const std::string& row : dbg) {
        if (row.find("idx=0/297390") != std::string::npos) saw_big = true;
        if (row.find("pos=(0.00,0.00,12000.00)") != std::string::npos) saw_ultra_far = true;
        if (row.find("idx=0/600003") != std::string::npos) saw_huge = true;
      }
      Check(saw_big && saw_ultra_far && !saw_huge,
            "RtPropBlas admits 297k-index landmarks & >6 km props in unlimited mode while rejecting >600k-index draws");
    }

    prop_blas.Shutdown();
    prop_blas.SetMaxDistance(1000.0f);
    const uint64_t tile_buf_va = prop_buf->GetGPUVirtualAddress();
    erdlss::PropDrawRecord tile_terr = make_prop_rec(-272.0f, -216.0f, 216.0f);
    tile_terr.is_terrain_blend = true;
    erdlss::PropDrawRecord tile_prop = make_prop_rec(-272.0f, -216.0f, 216.0f);
    tile_prop.key.ib_va = tile_buf_va + 64ull;
    tile_prop.key.first_index = 0;
    tile_prop.ib_avail = 4096ull - 64ull;
    tile_prop.is_terrain_blend = false;

    void* mp2 = nullptr;
    const D3D12_RANGE none2 = {0, 0};
    if (SUCCEEDED(prop_buf->Map(0, &none2, &mp2)) && mp2 != nullptr) {
      const uint16_t idx2[3] = {0, 1, 2};
      std::memcpy(static_cast<uint8_t*>(mp2) + 64, idx2, sizeof(idx2));
      prop_buf->Unmap(0, nullptr);
    }

    D3D12_RAYTRACING_INSTANCE_DESC er_tile[2] = {};
    for (int i = 0; i < 2; ++i) {
      er_tile[i].Transform[0][0] = 1.0f;
      er_tile[i].Transform[1][1] = 1.0f;
      er_tile[i].Transform[2][2] = 1.0f;
      er_tile[i].Transform[0][3] = -272.0f;
      er_tile[i].Transform[1][3] = -216.0f;
      er_tile[i].Transform[2][3] = 216.0f;
      er_tile[i].InstanceMask = 0xFFu;
      er_tile[i].AccelerationStructure = tile_buf_va + 1024ull + static_cast<uint64_t>(i) * 256ull;
    }
    erdlss::PreTlasPropOps ops1;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> out1;
    for (uint64_t f : {uint64_t{410}, uint64_t{411}}) {
      prop_blas.RecordDraw(f, tile_terr);
      prop_blas.RecordDraw(f, tile_prop);
      prop_blas.PrepareForTlas(fx.dev5.Get(), er_tile, 1, f, cam, true, &ops1, &out1);
    }
    Check(out1.size() == 1u,
          "RtPropBlas emits separate m60 tile Prop FLVER when 1 ER TLAS instance covers the shared terrain origin");

    prop_blas.RecordDraw(412, tile_terr);
    prop_blas.RecordDraw(412, tile_prop);
    prop_blas.PrepareForTlas(fx.dev5.Get(), er_tile, 2, 412, cam, true, &ops1, &out1);
    Check(out1.empty(), "RtPropBlas suppresses shared-origin tile Prop when ER already has >=2 TLAS instances there");
    prop_blas.Shutdown();
  }

  tlas_add.Shutdown();
}

void CheckStickyNativeAndFrustumExpiry(RtTestFixture& fx, ID3D12Resource* prop_buf,
                                       const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& er_insts,
                                       const float cam[3]) {
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  const uint64_t buf_va = prop_buf->GetGPUVirtualAddress();

  // Camera-relative 16:9 perspective VP looking along +Z: hfov ~73 deg (vp[0]=1.35), vfov ~45 deg (vp[5]=2.4).
  const float vp_16x9[16] = {
      1.35f, 0.0f, 0.0f, 0.0f,  // cx = 1.35 * dx
      0.0f,  2.4f, 0.0f, 0.0f,  // cy = 2.40 * dy
      0.0f,  0.0f, 0.0f, 0.1f,  // reversed-Z cz
      0.0f,  0.0f, 1.0f, 0.0f,  // cw = dz
  };
  const float fwd_z[3] = {0.0f, 0.0f, 1.0f};

  // Three anchors stay live through a floating-origin snap. ER culls only the fourth.
  // Trace the result so dropping all retained geometry or leaving it at the old origin both fail.
  for (float shift : {8.0f, 16.0f, 32.0f, 256.0f}) {
    erdlss::RtTlasAdd tlas;
    erdlss::RtPropBlas props;
    const erdlss::RtTlasTarget target{fx.tlas->GetGPUVirtualAddress(), fx.tlas->GetDesc().Width};
    std::array<D3D12_RAYTRACING_INSTANCE_DESC, 4> scene{};
    for (size_t i = 0; i < scene.size(); ++i) {
      scene[i] = er_insts[i + 1];
      scene[i].Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
      scene[i].Transform[0][3] = -shift;
      tlas.OnNativeBlasBuilt(scene[i].AccelerationStructure, true);
    }
    const float old_cam[3] = {-shift, cam[1], cam[2]};
    erdlss::PreparedTlasBuild prep;
    auto prepare = [&](uint64_t frame, uint32_t count, const float* eye) {
      return tlas.PrepareFromInstances(fx.dev5.Get(), scene.data(), count, frame, eye, true,
                                       &prep, &props, nullptr, target);
    };
    Check(prepare(10, 4, old_cam) && prep.total_count == 4, "Seed four live static placements");
    for (auto& inst : scene) inst.Transform[0][3] = 0.0f;
    Check(prepare(11, 3, old_cam) && prep.total_count == 4 && tlas.last_sticky_count.load() == 1,
          "Only the culled instance is retained when the camera lags a snap");
    Check(SUCCEEDED(fx.alloc->Reset()) && SUCCEEDED(fx.cmd->Reset(fx.alloc.Get(), nullptr)),
          "Reset for retained instance snap probe");
    fx.cmd->BuildRaytracingAccelerationStructure(&prep.tlas_desc, 0, nullptr);
    const auto barrier = erdlss::UavBarrier(fx.tlas.Get());
    fx.cmd->ResourceBarrier(1, &barrier);
    Check(SUCCEEDED(fx.cmd->Close()), "Close retained instance snap probe");
    ID3D12CommandList* list = fx.cmd.Get();
    fx.queue->ExecuteCommandLists(1, &list);
    fx.WaitQueue(fx.queue.Get());
    fx.TraceShadows(0b11110u, "Retained fourth triangle moved with the three live anchors", false);
    Check(prepare(12, 3, cam) && prep.total_count == 4 && tlas.last_sticky_count.load() == 1,
          "Camera catch-up preserves the culled instance");
    Check(prepare(13, 4, cam) && prep.total_count == 4 && tlas.last_sticky_count.load() == 0,
          "Returning native instance replaces its retained copy");
    const auto va = scene[3].AccelerationStructure;
    tlas.OnNativeBlasCopied(scene[0].AccelerationStructure, va);
    Check(prepare(14, 3, cam) && prep.total_count == 3, "BLAS copy invalidates the overwritten destination");
    Check(prepare(15, 4, cam) && prepare(16, 3, cam) && prep.total_count == 4,
          "Copied static BLAS can acquire a new retained placement");
    tlas.OnBufferDestroyed(va, va + 1);
    Check(prepare(17, 2, cam) && prep.total_count == 3, "Destroying one VA preserves the adjacent retained BLAS");
    tlas.OnNativeBlasBuilt(va, true);
    Check(prepare(18, 4, cam) && prepare(48, 3, cam) && prep.total_count == 3,
          "Scene gap discards old retained placements");
    tlas.Shutdown();
  }

  // 1. RtTlasAdd sticky_native_: evict smashed on-screen native static BLAS quickly while retaining behind-camera wall.
  {
    erdlss::RtTlasAdd tlas_add;
    erdlss::RtPropBlas sticky_prop_blas;
    sticky_prop_blas.UpdateCameraForward(fwd_z);
    sticky_prop_blas.UpdateCameraViewProj(vp_16x9);

    const uint64_t chair_va = er_insts[0].AccelerationStructure;
    tlas_add.OnNativeBlasBuilt(chair_va, /*is_static=*/true);

    // Anchor instance (dynamic, not in static_native_blas_) so er_count >= 1 on every frame.
    D3D12_RAYTRACING_INSTANCE_DESC anchor = er_insts[1];
    anchor.Transform[0][3] = 0.0f;
    anchor.Transform[1][3] = 0.0f;
    anchor.Transform[2][3] = 10.0f;

    D3D12_RAYTRACING_INSTANCE_DESC front_chair = er_insts[0];
    front_chair.Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
    front_chair.Transform[0][3] = 1.5f;   // delta = (1.5, 0, 5) -> |cx/cw| = 0.405 < 0.72 (on-screen)
    front_chair.Transform[1][3] = 0.0f;
    front_chair.Transform[2][3] = 3.0f;

    D3D12_RAYTRACING_INSTANCE_DESC back_wall = er_insts[0];
    back_wall.Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
    back_wall.Transform[0][3] = 0.0f;
    back_wall.Transform[1][3] = 0.0f;
    back_wall.Transform[2][3] = -6.0f;    // delta = (0, 0, -4) -> behind camera (cw = -4 < 0)

    const D3D12_RAYTRACING_INSTANCE_DESC frame10[3] = {anchor, front_chair, back_wall};
    erdlss::PreparedTlasBuild prep;
    tlas_add.PrepareFromInstances(fx.dev5.Get(), frame10, 3, 10, cam, true, &prep, &sticky_prop_blas);

    // Drop both static instances from ER's TLAS: within <=10 frames both remain sticky (flicker immunity).
    Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), &anchor, 1, 15, cam, true, &prep, &sticky_prop_blas) &&
              tlas_add.last_sticky_count.load() == 2u,
          "RtTlasAdd sticky_native retains missing static BLASes across brief <=10-frame flickers");

    // Past kStickyInFrontExpireFrames (10 frames): smashed on-screen chair evicts, behind-camera wall stays sticky!
    Check(tlas_add.PrepareFromInstances(fx.dev5.Get(), &anchor, 1, 22, cam, true, &prep, &sticky_prop_blas) &&
              tlas_add.last_sticky_count.load() == 1u && prep.total_count == 2u,
          "RtTlasAdd sticky_native evicts smashed on-screen static BLAS while retaining behind-camera wall");
    sticky_prop_blas.Shutdown();
    tlas_add.Shutdown();
  }

  // 2. RtPropBlas 16:9 ViewProj frustum expiry: horizontal off-center prop expires while vertically off-screen stays.
  {
    erdlss::RtTlasAdd tlas_add;
    erdlss::RtPropBlas prop_blas;
    prop_blas.SetMaxDistance(50.0f);
    prop_blas.UpdateCameraForward(fwd_z);
    prop_blas.UpdateCameraViewProj(vp_16x9);

    // Horizontal ~22 deg off-center: dot_fwd = 0.928 < 0.95 (old cone missed it!), but |cx/cw| = 0.54 < 0.72.
    const auto horiz_prop = MakePropRec(buf_va, 2.0f, 0.0f, 3.0f);
    // Vertically ~31 deg above center: |cy/cw| = 1.44 > 1.0 (off-screen past top edge).
    const auto vert_off_prop = MakePropRec(buf_va, 0.0f, 3.0f, 3.0f);

    erdlss::PreparedTlasBuild prep;
    for (uint64_t f : {uint64_t{50}, uint64_t{51}}) {
      prop_blas.RecordDraw(f, horiz_prop);
      prop_blas.RecordDraw(f, vert_off_prop);
      tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, f, cam, true, &prep, &prop_blas);
    }
    Check(prop_blas.last_injected_count.load() == 2u,
          "RtPropBlas confirms both horizontal on-screen and vertical off-screen props");

    // Stop drawing both for 35 consecutive frames (> kInFrontExpireFrames = 30, without tripping loading-pause gap).
    for (uint64_t f = 52; f <= 86; ++f) {
      tlas_add.PrepareFromInstances(fx.dev5.Get(), er_insts.data(), kNumObjects, f, cam, true, &prep, &prop_blas);
    }
    Check(prop_blas.last_injected_count.load() == 1u && prop_blas.last_offscreen_count.load() == 1u,
          "RtPropBlas ViewProj frustum expires unseen 22-deg horizontal prop while retaining 31-deg vertical off-screen prop");
    prop_blas.Shutdown();
    tlas_add.Shutdown();
  }
}

}  // namespace

void RunRtPropBlasTests(RtTestFixture& fx) {
  constexpr uint32_t kNumObjects = RtTestFixture::kNumObjects;
  CheckMaterialAndMultiBoneFilters();

  ComPtr<ID3D12Resource> prop_buf = CreatePackedPropBuffer(fx.dev5.Get());
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> er_insts(kNumObjects);
  void* p = nullptr;
  Check(SUCCEEDED(fx.inst_buf->Map(0, nullptr, &p)), "map inst_buf for RtPropBlas suite");
  std::memcpy(er_insts.data(), p, kNumObjects * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
  fx.inst_buf->Unmap(0, nullptr);

  const float cam[3] = {0.0f, 0.0f, -2.0f};

  CheckRetentionOriginSnapsAndDynamicEviction(fx, prop_buf.Get(), er_insts, cam);
  CheckStickyNativeAndFrustumExpiry(fx, prop_buf.Get(), er_insts, cam);
  CheckSpatialClustering(fx, prop_buf.Get(), er_insts, cam);
  CheckOverflowArenaAndHorizon(fx, prop_buf.Get(), er_insts, cam);
  fx.CheckNoD3dErrors("RtPropBlas regression suite");
}

}  // namespace erdlss_test
