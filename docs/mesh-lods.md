# How Elden Ring selects mesh detail

On PC build `2.7.2.0`, the camera, shadow-depth pass and native RT can make different LOD choices for the same static placement in the same frame. For one ridge placement, the camera drew two levels during a crossfade, the shadow-depth pass drew the coarser one, and native RT kept the finer one.

## What the camera and native RT drew

The archived vanilla ridge walk contains nine snapshots on an outward and return path. Each includes the camera draws and native TLAS instances. Matching the world transform in both records gives the following measurements for one placement of `AEG004_110`. Distances are from the camera to the placement origin. The percentages are the per-draw fade weights.

| Distance to origin | Camera LOD1, 7,113 indices | Camera LOD2, 4,026 indices | Native BLAS |
| ---: | ---: | ---: | --- |
| 117.3 m | 100% | — | LOD1 |
| 125.8 m | 65.6% | 34.4% | LOD1 |
| 130.0 m | 23.3% | 76.7% | LOD1 |
| 133.8 m | — | 100% | LOD1 |
| 142.7 m | — | 100% | LOD1 |
| 119.5 m on return | 100% | — | LOD1 |

At 117.3 m the same placement also submitted the 4,026-index LOD2 to the shadow-depth pass. A second asset, `AEG004_113`, reached 170.9 m with a camera draw of 11,340 indices at full weight. Its native BLAS retained two LOD1 geometries, with 22,776 and 4,488 indices. For both assets, expanding the captured native indices into XYZ triangle corners reproduced the installed LOD1 face sets exactly, including triangle order. The three observed placements kept their respective BLAS addresses through all nine snapshots.

The local evidence is in `build/ridge-acne-audit/vanilla1` (snapshot transforms, raster weights and TLAS addresses) and `build/ridge-acne-audit/vanilla-mesh3` (native index and position buffers). Disassembly of `eldenring.exe` (`2.7.2.0`) below establishes the general rule for FLVER models and explains why both assets stayed on LOD1 across all nine snapshots. The add-on's native range hook tests camera and sun volumes for admission to the TLAS. Extending that range does not select a different mesh level. [RT gather code](../src/rt_range_hook.cpp)

The PC system parameter `Gconfig_RaytracingQuality` has `renderDistance` values of 0.8, 0.9, 1.0 and 1.0 across the four enabled presets. The loader stores all five preset records starting at `CSGraphicsConfig + 0x3e4`. The ridge walk used a single RT preset. [Raw bytes and decoded fields](#pc-ray-tracing-quality-presets)

## How native RT chooses its BLAS level (`2.7.2.0`)

Disassembly of `eldenring.exe` (`2.7.2.0`) gives the general rule for FLVER models:

- **BLAS creation skips LOD0 whenever a model has more than one LOD.** At model load (`0x140b691b7..0x140b691f0`), ER fills a 3-byte LOD descriptor for `GXRtModelRes::CreateFromFlver` (`0x141aa1410`) from the FLVER's `lod_count` (`[flver + 0x30c]`):
  - `start_lod = (lod_count > 1) ? 1 : 0` (`cmp dword [rbx+0x30c], 1; seta`)
  - `max_lod_count = 0` (meaning all remaining LODs from `start_lod` to `lod_count - 1`)
  - `total_lods = lod_count`
- **A static BLAS is built for every level in `[start_lod .. lod_count - 1]`.** `BuildStaticBlases` (`0x141aa2900`) allocates BLAS slots for `[lo .. hi]` using `MapLodToBlasSlot` (`0x141aa0250`), and `InitLodTable` (`0x141aa3c60`) populates `model_res->lod_table` (`+0x78`) with `lod_table[i] = clamp(start_lod + i, lo, hi)`. For a 3-LOD FLVER (`LOD0/1/2`), `lod_table` is `[1, 2, 2]`; for a 1-LOD FLVER, it is `[0]`.
- **Normal gameplay leaves every instance at `active_lod = 0`.** `GXRtBLASModelInstance` (`0x141ac1ba0`, called from `0x140b73a40`) copies `model_res->lod_table` into `[blas + 0x1b8]` with zero bias (so `BuildLodRemapTable` at `0x141ac4c20` is a no-op) and initializes `active_lod` (`+0x160`) to `0`. At TLAS emit (`0x141ac2d40`), static instances select `lod_table[+0x160]` and animated instances select `lod_table[+0x180]` (synced from `+0x160` at `0x141ac33bc`). `CSModelIns::UpdateRtLod` (`0x140b72c30`) reads back `[CSModelIns + 0x590]` (which is `blas + 0x160` at `+0x430 + 0x160`) unchanged while updating only the 128-bit visibility mask.
- **Result:** every multi-LOD FLVER model permanently traces `lod_table[0] = LOD1` in native RT (and single-LOD models trace `LOD0`), regardless of camera distance. The only writer of a non-zero `active_lod` is a built-in global debug override on the `GXRT` world (`0x141ab44c0`, flags at `+0x13c`/`+0x13d`, calling `GXRtBLAS::SetLod` at `0x141ac2c70`), which can switch multi-LOD models between their already-built `LOD1..N-1` BLASes.

## How the raster levels are authored

The model's FLVER face sets carry LOD flags. A transition can select another index list in the same mesh or switch to a different mesh and material. Both layouts occur in the assets above. A numeric face-set position alone does not identify its level. For example, on `AEG004_113`, the first face set of mesh 2 is tagged `LodLevel1`.

For static assets, `AssetEnvironmentGeometryParam.refDrawParamId` references a `PartsDrawParam` row. Map placements also have an `isUsePartsDrawParamID` flag and a draw-row ID. The draw row provides boundary distances and margins in metres, an optional crossfade, and separate draw and shadow limits. The installed regulation has 385 draw rows, of which 311 enable crossfade. [ER draw parameter definition](https://github.com/soulsmods/Paramdex/blob/master/ER/Defs/PartsDrawParam.xml)

### Measuring the camera crossfade on the ridge

For 13 ridge placements, the camera's LOD1→2 fade follows the **distance to the nearest point on the model's world-space axis-aligned bounding box**. Matching draw transforms to retail MSB placements identified four assets, `AEG004_109`, `AEG004_110`, `AEG004_113` and `AEG004_114`. All 13 use draw row 45 with the placement override off. Its authored LOD1→2 boundary is 90 m and its margin is 10 m. The observed weights span **90–100 m**, with equal weights at 95 m.

To reproduce the distance, transform the eight corners of the FLVER header bounds by the placement's draw transform. Take the component-wise minimum and maximum of the transformed corners to get the world-space box, then use its nearest point to calculate each level's weight.

```text
nearest = clamp(cameraPosition, boxMin, boxMax)    // per component
d = length(cameraPosition - nearest)             // metres
LOD1 weight = clamp((100 - d) / 10, 0, 1)
LOD2 weight = 1 - LOD1 weight
```

In the continuous trace, **6,841 placement-frame pairs** contained both levels. The formula reproduced the recorded LOD1 weight with a maximum absolute error below 0.000004 on a 0–1 scale. Every pair had opposite dither signs. In frame 1170, one `AEG004_110` origin was 129.94 m from the camera, its box was 97.67 m away, and the measured weights were 23.3% and 76.7%. With the camera stationary, another placement held a 57.6% / 42.4% blend for 115 consecutive frames. This gives a repeatable point at which to inspect both levels. The measurement covers row 45's camera LOD1→2 transition on these four assets. [Local trace](../build/ridge-acne-audit/vanilla1/native/shots/ridge-weights.bin) · [Pipeline names](../build/ridge-acne-audit/vanilla1/native/shots/ridge-pipelines.tsv) · [Paired-weight decoder](../build/ridge-acne-audit/fade-probe/decode.py)

### Runtime evaluation in `eldenring.exe` (`2.7.2.0`)

Disassembly of the render-submission LOD evaluator (`0x140b31a10`) and `CSLodImp` (`0x140b536f0`) confirms that the ridge formula applies generally across all `PartsDrawParam` rows (including Stake row 53):

- **Distance metric (`0x140b32d40`):**
  - **Main camera (`[view + 0x114] == 0x38`):** Euclidean distance from the camera (`[view + 0x1a0]`) to the placement's world-space AABB (`0x141a24160`), multiplied by the view's LOD distance scale (`[view + 0x270]`, e.g. FOV/zoom scaling; `1.0` at normal FOV).
  - **Fixed shadow cascades (`view_type` `4..7`):** ignore camera distance and substitute fixed distances `(0.0, 32.0, 160.0, 320.0)` m from `0x142b6e278`, with crossfade disabled.
  - **Other shadow passes (`view_type` `2..0x2c`, excluding `4..7`):** compute AABB distance via `0x140b31890` (scaled by `[view + 0x270]` and the shadow view's `vtable[+0x38]`), then add `PartsDrawParam.shadowLodOffset` (`int8_t` at `+0x51`, clamped `>= 0`, `0x140d45df0`). Crossfade is disabled unless `[inst + 0x260]` is set. This explains why the ridge placement drew LOD2 in the shadow-depth pass while the camera drew LOD1 at `117.3 m`.
- **Load-balancer scale tables (`0x140d461e0`):** every frame `CSLodImp::Update` refreshes four 11-float scale arrays (indexed by `PartsDrawParam.drawDistType` at `+0x50`, `0..10`) from `LoadBalancerNewDrawDistScaleParam_win64` (rows `0..10`, `100..110`, `200..210`, `300..310`):
  - `0x143d88e30` (override flag `0x143d88e5c`, fallback `0x143b43440`, default `1.0f`): **LOD boundary scale** read by both `0x140d459c0` and `0x140d45b2f`.
  - `0x143d88e60` (override flag `0x143d88e5d`): **draw-distance cull scale** read by `CSLodItem::Update` (`0x140b545a0`).
  - `0x143d88e90` / `0x143d88ec0` (override flags `0x143d88e5e` / `0x143d88e5f`): secondary/shadow scale tables.
- **Boundary and crossfade math (`0x140d459c0` / `0x140d45b2f`):**
  - The load-balancer scale multiplies each `BorderDist` (`+0x00, +0x08, +0x10, +0x18, +0x20`), **not** the `PlayDist` margin (`+0x04, +0x0c, +0x14, +0x1c, +0x24`).
  - **Crossfade enabled (`0x140d459c0`):** for `eff_dist` inside `[border * scale, border * scale + playDist]`, returns the finer LOD and writes `weight = (eff_dist - border * scale) / playDist` so both levels draw with complementary weights (`1 - weight` and `weight`).
  - **Crossfade disabled (`0x140d45b2f`):** applies symmetric hysteresis (`border * scale + playDist` going coarser, `border * scale - playDist` going finer) against the previous main-camera LOD stored in `[inst + 0x220]` bits `5..6`.
- **`CSLodImp` draw-distance & RT activation (`0x140b545a0`):**
  - Uses camera-to-**OBB** distance (`0x141a241f0`) × `[view + 0x150]` for draw-distance culling (`(drawDist ± margin) * g_143d88e60[drawDistType] * globalScale`).
  - Separately computes an RT activation flag (`[item + 0x8a]`) via `0x140b13fd0` / `0x140b14230`: scales OBB distance by `max(sin(angle_to_sun), DistScaleMin)` (prioritizing shadow casters aligned toward the sun), caps against `max(ActivateDistMin, dirLightShadow.FadeStart + FadeRange, AO.FadeStart + FadeRange)` (`0x140b14090`), and evaluates hysteresis with `PlayDist` (`CS.Graphics.Raytracing.Lod.DistScaleMin`, `ActivateDistMin`, `PlayDist`).

### The Stake of Marika

The roam profile's `shots/rtprop.txt`, frame 7662, records three draws at the same origin, 6.8 m from the camera. All three index counts match the LOD0 face sets of `asset/aeg/aeg099/aeg099_502.geombnd.dcx`. Reading the five Stake variants individually distinguishes this one from `AEG099_500`, which has two mesh sections.

| Stake level | Section 0 indices | Section 1 indices | Section 2 indices | Total triangles |
| --- | ---: | ---: | ---: | ---: |
| LOD0 | 11,388 | 21,711 | 15,339 | 16,146 |
| LOD1 | 4,566 | 19,143 | 5,352 | 9,687 |
| LOD2 | 1,257 | 7,440 | 990 | 3,229 |

All five variants reference draw row **53**, with crossfade enabled. The authored LOD0→1 boundary and margin are 10 m and 1 m. For LOD1→2 they are 25 m and 2 m. Its draw distance is 128 m with a 10 m fade. Its shadow draw distance is 50 m with a shadow LOD offset of +1. The 6.8 m dump verifies LOD0. With unit view and boundary scales, the row evaluator predicts fades at **10–11 m** and **25–27 m** from the Stake's world-space bounds. A capture of its three sections inside either band remains open.

### Grass

Grass has its own `GrassLodRangeParam`. Row 0 has ranges of 40, 80 and 120 m with margins of 5, 10 and 20 m. ER's Grass2 LOD1 vertex shader also shrinks distant blades toward their pivot, and its material path applies a dithered fade. [Grass parameter definition](https://github.com/soulsmods/Paramdex/blob/master/ER/Defs/GrassLodRangeParam.xml) · [Grass vertex shader port](../src/wind_port.hlsl) · [Fade calculation](../src/wind_common.hlsli)

## Evidence for LOD debug controls on PC 2.7.2.0

### Per-instance fade weight and per-draw dither sign

**Read the resolved instance's weight from `b4`, and the active pixel shader's enable and sign from `b7`.** The sign selects the dither pattern for the draw. To label a mesh as incoming or outgoing while a player moves, also track its weight over time. Reversing travel reverses which level is gaining weight.

| Input on the inspected static material path | Meaning |
| --- | --- |
| VS `t25[b10.g_InstanceIdxOffset + StartInstanceLocation + drawLocalInstance]` | Index of the actual instance record. Two placements in one draw can resolve to different records. |
| `cbInstanceData`, `b4[208 * resolvedIndex + 0x70]` (byte offset) | One float, `ditherFadeAlpha`. The measured weights lie in [0, 1]. In the dither-enabled Stake shaders the PS loads lane X of constant register `13 * resolvedIndex + 7`. |
| PS `cbModelParam`, `b7 + 0x20` and `+ 0x24` | `FC_DitherEnable` and `FC_DitherFadePatternSwitch`, both floats. The active shader combines the weight with a signed sample from `g_DitherTexture` at `t38`. All instances in that draw share the sign. |
| VS `b5` | `cbObjMatrix` on the inspected Stake path. The transform helps identify the placement. The dither decision uses the `b4` and PS `b7` inputs above. |

**Shader coverage.** I reflected the named `M[...]` G-buffer pixel shaders from the installed `shaderbdle{,_dlc01,_dlc02}.shaderbdlebnd.dcx` raster binders. All **597** `_Gbuf_[A].ppo` entries had the 208-byte layout, weight at `+0x70`, both `b7` fields, `t38` and a discard instruction. Of **597** plain `_Gbuf.ppo` entries, 594 still declared the same weight and three omitted the instance CB entirely. None of the plain entries had the `b7` pattern switch or a discard instruction. All three of the Stake's material families had both PS variants. This establishes the layout for the surveyed shader family. A `PartsDrawParam` row alone cannot establish that an arbitrary pass consumes the weight. The inspector should report an unavailable pattern when the bound PS lacks it. [Archived shader disassembly](../build/ridge-acne-audit/lod-actual-M%5BAMSN_V%5D_Gbuf_%5BA%5D.txt) · [Capture probe and index resolution](../build/ridge-acne-audit/fade-probe/src/lod_probe.inl)

**Observed draws.** These examples join the raster draw's resolved transform and index counts to the retail MSB placement and its authored FLVER sections. The two-instance example uses the same transforms on both draws.

| Capture and placement | Finer level | Coarser level |
| --- | --- | --- |
| `ER RT.rdc`, `m60_49_37_00 / AEG040_064_1033`, one instance per draw | LOD1 sections of 1,815 and 45,156 indices both had **0.605223, +1** (EIDs 86295, 86305) | LOD2 sections of 102 and 15,552 indices both had **0.394777, −1** (86317, 86327) |
| Scene B, `AEG700_014_1000`, one instance per draw | Three LOD1 sections of 2,706, 6,264 and 498 indices, across three materials, all had **0.211559, +1** (105691, 105700, 105710) | Its single LOD2 section of 1,329 indices had **0.788441, −1** (105722) |
| Pinned cliff, two instances per draw | At EID 57621 the two slots had **0.018761** and **0.105827**, both with **+1** | At EID 57609 the same slots had **0.981239** and **0.894173**, both with **−1** |

The multi-section examples support grouping *after* identifying the placement and its sections. The ridge trace also recorded the same 4,026-index level with either sign across different draws. Neither the sign nor `+0x70` alone identifies an absolute LOD. The shipping capture currently copies the first 80 bytes from each assumed sequential `b4` record. The archived probe resolves `t25` and samples the actual PS binding, which matters for a general inspector. The Stake's available 6.8 m dump verifies only its three LOD0 sections. [Pinned capture values](../build/ridge-acne-audit/lod-weights.log) · [Add-on prop capture](../src/addon.cpp)

### Open-world map blocks and SuperLOD

**All three map tiers can supply native RT instances in the same frame.** In `ER RT.rdc`, a unique retail MSB transform matched 213 native TLAS asset placements from `_00`, 76 from `_01` and 67 from `_02`. Native instance 1 matches `AEG004_005` from `m60_24_18_01`. Instance 0 matches `AEG003_363` from `m60_12_09_02`. These counts cover unambiguous asset placements only. The suffix identifies the owning map tier, whose small, medium and large tiles span 256, 512 and 1,024 m. A parent tile can own ordinary rock assets as well as coarse landscape pieces. [Native capture](../build/rt-world-acceptance/native-er-rt-oracle.json) · [MSB matches](../build/ridge-acne-audit/vanilla-rt-oracle/msb-native-masks-with-param.json) · [Overworld grid reference](https://soulsmodding.com/doku.php?id=er-refmat%3Amap-overview)

**The ground itself can switch between separate FLVER files.** For the same ground footprint in Limgrave, the small map's `m423600` and the two parents' `m24423600` resolve to the same world origin. Each file has three sections, all tagged LOD0. The first two index lists are identical across all three files. The third section has **79,914 → 46,812 → 22,302** indices across `m60_42_36_00`, `m60_21_18_01` and `m60_10_09_02`. Both parents' `TileLoadConfig.MapID` names the small tile. All three placements override to draw row 1000, whose first two boundaries are 256 and 512 m and whose `enableCrossFade` is zero. Matching the third section distinguishes the tile representations even when the transform and the first two sections agree. [Retail face-set hashes](../build/ridge-acne-audit/vanilla-rt-oracle/msb-native-face-culls.json)

**Observed distances.** For `ER RT.rdc`, I matched five-target G-buffer draws with a named pixel shader to retail map sections by SHA-256 of the actual index bytes, then required a placement-origin match within 0.1 m and an unambiguous map tier. Distances below are camera-to-placement-origin distances, the metric used by the add-on's 300 m range check. The table covers the matched sections in this view.

| Map tier | Section draws / distinct origins | Distance to origin | Native TLAS at those origins |
| --- | ---: | ---: | --- |
| Small `_00` | 13 / 4 | 170–386 m | 6 section hashes matched native geometry. The other 7 had no native instance at the origin. |
| Medium `_01` | 25 / 7 | 508–897 m | No native instance at any of the 7 origins. Example raster EID 88955. |
| Large `_02` | 35 / 23 | 865–1,754 m | No native instance at any of the 23 origins. Example raster EID 90619. |

All 73 draws had `b4` fade weight 1.0. No matched origin drew two tiers in this frame. The medium and large distance ranges overlap, and the ridge walk does not follow one terrain footprint across a tile handoff. **The switch distance and whether an individual block handoff pops or fades remain unmeasured.** The binary separately reads `Game.Map.LoadGridDistance` (default 1.0, clamped to 0.5–2.0, getter `0x140e4e040`) and `Game.Map.ActivationFadeTime` (lookup at `0x145a2e28e`). The `SuperLOD` string at `0x141b60b7f` is a material property group containing `LookCamera : FadeStart` and `CrossBillboard : FadeStart`. That reference establishes a material fade path but gives no tile streaming radius.

For the reported 300 m case, every matched medium and large ground origin was already beyond injection range in this frame. Some distant terrain shaders also match the add-on's explicit `[Mb4`, `[3Mask`, `Far_AN` or `cheap_A` exclusions. To attribute a pop to an injected proxy, follow one footprint across a boundary and record its old and new **map/model IDs, raster section, actual TLAS submission and origin**. This also handles merged props whose replacement pieces have different origins. [Capture filter and range check](../src/rt_prop_blas.cpp)

### PC ray tracing quality presets

The five 28-byte rows come from the PC `Gconfig_RaytracingQuality.param` in `Game/param/systemparam/systemparam.parambnd.dcx`. At `0x140b1ce04` the loader supplies the destination base. Its loop at `0x140b18799` calls the converter and advances the destination by `0x1c` per row. The record address is therefore `CSGraphicsConfig + 0x3e4 + 0x1c * rowIndex`. The converter at `0x140b17840` normalizes bytes 0–2 to booleans, skips byte 3 and copies the six remaining dwords bit-for-bit.

| ID / stored name | +00 AO / +01 shadows / +02 unknown | +03 byte | +04 float | +08 int | +0C float | +10 int | +14 penumbraSize | +18 renderDistance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 Disable (Off) | 0 / 0 / 0 | 0 | 1 | 0 | 1 | 0 | 1 | 0.8 |
| 1 Low | 1 / 1 / 1 | 0 | 0.5 | 0 | 0.5 | 0 | 0.2 | 0.8 |
| 2 Middle (Medium) | 1 / 1 / 1 | 0 | 0.75 | 0 | 0.5 | 0 | 1 | 0.9 |
| 3 High | 1 / 1 / 1 | 0 | 1 | 0 | 1 | 0 | 1 | 1 |
| 4 Ultra (Max) | 1 / 1 / 1 | 0 | 2 | 0 | 2 | 0 | 1 | 1 |

Exact payload bytes in file order, grouped every four bytes. Row data starts at file offsets `0xb8`, `0xd4`, `0xf0`, `0x10c` and `0x128`.

```text
         +00      +04      +08      +0C      +10      +14      +18
Disable  00000000 0000803F 00000000 0000803F 00000000 0000803F CDCC4C3F
Low      01010100 0000003F 00000000 0000003F 00000000 CDCC4C3E CDCC4C3F
Middle   01010100 0000403F 00000000 0000003F 00000000 0000803F 6666663F
High     01010100 0000803F 00000000 0000803F 00000000 0000803F 0000803F
Ultra    01010100 00000040 00000000 00000040 00000000 0000803F 0000803F
```

High→Max changes exactly two fields, the floats at `+04` and `+0C`, both from 1 to 2. Their consumers still need tracing before either can be labeled an LOD bias or sampling multiplier. `+18` is the named distance scale and stays at 1 for both. Both integer fields are zero in all five rows, so neither encodes a varying instance cap in this table. [PC ray tracing parameter definition](https://github.com/soulsmods/Paramdex/blob/master/ER/Defs/Gconfig_RaytracingQuality.xml)

### Native RT geometry for terrain and SpeedTree

- **Terrain and rocks.** In `ER RT.rdc`, native instance 116 matches both index streams of `m60_48_36_00 / m483600`, whose beach and ground materials have only LOD0 face sets. The three-tier Limgrave example above also supplies one FLVER level per file. Native LOD0 for a single-level piece and native LOD1 for the multi-level ridge rocks both agree with the FLVER `start_lod` rule. Terrain can already be simplified by the choice of *file* before native BLAS creation. [Native face-set matches](../build/ridge-acne-audit/vanilla-rt-oracle/msb-native-face-cull-results.json)
- **SpeedTree.** Across three captures, 45 native sun-visible instance observations covering 11 authored tree models matched FLVER **LOD1**. The comparison used R16 index hashes, vertex/index counts and section order for 29 opaque trunk sections and 68 cutout sections. The tree raster path blends vertices, and native vertex positions can differ even with matching topology. These observations support the same authored FLVER level for the sampled trees. They establish the source topology but leave the position-generation and refit path as separate questions. [SpeedTree native geometry audit](../build/rt-world-acceptance/authored-speedtree-resident.json) · [Raster vertex measurements](../build/speedtree-capture-audit/measurements.json)
- **Reading the missing view.** The shader queries for a triangle within `0.04 m + 0.015 × camera-to-surface distance` on either side of the raster surface, subject to near-plane clipping. At 10 m the tolerance is 19 cm. A marked pixel means the query found no eligible triangle in that interval. Identifying a coarser mesh requires matching the actual native geometry or showing which tile representation was active. [Missing-view shader](../src/rt_extra_rays.hlsl)

## What this means for injected props

Two mechanisms in the missing-prop path could make transitions more visible. The vanilla ridge trace establishes the raster behavior. Attributing an in-game shadow or AO step to either mechanism requires a capture with injected props.

- **Both levels can occlude at once.** The add-on caches eligible vertex/index ranges and emits ready sections as opaque instances for both sun and AO rays. If both levels reach the TLAS, rays can hit either surface throughout the raster fade. The existing same-origin cleanup retires a section after it stops drawing. The Stake also has three legitimate sections at one origin at full LOD0 weight, so any future LOD selection needs to preserve every section of the selected level. [Mesh key](../src/rt_prop_blas.hpp) · [Placement retention and TLAS emission](../src/rt_prop_blas.cpp)
- **The injection cutoff uses the placement origin.** A large prop's origin can cross the configured range while its nearest surface is still well inside it. A shadow change at that cutoff can occur independently of a raster LOD change. [Range check in `PrepareForTlas`](../src/rt_prop_blas.cpp)

### Proposed debug control and first test

**Pin one prop** and follow it across frames. For the selected placement, show camera distance to both origin and bounds, each raster section and its fade weight, and the sections actually submitted to that frame's TLAS with their native or added source. A stable placement identifier would let the observer turn or move the camera without losing the selection. The existing `rtview instances` colors hits using the instance and primitive indices, so TLAS reordering alone can change a prop's color. The archived probe already reads the per-instance fade at byte 112 of the resolved 208-byte instance record and the pixel shader's dither sign. Its draw filter is specific to the ridge assets. [Archived fade probe](../build/ridge-acne-audit/fade-probe/src/lod_probe.inl) · [Instance debug shader](../src/rt_extra_rays.hlsl)

For a first comparison with existing controls, walk the same path toward and away from the sunlit Stake with `rtview sun-raw`, once with `rtprops off` and once with `rtprops on`. Pause inside the predicted 25–27 m band and watch the shadow edge on the ground. A step that appears only with added props would isolate their contribution. A frame-by-frame comparison of the raster weights and submitted TLAS sections would then distinguish a change of mesh from the loss of an entire placement. [Debug commands](../src/addon.cpp)

### Engine-side debug levers

Disassembly of `2.7.2.0` identifies five clean runtime levers for testing LOD transitions without editing regulation files. Four of them are implemented as opt-in debug controls in [rt_lod_hook.hpp](../src/rt_lod_hook.hpp) / [rt_lod_hook.cpp](../src/rt_lod_hook.cpp) (under **Ray Tracing → LOD debug controls** and remote command `rtlod`; not persisted to INI, zero modification when at defaults):

| Lever | Where in `eldenring.exe` | What it controls | Status / notes |
| --- | --- | --- | --- |
| **Raster LOD distance scale** | Hook `PartsDrawParam::EvalLodCrossFade` (`0x140d459c0`) & `EvalLodHysteresis` (`0x140d45b30`) | Scales effective LOD evaluation distance (`0.25x..4.0x`, `rtlod scale <f>`) | **Implemented** — shifts raster LOD & crossfade switches and shifts which LOD `RtPropBlas` captures |
| **Raster LOD force & crossfade toggle** | Hook `0x140d459c0` & `0x140d45b30` | Force a fixed raster LOD (`Off / LOD0..LOD3`, `rtlod force off\|0..3`) or snap crossfade at `0.5` (`rtlod fade on\|off`) | **Implemented** — isolates crossfade double-draws vs single-level switches in `RtPropBlas` |
| **Native RT BLAS LOD switch (`LOD1..N-1`)** | Call `GXRtBLAS::SetLod` (`0x141ac2c70`) from `RtRangeHook::Detour` on ready `GXRtModelItem*` (`[inst + 0xb0]`) | Live-switches multi-LOD native RT models to coarser BLAS slots (`0 / +1 / +2`, `rtlod rtblas 0\|1\|2`) | **Implemented** — zero extra BLAS build cost; cannot select `LOD0` unless built from `LOD0` |
| **Native RT BLAS `LOD0` opt-in** | Hook `GXRtModelRes::CreateFromFlver` (`0x141aa1410`) to pass `start_lod = 0` | Builds native BLASes starting at `LOD0` instead of `LOD1` for newly loaded multi-LOD models (`rtlod rtlod0 on\|off`) | **Implemented** — applies to models loaded after enabling (e.g. fast travel / zone load); higher VRAM and refit cost |
| **Draw-distance cull scale** | `0x143d88e60` (11 floats) + override flag `0x143d88e5d` | Multiplies `CSLodItem` pop-in/out draw distances globally | Not implemented (separate from LOD level transitions) |
