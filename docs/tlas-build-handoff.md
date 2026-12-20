# Replacing Elden Ring’s TLAS build

**Working in game as of `96d345b`.** With geometry addition enabled, the add-on supplies the expanded instance list to ER’s full TLAS build at ER’s destination GPU address. ER still supplies the base scene and owns the result and scratch buffers. Native AO and sun both traced the added cube with Ray Reconstruction off and `Rays: 0 (game)`. The in-game run recorded **0.12 ms TLAS, 0.00 ms extra, and zero fallbacks**. [In-game results, Experiment 3](rt-plan.md)

The decision at recording time is whether the expanded build fits the **live result and scratch ranges** on the active device. ER can recreate these resources. Its reserved capacity and its current instance count are different quantities.

## 1. Global t64 binding

The serialized global root signature has four descriptor tables. The parameter indices and offsets below are zero-based. All bindings are in register space 0.

| Root parameter | Descriptor ranges | Slots in table |
|---:|---|---:|
| 0 | CBV `b0` at offset 0, `b8–b9` at offsets 1–2 | 3 |
| **1** | **SRV `t64–t66` at offsets 0–2. The TLAS occupies offset 0.** | **3** |
| 2 | UAV `u0–u3` at offsets 0–3 | 4 |
| 3 | Samplers `s0–s15` at offsets 0–15 | 16 |

ER calls `SetComputeRootDescriptorTable(1, base)` before AO. Sun inherits the same binding on the same command list in **all five frames**. For example, in `ER RT.rdc` the table copy is structured chunk 61,797, the bind is 61,818, AO is 62,131, and sun is 62,249. The CBV and output UAV tables change between those dispatches. Chunk numbers here are indices in the structured capture. The corresponding AO and sun GPU event IDs in this capture are 93,357 and 93,362.

**Descriptor ownership has two parts.** Each capture begins with an acceleration-structure SRV in a CPU-only CBV/SRV/UAV heap. Its location resolves to byte zero of that frame’s actual TLAS result resource. During the frame, ER uses `CopyDescriptorsSimple` to populate the shader-visible slot it then binds. Each observed source SRV was already present at capture start. In retail, the TLAS allocation routine creates the associated view at RVA `0x1BF02B5`. The evidence supports a source view owned with the TLAS allocation and a transient visible copy per observed frame. The five individual frames do not establish the visible allocator’s wrap interval.

| Capture | CPU source slot | Shader-visible `t64` slot |
|---|---:|---:|
| ER RT | 32,002 | 41,582 |
| A | 11,458 | 50,606 |
| B | 11,458 | 116,357 |
| Early | 44,229 | 58,315 |
| Visible | 8,578 | 37,407 |

## 2. Readers and postbuild information

| Question | Finding |
|---|---|
| Which raygens executed? | Every capture had exactly two `DispatchRays` calls. The submitted shader records resolved to `GXRayGen_ao` followed by `GXRayGen_dirLightShadow`. A and B also used indirect draw and ordinary compute dispatch. Their command signatures contain no indirect ray dispatch. |
| Could a captured compute shader use `RayQuery`? | Every compute PSO present in these five captures had `cs_6_0` bytecode. Standard inline `RayQuery` starts at SM 6.5. The add-on’s own optional RayQuery views are additional readers when enabled. [DXR shader model requirements](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#rayquery) |
| Any AS copy or standalone postbuild query in those frames? | **Zero** `CopyRaytracingAccelerationStructure` calls and **zero** `EmitRaytracingAccelerationStructurePostbuildInfo` calls across all five. |
| Does the TLAS build attach postbuild descriptors? | All five had `NumPostbuildInfoDescs = 0` and an empty array. In the retail build backend, RVAs `0x1E912BF` and `0x1E912C2` clear the pointer and count directly before the build call at `0x1E912D3`. |

**Retail has a third dispatch path.** RVA `0x1BE9910` tests the radiance-enable byte, `0x1BE993D` loads the `GXRayGen` export, and `0x1BE99D7` calls the same per-effect dispatch helper used for AO and sun. Its raygen traces global `t64` with mask `0x04`. The radiance closest-hit shader can trace a secondary shadow ray through global `t64` with mask `0x02`. A local root argument associated only with a raygen cannot redirect that hit shader. This branch was inactive in all five captures. [Radiance raygen DXIL, local evidence](../build/stage2b-research/GXRayGen.ll) · [Radiance closest-hit DXIL, local evidence](../build/rt-reflections/GXClosestHit_radiance.dxil.ll)

The retail backend also contains AS compact, serialize, and deserialize copy calls at RVAs `0x1E90D24`, `0x1E90DA4`, and `0x1E90E14`. It can issue separate compacted-size and serialization-info queries at `0x1E915C5` and `0x1E91655`. These helpers accept a caller-supplied AS. I could verify their existence, but could not attribute a call on the gameplay TLAS to them. The compute-shader census covers the five captured frames. Retail permutations outside that sample remain unverified.

## 3. Native allocation sizes

The result and scratch columns are **D3D12 resource widths in bytes**, recovered by resolving the build VAs to their resource-creation records. Every build started at byte zero in each resource. Every TLAS was a full `PREFER_FAST_TRACE` build with a zero source VA. The last two columns are separate measurements from `GetRaytracingAccelerationStructurePrebuildInfo` on the local RTX 5090 with the expanded instance count.

| Capture | Native N | ER result | ER scratch | N+1 result required | N+1 scratch required |
|---|---:|---:|---:|---:|---:|
| ER RT | 376 | 303,616 | 3,453,952 | 115,712 | 43,136 |
| A | 272 | 303,616 | 4,444,160 | 84,992 | 31,872 |
| B | 222 | 303,616 | 3,576,832 | 68,864 | 26,112 |
| Early | 311 | 303,616 | 4,682,752 | 96,128 | 35,840 |
| Visible | 394 | 303,616 | 8,867,840 | 120,960 | 45,056 |

**Result capacity.** The retail TLAS object’s constructor initializes a budget of **1,000 instances**, a **1.5× growth factor**, and a **2,000-instance upper limit** starting at RVA `0x1BEF406`. The allocation routine accepts those settings from its caller, submits the configured count for a prebuild query at `0x1BF01D3`, and allocates the result named `TLAS Buffer`. The recorder compares the actual scene count with the current capacity at `0x1BE8C93`. On overflow it calls the growth routine at `0x1BEFBD0`, which applies the configured factor and limit and can recreate the buffer and view. Extra instances appended by the add-on after this check are invisible to ER’s growth decision.

On the RTX 5090, 1,000 instances require 303,488 result bytes, or **303,616** rounded up to 256 bytes. That matches every captured allocation. The same 1,000-instance query on the RX 7900 XT returned **1,467,008** bytes. Both the allocation width and the expanded prebuild requirement must come from the running device. The earlier N-versus-N+1 test compared two *required sizes*. It did not measure ER’s allocated width. [Two-adapter measurements, local evidence](../build/tlas-replacement-audit/prebuild.txt) · [DXR prebuild sizing](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#getraytracingaccelerationstructureprebuildinfo)

**Scratch capacity.** The TLAS and every BLAS build in each frame used the same scratch resource at offset zero. Retail’s scratch helper at `0x1A3D9C0` compares the requested bytes with the cached capacity and rounds a larger request up to 1 KiB. This accounts for a shared buffer whose size can vary independently of the current TLAS count. Preserve the existing BLAS flush and scratch ordering at the TLAS build point.

## 4. Implemented build path and private-TLAS alternatives

**The default for `rtadd dup` and `rtadd cube` is one build.** Preparation queries the device with the expanded count and checks the remaining result and scratch bytes from the live VA offsets. On a matching native full build, the hook copies ER’s description and replaces just `Inputs.InstanceDescs` and `Inputs.NumDescs`. ER’s existing `t64` descriptor then points at the combined scene. Disabling single-build mode or failing the capacity check selects the private second-TLAS path. Regression test 12 traces the cube at 4.25 m through ER’s destination VA and exercises the insufficient-capacity case. [Build interception](../src/rt_blas_batch.cpp) · [Expanded instance preparation](../src/rt_tlas_add.cpp) · [GPU regression](../tests/rt_feature_tests.cpp)

If the design requires an **add-on-owned result**, the two proposed routes have different coverage.

| Route | What Neon would need to own |
|---|---|
| **(a) Redirect the global table entry** | Substitute the AS SRV at ER’s observed copy into a fresh visible slot, matching the native AS and the replacement built for that submission. Preserve `t65`, `t66`, the rest of ER’s heap, and its CPU source view. All shaders reading global `t64`, including native AO and recursive hit shaders, inherit the replacement. Standalone AS copy/query commands carry explicit VAs and would need separate handling if observed. |
| **(b) Route through local `t0, space1`** | The current sun and combined sun/AO variants already accept the private VA. Standalone native AO exits the router before the custom-TLAS block, and export lookup matches the sun family. Add a standalone AO equivalent and resolve it against its own record. Cover every mode that can still run an original raygen. A future radiance pass also needs a solution for its closest-hit reader. [AO and sun routing](../src/rt_raygen_route.cpp) · [Export lookup](../src/rt_pipeline.cpp) |

**Between (a) and (b), I’d choose (b) for an explicitly AO/sun-only private renderer and (a) for a transparent replacement serving ER’s native shaders.** For the present cube or duplicate experiment, the native-address build is simpler than either. For (a), writing a fresh descriptor during ER’s copy avoids overwriting a slot an older GPU submission can still read. For (b), a recorded raygen table embeds a GPU VA, so its upload record and AS storage need the same submission-lifetime discipline. The current TLAS ring rotates through four slots and retires resized buffers by frame age. A ring index or frame number alone does not establish GPU completion or cover a later re-execution of the recorded list. [TLAS slot management](../src/rt_tlas_add.cpp) · [D3D12 descriptor-table versioning](https://learn.microsoft.com/en-us/windows/win32/direct3d12/advanced-use-of-descriptor-tables)

**GPU check.** A standalone DXR test built 394 synthetic instances, then 395, into the same 303,616-byte result buffer. Two raygens read the same global three-SRV table at root parameter 1. A sun-only addition appeared only in sun. Changing its mask to `0x03` made it visible in AO as well. Re-executing the older closed command lists restored the earlier outputs. All 20 ray results matched with the D3D12 debug layer enabled. The test fenced submissions and kept their inputs alive. In-game capture/replay and overlapping submissions with the integrated replacement remain unverified. [GPU results, local evidence](../build/tlas-replacement-audit/results.txt) · [Probe source, local evidence](../build/tlas-replacement-audit/probe.cpp)

## Evidence

The capture investigation used add-on revision `06e34d7`. The integrated build and in-game result are recorded at `96d345b`. The retail `eldenring.exe` file version was `2.7.2.0`, SHA-256 `f9118fea2cfd8fa3901e8060bfadb1552cb2471771ded8a5b662c4e298ffb328`. All executable addresses above are RVAs. The five captures were read with RenderDoc 1.44. The raw extraction, prebuild probe, and GPU test are in the investigating workspace’s ignored build directory. [Compact evidence and RVAs](../build/tlas-replacement-audit/evidence.json) · [Capture extractor](../build/tlas-replacement-audit/capture.py) · [GPU test runner](../build/tlas-replacement-audit/run.ps1)
