<div align="center">

# NVDriver

**Native macOS GPU Driver Stack for Modern NVIDIA GSP-RM GPUs**

*Built over unmodified upstream [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) and [Mesa](https://gitlab.freedesktop.org/mesa/mesa)*

[![macOS](https://img.shields.io/badge/macOS-13%20Ventura%20%E2%86%92%2026%20Tahoe-111827?style=flat-square&logo=apple&logoColor=white)](#compatibility)
[![GPUs](https://img.shields.io/badge/NVIDIA-Turing%20%7C%20Ampere%20%7C%20Ada%20%7C%20Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white)](#compatibility)
[![APIs](https://img.shields.io/badge/APIs-Metal%203%2F4%20%7C%20Vulkan%201.4%20(NVK)%20%7C%20OpenGL%204.6%20(Zink)%20%7C%20AV1%20HW%20Decode-2563EB?style=flat-square)](#architecture)

</div>

---

> [!NOTE]
> NVDriver is under active development. Always keep a working macOS recovery path and backup EFI available before installing kernel extensions.

This repository is the [`xnpty/NVDriver`](https://github.com/xnpty/NVDriver) full-featured fork of NVDriver. Its `master` branch delivers the complete universal macOS 13–26+ stack: **Metal 3 & Metal 4** (`NVMTL4` + tensor lowering), **Tensor Core (HMMA) MPS GEMM, Conv2D & Depthwise** acceleration, **volumetric/raymarching shader compiler optimizations**, **native AV1 hardware decoding (`NVDEC` + `AppleAVD` VideoToolbox bridge)**, a native **Vulkan 1.4 (`Mesa NVK`) + OpenGL 4.6 (`Mesa Zink` / `CGL`)** stack, and all kernel/display/video stability & throughput fixes — while keeping the `mesa/` and `open-gpu-kernel-modules/` submodules **100% clean** via staged out-of-tree patches.

---

## Architecture

```mermaid
flowchart TB
    subgraph Apps["Applications & Frameworks"]
        A1["Metal 3 / Metal 4 & CoreML / MPS"]
        A2["Vulkan 1.4 / DXVK / vkd3d"]
        A3["OpenGL 4.6 / SDL / Minecraft"]
        A4["VideoToolbox / AppleGVA / Safari / Chromium / AirPlay"]
    end

    subgraph Userspace["Userspace Drivers"]
        U1["NVMTLDriver.bundle<br/>Metal 3/4 • AIR → NIR → NAK • BAR1 Shaders • Tensor GEMM & Conv2D"]
        U2["Mesa NVK 1.4 + Zero-Copy IOSurface WSI<br/>nvkmd_darwin"]
        U3["Mesa Zink + CGL Interposer"]
        U4["NVVADriver.bundle & AppleAVD Bridge<br/>AV1 / HEVC / H.264 / VP9"]
    end

    subgraph Kernel["macOS Kernel Extensions"]
        K1["Apple IOAcceleratorFamily2 & AppleAVD"]
        K2["NVGeForce.kext<br/>NVSharedUserClient ABI v2 • Warm VASpace Pool • NVDEC AV1/H.264/HEVC/VP9 • NVAppleAVD"]
        K3["NVRMOpen.kext<br/>NVRMOpenKPI v20 • P0 Perf Boost • TGP Bridge • NVKMS Alloc Cache"]
        K4["Unmodified OGKM / GSP-RM + Out-of-Tree Patches"]
    end

    A1 --> U1 --> K1
    A2 --> U2 --> K1
    A3 --> U3 --> U2
    A4 --> U4 --> K1
    K1 --> K2 --> K3 --> K4
```

---

## Core Components

| Module | Path | Responsibilities |
|---|---|---|
| **NVRMOpen** | `src/kernel-darwin/nvrm-os` | GSP-RM core, PCI/ReBAR management, firmware loader, 6 out-of-tree OGKM stability/display patches, Dekker-locked RM P0 Perf Boost, opt-in notebook TGP bridge (`nvrmtgp=1`), and `gNvkmsAllocCache` |
| **NVGeForce** | `src/kernel-darwin/nvgeforce` | Darwin `IOGraphicsAccelerator2` implementation, command queues, VRAM/GART paging, 4-slot warm user VASpace pool, `NVSharedUserClient` ABI v2, H.264 LTR/MMCO fixes, **NVDEC `0xC7B0`/`0xC9B0` AV1 decoder**, and **`NVAppleAVD`** native VideoToolbox AV1 bridge |
| **NVMTLDriver** | `src/userspace/nvmtl` | **Metal 3 & Metal 4 (`NVMTL4.mm`)** userspace plugin, `kMmeAccumulate64`, CPU encode optimizations (cached transient slabs, dirty argument tables, unused attachment elision), tiered direct BAR1 WC shader slabs on ReBAR GPUs, macOS 26+ `CA_BACKDROP_SCALE=1` fix, and **Tensor Core (HMMA) MPS GEMM (`NVMTLTensorGemm`) + Conv2D & Depthwise (`NVMTLTensorConv`)** accelerators |
| **NVAir2Nak** | `src/userspace/nvair2nir` | AIR → NIR → NAK compiler pipeline with **Metal 4 tensor lowering (`air_lower_tensor.cpp`)**, **single-entry CFG region coalescing & constant `pow`/`powr` specialization** (for high-FPS volumetric/raymarching shaders), 7 out-of-tree Mesa NAK patches, wide `load_global_nv` legalization, and async GCD `.nvsass` shader disk cache |
| **NVVADriver** | `src/userspace/nvva` | AppleGVA / VideoToolbox acceleration for **AV1**, H.264 (including dithering pass-through & multi-command queries), HEVC, and VP9 decode (`NVDEC`) plus H.264/HEVC encode (`NVENC`) |
| **NVK + Zink** | [`src/userspace/nvk`](./src/userspace/nvk/README.md) | Native Vulkan 1.4 (`Mesa NVK`) ICD + zero-CPU-copy Metal/IOSurface WSI + OpenGL 4.6 (`Mesa Zink` & `CGL`) built on `nvkmd_darwin` over `IOAccelerator` (zero `NVRMUserClient` bypass) |

---

## Key Enhancements Integrated in `master`

| Area | Highlights |
|---|---|
| **Metal 4 & Tensor Lowering** | Full macOS 26+ Metal 4 userspace implementation (`NVMTL4.mm`: `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4ArgumentTable`, `MTL4Render/ComputeCommandEncoder`, `MTL4Compiler`, `MTL4MachineLearningCommandEncoder`), `air_lower_tensor.cpp` (`MTL4Tensor` lowering), `kMmeAccumulate64` MME macro, and CPU encode fast paths (cached transient command slabs, dirty argument-table tracking, unused render-pass attachment elision) |
| **Tensor Core MPS GEMM & Conv2D / Depthwise** | Runtime-hooked `simdgroup_matrix` (HMMA) FP16 / Dual-Half FP32 / opt-in TF32 accelerator for `MPSMatrixMultiplication` & `MPSNDArrayMatrixMultiplication` (`NVMTLTensorGemm.mm`) plus self-verifying, hardware-timed vectorized FP32, Depthwise 2D, and Tensor Core Conv2D dispatch (`NVMTLTensorConv.mm` + `NVMTLTensorConv.metal`) with zero link-time MPS dependency |
| **Volumes & Shader FPS Compiler Optimizations** | Single-entry CFG sub-region coalescing (`air_cfg_structurize.cpp`), widened constant-exponent `pow`/`powr` specialization (`air_lower_compute.cpp`), dominator-tree fragment bounds-check hoisting & pre-vectorized global loads, cost-gated LDSM.X2/X4 coalescing, constant-scratch-to-rodata promotion, OpenCL image-write format specialization & inline dispatch, and automatic stale `.nvsass` cache pruning |
| **Native AV1 HW Decode (`NVAV1` — up to 4K/8K 10-bit)** | Full kernel-side AV1 OBU parser (including spec-accurate non-uniform tile row bounds, duplicate forward-ref & `delta_frame_id` handling, signed film grain chroma with dual rotating display slots), destination IOSurface GPU VA caching, overlapped Copy Engine detile copies, `IOSurface` write locking, packed 10-bit (`p420`/`pf20`) support for 2K/4K 10-bit playback, and damaged-frame/sleep recovery via native `NVAppleAVD` VideoToolbox bridge ported from [xnpty/NVAV1](https://github.com/xnpty/NVAV1) |
| **Vulkan 1.4 & OpenGL 4.6** | `nvkmd_darwin` over `NVSharedUserClient` ABI v2 (`NVRMOpenKPI` v20); zero-copy IOSurface WSI; Write-Combined BAR1 mapping (`~6.2 ns`); `VK_EXT_host_image_copy`; OpenGL 4.5/4.6 DSA/MDI; dynamic `NSOpenGLContext` view reparenting (`RenderPearl`/SDL3/Minecraft 26.3+); `VK_ERROR_DEVICE_LOST` reset recovery |
| **Video & AirPlay** | H.264 long-term references (`LTR`), MMCO 1–6, RPLM op 2, `gaps_in_frame_num`, mid-stream PPS, flexible NV12 sizing (eliminates AirPlay/WebRTC green screen); AppleGVA H.264 dithering pass-through & multi-command handling |
| **OGKM Out-of-Tree Patches** | 6 stability & display patches (timer teardown, FIFO RPC cleanup, `NotifShare` locking, RG semaphore vblank interrupts, EVO pushbuffer free-space accounting, eDP panel power across first modeset) staged automatically by `tools/build_ogkm_core.py` |
| **Mesa NAK & `nvair2nir`** | 7 NAK correctness/optimization patches staged by `tools/build_mesa_nak.py`; `split_wide_global_nv_load` pre-NAK legalization; single-buffer POSIX I/O + background GCD `.nvsass` shader disk cache + auto-prune |
| **NVMTL Compositor, Fixes & Startup** | Scoped render/copy/compute barriers & pre-baked channel init slices; VRAM shadow for `ShaderWrite` linear sysmem IOSurfaces (eliminates VideoToolbox PCIe write storms); 512-entry LRU render PSO cache & `vsUsesBaseDraw` elision; batched mipgen (`2.0×–3.5×` faster Cube/Array/3D); pressure-tiered resource pools & idle trim; macOS 26+ WindowServer `CA_BACKDROP_SCALE=1` fix; nil pipeline label guard; tiered (`1 → 4 → 16 MiB`) direct BAR1 WC shader slabs |
| **Kernel Performance, VRAM Parking & Power** | Bucketed standalone VRAM parking & background deferred reaper; hysteresis VRAM pressure tiers on `NVSharedStatusPage`; 4 MiB Turing+ suballoc slabs; Blackwell membar skip; 4-slot warm user VASpace pool; Dekker-locked RM P0 Perf Boost + Rated TDP floor + PM resume recovery; opt-in notebook TGP bridge (`nvrmtgp=1`); `gNvkmsAllocCache` per-flip cache; leaner `NVSegmentResourceList` (`kInlineGroups = 16`) |

---

## Compatibility

- **macOS:** Ventura 13 → Sonoma 14 → Sequoia 15 → Tahoe 26+
- **Hardware:** GSP-RM NVIDIA GPUs (x86_64 Hackintosh / eGPU / PCIe systems)

| Architecture | Chip Families | Metal 3 / 4 | Vulkan 1.4 (`NVK`) | OpenGL 4.6 (`Zink`) | AV1 HW Decode | Tensor GEMM & Conv2D |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Turing** | `TU10x` / `TU11x` | Supported | Supported | Supported | — | `TU10x` only |
| **Ampere** | `GA10x` | Supported | Supported | Supported | Supported | Supported |
| **Ada Lovelace** | `AD10x` | Supported | Supported | Supported | Supported | Supported |
| **Blackwell** | `GB10x` / `GB20x` | Supported | Supported | Supported | Supported | Supported |

---

## Configuration

### Boot Arguments

| Argument | Description |
|---|---|
| `-nvrmoff` | Disable `NVRMOpen.kext` completely |
| `-nvrmdbg` | Enable verbose debug logging (Debug builds) |
| `-nvnomtl` | Disable NVIDIA graphics acceleration (equivalent to per-GPU `disable-metal` property) |
| `nvrmbar1=max` / `nvrmbar1=<MiB>` | Resize PCIe BAR1 at boot (`<MiB>` power of two; requires Above 4G Decoding + Resizable BAR in BIOS) |
| `nvrmboost=0` / `nvrmboost=apps` | Disable RM P0 Perf Boost, or restrict boosting to non-admin app workloads (default: enabled on AC) |
| `nvrmtgp=1` | Opt-in notebook TGP unlock via RM internal PMGR bridge for laptops lacking macOS ACPI PRH tables |

### Runtime Environment Variables

| Variable | Description |
|---|---|
| `NVMTL_SYNC_SHADER_CACHE=1` | Force synchronous `.nvsass` shader disk cache writes (default: asynchronous background GCD queue) |
| `NVMTL_BACKDROP_SCALE_WORKAROUND=0` | Disable the macOS 26+ WindowServer `CA_BACKDROP_SCALE=1` partial-backdrop workaround |
| `NVMTL_NVGEMM=0` | Disable Tensor Core `MPSMatrixMultiplication` acceleration |
| `NVMTL_NVGEMM_FP32=dual\|tf32\|off` | Select FP32 Tensor GEMM precision mode (`dual` default, `tf32` opt-in high-throughput mode) |
| `NVMTL_NVGEMM_F16ACC=1` | Enable FP16 accumulation fast path for FP16 GEMM workloads |
| `NVMTL_NVCONV=0` | Disable Tensor Core & vectorized Conv2D / Depthwise MPS acceleration |
| `NVMTL_NVCONV_TF32=0..3` | Control Conv2D HMMA tolerance tier (`0` strict FP32 only, `3` default relaxed FP16-in/FP32-acc with locked epilogue verification) |

---

## Building Native Vulkan (`NVK`) & OpenGL 4.6 (`Zink` + `CGL`)

```sh
# Builds Mesa NVK 1.4 ICD, Metal/IOSurface WSI, Mesa Zink, and CGL interposer
# Requires NVMesaNAK static libs (tools/build_mesa_nak.py) and Python 3 (mako, pyyaml)
tools/build_nvk_stack.sh --python /path/to/python3
```

Launcher scripts are provided in `src/userspace/nvk/bin/`:

```sh
src/userspace/nvk/bin/run-vulkan-nvk <vulkan-app>
src/userspace/nvk/bin/run-opengl-zink <opengl-app>
src/userspace/nvk/bin/run-minecraft-nvk <minecraft-cmd>
```

For full architecture notes and verification test suites, see [`src/userspace/nvk/README.md`](./src/userspace/nvk/README.md).

---

## Installation

Add the following kexts to OpenCore `EFI/OC/Kexts` (`Kernel → Add`) in **this exact order**:

1. `Lilu.kext`
2. `AMFIAnchor.kext`
3. [`NVDriverAnchor.kext`](./assets/NVDriverAnchor.zip)

<details>
<summary><strong>Installation, Recovery & Uninstall Instructions</strong></summary>

#### Build / Package from This Fork
- Build `NVDriver.xcodeproj` (`Release` configuration) from this repository, or obtain a build package from [`xnpty/NVDriver` Releases](https://github.com/xnpty/NVDriver/releases).
- Place the built archive alongside [`NVDriver.command`](./NVDriver.command) and choose **2 - Offline** when prompted so you install **this fork's** binaries directly.

#### Fresh Install from macOS Recovery
1. Copy `NVDriver.command` and your build archive from this fork to your installer USB drive or EFI partition.
2. Complete macOS installation until `macOS Installer` disappears from the OpenCore boot picker, then boot into **Recovery**.
3. Open **Utilities → Terminal**, inspect volumes with `ls /Volumes`, and run:
   ```sh
   bash /Volumes/<VolumeName>/NVDriver.command
   ```
4. Select **2 - Offline**, choose the target macOS volume, confirm installation, and reboot to finish Setup Assistant.

#### Install or Update from macOS
```sh
bash NVDriver.command
```
Select **2 - Offline** with your build archive from this fork. If prompted for extension approval, open **System Settings → Privacy & Security** and click **Allow**.

#### Uninstall
```sh
bash NVDriver.command --uninstall
```
Confirm the target volume and restart once complete.

</details>

---

## Repository Branches

<details>
<summary><strong>View All Maintained Branches in This Fork</strong></summary>

| Branch | Scope | Status |
|---|---|---|
| `master` / `feat/all-in-one` | Complete universal macOS 13–26+ stack: Metal 3/4, Tensor Core GEMM & Conv2D/Depthwise, Volumes/Shader FPS compiler opts, Native AV1 HW Decode, Native Vulkan 1.4 (`NVK`) + OpenGL 4.6 (`Zink`/`CGL`), and all kernel/video/display fixes | Primary |
| `feat/av1-hw-decode` | Native AV1 hardware decode via NVDEC `0xC7B0`/`0xC9B0` + `AppleAVD` VideoToolbox bridge | Integrated |
| `feat/native-nvk-zink` | Native Vulkan 1.4 (`NVK`) + OpenGL 4.6 (`Zink`/`CGL`) over `nvkmd_darwin` | Integrated |
| `fix/video-h264-airplay-gva` | H.264 AirPlay/WebRTC LTR/MMCO + AppleGVA dithering fixes | Integrated |
| `fix/ogkm-stability-display-patches` | Out-of-tree OGKM stability & display patch series | Integrated |
| `feat/nak-patches-and-nvair-perf` | Out-of-tree Mesa NAK patches, wide `load_global_nv` split, async shader cache | Integrated |
| `feat/nvmtl-macos26-fixes-and-perf` | macOS 26+ backdrop fix, nil label guard, BAR1 shader slabs, single-pass metallib | Integrated |
| `perf/kernel-vaspace-p0-flip` | Warm VASpace pool, RM P0 perf boost, opt-in TGP bridge, NVKMS alloc cache | Integrated |
| `feat/nvmtl-tensor-gemm` | Tensor Core (HMMA) MPS GEMM accelerator | Integrated |
| `local/rtx4050-full` | Full RTX 4050 tuning snapshot | Archive |
| `local/mac27-upstream-20261228` | macOS 27.x experimental stack | Experimental |
| `feat/gl-cl-userspace-opt` / `feat/stability-perf-fixes` | Historical userspace optimization snapshots | Archive |

</details>

---

## Credits

- **[xnpty](https://github.com/xnpty)** — fork maintainer; Metal 4 (`NVMTL4` + tensor lowering) integration, Tensor Core (HMMA) MPS GEMM & Conv2D/Depthwise accelerators, volumetric/raymarching shader compiler optimizations, Native Vulkan 1.4 (`NVK` / `nvkmd_darwin`) & OpenGL 4.6 (`Zink` / `CGL`) stack, Native AV1 NVDEC hardware decoder & `AppleAVD` VideoToolbox bridge, AirPlay/WebRTC H.264 LTR/MMCO & AppleGVA fixes, OGKM & Mesa NAK out-of-tree patch series, and macOS 13–26+ kernel/Metal performance optimizations
- **[lzhoang2801](https://github.com/lzhoang2801)** — original NVDriver creator, core architecture, and Metal/GSP-RM foundation
- **[NVIDIA](https://www.nvidia.com)** — [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- **[Mesa](https://gitlab.freedesktop.org/mesa/mesa)** — `NIR`, `NAK`, `NIL`, `NVK`, and `Zink`
- **[Acidanthera](https://github.com/acidanthera)** — [MacKernelSDK](https://github.com/acidanthera/MacKernelSDK) and [Lilu](https://github.com/acidanthera/Lilu)
- **[b00t0x](https://github.com/b00t0x)** — [AMFIAnchor](https://github.com/b00t0x/AMFIAnchor)
- **[mickys/nvenc](https://github.com/mickys/nvenc/tree/1e91845d6f37d8bce671d62c14f4390324da3659)** — HEVC/VP9 decoding and NVENC bitstream setup
- **[xnpty/NVAV1](https://github.com/xnpty/NVAV1/tree/054161842b89db1a8b5f3861b0df3ab837d75102)** — AV1 hardware decoding (`NVDEC 0xC7B0`/`0xC9B0`+) and the native `AppleAVD` VideoToolbox bridge
- **[Apple](https://www.apple.com)** — macOS
