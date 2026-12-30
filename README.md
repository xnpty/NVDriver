# NVDriver (`xnpty` Fork)

A macOS GPU driver stack for modern GSP-RM NVIDIA GPUs, built over unmodified upstream [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) and [Mesa](https://gitlab.freedesktop.org/mesa/mesa) (`NIR` / `NAK` / `NIL` / `NVK` / `Zink`).

This fork's `master` branch integrates all verified universal macOS 13–26+ fixes, performance optimizations, Tensor Core MPS acceleration, and the native Vulkan 1.4 (`NVK`) + OpenGL 4.6 (`Zink` + `CGL`) stack on top of upstream [`lzhoang2801/NVDriver`](https://github.com/lzhoang2801/NVDriver) while keeping both `mesa/` and `open-gpu-kernel-modules/` submodules 100% unmodified.

> [!NOTE]
> NVDriver is under active development. Use at your own risk and keep a working recovery path available.

## Components

| Component | Role |
|---|---|
| `NVRMOpen.kext` | GSP-RM core, PCI/BAR management, firmware loader, 6 out-of-tree OGKM stability/display patches, RM P0 Perf Boost, opt-in notebook TGP bridge (`nvrmtgp=1`), and NVKMS allocation cache |
| `NVGeForce.kext` | Darwin accelerator, command queues, VRAM/GART paging, warm user VASpace pool, H.264 LTR/MMCO video decoder fixes, and `NVSharedUserClient` ABI v2 for `nvkmd_darwin` |
| `NVMTLDriver.bundle` | Metal userspace plugin, AIR-to-NAK shader compiler (7 out-of-tree Mesa NAK patches + async `.nvsass` disk cache), direct BAR1 WC shader slabs, macOS 26+ backdrop fix, and Tensor Core (HMMA) MPS GEMM accelerator |
| `NVVADriver.bundle` | AppleGVA and VideoToolbox support for H.264 (including dithering pass-through / multi-command), HEVC, and VP9 decoding (NVDEC) and H.264/HEVC encoding (NVENC) |
| Native Vulkan 1.4 & OpenGL 4.6 (`src/userspace/nvk/`) | Mesa `NVK` 1.4 ICD + zero-CPU-copy Metal/IOSurface WSI + Mesa `Zink` / `CGL` OpenGL 4.6 bridge routed cleanly through `nvkmd_darwin -> IOAccelerator -> NVGeForce -> NVRMOpenKPI` ([details](./src/userspace/nvk/README.md)) |

## What's Added in This Fork (`master`)

- **Native Vulkan 1.4 (`NVK`) & OpenGL 4.6 (`Zink` + `CGL`)** ([PR #80](https://github.com/lzhoang2801/NVDriver/pull/80)):
  - Full `nvkmd_darwin` backend over `IOAccelerator` + `NVSharedUserClient` ABI v2 (`NVRMOpenKPI` v20) — zero `NVRMUserClient` bypass and zero submodule rewrites.
  - Zero-CPU-copy Metal/IOSurface presentation WSI, Write-Combined BAR1 memory mapping, `VK_EXT_host_image_copy`, full OpenGL 4.5/4.6 DSA/MDI support, dynamic `NSOpenGLContext` view reparenting (`RenderPearl`/SDL3/Minecraft 26.3+), and GPU reset recovery.
- **Video / AirPlay / AppleGVA Fixes** ([PR #86](https://github.com/lzhoang2801/NVDriver/pull/86)):
  - H.264 long-term reference (`LTR`), MMCO 1–6, RPLM op 2, `gaps_in_frame_num`, mid-stream PPS, and flexible NV12 surface sizing (fixes AirPlay / WebRTC green screen).
  - AppleGVA H.264 dithering pass-through and multi-command query handling.
- **Out-of-Tree OGKM & Mesa NAK Patch Series** ([PR #87](https://github.com/lzhoang2801/NVDriver/pull/87), [PR #88](https://github.com/lzhoang2801/NVDriver/pull/88)):
  - 6 OGKM stability/display patches staged automatically by `tools/build_ogkm_core.py`.
  - 7 Mesa NAK correctness/optimization patches staged automatically by `tools/build_mesa_nak.py`, plus `split_wide_global_nv_load` and fast POSIX I/O + async GCD `.nvsass` shader disk caching in `nvair2nir`.
- **NVMTL Fixes, Startup & Tensor Core Performance** ([PR #89](https://github.com/lzhoang2801/NVDriver/pull/89), [PR #91](https://github.com/lzhoang2801/NVDriver/pull/91)):
  - macOS 26+ WindowServer `CA_BACKDROP_SCALE=1` workaround for QuartzCore partial-backdrop edge bleed, nil pipeline label guard, single-pass metallib enumeration, and tiered (`1 -> 4 -> 16 MiB`) direct BAR1 WC shader slabs on ReBAR GPUs.
  - Self-contained Tensor Core (`simdgroup_matrix` / HMMA) accelerator for Apple `MPSMatrixMultiplication` and `MPSNDArrayMatrixMultiplication` (Turing `TU10x`+, Ampere, Ada, Blackwell).
- **Kernel Throughput & Power Management** ([PR #90](https://github.com/lzhoang2801/NVDriver/pull/90)):
  - 4-slot background-refilled warm user VASpace pool for faster Metal/Vulkan app startup.
  - Race-free Dekker-locked RM P0 Perf Boost + Rated TDP floor (auto-clears on idle or battery), opt-in notebook TGP bridge (`nvrmtgp=1`), `gNvkmsAllocCache` per-flip allocation cache, and leaner `NVSegmentResourceList` inline heap footprint.

## Compatibility

NVDriver is compatible with macOS Ventura 13 up to macOS Tahoe 26+.

Supported GSP-RM NVIDIA GPU architectures:

| Architecture | Chip Families |
|---|---|
| Turing | `TU10x` / `TU11x` |
| Ampere | `GA10x` |
| Ada Lovelace | `AD10x` |
| Blackwell | `GB10x` / `GB20x` |

## Boot Arguments & Runtime Knobs

### Boot Arguments

- `-nvrmoff` — disable `NVRMOpen`
- `-nvrmdbg` — enable debug logging (Debug builds)
- `-nvnomtl` (or the per-GPU `disable-metal` property) — disable NVIDIA graphics acceleration
- `nvrmbar1=max` or `nvrmbar1=<MiB>` (power of two) — resize BAR1 at boot (requires Resizable BAR and Above 4G Decoding in firmware)
- `nvrmboost=0` or `nvrmboost=apps` — disable RM P0 Perf Boost, or restrict it to non-admin app workloads (enabled by default on AC)
- `nvrmtgp=1` — opt-in notebook TGP mode configuration via RM internal bridge for laptops lacking macOS ACPI PRH tables

### Userspace Environment Variables

- `NVMTL_SYNC_SHADER_CACHE=1` — force synchronous `.nvsass` shader disk cache writes
- `NVMTL_BACKDROP_SCALE_WORKAROUND=0` — disable the macOS 26+ WindowServer `CA_BACKDROP_SCALE=1` workaround
- `NVMTL_NVGEMM=0` — disable Tensor Core `MPSMatrixMultiplication` acceleration
- `NVMTL_NVGEMM_FP32=dual|tf32|off` — select FP32 Tensor GEMM mode (`dual` default, `tf32` opt-in fast mode)
- `NVMTL_NVGEMM_F16ACC=1` — enable FP16 accumulation fast path for FP16 GEMM

## Building Native Vulkan (NVK) & OpenGL 4.6 (Zink + CGL)

```sh
# Build NVK Vulkan 1.4 ICD, Metal/IOSurface WSI, Zink OpenGL 4.6, and CGL bridge
tools/build_nvk_stack.sh --python /path/to/python3
```

Launcher wrappers are provided under `src/userspace/nvk/bin/` (`run-vulkan-nvk`, `run-opengl-zink`, `run-minecraft-nvk`). See [`src/userspace/nvk/README.md`](./src/userspace/nvk/README.md) for architecture details and verification suites.

## Fork Branches

| Branch | Purpose |
|---|---|
| `master` / `feat/all-in-one` | Integrated universal macOS 13–26+ stack combining all 7 verified PRs above |
| `feat/native-nvk-zink` | Native Vulkan 1.4 (NVK) + OpenGL 4.6 (Zink/CGL) over `nvkmd_darwin` ([PR #80](https://github.com/lzhoang2801/NVDriver/pull/80)) |
| `fix/video-h264-airplay-gva` | H.264 AirPlay/WebRTC LTR/MMCO + AppleGVA dithering fixes ([PR #86](https://github.com/lzhoang2801/NVDriver/pull/86)) |
| `fix/ogkm-stability-display-patches` | Out-of-tree OGKM stability & display patch series ([PR #87](https://github.com/lzhoang2801/NVDriver/pull/87)) |
| `feat/nak-patches-and-nvair-perf` | Out-of-tree Mesa NAK patches, wide `load_global_nv` split, async shader cache ([PR #88](https://github.com/lzhoang2801/NVDriver/pull/88)) |
| `feat/nvmtl-macos26-fixes-and-perf` | macOS 26+ backdrop fix, nil label guard, BAR1 shader slabs, single-pass metallib ([PR #89](https://github.com/lzhoang2801/NVDriver/pull/89)) |
| `perf/kernel-vaspace-p0-flip` | Warm VASpace pool, RM P0 perf boost, opt-in TGP bridge, NVKMS alloc cache ([PR #90](https://github.com/lzhoang2801/NVDriver/pull/90)) |
| `feat/nvmtl-tensor-gemm` | Tensor Core (HMMA) MPS GEMM accelerator ([PR #91](https://github.com/lzhoang2801/NVDriver/pull/91)) |
| `feat/av1-hw-decode` | Native AV1 hardware decode via NVDEC + AppleAVD VideoToolbox bridge |
| `local/rtx4050-full` | Full RTX 4050 experimental branch (includes Tensor Conv2D/Depthwise + VRAM parking) |
| `local/mac27-upstream-20261228` | macOS 27.x experimental stack (Metal 4, RT, Liquid Glass v4, Tensor Conv/GEMM) |
| `feat/gl-cl-userspace-opt` / `feat/stability-perf-fixes` | Archived userspace GL/CL & Tensor Conv tuning snapshots |

## Installation

Add these kexts to OpenCore `EFI/OC/Kexts` (`Kernel -> Add`) in this exact order:

1. `Lilu.kext`
2. `AMFIAnchor.kext`
3. [`NVDriverAnchor.kext`](./assets/NVDriverAnchor.zip)

### Download

- **Online:** Download [NVDriver.command](./NVDriver.command).
- **Offline:** Extract the Release or Debug ZIP from [Upstream Releases](https://github.com/lzhoang2801/NVDriver/releases/latest) or build from source. Choose **2 - Offline** when prompted.

### Fresh install from Recovery

1. Prepare your USB installer and copy the script or the extracted files to the USB drive or EFI partition.
2. Install macOS. When `macOS Installer` disappears from the OpenCore boot menu, boot into Recovery.
3. Open **Utilities → Terminal**. Run `ls /Volumes` to find your USB volume or EFI partition (mount EFI first). For a volume named `Onn`, run:
   ```sh
   bash /Volumes/Onn/NVDriver.command
   ```
4. Select the macOS installation and confirm the target.
5. Restart into the selected macOS installation and complete Setup Assistant.

### Install or update from macOS

In Terminal, run `bash ~/Downloads/NVDriver.command` or use the path where you saved the script. Enter your administrator password when prompted.
If macOS prompts for extension approval, open **System Settings -> Privacy & Security** and click **Allow**.

### Uninstall

Run `bash NVDriver.command --uninstall` from macOS or Recovery. Confirm the target and restart when finished.

## Credits

- [lzhoang2801](https://github.com/lzhoang2801/NVDriver) for upstream NVDriver
- [Apple](https://www.apple.com) for macOS
- [NVIDIA](https://www.nvidia.com) for [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) for `NIR`, `NAK`, `NIL`, `NVK`, and `Zink`
- [Acidanthera](https://github.com/acidanthera) for [MacKernelSDK](https://github.com/acidanthera/MacKernelSDK) and [Lilu](https://github.com/acidanthera/Lilu)
- [b00t0x](https://github.com/b00t0x) for [AMFIAnchor](https://github.com/b00t0x/AMFIAnchor)
- [mickys/nvenc](https://github.com/mickys/nvenc/tree/1e91845d6f37d8bce671d62c14f4390324da3659) for HEVC and VP9 decoding and NVENC bitstream setup
