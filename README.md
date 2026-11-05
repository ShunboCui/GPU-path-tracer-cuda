# Simple CUDA GPU Path Tracer

A minimal, standalone CUDA C++ path tracer. It loads a glTF model (default: DamagedHelmet) and path traces it on a ground plane. No CURAND, OptiX, OpenGL, or third-party rendering libraries are required.

## Requirements

- NVIDIA GPU and NVIDIA driver
- CUDA Toolkit with `nvcc`
- On Windows, a supported Visual Studio C++ build toolchain (open an x64 Native Tools / Developer Command Prompt so `nvcc` can find MSVC)

For GeForce RTX 50-series GPUs such as RTX 5070, use a CUDA Toolkit version with native Blackwell support (CUDA 12.8 or newer) and `-arch=sm_120`. NVIDIA lists RTX 5070 as compute capability 12.0: https://developer.nvidia.com/cuda/gpus

## Compile on Windows

Open the **x64 Native Tools Command Prompt for Visual Studio** (or a terminal where both `nvcc` and MSVC `cl.exe` are on PATH), change to this folder, and run:

```bat
nvcc -O3 -std=c++17 -arch=sm_120 gpu_path_tracer.cu -o gpu_path_tracer.exe
```

## Textures: tiled files and the simulated GPU pool

Textures are no longer decoded from JPG at render time. They are converted offline into tiled,
mip-mapped `.ttx` files (128x128 tiles with a 1-texel wrapped border, layout in `ttx_format.h`):

```bat
toolsuild_tools.bat
tools\convert_textures.bat
```

The renderer reads `tiled/<image name>.ttx` and treats them as virtual textures:

- **Tile pool** = the simulated GPU memory. A fixed-size device buffer of tile slots, sized by
  `--tex-budget-mb` (default 32 MiB; the helmet's textures total 112 MiB; `0` = everything fits).
- **Page table** maps (texture, mip, tile) to a pool slot or -1 (not resident).
- **Sampling** is done in the kernel (no hardware textures): own tile addressing, bilinear/trilinear
  filtering, sRGB decode per texel.
- **Mip selection** uses a ray cone (pixel spread, grown at every bounce), so distant/indirect hits use coarse mips.
- **Fallback**: if the wanted tile is missing, the sampler walks up to coarser mips. The single-tile tail of every
  mip chain is always resident, so a lookup always succeeds.
- **Miss feedback**: every lookup counts the tile it wanted (hit or miss) in a per-page device counter. After the
  render the host prints the working set per mip, how much of it is not resident, and the hottest missing tiles,
  i.e. exactly what a loader would fetch first.
- **Streaming**: the render is split into passes (`--passes`). Between passes the CPU (`TileStreamer`) reads the
  tiles the kernel wanted but did not find from the `.ttx` files, most-used first, up to `--tex-load-tiles` per
  pass (the simulated disk/PCIe budget), copies them into free pool slots, evicts least-recently-used tiles when
  the pool is full (tiles used in the current pass and the always-resident tail are never evicted) and uploads
  the new page table. The kernel never touches the disk.
- **Accumulation**: pass results are summed on the GPU, so samples taken while tiles were still missing stay in
  the average. `--discard-passes K` leaves the first K passes out of the final image, and `--compare` renders the
  same passes with every tile resident and prints the PSNR (accumulated, per pass, with and without discarding).
- The initial residency is the always-resident tail plus a deterministic random subset up to the budget
  (`--tex-initial random`, default) or the tail only (`--tex-initial tail`).

## Run

Default (800 x 450, 32 samples per pixel, `DamagedHelmet.gltf`, 32 MiB texture pool):

```bat
gpu_path_tracer.exe
```

Arguments: width, height, samples per pixel, output base name, glTF path, optional view direction (three numbers,
from the model towards the camera), then options:

```bat
gpu_path_tracer.exe 1280 720 64 my_render DamagedHelmet.gltf 0.35 0.15 1 --tex-budget-mb 8
```

| Option | Meaning |
|---|---|
| `--tex-budget-mb N` | Tile pool size in MiB (0 = unlimited, full residency = reference render) |
| `--tex-lod-bias F` | Added to the selected mip level |
| `--tiled-dir DIR` | Directory with the `.ttx` files (default `tiled/`) |
| `--passes N` | Split the samples into N passes (default 1) |
| `--tex-load-tiles N` | Tiles the streamer may load between passes (0 = streaming off, default) |
| `--tex-initial random\|tail` | Initial residency: random fill (default) or only the always-resident tail |
| `--discard-passes K` | Leave the first K passes out of the final image |
| `--compare` | Also render with full residency and print PSNR per pass |

Example, tiles streamed in over 8 passes, compared against full residency:

```bat
gpu_path_tracer.exe 800 450 64 stream --passes 8 --tex-initial tail --tex-load-tiles 64 --compare --discard-passes 2
```

The program writes `<base>.png`, `.bmp` and `.ppm` and prints load/tile-fill/BVH/upload/render timings plus
tile lookup and miss statistics.

## Pipeline

1. Parse a `.gltf` (`third_party/mini_json.h`), read the `.bin` buffers, flatten the node hierarchy into world-space triangles
2. Open the `.ttx` headers, build the page table and fill the tile pool
3. Build a BVH on the host, traverse it on the GPU
4. Path trace with a glTF metallic-roughness material (base color, metal/roughness, emissive, AO, normal map)
5. Auto-frame the camera on the model bounds and save PNG/BMP/PPM

Still a learning renderer: no denoiser, only a sky light plus emissive surfaces.
