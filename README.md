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

## Run

Default (800 x 450, 32 samples per pixel, `DamagedHelmet.gltf`):

```bat
gpu_path_tracer.exe
```

Arguments: width, height, samples per pixel, output base name, glTF path, and an optional view direction (three numbers, from the model towards the camera):

```bat
gpu_path_tracer.exe 1280 720 64 my_render DamagedHelmet.gltf 0.35 0.15 1
```

The program writes `<base>.png`, `.bmp` and `.ppm` into the current directory and prints per-stage timings (load/decode, BVH, upload, render).

## What the code demonstrates

Offline-style asset pipeline:

1. Parse a `.gltf` (self-contained mini JSON reader in `third_party/mini_json.h`) and read the `.bin` buffers
2. Flatten the node hierarchy (TRS / matrix) into world-space triangles
3. Decode textures with `stb_image` and upload them as CUDA texture objects (hardware sRGB for base color / emissive)
4. Build a BVH on the host and traverse it on the GPU
5. Path trace with a glTF metallic-roughness material: base color, metal/roughness, emissive, AO and normal maps
6. Auto-frame the camera on the model bounds and save PNG/BMP/PPM

Still a learning renderer: no denoiser, only a sky light plus emissive surfaces, and all textures are uploaded up front. That keeps it a small base for tile-based texture caching and missing-texture request queues later.
