# Simple CUDA GPU Path Tracer

A minimal, standalone CUDA C++ path tracer. It renders a ground plane and three spheres (diffuse, metal, glass), tracing multiple random bounces per pixel. No CURAND, OptiX, OpenGL, or third-party rendering libraries are required.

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

Default (800 x 450, 32 samples per pixel):

```bat
gpu_path_tracer.exe
```

Custom width, height, samples per pixel, and output file base name:

```bat
gpu_path_tracer.exe 1280 720 64 my_render
```

The program writes `gpu_path_tracer.bmp` and `gpu_path_tracer.ppm` by default. The BMP can be opened directly in Windows. Output files are written into the current working directory.

Start with a quick test before increasing quality:

```bat
gpu_path_tracer.exe 400 225 8 quick_test
```

## What the code demonstrates

- One CUDA thread per pixel
- Random sampling and anti-aliasing
- Ray-sphere intersection on the GPU
- Multiple bounces per path
- Diffuse, fuzzy-metal, and dielectric (glass) materials
- GPU output buffer copied to the CPU and saved as an image

This is a learning renderer, not a production renderer. It uses a small hard-coded sphere scene, no BVH, no image textures, no denoiser, and no demand-loading/cache system yet. That makes it a small base for adding tile-based texture caching and missing-texture request queues later.
