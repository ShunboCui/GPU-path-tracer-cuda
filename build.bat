@echo off
setlocal
nvcc -O3 -std=c++17 -arch=sm_120 gpu_path_tracer.cu -o gpu_path_tracer.exe
if errorlevel 1 (
  echo Build failed. Check that CUDA Toolkit and Visual Studio C++ tools are installed.
  exit /b 1
)
echo Build succeeded. Run gpu_path_tracer.exe to render the default scene.
