@echo off
rem Builds the offline texture converter (run from an x64 Native Tools prompt, in the project root).
cl /nologo /O2 /EHsc /std:c++17 /utf-8 tools\make_tiled_tex.cpp /Fe:tools\make_tiled_tex.exe /Fo:tools\ || exit /b 1
echo Built tools\make_tiled_tex.exe
