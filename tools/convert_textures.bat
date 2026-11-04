@echo off
rem Converts the DamagedHelmet textures into tiled .ttx files (run from the project root).
if not exist tiled mkdir tiled
tools\make_tiled_tex.exe Default_albedo.jpg tiled\Default_albedo.ttx --srgb
tools\make_tiled_tex.exe Default_emissive.jpg tiled\Default_emissive.ttx --srgb
tools\make_tiled_tex.exe Default_metalRoughness.jpg tiled\Default_metalRoughness.ttx
tools\make_tiled_tex.exe Default_AO.jpg tiled\Default_AO.ttx
tools\make_tiled_tex.exe Default_normal.jpg tiled\Default_normal.ttx
