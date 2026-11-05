# Call Flow Index

The important steps and methods built so far, listed in execution order. Line numbers refer to `gpu_path_tracer.cu`.

## Overview

```mermaid
flowchart TD
    A["Offline conversion<br/>make_tiled_tex.exe<br/>JPG → tiled, mip-mapped .ttx"]:::off
    subgraph HOST["Host side: main()"]
        B["1 Load glTF<br/>triangles + materials + texture refs"]
        C["2 Build BVH"]
        D["3 Virtual texture residency<br/>page table + tile pool"]
        E["4 Camera / upload to device"]
    end
    subgraph GPU["Device side: renderKernel (one thread per pixel)"]
        F["tracePath<br/>bounce loop"]
        G["hitWorld<br/>spheres + BVH triangles"]
        H["scatterPbr<br/>fetch material, pick next direction"]
        I["sampleVT<br/>ray cone → mip level"]
        J["sampleMipBilinear<br/>page table, pool read, coarser-mip fallback"]
    end
    K["Read back counters + page usage<br/>reportTileRequests"]
    L["Save PNG / BMP / PPM"]
    A --> B
    B --> C --> D --> E --> F
    F --> G --> H --> I --> J
    J -->|"sampled texture value"| H
    H -->|"next ray"| F
    F -->|"pixel color"| K --> L
    classDef off fill:#eee,stroke:#888
```

## Device-side flow of one sample (the core of the path tracer)

```mermaid
flowchart TD
    P["renderKernel<br/>pixel (x,y) fires a camera ray"] --> T["tracePath<br/>coneWidth = 0, coneSpread = pixel angle"]
    T --> HW["hitWorld"]
    HW -->|"miss"| SKY["skyColor<br/>add sky light, stop"]
    HW -->|"hit sphere (ground)"| DIF["diffuse bounce, widen cone"]
    HW -->|"hit triangle"| CW["coneWidth += coneSpread × distance"]
    CW --> SC["scatterPbr"]
    SC --> LOD["lodTri = triangle UV area / world area<br/>+ log2(coneWidth / cosθ) + lodBias"]
    LOD --> VT["sampleVT × 5<br/>baseColor / metalRough / emissive / AO / normal"]
    VT --> M0["sampleMipBilinear(mip m0)"]
    M0 --> PT{"page table slot ≥ 0 ?"}
    PT -->|"yes: tile is in the pool"| RD["read 4 texels from the pool<br/>sRGB decode + bilinear"]
    PT -->|"no: missing"| FB["mip + 1, recompute tile coords, look up again<br/>(coarsest 8 levels are always resident, so this ends)"]
    FB --> PT
    RD --> OUT["texture value returns to scatterPbr"]
    OUT --> LB["pick lobe: metal / Fresnel specular / diffuse<br/>update throughput, emission, cone spread"]
    LB --> RR["Russian roulette (depth ≥ 3)"]
    RR --> T
    DIF --> RR
    VT -.-> CNT["every lookup: pageUse[wanted tile] += 1<br/>lookups / misses / fallback levels counted"]
```

## Index

### 1. Offline preprocessing

| Step | Location | What it does |
|---|---|---|
| Texture conversion | `tools/make_tiled_tex.cpp` | Decodes the JPG; builds the mip chain (box filter, in linear light for sRGB textures); cuts it into 128×128 tiles plus a 1-texel wrapped border; writes a `.ttx` and reads it back to verify |
| File format | `ttx_format.h` | `TtxHeader`, `TtxMip`; fixed-size tiles, tile N is at `dataOffset + N × tileBytes` |
| One-step conversion | `tools/convert_textures.bat` | Converts the helmet's 5 textures into `tiled/Default_*.ttx` |

### 2. Host-side loading (`main`, line 1168)

| Step | Function (line) | Notes |
|---|---|---|
| Argument parsing | `main` | `--tex-budget-mb`, `--tex-lod-bias`, `--tiled-dir`, plus the positional arguments |
| Read glTF | `loadGltfFile` (728), `MiniJson` (`third_party/mini_json.h`) | Reads `.gltf` and `.bin`; the bundled nlohmann `json.hpp` is the multi-header layout and cannot be included alone, so a small JSON reader is used instead |
| Flatten node transforms | `appendNode` (787), `nodeMatrix` (647) | Recurses through TRS / matrix nodes and bakes triangles into world space |
| Read geometry | `appendMesh` (746), `readFloatAccessor` (692), `readIndexAccessor` (709) | Positions, normals, UVs, indices; honors `byteStride` |
| Read materials | `loadMaterials` (980), `textureRef` (856), `TextureLibrary::get` (811) | Maps each image name to `tiled/<name>.ttx` and reads the header only; materials store virtual texture indices |
| Build BVH | `buildBVHFor` (1080), `buildBVH` (1041) | Median split on the longest centroid axis, at most 4 triangles per leaf; triangles are reordered to match the leaves |
| Residency and pool | `buildResidency` (875) | Keeps the coarsest single-tile mips of every texture resident, then picks other tiles with a fixed random seed until the budget is full; reads them from disk and fills the page table |
| Camera and scene | `main` | Frames the model bounds automatically and computes `pixelSpread`; the ground is one large sphere |
| Upload | `main` | Triangles, BVH, materials, `VTex`, page table, pool, counters and `pageUse` via `cudaMalloc` + `cudaMemcpy` |

### 3. Device side (one thread per pixel)

| Layer | Function (line) | Responsibility |
|---|---|---|
| Entry | `renderKernel` (578) | Several jittered samples per pixel; adds each thread's statistics to the global counters; gamma and write-out |
| Path | `tracePath` (517) | Iterative bounces; keeps throughput, radiance and the ray cone (`coneWidth`, `coneSpread`); Russian roulette |
| Intersection | `hitWorld` (305) | Spheres first, then triangles; unified into one `HitRecord` |
| | `hitMesh` (273), `hitAABB` (263), `hitTriangle` (245) | Stack-based BVH traversal; Möller–Trumbore intersection |
| Shading | `scatterPbr` (441) | Interpolates UV and normal; computes `lodTri`; samples the 5 textures; normal mapping (tangent derived from the UVs); chooses the metal / specular / diffuse lobe; outputs the next ray and the cone spread |
| Textures | `sampleVT` (423) | Converts `lodTri` into this texture's mip level and blends the two neighboring levels (trilinear) |
| | `sampleMipBilinear` (367) | Computes tile coordinates and looks up the page table; on a miss walks up to coarser mips; records the miss feedback; bilinear read of the pool texels |
| | `fetchTexel` (359), `c_srgbLut` | Reads RGBA8 and decodes sRGB through a lookup table |
| Environment | `skyColor` (332) | Sky gradient for rays that miss; the only light source in the scene (besides the helmet's emission) |

### 4. Post-render analysis

| Step | Location | Notes |
|---|---|---|
| Miss feedback report | `reportTileRequests` (926) | Compares the page table with `pageUse`: per-mip working set, resident and missing tiles, and the most-requested missing tiles |
| Statistics output | `main` | Lookup count, miss ratio, average fallback depth; per-stage timings |
| Save | `saveBMP` (1121), `savePPM` (1159), `stbi_write_png` | Writes all three formats |

## Methods and key parameters

| Method | Key points |
|---|---|
| Software virtual texturing | The pool is the simulated GPU memory; the page table maps (texture, mip, tile) to a pool slot, -1 means not resident |
| Page id | `pageOffset + mip.firstTile + ty × tilesX + tx` |
| Tile | 128×128 payload plus a 1-texel wrapped border, 130×130×4 = 67,600 bytes, fixed size |
| LOD selection | Ray cone: starts at the camera pixel angle and grows at every bounce; diffuse lobe adds 0.3, specular lobes scale with roughness |
| Fallback | A missing tile falls back to the next coarser mip; the 8 single-tile levels at the tail of every mip chain are always resident, so a lookup always succeeds |
| Miss feedback | Lanes of a warp that want the same page are merged with `__match_any_sync` into a single atomic add |
| Budget | `--tex-budget-mb`, default 32 MiB (496 slots); 0 means everything resident (the reference render) |

## Not implemented yet

- The pool content stays fixed during the render; a missing tile only degrades quality and never triggers a load.
- There is no loader (reading missing tiles, LRU eviction, async copies) and no multi-pass accumulation. Those are the next steps.
