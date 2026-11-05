# 调用流程目录

按一次渲染的执行顺序，列出到目前为止做过的重要步骤和方法。行号对应 `gpu_path_tracer.cu`。

## 总览

```mermaid
flowchart TD
    A["离线转换<br/>make_tiled_tex.exe<br/>JPG → 分块带 mip 的 .ttx"]:::off
    subgraph HOST["主机端 main()"]
        B["1 加载 glTF<br/>三角形 + 材质 + 贴图引用"]
        C["2 建 BVH"]
        D["3 虚拟纹理驻留<br/>页表 + tile 池"]
        E["4 相机 / 上传到显存"]
    end
    subgraph GPU["设备端 renderKernel（每像素一个线程）"]
        F["tracePath<br/>逐次弹射"]
        G["hitWorld<br/>球体 + BVH 三角形"]
        H["scatterPbr<br/>取材质、选下一方向"]
        I["sampleVT<br/>ray cone → mip 级别"]
        J["sampleMipBilinear<br/>查页表、读池、缺失则退粗 mip"]
    end
    K["读回计数器 + 页使用情况<br/>reportTileRequests"]
    L["保存 PNG / BMP / PPM"]
    A --> B
    B --> C --> D --> E --> F
    F --> G --> H --> I --> J
    J -->|"采到的贴图值"| H
    H -->|"下一条光线"| F
    F -->|"每像素颜色"| K --> L
    classDef off fill:#eee,stroke:#888
```

## 一次采样的设备端流程（路径追踪的核心）

```mermaid
flowchart TD
    P["renderKernel<br/>像素 (x,y) 发射一条相机光线"] --> T["tracePath<br/>coneWidth = 0, coneSpread = 像素张角"]
    T --> HW["hitWorld"]
    HW -->|"没命中"| SKY["skyColor<br/>加天空光，结束"]
    HW -->|"命中球体（地面）"| DIF["漫反射，扩大 cone"]
    HW -->|"命中三角形"| CW["coneWidth += coneSpread × 距离"]
    CW --> SC["scatterPbr"]
    SC --> LOD["lodTri = 三角形 UV 面积/世界面积<br/>+ log2(coneWidth / cosθ) + lodBias"]
    LOD --> VT["sampleVT × 5<br/>baseColor / metalRough / emissive / AO / normal"]
    VT --> M0["sampleMipBilinear(mip m0)"]
    M0 --> PT{"页表 slot ≥ 0 ?"}
    PT -->|"是：tile 在池里"| RD["读池里的 4 个纹素<br/>sRGB 解码 + 双线性"]
    PT -->|"否：缺失"| FB["mip + 1，重新算 tile 坐标再查<br/>（最粗 8 级常驻，必定命中）"]
    FB --> PT
    RD --> OUT["贴图值返回 scatterPbr"]
    OUT --> LB["选瓣：金属 / 菲涅尔镜面 / 漫反射<br/>更新 throughput、emissive、cone 扩散"]
    LB --> RR["俄罗斯轮盘（depth ≥ 3）"]
    RR --> T
    DIF --> RR
    VT -.-> CNT["每次查找：pageUse[想要的 tile] 加一<br/>lookups / misses / 回退级数累加"]
```

## 目录

### 一、离线预处理

| 步骤 | 位置 | 做什么 |
|---|---|---|
| 贴图转换 | `tools/make_tiled_tex.cpp` | 解码 JPG；sRGB 贴图转线性后生成 mip 链（盒式滤波）；切成 128×128 的 tile，外加 1 像素环绕边框；写成 `.ttx`，并读回校验 |
| 文件格式 | `ttx_format.h` | `TtxHeader`、`TtxMip`；定长 tile，第 N 个 tile 的位置是 `dataOffset + N × tileBytes` |
| 一键转换 | `tools/convert_textures.bat` | 转换头盔的 5 张贴图到 `tiled/Default_*.ttx` |

### 二、主机端加载（`main`，第 1168 行）

| 步骤 | 函数（行号） | 说明 |
|---|---|---|
| 解析参数 | `main` | `--tex-budget-mb`、`--tex-lod-bias`、`--tiled-dir`，加上位置参数 |
| 读 glTF | `loadGltfFile`（728）、`MiniJson`（`third_party/mini_json.h`） | 读 `.gltf` 和 `.bin`；nlohmann 的 json.hpp 是多文件版，不能单独用，所以自带一个小 JSON 读取器 |
| 展开节点变换 | `appendNode`（787）、`nodeMatrix`（647） | 递归处理 TRS / 矩阵，把三角形烘到世界空间 |
| 读几何 | `appendMesh`（746）、`readFloatAccessor`（692）、`readIndexAccessor`（709） | 位置、法线、UV、索引，按 byteStride 读取 |
| 读材质 | `loadMaterials`（980）、`textureRef`（856）、`TextureLibrary::get`（811） | 贴图名映射到 `tiled/<名>.ttx`，只读文件头；材质里存的是虚拟纹理编号 |
| 建 BVH | `buildBVHFor`（1080）、`buildBVH`（1041） | 按最长质心轴中位数划分，叶子最多 4 个三角形，三角形按叶子顺序重排 |
| 驻留与池 | `buildResidency`（875） | 常驻每张贴图最粗的单 tile mip，再用固定随机种子选其他 tile 直到填满预算；从磁盘读入并填页表 |
| 相机与场景 | `main` | 按包围盒自动取景，计算 `pixelSpread`；地面是一个大球 |
| 上传 | `main` | 三角形、BVH、材质、`VTex`、页表、池、计数器、`pageUse` 都 `cudaMalloc` 加 `cudaMemcpy` |

### 三、设备端（每像素一个线程）

| 层级 | 函数（行号） | 职责 |
|---|---|---|
| 入口 | `renderKernel`（578） | 每像素若干样本，抖动采样；把每线程的统计累加到全局计数器；gamma 并写出 |
| 路径 | `tracePath`（517） | 迭代弹射；维护 throughput、radiance、ray cone（`coneWidth`、`coneSpread`）；俄罗斯轮盘 |
| 求交 | `hitWorld`（305） | 先球体，再三角形；统一成 `HitRecord` |
| | `hitMesh`（273）、`hitAABB`（263）、`hitTriangle`（245） | 栈式遍历 BVH；Möller–Trumbore 求交 |
| 着色 | `scatterPbr`（441） | 插值 UV 和法线；算 `lodTri`；采 5 张贴图；法线贴图（切线由 UV 求导得到）；选金属 / 镜面 / 漫反射瓣；输出下一条光线和 cone 扩散 |
| 贴图 | `sampleVT`（423） | 把 `lodTri` 换成该贴图的 mip 级别，在相邻两级之间做三线性 |
| | `sampleMipBilinear`（367） | 算 tile 坐标，查页表；缺失就逐级退到更粗的 mip；记录缺失反馈；读池中纹素做双线性 |
| | `fetchTexel`（359）、`c_srgbLut` | 读 RGBA8 并解码 sRGB（查表） |
| 环境 | `skyColor`（332） | 没命中时的天空渐变光，场景里唯一的光源（另有头盔自发光） |

### 四、渲染后的分析

| 步骤 | 位置 | 说明 |
|---|---|---|
| 缺失反馈报告 | `reportTileRequests`（926） | 对比页表和 `pageUse`：每个 mip 的工作集、已驻留、缺失，以及被查找最多的缺失 tile |
| 统计输出 | `main` | 查找次数、缺失比例、平均回退级数；各阶段耗时 |
| 保存 | `saveBMP`（1121）、`savePPM`（1159）、`stbi_write_png` | 三种格式一起写出 |

## 方法与关键参数

| 方法 | 关键点 |
|---|---|
| 软件虚拟纹理 | 池 = 模拟显存；页表把（贴图、mip、tile）映射到池槽位，-1 表示缺失 |
| 页 id | `pageOffset + mip.firstTile + ty × tilesX + tx` |
| tile | 128×128 有效区加 1 像素环绕边框，共 130×130×4 = 67600 字节，定长 |
| LOD 选择 | ray cone：相机像素张角，每次弹射累加；漫反射瓣扩散 0.3，镜面瓣按粗糙度缩放 |
| 降级 | 目标 tile 缺失时逐级退到更粗的 mip；每张贴图最粗的 8 个单 tile 级别常驻，保证必定命中 |
| 缺失反馈 | 同一 warp 内要同一页的线程用 `__match_any_sync` 合并成一次原子加 |
| 预算 | `--tex-budget-mb`，默认 32 MiB（496 个槽位），0 表示全部驻留（参考图） |

## 当前没有的部分

- 池里的内容在渲染期间固定不变；缺失只会降级，不会触发加载。
- 没有加载器（读缺失 tile、LRU 淘汰、异步拷贝），也没有分 pass 累积。这两项是接下来要做的步骤。
