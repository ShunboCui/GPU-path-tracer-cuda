// Offline texture converter: image -> tiled, mip-mapped ".ttx" file for streaming.
//
//   make_tiled_tex <in.jpg|png> <out.ttx> [--srgb] [--tile N] [--upscale K]
//
// File layout (little endian):
//   TtxHeader | TtxMip[mipCount] | tile data
// Every tile has the same size ((tile + 2*border)^2 RGBA8 texels, border texels wrapped from the
// neighbouring tiles), so tile (mip, tx, ty) lives at
//   dataOffset + (mip.firstTile + ty * mip.tilesX + tx) * tileBytes
// which lets a streamer fetch any tile with a single seek+read.
// Mips are box-filtered down to 1x1 (in linear light for sRGB textures).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"

#pragma pack(push, 1)
struct TtxHeader {
    char magic[4];          // "TTX1"
    uint32_t width, height; // mip 0 size
    uint32_t tileSize;      // payload texels per tile edge
    uint32_t border;        // extra wrapped texels around each tile
    uint32_t mipCount;
    uint32_t srgb;          // 1 = color data stored sRGB-encoded
    uint32_t tileBytes;     // bytes per stored tile
    uint64_t dataOffset;    // file offset of the first tile
    uint64_t totalTiles;
};
struct TtxMip {
    uint32_t width, height, tilesX, tilesY, firstTile;
};
#pragma pack(pop)

static float srgbToLinear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
static float linearToSrgb(float c) {
    c = std::min(std::max(c, 0.0f), 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

struct Level {
    int w = 0, h = 0;
    std::vector<float> rgba;  // linear light for sRGB textures, 4 floats per texel
};

static Level fromBytes(const unsigned char* px, int w, int h, bool srgb) {
    float lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = srgb ? srgbToLinear(i / 255.0f) : i / 255.0f;
    Level l;
    l.w = w; l.h = h;
    l.rgba.resize(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        for (int c = 0; c < 3; ++c) l.rgba[i * 4 + c] = lut[px[i * 4 + c]];
        l.rgba[i * 4 + 3] = px[i * 4 + 3] / 255.0f;
    }
    return l;
}

// Bilinear upscale with wrap-around, used to fabricate larger textures for streaming tests.
static Level upscale(const Level& src, int k) {
    Level d;
    d.w = src.w * k; d.h = src.h * k;
    d.rgba.resize(static_cast<size_t>(d.w) * d.h * 4);
    for (int y = 0; y < d.h; ++y) {
        float fy = (y + 0.5f) / k - 0.5f;
        int y0 = static_cast<int>(std::floor(fy));
        float ty = fy - y0;
        int ya = (y0 + src.h) % src.h, yb = (y0 + 1 + src.h) % src.h;
        for (int x = 0; x < d.w; ++x) {
            float fx = (x + 0.5f) / k - 0.5f;
            int x0 = static_cast<int>(std::floor(fx));
            float tx = fx - x0;
            int xa = (x0 + src.w) % src.w, xb = (x0 + 1 + src.w) % src.w;
            for (int c = 0; c < 4; ++c) {
                float v00 = src.rgba[(static_cast<size_t>(ya) * src.w + xa) * 4 + c];
                float v10 = src.rgba[(static_cast<size_t>(ya) * src.w + xb) * 4 + c];
                float v01 = src.rgba[(static_cast<size_t>(yb) * src.w + xa) * 4 + c];
                float v11 = src.rgba[(static_cast<size_t>(yb) * src.w + xb) * 4 + c];
                d.rgba[(static_cast<size_t>(y) * d.w + x) * 4 + c] =
                    (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
            }
        }
    }
    return d;
}

static Level halve(const Level& s) {
    Level d;
    d.w = std::max(1, s.w / 2); d.h = std::max(1, s.h / 2);
    d.rgba.resize(static_cast<size_t>(d.w) * d.h * 4);
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x)
            for (int c = 0; c < 4; ++c) {
                float sum = 0.0f;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        int sx = std::min(x * 2 + dx, s.w - 1), sy = std::min(y * 2 + dy, s.h - 1);
                        sum += s.rgba[(static_cast<size_t>(sy) * s.w + sx) * 4 + c];
                    }
                d.rgba[(static_cast<size_t>(y) * d.w + x) * 4 + c] = sum * 0.25f;
            }
    return d;
}

static std::vector<unsigned char> quantize(const Level& l, bool srgb) {
    std::vector<unsigned char> out(static_cast<size_t>(l.w) * l.h * 4);
    for (size_t i = 0; i < static_cast<size_t>(l.w) * l.h; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = l.rgba[i * 4 + c];
            if (srgb) v = linearToSrgb(v);
            out[i * 4 + c] = static_cast<unsigned char>(std::min(std::max(v, 0.0f), 1.0f) * 255.0f + 0.5f);
        }
        out[i * 4 + 3] = static_cast<unsigned char>(std::min(std::max(l.rgba[i * 4 + 3], 0.0f), 1.0f) * 255.0f + 0.5f);
    }
    return out;
}

static int wrap(int v, int n) { return ((v % n) + n) % n; }

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <in> <out.ttx> [--srgb] [--tile N] [--upscale K]\n";
        return 1;
    }
    const std::string inPath = argv[1], outPath = argv[2];
    bool srgb = false;
    int tile = 128, up = 1;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--srgb") srgb = true;
        else if (a == "--tile" && i + 1 < argc) tile = std::atoi(argv[++i]);
        else if (a == "--upscale" && i + 1 < argc) up = std::atoi(argv[++i]);
        else { std::cerr << "Unknown argument " << a << "\n"; return 1; }
    }
    const int border = 1;

    int w = 0, h = 0, ch = 0;
    unsigned char* px = stbi_load(inPath.c_str(), &w, &h, &ch, 4);
    if (!px) { std::cerr << "Cannot decode " << inPath << ": " << stbi_failure_reason() << "\n"; return 1; }
    Level base = fromBytes(px, w, h, srgb);
    stbi_image_free(px);
    if (up > 1) base = upscale(base, up);

    std::vector<Level> levels{std::move(base)};
    while (levels.back().w > 1 || levels.back().h > 1) levels.push_back(halve(levels.back()));

    std::vector<std::vector<unsigned char>> bytes;
    for (const Level& l : levels) bytes.push_back(quantize(l, srgb));

    const int stored = tile + 2 * border;
    TtxHeader hd{};
    std::memcpy(hd.magic, "TTX1", 4);
    hd.width = levels[0].w; hd.height = levels[0].h;
    hd.tileSize = tile; hd.border = border;
    hd.mipCount = static_cast<uint32_t>(levels.size());
    hd.srgb = srgb ? 1 : 0;
    hd.tileBytes = stored * stored * 4;
    hd.dataOffset = sizeof(TtxHeader) + levels.size() * sizeof(TtxMip);

    std::vector<TtxMip> mips;
    uint32_t first = 0;
    for (const Level& l : levels) {
        TtxMip m{};
        m.width = l.w; m.height = l.h;
        m.tilesX = (l.w + tile - 1) / tile; m.tilesY = (l.h + tile - 1) / tile;
        m.firstTile = first;
        first += m.tilesX * m.tilesY;
        mips.push_back(m);
    }
    hd.totalTiles = first;

    std::ofstream out(outPath, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hd), sizeof(hd));
    out.write(reinterpret_cast<const char*>(mips.data()), mips.size() * sizeof(TtxMip));
    std::vector<unsigned char> tileBuf(hd.tileBytes);
    for (size_t m = 0; m < levels.size(); ++m) {
        const Level& l = levels[m];
        for (uint32_t ty = 0; ty < mips[m].tilesY; ++ty)
            for (uint32_t tx = 0; tx < mips[m].tilesX; ++tx) {
                for (int j = 0; j < stored; ++j)
                    for (int i = 0; i < stored; ++i) {
                        int sx = wrap(static_cast<int>(tx) * tile + i - border, l.w);
                        int sy = wrap(static_cast<int>(ty) * tile + j - border, l.h);
                        std::memcpy(&tileBuf[(static_cast<size_t>(j) * stored + i) * 4],
                                    &bytes[m][(static_cast<size_t>(sy) * l.w + sx) * 4], 4);
                    }
                out.write(reinterpret_cast<const char*>(tileBuf.data()), tileBuf.size());
            }
    }
    out.close();

    // Read back and verify the tile interiors against the quantized mip levels.
    std::ifstream in(outPath, std::ios::binary);
    TtxHeader rh{};
    in.read(reinterpret_cast<char*>(&rh), sizeof(rh));
    std::vector<TtxMip> rm(rh.mipCount);
    in.read(reinterpret_cast<char*>(rm.data()), rm.size() * sizeof(TtxMip));
    size_t bad = 0;
    for (size_t m = 0; m < levels.size(); ++m)
        for (uint32_t ty = 0; ty < rm[m].tilesY; ++ty)
            for (uint32_t tx = 0; tx < rm[m].tilesX; ++tx) {
                uint64_t idx = rm[m].firstTile + static_cast<uint64_t>(ty) * rm[m].tilesX + tx;
                in.seekg(static_cast<std::streamoff>(rh.dataOffset + idx * rh.tileBytes));
                in.read(reinterpret_cast<char*>(tileBuf.data()), tileBuf.size());
                for (int j = 0; j < tile; ++j)
                    for (int i = 0; i < tile; ++i) {
                        int x = static_cast<int>(tx) * tile + i, y = static_cast<int>(ty) * tile + j;
                        if (x >= levels[m].w || y >= levels[m].h) continue;
                        const unsigned char* a = &tileBuf[(static_cast<size_t>(j + border) * stored + i + border) * 4];
                        const unsigned char* b = &bytes[m][(static_cast<size_t>(y) * levels[m].w + x) * 4];
                        if (std::memcmp(a, b, 4) != 0) ++bad;
                    }
            }

    std::printf("%s -> %s: %ux%u, %u mips, %llu tiles of %dx%d (+%d border), %s, %.2f MiB (%s)\n",
                inPath.c_str(), outPath.c_str(), rh.width, rh.height, rh.mipCount,
                static_cast<unsigned long long>(rh.totalTiles), tile, tile, border,
                srgb ? "sRGB" : "linear",
                (rh.dataOffset + rh.totalTiles * rh.tileBytes) / (1024.0 * 1024.0),
                bad == 0 ? "verified" : "VERIFY FAILED");
    return bad == 0 ? 0 : 2;
}
