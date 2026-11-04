// On-disk layout of the tiled, mip-mapped ".ttx" texture files, shared by the offline converter
// (tools/make_tiled_tex.cpp) and the renderer's texture streaming code.
//
//   TtxHeader | TtxMip[mipCount] | tile data
//
// Every tile has the same size ((tileSize + 2*border)^2 RGBA8 texels; border texels are wrapped
// from the neighbouring tiles), so tile (mip, tx, ty) lives at
//   dataOffset + (mip.firstTile + ty * mip.tilesX + tx) * tileBytes
#pragma once
#include <cstdint>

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

constexpr int kTtxMaxMips = 16;
