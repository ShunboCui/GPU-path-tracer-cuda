// A small, standalone CUDA Path Tracer that loads a glTF model.
// Offline-style pipeline: parse glTF -> flatten node transforms -> decode textures ->
// build BVH -> upload to GPU -> render -> save.
// Each CUDA thread renders one pixel; each pixel traces multiple random paths.
// No external rendering libraries or CURAND dependency is required.

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <chrono>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"
#include "third_party/mini_json.h"
#include "ttx_format.h"

using json = MiniJson;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << cudaGetErrorString(err__) << "\n";            \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                       \
    } while (0)

struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}

    __host__ __device__ Vec3 operator-() const { return Vec3(-x, -y, -z); }
    __host__ __device__ Vec3 operator+(const Vec3& b) const { return Vec3(x + b.x, y + b.y, z + b.z); }
    __host__ __device__ Vec3 operator-(const Vec3& b) const { return Vec3(x - b.x, y - b.y, z - b.z); }
    __host__ __device__ Vec3 operator*(float t) const { return Vec3(x * t, y * t, z * t); }
    __host__ __device__ Vec3 operator*(const Vec3& b) const { return Vec3(x * b.x, y * b.y, z * b.z); }
    __host__ __device__ Vec3 operator/(float t) const { return Vec3(x / t, y / t, z / t); }
    __host__ __device__ Vec3& operator+=(const Vec3& b) { x += b.x; y += b.y; z += b.z; return *this; }

    __host__ __device__ float dot(const Vec3& b) const { return x * b.x + y * b.y + z * b.z; }
    __host__ __device__ Vec3 cross(const Vec3& b) const {
        return Vec3(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x);
    }
    __host__ __device__ float lengthSquared() const { return dot(*this); }
    __host__ __device__ float length() const { return sqrtf(lengthSquared()); }
    __host__ __device__ Vec3 normalized() const {
        float len = length();
        return (len > 1.0e-20f) ? (*this / len) : Vec3(0, 0, 0);
    }
};

__host__ __device__ inline Vec3 operator*(float t, const Vec3& v) { return v * t; }

struct Ray {
    Vec3 origin;
    Vec3 direction;
    __host__ __device__ Ray() = default;
    __host__ __device__ Ray(const Vec3& o, const Vec3& d) : origin(o), direction(d) {}
    __host__ __device__ Vec3 at(float t) const { return origin + direction * t; }
};

enum MaterialType {
    MAT_DIFFUSE = 0,
    MAT_METAL = 1,
    MAT_DIELECTRIC = 2,
    MAT_PBR = 3        // glTF metallic-roughness material, looked up through the triangle
};

struct Sphere {
    Vec3 center;
    float radius;
    int materialType;
    Vec3 albedo;
    float fuzz;
    float refractiveIndex;
};

// glTF metallic-roughness material. Texture fields are virtual texture indices, -1 = none.
struct PbrMaterial {
    Vec3 baseColor;
    float metallic;
    Vec3 emissive;
    float roughness;
    float normalScale;
    int baseTex;
    int metalRoughTex;   // G = roughness, B = metallic
    int emissiveTex;
    int occlusionTex;    // R = ambient occlusion
    int normalTex;
};

struct Triangle {
    Vec3 p[3];
    Vec3 n[3];
    float u[3];
    float v[3];
    int material;
};

struct BVHNode {
    Vec3 bmin;
    int offset;   // leaf: first triangle; inner: right child index (left child is index + 1)
    Vec3 bmax;
    int count;    // > 0 for leaves
};

struct Camera {
    Vec3 origin;
    Vec3 lowerLeft;
    Vec3 horizontal;
    Vec3 vertical;
    float pixelSpread;   // ray cone angle of one pixel (radians)
};

// Virtual texture description (device copy of a .ttx header). Page id of tile (mip, tx, ty) is
// pageOffset + mips[mip].firstTile + ty * tilesX + tx.
struct VTexMip {
    int width, height, tilesX, firstTile;
};
struct VTex {
    int width, height, mipCount, srgb, pageOffset;
    VTexMip mips[kTtxMaxMips];
};
struct VTStats {   // per-thread counters, flushed to Scene::counters at the end of the kernel
    unsigned int lookups, misses, fallbackLevels;
};

struct Scene {
    Camera camera;
    const Sphere* spheres;
    int sphereCount;
    const BVHNode* nodes;
    const Triangle* triangles;
    int nodeCount;
    const PbrMaterial* materials;
    // Virtual textures
    const VTex* vtex;
    const int* pageTable;            // page id -> pool slot, or -1 if not resident
    const unsigned char* pool;       // tile pool (the simulated GPU memory)
    int tileSize, border, tileBytes;
    float lodBias;
    unsigned long long* counters;    // lookups, misses, fallbackLevels
    unsigned int* pageUse;           // per page id: lookups that wanted this tile (hit or miss)
};

struct HitRecord {
    Vec3 point;
    Vec3 normal;       // Geometric normal, always oriented against the incident ray.
    float t;
    bool frontFace;
    int materialType;
    Vec3 albedo;
    float fuzz;
    float refractiveIndex;
    int triangle;      // MAT_PBR only
    float b1, b2;      // barycentric weights of vertices 1 and 2
};

// Tiny per-thread xorshift RNG; avoids an extra CURAND dependency for this demo.
__device__ inline uint32_t randomUInt(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

__device__ inline float randomFloat(uint32_t* state) {
    // 24 random mantissa bits, result in [0, 1).
    return static_cast<float>(randomUInt(state) >> 8) * (1.0f / 16777216.0f);
}

__device__ inline float randomRange(float lo, float hi, uint32_t* state) {
    return lo + (hi - lo) * randomFloat(state);
}

__device__ Vec3 randomInUnitSphere(uint32_t* state) {
    for (;;) {
        Vec3 p(randomRange(-1.0f, 1.0f, state),
               randomRange(-1.0f, 1.0f, state),
               randomRange(-1.0f, 1.0f, state));
        if (p.lengthSquared() < 1.0f) return p;
    }
}

__device__ Vec3 randomUnitVector(uint32_t* state) {
    return randomInUnitSphere(state).normalized();
}

__device__ inline Vec3 reflect(const Vec3& v, const Vec3& n) {
    return v - 2.0f * v.dot(n) * n;
}

__device__ inline float schlickReflectance(float cosine, float refractionRatio) {
    float r0 = (1.0f - refractionRatio) / (1.0f + refractionRatio);
    r0 *= r0;
    float oneMinusCos = 1.0f - cosine;
    float x2 = oneMinusCos * oneMinusCos;
    return r0 + (1.0f - r0) * x2 * x2 * oneMinusCos;
}

__device__ bool hitSphere(const Sphere& sphere, const Ray& ray,
                          float tMin, float tMax, HitRecord& rec) {
    Vec3 oc = ray.origin - sphere.center;
    float a = ray.direction.lengthSquared();
    float halfB = oc.dot(ray.direction);
    float c = oc.lengthSquared() - sphere.radius * sphere.radius;
    float discriminant = halfB * halfB - a * c;
    if (discriminant < 0.0f) return false;

    float sqrtd = sqrtf(discriminant);
    float root = (-halfB - sqrtd) / a;
    if (root < tMin || root > tMax) {
        root = (-halfB + sqrtd) / a;
        if (root < tMin || root > tMax) return false;
    }

    rec.t = root;
    rec.point = ray.at(root);
    Vec3 outwardNormal = (rec.point - sphere.center) / sphere.radius;
    rec.frontFace = ray.direction.dot(outwardNormal) < 0.0f;
    rec.normal = rec.frontFace ? outwardNormal : -outwardNormal;
    rec.materialType = sphere.materialType;
    rec.albedo = sphere.albedo;
    rec.fuzz = sphere.fuzz;
    rec.refractiveIndex = sphere.refractiveIndex;
    return true;
}

// Moller-Trumbore. Returns t and barycentric weights b1, b2 of vertices 1 and 2.
__device__ inline bool hitTriangle(const Triangle& tri, const Ray& ray, float tMin, float tMax,
                                   float& t, float& b1, float& b2) {
    Vec3 e1 = tri.p[1] - tri.p[0];
    Vec3 e2 = tri.p[2] - tri.p[0];
    Vec3 pvec = ray.direction.cross(e2);
    float det = e1.dot(pvec);
    if (fabsf(det) < 1.0e-12f) return false;
    float invDet = 1.0f / det;
    Vec3 tvec = ray.origin - tri.p[0];
    b1 = tvec.dot(pvec) * invDet;
    if (b1 < 0.0f || b1 > 1.0f) return false;
    Vec3 qvec = tvec.cross(e1);
    b2 = ray.direction.dot(qvec) * invDet;
    if (b2 < 0.0f || b1 + b2 > 1.0f) return false;
    t = e2.dot(qvec) * invDet;
    return t >= tMin && t <= tMax;
}

__device__ inline bool hitAABB(const BVHNode& node, const Vec3& origin, const Vec3& invDir,
                               float tMin, float tMax) {
    float tx0 = (node.bmin.x - origin.x) * invDir.x, tx1 = (node.bmax.x - origin.x) * invDir.x;
    float ty0 = (node.bmin.y - origin.y) * invDir.y, ty1 = (node.bmax.y - origin.y) * invDir.y;
    float tz0 = (node.bmin.z - origin.z) * invDir.z, tz1 = (node.bmax.z - origin.z) * invDir.z;
    float lo = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), tMin));
    float hi = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fminf(fmaxf(tz0, tz1), tMax));
    return lo <= hi;
}

__device__ bool hitMesh(const Scene& scene, const Ray& ray, float tMin, float& tMax, HitRecord& rec) {
    if (scene.nodeCount == 0) return false;
    const Vec3 invDir(1.0f / ray.direction.x, 1.0f / ray.direction.y, 1.0f / ray.direction.z);
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    bool hitAnything = false;

    while (sp > 0) {
        const int nodeIndex = stack[--sp];
        const BVHNode node = scene.nodes[nodeIndex];
        if (!hitAABB(node, ray.origin, invDir, tMin, tMax)) continue;
        if (node.count > 0) {
            for (int i = node.offset; i < node.offset + node.count; ++i) {
                float t, b1, b2;
                if (hitTriangle(scene.triangles[i], ray, tMin, tMax, t, b1, b2)) {
                    tMax = t;
                    rec.t = t;
                    rec.triangle = i;
                    rec.b1 = b1;
                    rec.b2 = b2;
                    hitAnything = true;
                }
            }
        } else {
            stack[sp++] = node.offset;      // right child
            stack[sp++] = nodeIndex + 1;    // left child, visited first
        }
    }
    return hitAnything;
}

__device__ bool hitWorld(const Scene& scene, const Ray& ray,
                         float tMin, float tMax, HitRecord& closestRecord) {
    HitRecord temp;
    bool hitAnything = false;
    float closestSoFar = tMax;

    for (int i = 0; i < scene.sphereCount; ++i) {
        if (hitSphere(scene.spheres[i], ray, tMin, closestSoFar, temp)) {
            hitAnything = true;
            closestSoFar = temp.t;
            closestRecord = temp;
        }
    }

    if (hitMesh(scene, ray, tMin, closestSoFar, temp)) {
        const Triangle& tri = scene.triangles[temp.triangle];
        Vec3 geomNormal = (tri.p[1] - tri.p[0]).cross(tri.p[2] - tri.p[0]).normalized();
        closestRecord = temp;
        closestRecord.point = ray.at(temp.t);
        closestRecord.frontFace = ray.direction.dot(geomNormal) < 0.0f;
        closestRecord.normal = closestRecord.frontFace ? geomNormal : -geomNormal;
        closestRecord.materialType = MAT_PBR;
        hitAnything = true;
    }
    return hitAnything;
}

__device__ Vec3 skyColor(const Ray& ray) {
    Vec3 unitDirection = ray.direction.normalized();
    float t = 0.5f * (unitDirection.y + 1.0f);
    Vec3 white(1.0f, 1.0f, 1.0f);
    Vec3 skyBlue(0.5f, 0.7f, 1.0f);
    return (1.0f - t) * white + t * skyBlue;
}

// ---------------------------------------------------------------------------------------
// Virtual textures: tiles live in a fixed-size pool (the simulated GPU memory); a page table
// maps (texture, mip, tile) to a pool slot or -1 when the tile is not resident. Sampling does
// its own tile addressing and bilinear/trilinear filtering, and falls back to coarser mips
// when the wanted tile is missing.
// ---------------------------------------------------------------------------------------

__constant__ float c_srgbLut[256];

__device__ inline int wrapInt(int v, int n) {
    int r = v % n;
    return r < 0 ? r + n : r;
}

__device__ inline float4 lerp4(const float4& a, const float4& b, float t) {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                       a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

__device__ inline float4 fetchTexel(const unsigned char* tile, int stride, int x, int y, bool srgb) {
    const uchar4 c = *reinterpret_cast<const uchar4*>(tile + (static_cast<size_t>(y) * stride + x) * 4);
    if (srgb) return make_float4(c_srgbLut[c.x], c_srgbLut[c.y], c_srgbLut[c.z], c.w * (1.0f / 255.0f));
    return make_float4(c.x * (1.0f / 255.0f), c.y * (1.0f / 255.0f), c.z * (1.0f / 255.0f), c.w * (1.0f / 255.0f));
}

// Bilinear sample of one mip level. If the tile is not resident, walks up to coarser mips
// (the tail of every mip chain is always resident, so this terminates).
__device__ float4 sampleMipBilinear(const Scene& scene, const VTex& tex, int mip,
                                    float u, float v, VTStats& stats) {
    const int T = scene.tileSize, B = scene.border, stride = T + 2 * B;
    u -= floorf(u);
    v -= floorf(v);

    int m = mip, slot = -1, lx = 0, ly = 0, wantedPage = -1;
    float fx = 0.0f, fy = 0.0f;
    for (;;) {
        const VTexMip& mi = tex.mips[m];
        const float x = u * mi.width - 0.5f, y = v * mi.height - 0.5f;
        const float x0f = floorf(x), y0f = floorf(y);
        fx = x - x0f;
        fy = y - y0f;
        const int x0 = wrapInt(static_cast<int>(x0f), mi.width);
        const int y0 = wrapInt(static_cast<int>(y0f), mi.height);
        const int tx = x0 / T, ty = y0 / T;
        const int page = tex.pageOffset + mi.firstTile + ty * mi.tilesX + tx;
        if (m == mip) wantedPage = page;
        slot = scene.pageTable[page];
        lx = x0 - tx * T + B;   // x0 + 1 stays inside the tile thanks to the 1-texel border
        ly = y0 - ty * T + B;
        if (slot >= 0 || m == tex.mipCount - 1) break;
        ++m;
    }

    // Miss feedback: record which tile this lookup wanted, hit or miss. The host later compares
    // this with the page table to get the working set and the list of tiles to load. Lanes that
    // want the same page are merged into a single atomic.
    {
        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, wantedPage);
        unsigned laneId;
        asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
        if (static_cast<unsigned>(__ffs(peers) - 1) == laneId)
            atomicAdd(&scene.pageUse[wantedPage], static_cast<unsigned>(__popc(peers)));
    }

    stats.lookups++;
    if (m > mip) {
        stats.misses++;
        stats.fallbackLevels += static_cast<unsigned>(m - mip);
    }
    if (slot < 0) return make_float4(0.5f, 0.5f, 0.5f, 1.0f);

    const unsigned char* tile = scene.pool + static_cast<size_t>(slot) * scene.tileBytes;
    const bool srgb = tex.srgb != 0;
    const float4 c00 = fetchTexel(tile, stride, lx, ly, srgb);
    const float4 c10 = fetchTexel(tile, stride, lx + 1, ly, srgb);
    const float4 c01 = fetchTexel(tile, stride, lx, ly + 1, srgb);
    const float4 c11 = fetchTexel(tile, stride, lx + 1, ly + 1, srgb);
    return lerp4(lerp4(c00, c10, fx), lerp4(c01, c11, fx), fy);
}

// Trilinear sample. `lodTri` is the mip level for a texture with 1 texel per unit of
// sqrt(uvArea / worldArea); the per-texture size term is added here.
__device__ Vec3 sampleVT(const Scene& scene, int texId, float u, float v, float lodTri, VTStats& stats) {
    const VTex& tex = scene.vtex[texId];
    float lod = lodTri + 0.5f * log2f(static_cast<float>(tex.width) * static_cast<float>(tex.height));
    lod = fminf(fmaxf(lod, 0.0f), static_cast<float>(tex.mipCount - 1));
    const int m0 = static_cast<int>(floorf(lod));
    const float f = lod - static_cast<float>(m0);
    float4 c = sampleMipBilinear(scene, tex, m0, u, v, stats);
    if (f > 0.001f && m0 + 1 < tex.mipCount)
        c = lerp4(c, sampleMipBilinear(scene, tex, m0 + 1, u, v, stats), f);
    return Vec3(c.x, c.y, c.z);
}

// Ray cone growth added at each bounce: wide for diffuse, narrow for (near-)specular lobes.
constexpr float kDiffuseConeSpread = 0.3f;

// Evaluates the glTF material at the hit point (textures, normal map), adds emission to
// `radiance` and samples the next direction. Returns false if the path should terminate.
// `coneWidth` is the ray cone footprint (world units) at the hit; it selects the texture mip.
__device__ bool scatterPbr(const Scene& scene, const Ray& ray, const HitRecord& hit,
                           uint32_t* rng, Vec3& throughput, Vec3& radiance, Ray& next,
                           float coneWidth, VTStats& stats, float& spreadAdd) {
    const Triangle& tri = scene.triangles[hit.triangle];
    const PbrMaterial& mat = scene.materials[tri.material];
    const float b1 = hit.b1, b2 = hit.b2, w0 = 1.0f - b1 - b2;

    const float u = w0 * tri.u[0] + b1 * tri.u[1] + b2 * tri.u[2];
    const float v = w0 * tri.v[0] + b1 * tri.v[1] + b2 * tri.v[2];

    Vec3 N = (w0 * tri.n[0] + b1 * tri.n[1] + b2 * tri.n[2]).normalized();
    if (N.dot(hit.normal) < 0.0f) N = -N;

    // Texture LOD from the ray cone: log2(texels covered by the cone footprint on this triangle).
    const Vec3 e1 = tri.p[1] - tri.p[0], e2 = tri.p[2] - tri.p[0];
    const float du1 = tri.u[1] - tri.u[0], dv1 = tri.v[1] - tri.v[0];
    const float du2 = tri.u[2] - tri.u[0], dv2 = tri.v[2] - tri.v[0];
    const float det = du1 * dv2 - du2 * dv1;
    const float worldArea = 0.5f * e1.cross(e2).length();
    const float uvArea = 0.5f * fabsf(det);
    const float cosIncidence = fmaxf(fabsf(ray.direction.normalized().dot(hit.normal)), 0.05f);
    const float lodTri = 0.5f * log2f(fmaxf(uvArea, 1.0e-20f) / fmaxf(worldArea, 1.0e-20f))
                       + log2f(fmaxf(coneWidth, 1.0e-8f) / cosIncidence) + scene.lodBias;

    Vec3 base = mat.baseColor;
    if (mat.baseTex >= 0) base = base * sampleVT(scene, mat.baseTex, u, v, lodTri, stats);
    float metallic = mat.metallic, roughness = mat.roughness;
    if (mat.metalRoughTex >= 0) {
        Vec3 mr = sampleVT(scene, mat.metalRoughTex, u, v, lodTri, stats);
        roughness *= mr.y;
        metallic *= mr.z;
    }
    Vec3 emissive = mat.emissive;
    if (mat.emissiveTex >= 0) emissive = emissive * sampleVT(scene, mat.emissiveTex, u, v, lodTri, stats);
    float ao = mat.occlusionTex >= 0 ? sampleVT(scene, mat.occlusionTex, u, v, lodTri, stats).x : 1.0f;

    if (mat.normalTex >= 0 && fabsf(det) > 1.0e-20f) {
        // Tangent frame from the UV parameterisation of the triangle.
        float r = 1.0f / det;
        Vec3 T = (e1 * dv2 - e2 * dv1) * r;
        Vec3 dPdv = (e2 * du1 - e1 * du2) * r;
        T = (T - N * N.dot(T)).normalized();
        Vec3 B = N.cross(T);
        // glTF normal maps use +Y = up in the image, i.e. decreasing v.
        if (B.dot(-dPdv) < 0.0f) B = -B;
        Vec3 c = sampleVT(scene, mat.normalTex, u, v, lodTri, stats);
        Vec3 nt((c.x * 2.0f - 1.0f) * mat.normalScale, (c.y * 2.0f - 1.0f) * mat.normalScale,
                c.z * 2.0f - 1.0f);
        N = (T * nt.x + B * nt.y + N * nt.z).normalized();
    }

    radiance += throughput * emissive;

    const Vec3 dir = ray.direction.normalized();
    const float cosTheta = fminf(fmaxf((-dir).dot(N), 0.0f), 1.0f);
    const float fresnel = schlickReflectance(cosTheta, 1.0f / 1.5f);  // F0 = 0.04 dielectric coat

    Vec3 scattered;
    if (randomFloat(rng) < metallic) {
        scattered = reflect(dir, N) + roughness * roughness * randomInUnitSphere(rng);
        throughput = throughput * base;
        spreadAdd = roughness * roughness * kDiffuseConeSpread;
    } else if (randomFloat(rng) < fresnel) {
        scattered = reflect(dir, N) + roughness * roughness * randomInUnitSphere(rng);
        spreadAdd = roughness * roughness * kDiffuseConeSpread;
    } else {
        scattered = N + randomUnitVector(rng);
        if (scattered.lengthSquared() < 1.0e-12f) scattered = N;
        throughput = throughput * base * ao;
        spreadAdd = kDiffuseConeSpread;
    }
    if (scattered.dot(hit.normal) <= 0.0f) return false;
    next = Ray(hit.point + 0.001f * hit.normal, scattered);
    return true;
}

__device__ Vec3 tracePath(Ray ray, const Scene& scene, int maxDepth, uint32_t* rngState, VTStats& stats) {
    Vec3 radiance(0, 0, 0);
    Vec3 throughput(1, 1, 1);
    // Ray cone: footprint width at the ray origin and its growth per unit distance.
    float coneWidth = 0.0f;
    float coneSpread = scene.camera.pixelSpread;

    for (int depth = 0; depth < maxDepth; ++depth) {
        HitRecord hit;
        if (!hitWorld(scene, ray, 0.001f, 1.0e30f, hit)) {
            radiance += throughput * skyColor(ray);
            break;
        }
        coneWidth += coneSpread * hit.t * ray.direction.length();

        if (hit.materialType == MAT_PBR) {
            Ray next;
            float spreadAdd = 0.0f;
            if (!scatterPbr(scene, ray, hit, rngState, throughput, radiance, next,
                            coneWidth, stats, spreadAdd)) break;
            ray = next;
            coneSpread += spreadAdd;
        }
        else if (hit.materialType == MAT_DIFFUSE) {
            Vec3 scatterDirection = hit.normal + randomUnitVector(rngState);
            if (scatterDirection.lengthSquared() < 1.0e-12f) {
                scatterDirection = hit.normal;
            }
            ray = Ray(hit.point + 0.001f * hit.normal, scatterDirection);
            throughput = throughput * hit.albedo;
            coneSpread += kDiffuseConeSpread;
        }
        else if (hit.materialType == MAT_METAL) {
            Vec3 reflected = reflect(ray.direction.normalized(), hit.normal);
            Vec3 scattered = reflected + hit.fuzz * randomInUnitSphere(rngState);
            if (scattered.dot(hit.normal) <= 0.0f) break;
            ray = Ray(hit.point + 0.001f * hit.normal, scattered);
            throughput = throughput * hit.albedo;
            coneSpread += hit.fuzz * kDiffuseConeSpread;
        }
        else { // Dielectric / glass: only reachable from sphere materials
            break;
        }

        // Russian roulette after a few bounces.
        if (depth >= 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            p = fminf(fmaxf(p, 0.05f), 0.95f);
            if (randomFloat(rngState) > p) break;
            throughput = throughput / p;
        }
    }

    return radiance;
}


__device__ inline float clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 0.999f);
}

__device__ inline uint32_t hashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// One pass = `samplesPerPass` samples per pixel. The per-pass radiance sum is written to
// `passSum` (RGB floats, not averaged); the host accumulates passes so that texture residency
// can change between passes. The seed depends on the pass index so passes are independent.
__global__ void renderKernel(float* passSum, int width, int height, int samplesPerPass,
                             int maxDepth, int passIndex, Scene scene) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int pixelIndex = y * width + x;
    uint32_t seed = hashU32(static_cast<uint32_t>(pixelIndex) * 9781u + static_cast<uint32_t>(passIndex) * 6271u + 1u);
    if (seed == 0) seed = 1u;

    const Camera& cam = scene.camera;
    Vec3 pixelColor(0, 0, 0);
    VTStats stats{0, 0, 0};
    for (int s = 0; s < samplesPerPass; ++s) {
        float u = (static_cast<float>(x) + randomFloat(&seed)) / static_cast<float>(width);
        // The output buffer is top-down; invert y to make the sky appear at the top.
        float v = (static_cast<float>(height - 1 - y) + randomFloat(&seed)) / static_cast<float>(height);
        Vec3 direction = cam.lowerLeft + u * cam.horizontal + v * cam.vertical - cam.origin;
        pixelColor += tracePath(Ray(cam.origin, direction), scene, maxDepth, &seed, stats);
    }

    atomicAdd(&scene.counters[0], static_cast<unsigned long long>(stats.lookups));
    atomicAdd(&scene.counters[1], static_cast<unsigned long long>(stats.misses));
    atomicAdd(&scene.counters[2], static_cast<unsigned long long>(stats.fallbackLevels));

    passSum[3 * pixelIndex + 0] = pixelColor.x;
    passSum[3 * pixelIndex + 1] = pixelColor.y;
    passSum[3 * pixelIndex + 2] = pixelColor.z;
}

__global__ void addKernel(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ---------------------------------------------------------------------------------------
// Host side: glTF loading
// ---------------------------------------------------------------------------------------

struct Mat4 {
    float m[16];  // column-major, as in glTF
    static Mat4 identity() {
        Mat4 r{};
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }
    Mat4 operator*(const Mat4& b) const {
        Mat4 r{};
        for (int c = 0; c < 4; ++c)
            for (int row = 0; row < 4; ++row) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += m[k * 4 + row] * b.m[c * 4 + k];
                r.m[c * 4 + row] = s;
            }
        return r;
    }
    Vec3 point(const Vec3& p) const {
        return Vec3(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
                    m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
                    m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
    }
    Vec3 direction(const Vec3& p) const {
        return Vec3(m[0] * p.x + m[4] * p.y + m[8] * p.z,
                    m[1] * p.x + m[5] * p.y + m[9] * p.z,
                    m[2] * p.x + m[6] * p.y + m[10] * p.z);
    }
};

static Mat4 nodeMatrix(const json& node) {
    if (node.contains("matrix")) {
        Mat4 r{};
        for (int i = 0; i < 16; ++i) r.m[i] = node["matrix"][i].get<float>();
        return r;
    }
    float t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
    if (node.contains("translation")) for (int i = 0; i < 3; ++i) t[i] = node["translation"][i].get<float>();
    if (node.contains("rotation"))    for (int i = 0; i < 4; ++i) q[i] = node["rotation"][i].get<float>();
    if (node.contains("scale"))       for (int i = 0; i < 3; ++i) s[i] = node["scale"][i].get<float>();
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    const float R[3][3] = {
        { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w) },
        { 2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w) },
        { 2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y) }
    };
    Mat4 r = Mat4::identity();
    for (int c = 0; c < 3; ++c)
        for (int row = 0; row < 3; ++row) r.m[c * 4 + row] = R[row][c] * s[c];
    r.m[12] = t[0]; r.m[13] = t[1]; r.m[14] = t[2];
    return r;
}

static std::vector<unsigned char> readBinaryFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << path << "\n"; std::exit(EXIT_FAILURE); }
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct GltfFile {
    json doc;
    std::string directory;
    std::vector<std::vector<unsigned char>> buffers;
};

static int componentCount(const std::string& type) {
    if (type == "SCALAR") return 1;
    if (type == "VEC2") return 2;
    if (type == "VEC3") return 3;
    if (type == "VEC4") return 4;
    std::cerr << "Unsupported accessor type " << type << "\n";
    std::exit(EXIT_FAILURE);
}

// Reads an accessor as floats or (for integer types) as raw values converted to float/uint32.
static std::vector<float> readFloatAccessor(const GltfFile& g, int accessorIndex, int expectedComps) {
    const json& acc = g.doc["accessors"][accessorIndex];
    const json& view = g.doc["bufferViews"][acc["bufferView"].get<int>()];
    const int comps = componentCount(acc["type"].get<std::string>());
    if (comps != expectedComps || acc["componentType"].get<int>() != 5126) {
        std::cerr << "Accessor " << accessorIndex << " is not float x" << expectedComps << "\n";
        std::exit(EXIT_FAILURE);
    }
    const size_t count = acc["count"].get<size_t>();
    const size_t stride = view.contains("byteStride") ? view["byteStride"].get<size_t>() : comps * 4;
    const size_t offset = view.value("byteOffset", 0) + acc.value("byteOffset", 0);
    const unsigned char* base = g.buffers[view["buffer"].get<int>()].data() + offset;
    std::vector<float> out(count * comps);
    for (size_t i = 0; i < count; ++i) std::memcpy(&out[i * comps], base + i * stride, comps * 4);
    return out;
}

static std::vector<uint32_t> readIndexAccessor(const GltfFile& g, int accessorIndex) {
    const json& acc = g.doc["accessors"][accessorIndex];
    const json& view = g.doc["bufferViews"][acc["bufferView"].get<int>()];
    const int ctype = acc["componentType"].get<int>();
    const size_t size = ctype == 5121 ? 1 : (ctype == 5123 ? 2 : 4);
    const size_t count = acc["count"].get<size_t>();
    const size_t stride = view.contains("byteStride") ? view["byteStride"].get<size_t>() : size;
    const size_t offset = view.value("byteOffset", 0) + acc.value("byteOffset", 0);
    const unsigned char* base = g.buffers[view["buffer"].get<int>()].data() + offset;
    std::vector<uint32_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        const unsigned char* p = base + i * stride;
        if (size == 1) out[i] = *p;
        else if (size == 2) { uint16_t v; std::memcpy(&v, p, 2); out[i] = v; }
        else { uint32_t v; std::memcpy(&v, p, 4); out[i] = v; }
    }
    return out;
}

static GltfFile loadGltfFile(const std::string& path) {
    GltfFile g;
    std::ifstream in(path);
    if (!in) { std::cerr << "Cannot open " << path << "\n"; std::exit(EXIT_FAILURE); }
    g.doc = json::parse(in);
    const size_t slash = path.find_last_of("/\\");
    g.directory = (slash == std::string::npos) ? "" : path.substr(0, slash + 1);
    for (const json& b : g.doc["buffers"]) {
        if (!b.contains("uri") || b["uri"].get<std::string>().rfind("data:", 0) == 0) {
            std::cerr << "Only external buffer URIs are supported\n";
            std::exit(EXIT_FAILURE);
        }
        g.buffers.push_back(readBinaryFile(g.directory + b["uri"].get<std::string>()));
    }
    return g;
}

// Appends the triangles of every primitive of `meshIndex`, baked into world space.
static void appendMesh(const GltfFile& g, int meshIndex, const Mat4& world, int defaultMaterial,
                       std::vector<Triangle>& out) {
    for (const json& prim : g.doc["meshes"][meshIndex]["primitives"]) {
        if (prim.value("mode", 4) != 4) continue;  // triangles only
        const json& attrs = prim["attributes"];
        const std::vector<float> pos = readFloatAccessor(g, attrs["POSITION"].get<int>(), 3);
        const bool hasNormals = attrs.contains("NORMAL");
        const bool hasUV = attrs.contains("TEXCOORD_0");
        std::vector<float> nrm, uv;
        if (hasNormals) nrm = readFloatAccessor(g, attrs["NORMAL"].get<int>(), 3);
        if (hasUV) uv = readFloatAccessor(g, attrs["TEXCOORD_0"].get<int>(), 2);

        std::vector<uint32_t> idx;
        if (prim.contains("indices")) {
            idx = readIndexAccessor(g, prim["indices"].get<int>());
        } else {
            idx.resize(pos.size() / 3);
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint32_t>(i);
        }
        const int material = prim.contains("material") ? prim["material"].get<int>() : defaultMaterial;

        for (size_t i = 0; i + 2 < idx.size(); i += 3) {
            Triangle tri;
            tri.material = material;
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = idx[i + k];
                tri.p[k] = world.point(Vec3(pos[3 * vi], pos[3 * vi + 1], pos[3 * vi + 2]));
                if (hasNormals)
                    tri.n[k] = world.direction(Vec3(nrm[3 * vi], nrm[3 * vi + 1], nrm[3 * vi + 2])).normalized();
                tri.u[k] = hasUV ? uv[2 * vi] : 0.0f;
                tri.v[k] = hasUV ? uv[2 * vi + 1] : 0.0f;
            }
            if (!hasNormals) {
                Vec3 n = (tri.p[1] - tri.p[0]).cross(tri.p[2] - tri.p[0]).normalized();
                tri.n[0] = tri.n[1] = tri.n[2] = n;
            }
            out.push_back(tri);
        }
    }
}

static void appendNode(const GltfFile& g, int nodeIndex, const Mat4& parent, int defaultMaterial,
                       std::vector<Triangle>& out) {
    const json& node = g.doc["nodes"][nodeIndex];
    const Mat4 world = parent * nodeMatrix(node);
    if (node.contains("mesh")) appendMesh(g, node["mesh"].get<int>(), world, defaultMaterial, out);
    if (node.contains("children"))
        for (const json& c : node["children"]) appendNode(g, c.get<int>(), world, defaultMaterial, out);
}

static double msSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// ---------------------------------------------------------------------------------------
// Host side: virtual textures (.ttx files, tile pool, page table)
// ---------------------------------------------------------------------------------------

struct TtxFile {
    std::string path;
    TtxHeader header;
    std::vector<TtxMip> mips;
    uint32_t pageOffset = 0;   // first page id of this texture in the global page table
};

struct TextureLibrary {
    std::string directory;
    std::vector<TtxFile> files;
    std::map<std::string, int> byStem;
    uint64_t totalPages = 0;

    // Returns the virtual texture index for the image `stem` (opens the header only).
    int get(const std::string& stem) {
        auto found = byStem.find(stem);
        if (found != byStem.end()) return found->second;

        TtxFile f;
        f.path = directory + stem + ".ttx";
        std::ifstream in(f.path, std::ios::binary);
        if (!in) {
            std::cerr << "Missing " << f.path << ". Convert the textures first (tools\\convert_textures.bat).\n";
            std::exit(EXIT_FAILURE);
        }
        in.read(reinterpret_cast<char*>(&f.header), sizeof(TtxHeader));
        if (!in || std::memcmp(f.header.magic, "TTX1", 4) != 0 || f.header.mipCount > kTtxMaxMips) {
            std::cerr << f.path << " is not a valid .ttx file\n";
            std::exit(EXIT_FAILURE);
        }
        f.mips.resize(f.header.mipCount);
        in.read(reinterpret_cast<char*>(f.mips.data()), f.mips.size() * sizeof(TtxMip));
        if (!files.empty() && (files[0].header.tileSize != f.header.tileSize ||
                               files[0].header.border != f.header.border)) {
            std::cerr << "All .ttx files must share the same tile size\n";
            std::exit(EXIT_FAILURE);
        }
        f.pageOffset = static_cast<uint32_t>(totalPages);
        totalPages += f.header.totalTiles;
        files.push_back(std::move(f));
        byStem[stem] = static_cast<int>(files.size()) - 1;
        return byStem[stem];
    }
};

static std::string imageStem(const std::string& uri) {
    size_t slash = uri.find_last_of("/\\");
    std::string name = slash == std::string::npos ? uri : uri.substr(slash + 1);
    size_t dot = name.find_last_of('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

static int textureRef(const GltfFile& g, int textureIndex, TextureLibrary& lib) {
    const int source = g.doc["textures"][textureIndex]["source"].get<int>();
    return lib.get(imageStem(g.doc["images"][source]["uri"].get<std::string>()));
}

struct PoolInfo {
    size_t slots = 0;
    size_t totalTiles = 0;
    size_t tileBytes = 0;
    size_t alwaysResident = 0;   // single-tile mips at the tail of every chain
    size_t randomResident = 0;   // arbitrary other tiles that fit in the remaining budget
    double fillMs = 0.0;
};

// Decides which tiles are resident and reads them from disk into `poolData`.
// Slot assignment: first the single-tile tail mips of every texture (so any lookup can always
// fall back to something), then a deterministic random subset of the remaining tiles until the
// budget is exhausted (tailOnly: skip the random part and start with just the tail). This is the
// initial state; the TileStreamer changes it between passes. budgetMiB <= 0 means "everything fits".
static PoolInfo buildResidency(const TextureLibrary& lib, double budgetMiB, bool tailOnly,
                               std::vector<int>& pageTable, std::vector<unsigned char>& poolData,
                               std::vector<int>& slotOwner, std::vector<char>& pinned) {
    auto t0 = std::chrono::steady_clock::now();
    PoolInfo info;
    info.tileBytes = lib.files[0].header.tileBytes;
    info.totalTiles = static_cast<size_t>(lib.totalPages);
    info.slots = budgetMiB > 0.0 ? static_cast<size_t>(budgetMiB * 1024.0 * 1024.0 / info.tileBytes)
                                 : info.totalTiles;
    info.slots = std::min(info.slots, info.totalTiles);

    struct PageRef { int file, mip, tile; };
    std::vector<PageRef> mandatory, optional;
    for (size_t fi = 0; fi < lib.files.size(); ++fi)
        for (size_t mi = 0; mi < lib.files[fi].mips.size(); ++mi) {
            const TtxMip& m = lib.files[fi].mips[mi];
            const int count = static_cast<int>(m.tilesX * m.tilesY);
            for (int t = 0; t < count; ++t)
                (count == 1 ? mandatory : optional).push_back({static_cast<int>(fi), static_cast<int>(mi), t});
        }
    if (info.slots < mandatory.size()) {
        std::cerr << "Texture budget too small: need at least "
                  << (mandatory.size() * info.tileBytes) / (1024.0 * 1024.0) << " MiB for the always-resident mips\n";
        std::exit(EXIT_FAILURE);
    }
    std::mt19937 rng(12345);
    std::shuffle(optional.begin(), optional.end(), rng);

    std::vector<PageRef> assigned = mandatory;
    const size_t extra = tailOnly ? 0 : std::min(optional.size(), info.slots - mandatory.size());
    assigned.insert(assigned.end(), optional.begin(), optional.begin() + extra);
    info.alwaysResident = mandatory.size();
    info.randomResident = extra;

    pageTable.assign(static_cast<size_t>(lib.totalPages), -1);
    poolData.assign(info.slots * info.tileBytes, 0);
    slotOwner.assign(info.slots, -1);
    pinned.assign(static_cast<size_t>(lib.totalPages), 0);
    std::vector<std::ifstream> streams;
    for (const TtxFile& f : lib.files) streams.emplace_back(f.path, std::ios::binary);
    for (size_t slot = 0; slot < assigned.size(); ++slot) {
        const PageRef& r = assigned[slot];
        const TtxFile& f = lib.files[r.file];
        const uint64_t local = f.mips[r.mip].firstTile + static_cast<uint64_t>(r.tile);
        streams[r.file].seekg(static_cast<std::streamoff>(f.header.dataOffset + local * f.header.tileBytes));
        streams[r.file].read(reinterpret_cast<char*>(&poolData[slot * info.tileBytes]), info.tileBytes);
        const size_t page = f.pageOffset + local;
        pageTable[page] = static_cast<int>(slot);
        slotOwner[slot] = static_cast<int>(page);
        if (slot < mandatory.size()) pinned[page] = 1;
    }
    info.fillMs = msSince(t0);
    return info;
}

// ---------------------------------------------------------------------------------------
// Tile streamer (CPU side): between passes it looks at which tiles the kernel wanted, reads the
// missing ones from disk, copies them into the pool and updates the page table. The kernel
// never touches the disk; it only reports what it needed.
// ---------------------------------------------------------------------------------------

struct StreamStats {
    size_t missing = 0;   // tiles wanted this pass that were not resident
    size_t loaded = 0;
    size_t evicted = 0;
    size_t blocked = 0;   // wanted tiles that could not get a slot (pool full of tiles used this pass)
    double mib = 0.0;
    double ms = 0.0;
};

struct TileStreamer {
    const TextureLibrary* lib = nullptr;
    std::vector<int>* pageTable = nullptr;   // host copy, uploaded after every update
    std::vector<int> slotOwner;              // page id per pool slot, -1 = free
    std::vector<char> pinned;                // per page: never evicted (always-resident tail)
    std::vector<unsigned> lastUsed;          // per slot: last pass that used it, plus one (0 = never)
    std::vector<int> pageFile;               // page id -> texture file index
    std::vector<std::ifstream> files;
    std::vector<unsigned char> staging;
    unsigned char* devicePool = nullptr;
    int* devicePageTable = nullptr;
    size_t tileBytes = 0;

    void init(const TextureLibrary& l, std::vector<int>& table, std::vector<int> owners, std::vector<char> pins,
              unsigned char* dPool, int* dTable, size_t bytes) {
        lib = &l;
        pageTable = &table;
        slotOwner = std::move(owners);
        pinned = std::move(pins);
        lastUsed.assign(slotOwner.size(), 0);
        devicePool = dPool;
        devicePageTable = dTable;
        tileBytes = bytes;
        staging.resize(bytes);
        pageFile.assign(static_cast<size_t>(l.totalPages), 0);
        for (size_t fi = 0; fi < l.files.size(); ++fi) {
            for (uint64_t p = 0; p < l.files[fi].header.totalTiles; ++p) pageFile[l.files[fi].pageOffset + p] = static_cast<int>(fi);
            files.emplace_back(l.files[fi].path, std::ios::binary);
        }
    }

    // `pageUse`: per page, how often this pass wanted it. `maxLoads` caps tiles loaded per call
    // (the simulated disk/PCIe budget); 0 disables streaming (residency stays as it is).
    StreamStats update(const std::vector<unsigned int>& pageUse, unsigned pass, size_t maxLoads) {
        StreamStats s;
        std::vector<int>& pt = *pageTable;
        const unsigned stamp = pass + 1;

        for (size_t p = 0; p < pt.size(); ++p)
            if (pageUse[p] && pt[p] >= 0) lastUsed[pt[p]] = stamp;

        std::vector<std::pair<unsigned int, int>> missing;   // (lookups, page)
        for (size_t p = 0; p < pt.size(); ++p)
            if (pageUse[p] && pt[p] < 0) missing.push_back({pageUse[p], static_cast<int>(p)});
        s.missing = missing.size();
        if (maxLoads == 0 || missing.empty()) return s;
        std::sort(missing.begin(), missing.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        // Free slots first, then least recently used tiles that this pass did not need.
        std::vector<int> freeSlots, victims;
        for (size_t slot = 0; slot < slotOwner.size(); ++slot) {
            if (slotOwner[slot] < 0) freeSlots.push_back(static_cast<int>(slot));
            else if (!pinned[slotOwner[slot]] && lastUsed[slot] != stamp) victims.push_back(static_cast<int>(slot));
        }
        std::stable_sort(victims.begin(), victims.end(), [this](int a, int b) { return lastUsed[a] < lastUsed[b]; });
        size_t nextFree = 0, nextVictim = 0;

        auto t0 = std::chrono::steady_clock::now();
        const size_t count = std::min(maxLoads, missing.size());
        for (size_t i = 0; i < count; ++i) {
            const int page = missing[i].second;
            int slot;
            if (nextFree < freeSlots.size()) {
                slot = freeSlots[nextFree++];
            } else if (nextVictim < victims.size()) {
                slot = victims[nextVictim++];
                pt[slotOwner[slot]] = -1;
                ++s.evicted;
            } else {
                s.blocked = count - i;
                break;
            }
            const int fi = pageFile[page];
            const uint64_t local = static_cast<uint64_t>(page) - lib->files[fi].pageOffset;
            files[fi].seekg(static_cast<std::streamoff>(lib->files[fi].header.dataOffset + local * tileBytes));
            files[fi].read(reinterpret_cast<char*>(staging.data()), tileBytes);
            CUDA_CHECK(cudaMemcpy(devicePool + static_cast<size_t>(slot) * tileBytes, staging.data(), tileBytes,
                                  cudaMemcpyHostToDevice));
            slotOwner[slot] = page;
            pt[page] = slot;
            lastUsed[slot] = stamp;
            ++s.loaded;
        }
        CUDA_CHECK(cudaMemcpy(devicePageTable, pt.data(), pt.size() * sizeof(int), cudaMemcpyHostToDevice));
        s.mib = static_cast<double>(s.loaded) * tileBytes / (1024.0 * 1024.0);
        s.ms = msSince(t0);
        return s;
    }
};

// Host side of the miss feedback: turns the per-page use counters written by the kernel into a
// working-set report and the ordered list of tiles a loader would have to fetch.
static void reportTileRequests(const TextureLibrary& lib, const std::vector<int>& pageTable,
                               const std::vector<unsigned int>& pageUse, const PoolInfo& pool) {
    struct MipRow { size_t touched = 0, resident = 0, missing = 0; unsigned long long uses = 0, missUses = 0; };
    std::vector<MipRow> rows(kTtxMaxMips);
    struct Request { int file, mip; uint32_t tile; unsigned int count; };
    std::vector<Request> missing;
    int maxMip = 0;

    for (size_t fi = 0; fi < lib.files.size(); ++fi) {
        const TtxFile& f = lib.files[fi];
        for (size_t mi = 0; mi < f.mips.size(); ++mi) {
            const TtxMip& m = f.mips[mi];
            const uint32_t count = m.tilesX * m.tilesY;
            for (uint32_t t = 0; t < count; ++t) {
                const uint64_t page = f.pageOffset + m.firstTile + t;
                const unsigned int uses = pageUse[page];
                if (uses == 0) continue;
                MipRow& r = rows[mi];
                maxMip = std::max(maxMip, static_cast<int>(mi));
                ++r.touched;
                r.uses += uses;
                if (pageTable[page] >= 0) {
                    ++r.resident;
                } else {
                    ++r.missing;
                    r.missUses += uses;
                    missing.push_back({static_cast<int>(fi), static_cast<int>(mi), t, uses});
                }
            }
        }
    }

    size_t touched = 0, missingTiles = 0;
    for (const MipRow& r : rows) { touched += r.touched; missingTiles += r.missing; }
    const double tileMiB = static_cast<double>(pool.tileBytes) / (1024.0 * 1024.0);
    std::cout << "Tile requests (what the view wanted at its selected mip):\n";
    std::cout << "  working set: " << touched << " tiles (" << touched * tileMiB << " MiB), pool holds "
              << pool.slots << " tiles; missing now: " << missingTiles << " tiles (" << missingTiles * tileMiB << " MiB)\n";
    std::cout << "  mip  touched  resident  missing  lookups      lookups on missing\n";
    for (int m = 0; m <= maxMip; ++m) {
        const MipRow& r = rows[m];
        std::printf("  %3d  %7zu  %8zu  %7zu  %11llu  %11llu\n", m, r.touched, r.resident, r.missing, r.uses, r.missUses);
    }

    std::sort(missing.begin(), missing.end(), [](const Request& a, const Request& b) { return a.count > b.count; });
    std::cout << "  hottest missing tiles (a loader would fetch these first):\n";
    for (size_t i = 0; i < std::min<size_t>(5, missing.size()); ++i) {
        const Request& r = missing[i];
        const TtxMip& m = lib.files[r.file].mips[r.mip];
        std::printf("    %s mip %d tile (%u,%u): %u lookups\n", lib.files[r.file].path.c_str(), r.mip,
                    r.tile % m.tilesX, r.tile / m.tilesX, r.count);
    }
}

static std::vector<PbrMaterial> loadMaterials(const GltfFile& g, TextureLibrary& lib) {
    std::vector<PbrMaterial> out;
    auto texIndex = [](const json& j, const char* key) -> int {
        return j.contains(key) ? j[key]["index"].get<int>() : -1;
    };
    auto newMaterial = [] {
        PbrMaterial pm{};
        pm.baseColor = Vec3(1, 1, 1);
        pm.metallic = 1.0f;
        pm.roughness = 1.0f;
        pm.normalScale = 1.0f;
        pm.baseTex = pm.metalRoughTex = pm.emissiveTex = pm.occlusionTex = pm.normalTex = -1;
        return pm;
    };
    if (g.doc.contains("materials")) {
        for (const json& m : g.doc["materials"]) {
            PbrMaterial pm = newMaterial();
            int baseTex = -1, mrTex = -1;
            if (m.contains("pbrMetallicRoughness")) {
                const json& p = m["pbrMetallicRoughness"];
                if (p.contains("baseColorFactor"))
                    pm.baseColor = Vec3(p["baseColorFactor"][0].get<float>(), p["baseColorFactor"][1].get<float>(), p["baseColorFactor"][2].get<float>());
                pm.metallic = p.value("metallicFactor", 1.0f);
                pm.roughness = p.value("roughnessFactor", 1.0f);
                baseTex = texIndex(p, "baseColorTexture");
                mrTex = texIndex(p, "metallicRoughnessTexture");
            }
            if (m.contains("emissiveFactor"))
                pm.emissive = Vec3(m["emissiveFactor"][0].get<float>(), m["emissiveFactor"][1].get<float>(), m["emissiveFactor"][2].get<float>());
            if (m.contains("normalTexture")) pm.normalScale = m["normalTexture"].value("scale", 1.0f);
            const int emTex = texIndex(m, "emissiveTexture");
            const int aoTex = texIndex(m, "occlusionTexture");
            const int nmTex = texIndex(m, "normalTexture");
            if (baseTex >= 0) pm.baseTex = textureRef(g, baseTex, lib);
            if (mrTex >= 0) pm.metalRoughTex = textureRef(g, mrTex, lib);
            if (emTex >= 0) pm.emissiveTex = textureRef(g, emTex, lib);
            if (aoTex >= 0) pm.occlusionTex = textureRef(g, aoTex, lib);
            if (nmTex >= 0) pm.normalTex = textureRef(g, nmTex, lib);
            out.push_back(pm);
        }
    }
    // Fallback material for primitives without one.
    PbrMaterial def = newMaterial();
    def.baseColor = Vec3(0.8f, 0.8f, 0.8f);
    def.metallic = 0.0f;
    out.push_back(def);
    return out;
}


// ---------------------------------------------------------------------------------------
// Host side: BVH (median split on the longest centroid axis)
// ---------------------------------------------------------------------------------------

struct BuildItem {
    Vec3 bmin, bmax, centroid;
    int triangle;
};

static float axisValue(const Vec3& v, int axis) { return axis == 0 ? v.x : (axis == 1 ? v.y : v.z); }

static int buildBVH(std::vector<BVHNode>& nodes, std::vector<BuildItem>& items, int begin, int end) {
    const int nodeIndex = static_cast<int>(nodes.size());
    nodes.emplace_back();

    Vec3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
    Vec3 cmin = bmin, cmax = bmax;
    for (int i = begin; i < end; ++i) {
        const BuildItem& it = items[i];
        bmin = Vec3(std::min(bmin.x, it.bmin.x), std::min(bmin.y, it.bmin.y), std::min(bmin.z, it.bmin.z));
        bmax = Vec3(std::max(bmax.x, it.bmax.x), std::max(bmax.y, it.bmax.y), std::max(bmax.z, it.bmax.z));
        cmin = Vec3(std::min(cmin.x, it.centroid.x), std::min(cmin.y, it.centroid.y), std::min(cmin.z, it.centroid.z));
        cmax = Vec3(std::max(cmax.x, it.centroid.x), std::max(cmax.y, it.centroid.y), std::max(cmax.z, it.centroid.z));
    }

    const Vec3 extent = cmax - cmin;
    int axis = 0;
    if (extent.y > axisValue(extent, axis)) axis = 1;
    if (extent.z > axisValue(extent, axis)) axis = 2;

    const int count = end - begin;
    if (count <= 4 || axisValue(extent, axis) <= 0.0f) {
        nodes[nodeIndex].bmin = bmin; nodes[nodeIndex].bmax = bmax;
        nodes[nodeIndex].offset = begin; nodes[nodeIndex].count = count;
        return nodeIndex;
    }

    const int mid = (begin + end) / 2;
    std::nth_element(items.begin() + begin, items.begin() + mid, items.begin() + end,
                     [axis](const BuildItem& a, const BuildItem& b) {
                         return axisValue(a.centroid, axis) < axisValue(b.centroid, axis);
                     });
    buildBVH(nodes, items, begin, mid);                       // left child == nodeIndex + 1
    const int right = buildBVH(nodes, items, mid, end);
    nodes[nodeIndex].bmin = bmin; nodes[nodeIndex].bmax = bmax;
    nodes[nodeIndex].offset = right; nodes[nodeIndex].count = 0;
    return nodeIndex;
}

// Builds the BVH and reorders `triangles` so that leaves reference contiguous ranges.
static std::vector<BVHNode> buildBVHFor(std::vector<Triangle>& triangles) {
    std::vector<BuildItem> items(triangles.size());
    for (size_t i = 0; i < triangles.size(); ++i) {
        const Triangle& t = triangles[i];
        BuildItem& it = items[i];
        it.triangle = static_cast<int>(i);
        it.bmin = Vec3(std::min({t.p[0].x, t.p[1].x, t.p[2].x}), std::min({t.p[0].y, t.p[1].y, t.p[2].y}),
                       std::min({t.p[0].z, t.p[1].z, t.p[2].z}));
        it.bmax = Vec3(std::max({t.p[0].x, t.p[1].x, t.p[2].x}), std::max({t.p[0].y, t.p[1].y, t.p[2].y}),
                       std::max({t.p[0].z, t.p[1].z, t.p[2].z}));
        it.centroid = (it.bmin + it.bmax) * 0.5f;
    }
    std::vector<BVHNode> nodes;
    nodes.reserve(triangles.size() / 2 + 1);
    if (!items.empty()) buildBVH(nodes, items, 0, static_cast<int>(items.size()));

    std::vector<Triangle> sorted(triangles.size());
    for (size_t i = 0; i < items.size(); ++i) sorted[i] = triangles[items[i].triangle];
    triangles.swap(sorted);
    return nodes;
}

// ---------------------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------------------

static void writeU16(std::ofstream& out, uint16_t value) {
    char bytes[2] = { static_cast<char>(value & 0xFF), static_cast<char>((value >> 8) & 0xFF) };
    out.write(bytes, 2);
}

static void writeU32(std::ofstream& out, uint32_t value) {
    char bytes[4] = {
        static_cast<char>(value & 0xFF),
        static_cast<char>((value >> 8) & 0xFF),
        static_cast<char>((value >> 16) & 0xFF),
        static_cast<char>((value >> 24) & 0xFF)
    };
    out.write(bytes, 4);
}

static bool saveBMP(const std::string& filename, const std::vector<unsigned char>& rgb,
                    int width, int height) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) return false;

    const uint32_t rowBytes = static_cast<uint32_t>(width * 3);
    const uint32_t paddedRowBytes = (rowBytes + 3u) & ~3u;
    const uint32_t imageBytes = paddedRowBytes * static_cast<uint32_t>(height);
    const uint32_t fileBytes = 54u + imageBytes;

    out.put('B'); out.put('M');
    writeU32(out, fileBytes);
    writeU16(out, 0); writeU16(out, 0);
    writeU32(out, 54);
    writeU32(out, 40);
    writeU32(out, static_cast<uint32_t>(width));
    writeU32(out, static_cast<uint32_t>(height));
    writeU16(out, 1);
    writeU16(out, 24);
    writeU32(out, 0);
    writeU32(out, imageBytes);
    writeU32(out, 2835); writeU32(out, 2835);
    writeU32(out, 0); writeU32(out, 0);

    const char padding[3] = {0, 0, 0};
    const int paddingCount = static_cast<int>(paddedRowBytes - rowBytes);
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * width + x) * 3;
            out.put(static_cast<char>(rgb[idx + 2])); // BMP stores B, G, R
            out.put(static_cast<char>(rgb[idx + 1]));
            out.put(static_cast<char>(rgb[idx + 0]));
        }
        out.write(padding, paddingCount);
    }
    return static_cast<bool>(out);
}

static bool savePPM(const std::string& filename, const std::vector<unsigned char>& rgb,
                    int width, int height) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return static_cast<bool>(out);
}

// Converts an accumulated radiance sum (RGB floats, `count` samples per pixel) into the 8-bit
// image the viewer sees: average, gamma 2, clamp. Same math as the old single-pass kernel.
static std::vector<unsigned char> toDisplay(const std::vector<float>& sum, double count) {
    std::vector<unsigned char> out(sum.size());
    for (size_t i = 0; i < sum.size(); ++i) {
        const float v = std::sqrt(std::max(static_cast<float>(sum[i] / count), 0.0f));
        out[i] = static_cast<unsigned char>(256.0f * std::min(std::max(v, 0.0f), 0.999f));
    }
    return out;
}

static double psnr(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    double mse = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(a.size());
    return mse <= 1.0e-12 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

int main(int argc, char** argv) {
    int width = 800;
    int height = 450;
    int samplesPerPixel = 32;
    std::string outputBase = "gpu_path_tracer";
    std::string modelPath = "DamagedHelmet.gltf";

    // Texture streaming simulation options.
    double texBudgetMiB = 32.0;          // size of the tile pool (simulated GPU memory); 0 = unlimited
    float lodBias = 0.0f;
    std::string tiledDir = "tiled/";
    int passes = 1;                      // the samples are split into this many passes
    size_t loadTilesPerPass = 0;         // streaming budget per pass (tiles); 0 = residency never changes
    bool texInitialTailOnly = false;     // start with only the always-resident tail instead of a random fill
    int discardPasses = 0;               // leave the first K passes out of the final image
    bool compare = false;                // also render with every tile resident and report PSNR

    std::vector<std::string> args;
    bool badOption = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tex-budget-mb" && i + 1 < argc) texBudgetMiB = std::atof(argv[++i]);
        else if (a == "--tex-lod-bias" && i + 1 < argc) lodBias = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--tiled-dir" && i + 1 < argc) {
            tiledDir = argv[++i];
            if (tiledDir.back() != '/' && tiledDir.back() != '\\') tiledDir += '/';
        }
        else if (a == "--passes" && i + 1 < argc) passes = std::atoi(argv[++i]);
        else if (a == "--tex-load-tiles" && i + 1 < argc) loadTilesPerPass = static_cast<size_t>(std::atoll(argv[++i]));
        else if (a == "--tex-initial" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "tail") texInitialTailOnly = true;
            else if (mode != "random") badOption = true;
        }
        else if (a == "--discard-passes" && i + 1 < argc) discardPasses = std::atoi(argv[++i]);
        else if (a == "--compare") compare = true;
        else if (a.rfind("--", 0) == 0) badOption = true;
        else args.push_back(a);
    }
    if (args.size() > 0) width = std::atoi(args[0].c_str());
    if (args.size() > 1) height = std::atoi(args[1].c_str());
    if (args.size() > 2) samplesPerPixel = std::atoi(args[2].c_str());
    if (args.size() > 3) outputBase = args[3];
    if (args.size() > 4) modelPath = args[4];
    Vec3 viewDir(0.35f, 0.15f, 1.0f);   // direction from the model towards the camera
    if (args.size() > 7) viewDir = Vec3(static_cast<float>(std::atof(args[5].c_str())),
                                        static_cast<float>(std::atof(args[6].c_str())),
                                        static_cast<float>(std::atof(args[7].c_str())));

    if (badOption || passes < 1 || discardPasses < 0 || discardPasses >= passes || width < 1 || height < 1 || samplesPerPixel < 1 || width > 16384 || height > 16384) {
        std::cerr << "Usage: " << argv[0] << " [width] [height] [samples_per_pixel] [output_base] [model.gltf] [view_x view_y view_z]\n"
                  << "       [--tex-budget-mb N] [--tex-lod-bias F] [--tiled-dir DIR]\n"
                  << "       [--passes N] [--tex-load-tiles N] [--tex-initial random|tail] [--discard-passes K] [--compare]\n";
        return EXIT_FAILURE;
    }
    const int maxDepth = 10;

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "No CUDA-capable GPU was detected.\n";
        return EXIT_FAILURE;
    }
    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::cout << "GPU: " << prop.name << "\n";

    // ---- 1. Load model, materials and textures --------------------------------------
    std::cout << "Loading " << modelPath << "...\n";
    auto tLoad = std::chrono::steady_clock::now();
    GltfFile gltf = loadGltfFile(modelPath);

    TextureLibrary textures;
    textures.directory = tiledDir;
    std::vector<PbrMaterial> materials = loadMaterials(gltf, textures);
    const int defaultMaterial = static_cast<int>(materials.size()) - 1;

    std::vector<int> roots;
    if (gltf.doc.contains("scenes")) {
        const int sceneIndex = gltf.doc.value("scene", 0);
        for (const json& n : gltf.doc["scenes"][sceneIndex]["nodes"]) roots.push_back(n.get<int>());
    } else {
        std::vector<bool> isChild(gltf.doc["nodes"].size(), false);
        for (const json& n : gltf.doc["nodes"])
            if (n.contains("children")) for (const json& c : n["children"]) isChild[c.get<int>()] = true;
        for (size_t i = 0; i < isChild.size(); ++i) if (!isChild[i]) roots.push_back(static_cast<int>(i));
    }
    std::vector<Triangle> triangles;
    for (int r : roots) appendNode(gltf, r, Mat4::identity(), defaultMaterial, triangles);
    if (triangles.empty()) { std::cerr << "Model contains no triangles\n"; return EXIT_FAILURE; }
    const double loadMs = msSince(tLoad);

    // ---- 2. Build BVH ---------------------------------------------------------------
    auto tBvh = std::chrono::steady_clock::now();
    std::vector<BVHNode> nodes = buildBVHFor(triangles);
    const double bvhMs = msSince(tBvh);

    Vec3 boundsMin = nodes[0].bmin, boundsMax = nodes[0].bmax;
    const Vec3 center = (boundsMin + boundsMax) * 0.5f;
    const float radius = (boundsMax - boundsMin).length() * 0.5f;

    // ---- 3. Scene setup: ground, camera framed on the model bounds ------------------
    const Sphere hostSpheres[] = {
        { Vec3(center.x, boundsMin.y - 1000.0f, center.z), 1000.0f, MAT_DIFFUSE, Vec3(0.5f, 0.5f, 0.5f), 0.0f, 1.5f }
    };
    const int sphereCount = static_cast<int>(sizeof(hostSpheres) / sizeof(hostSpheres[0]));

    const float vfov = 30.0f * 3.14159265f / 180.0f;
    Camera cam;
    cam.origin = center + viewDir.normalized() * (radius / sinf(vfov * 0.5f));
    const Vec3 forward = (center - cam.origin).normalized();
    const Vec3 right = forward.cross(Vec3(0, 1, 0)).normalized();
    const Vec3 up = right.cross(forward);
    const float halfH = tanf(vfov * 0.5f);
    const float halfW = halfH * static_cast<float>(width) / static_cast<float>(height);
    cam.horizontal = right * (2.0f * halfW);
    cam.vertical = up * (2.0f * halfH);
    cam.lowerLeft = cam.origin + forward - cam.horizontal * 0.5f - cam.vertical * 0.5f;
    cam.pixelSpread = 2.0f * halfH / static_cast<float>(height);

    std::cout << "Triangles: " << triangles.size() << ", BVH nodes: " << nodes.size()
              << ", materials: " << materials.size() << ", textures: " << textures.files.size() << "\n";

    // ---- 3b. Texture residency: tile pool (simulated GPU memory) + page table ---------
    std::vector<int> pageTable, slotOwner;
    std::vector<char> pinned;
    std::vector<unsigned char> poolData;
    const PoolInfo pool = buildResidency(textures, texBudgetMiB, texInitialTailOnly, pageTable, poolData,
                                         slotOwner, pinned);
    const double virtualMiB = static_cast<double>(pool.totalTiles) * pool.tileBytes / (1024.0 * 1024.0);
    const double poolMiB = static_cast<double>(pool.slots) * pool.tileBytes / (1024.0 * 1024.0);
    std::cout << "Texture pool: " << poolMiB << " MiB (" << pool.slots << " tiles) for " << virtualMiB
              << " MiB of virtual textures (" << pool.totalTiles << " tiles); initially "
              << 100.0 * (pool.alwaysResident + pool.randomResident) / pool.totalTiles << "% resident: "
              << pool.alwaysResident << " always-resident tail tiles + " << pool.randomResident << " others\n";

    std::vector<VTex> vtexHost(textures.files.size());
    for (size_t i = 0; i < textures.files.size(); ++i) {
        const TtxFile& f = textures.files[i];
        VTex& d = vtexHost[i];
        d.width = static_cast<int>(f.header.width);
        d.height = static_cast<int>(f.header.height);
        d.mipCount = static_cast<int>(f.header.mipCount);
        d.srgb = static_cast<int>(f.header.srgb);
        d.pageOffset = static_cast<int>(f.pageOffset);
        for (size_t m = 0; m < f.mips.size(); ++m)
            d.mips[m] = { static_cast<int>(f.mips[m].width), static_cast<int>(f.mips[m].height),
                          static_cast<int>(f.mips[m].tilesX), static_cast<int>(f.mips[m].firstTile) };
    }
    {
        float lut[256];
        for (int i = 0; i < 256; ++i) {
            const float c = i / 255.0f;
            lut[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_srgbLut, lut, sizeof(lut)));
    }

    // ---- 4. Upload ------------------------------------------------------------------
    auto tUpload = std::chrono::steady_clock::now();
    Sphere* deviceSpheres = nullptr;
    BVHNode* deviceNodes = nullptr;
    Triangle* deviceTriangles = nullptr;
    PbrMaterial* deviceMaterials = nullptr;
    VTex* deviceVTex = nullptr;
    int* devicePageTable = nullptr;
    unsigned char* devicePool = nullptr;
    unsigned long long* deviceCounters = nullptr;
    unsigned int* devicePageUse = nullptr;
    const size_t pixelFloats = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    float *devicePass = nullptr, *deviceAll = nullptr, *deviceKeep = nullptr;

    CUDA_CHECK(cudaMalloc(&deviceSpheres, sizeof(hostSpheres)));
    CUDA_CHECK(cudaMemcpy(deviceSpheres, hostSpheres, sizeof(hostSpheres), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceNodes, nodes.size() * sizeof(BVHNode)));
    CUDA_CHECK(cudaMemcpy(deviceNodes, nodes.data(), nodes.size() * sizeof(BVHNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceTriangles, triangles.size() * sizeof(Triangle)));
    CUDA_CHECK(cudaMemcpy(deviceTriangles, triangles.data(), triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceMaterials, materials.size() * sizeof(PbrMaterial)));
    CUDA_CHECK(cudaMemcpy(deviceMaterials, materials.data(), materials.size() * sizeof(PbrMaterial), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceVTex, vtexHost.size() * sizeof(VTex)));
    CUDA_CHECK(cudaMemcpy(deviceVTex, vtexHost.data(), vtexHost.size() * sizeof(VTex), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&devicePageTable, pageTable.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(devicePageTable, pageTable.data(), pageTable.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&devicePool, poolData.size()));
    CUDA_CHECK(cudaMemcpy(devicePool, poolData.data(), poolData.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceCounters, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&devicePageUse, pageTable.size() * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&devicePass, pixelFloats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceAll, pixelFloats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceKeep, pixelFloats * sizeof(float)));
    CUDA_CHECK(cudaMemset(deviceAll, 0, pixelFloats * sizeof(float)));
    CUDA_CHECK(cudaMemset(deviceKeep, 0, pixelFloats * sizeof(float)));

    Scene scene{};
    scene.camera = cam;
    scene.spheres = deviceSpheres;
    scene.sphereCount = sphereCount;
    scene.nodes = deviceNodes;
    scene.nodeCount = static_cast<int>(nodes.size());
    scene.triangles = deviceTriangles;
    scene.materials = deviceMaterials;
    scene.vtex = deviceVTex;
    scene.pageTable = devicePageTable;
    scene.pool = devicePool;
    scene.tileSize = static_cast<int>(textures.files[0].header.tileSize);
    scene.border = static_cast<int>(textures.files[0].header.border);
    scene.tileBytes = static_cast<int>(pool.tileBytes);
    scene.lodBias = lodBias;
    scene.counters = deviceCounters;
    scene.pageUse = devicePageUse;

    // Reference renderer for --compare: same scene and seeds, but every tile is resident.
    Scene refScene = scene;
    unsigned char* refPool = nullptr;
    int* refPageTable = nullptr;
    unsigned long long* refCounters = nullptr;
    unsigned int* refPageUse = nullptr;
    float *refPass = nullptr, *refAll = nullptr, *refKeep = nullptr;
    if (compare) {
        std::vector<int> fullTable, fullOwner;
        std::vector<char> fullPinned;
        std::vector<unsigned char> fullPool;
        buildResidency(textures, 0.0, false, fullTable, fullPool, fullOwner, fullPinned);
        CUDA_CHECK(cudaMalloc(&refPool, fullPool.size()));
        CUDA_CHECK(cudaMemcpy(refPool, fullPool.data(), fullPool.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&refPageTable, fullTable.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(refPageTable, fullTable.data(), fullTable.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&refCounters, 3 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&refPageUse, fullTable.size() * sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&refPass, pixelFloats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&refAll, pixelFloats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&refKeep, pixelFloats * sizeof(float)));
        CUDA_CHECK(cudaMemset(refAll, 0, pixelFloats * sizeof(float)));
        CUDA_CHECK(cudaMemset(refKeep, 0, pixelFloats * sizeof(float)));
        refScene.pool = refPool;
        refScene.pageTable = refPageTable;
        refScene.counters = refCounters;
        refScene.pageUse = refPageUse;
    }
    const double uploadMs = msSince(tUpload);

    TileStreamer streamer;
    streamer.init(textures, pageTable, slotOwner, pinned, devicePool, devicePageTable, pool.tileBytes);

    // ---- 5. Render in passes; stream tiles between passes ---------------------------
    const int sppPerPass = (samplesPerPixel + passes - 1) / passes;
    std::cout << "Rendering " << width << "x" << height << ": " << passes << " pass(es) x " << sppPerPass
              << " samples/pixel, max depth " << maxDepth << "; streaming "
              << (loadTilesPerPass ? "up to " + std::to_string(loadTilesPerPass) + " tiles/pass" : std::string("off"))
              << (discardPasses ? ", first " + std::to_string(discardPasses) + " pass(es) excluded from the final image"
                                : std::string()) << "\n";
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const int addBlocks = static_cast<int>((pixelFloats + 255) / 256);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto runPass = [&](const Scene& sc, float* out, int pass) {
        CUDA_CHECK(cudaMemset(sc.counters, 0, 3 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(const_cast<unsigned int*>(sc.pageUse), 0, pageTable.size() * sizeof(unsigned int)));
        CUDA_CHECK(cudaEventRecord(start));
        renderKernel<<<grid, block>>>(out, width, height, sppPerPass, maxDepth, pass, sc);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return static_cast<double>(ms);
    };
    auto fetch = [&](const float* dev, std::vector<float>& host) {
        host.resize(pixelFloats);
        CUDA_CHECK(cudaMemcpy(host.data(), dev, pixelFloats * sizeof(float), cudaMemcpyDeviceToHost));
    };

    double renderMs = 0.0, streamMs = 0.0;
    int keptPasses = 0;
    unsigned long long counters[3] = {0, 0, 0};
    std::vector<unsigned int> pageUse(pageTable.size());
    std::vector<float> hostAll, hostPass, hostRefAll, hostRefPass;
    std::cout << "Per pass: miss = lookups whose wanted tile was not resident; working set = distinct tiles wanted\n";

    for (int p = 0; p < passes; ++p) {
        const double ms = runPass(scene, devicePass, p);
        renderMs += ms;
        addKernel<<<addBlocks, 256>>>(deviceAll, devicePass, static_cast<int>(pixelFloats));
        if (p >= discardPasses) {
            addKernel<<<addBlocks, 256>>>(deviceKeep, devicePass, static_cast<int>(pixelFloats));
            ++keptPasses;
        }
        if (compare) {
            runPass(refScene, refPass, p);
            addKernel<<<addBlocks, 256>>>(refAll, refPass, static_cast<int>(pixelFloats));
            if (p >= discardPasses) addKernel<<<addBlocks, 256>>>(refKeep, refPass, static_cast<int>(pixelFloats));
        }
        CUDA_CHECK(cudaGetLastError());

        // runPass() on the reference scene reset nothing of ours; read this pass' feedback.
        CUDA_CHECK(cudaMemcpy(counters, deviceCounters, sizeof(counters), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pageUse.data(), devicePageUse, pageUse.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        size_t workingSet = 0;
        for (unsigned int u : pageUse) workingSet += u ? 1 : 0;

        const bool last = (p == passes - 1);
        if (last) reportTileRequests(textures, pageTable, pageUse, pool);   // state the kernel saw
        StreamStats st;
        if (last) {
            st.missing = 0;
            for (size_t i = 0; i < pageUse.size(); ++i) if (pageUse[i] && pageTable[i] < 0) ++st.missing;
        } else {
            st = streamer.update(pageUse, static_cast<unsigned>(p), loadTilesPerPass);
            streamMs += st.ms;
        }

        std::printf("  pass %2d/%d  miss %5.1f%%  working set %4zu tiles, missing %4zu | loaded %4zu evicted %4zu blocked %3zu (%.1f MiB, %.1f ms) | render %.1f ms",
                    p + 1, passes, counters[0] ? 100.0 * counters[1] / counters[0] : 0.0, workingSet, st.missing,
                    st.loaded, st.evicted, st.blocked, st.mib, st.ms, ms);
        if (compare) {
            fetch(deviceAll, hostAll);
            fetch(refAll, hostRefAll);
            fetch(devicePass, hostPass);
            fetch(refPass, hostRefPass);
            const double n = static_cast<double>(p + 1) * sppPerPass;
            std::printf(" | PSNR vs full residency: accumulated %.2f dB, this pass alone %.2f dB",
                        psnr(toDisplay(hostAll, n), toDisplay(hostRefAll, n)),
                        psnr(toDisplay(hostPass, sppPerPass), toDisplay(hostRefPass, sppPerPass)));
        }
        std::printf("\n");
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Final image: passes from `discardPasses` on (all passes when it is 0).
    std::vector<float> hostFinal;
    fetch(deviceKeep, hostFinal);
    const double finalSamples = static_cast<double>(keptPasses) * sppPerPass;
    const std::vector<unsigned char> pixels = toDisplay(hostFinal, finalSamples);
    if (compare) {
        std::vector<float> hostRefFinal;
        fetch(refKeep, hostRefFinal);
        fetch(deviceAll, hostAll);
        fetch(refAll, hostRefAll);
        const double nAll = static_cast<double>(passes) * sppPerPass;
        std::printf("Final PSNR vs full residency: all %d passes %.2f dB", passes, psnr(toDisplay(hostAll, nAll), toDisplay(hostRefAll, nAll)));
        if (discardPasses > 0)
            std::printf(", without the first %d pass(es) %.2f dB", discardPasses, psnr(pixels, toDisplay(hostRefFinal, finalSamples)));
        std::printf("\n");
    }

    CUDA_CHECK(cudaFree(deviceSpheres));
    CUDA_CHECK(cudaFree(deviceNodes));
    CUDA_CHECK(cudaFree(deviceTriangles));
    CUDA_CHECK(cudaFree(deviceMaterials));
    CUDA_CHECK(cudaFree(deviceVTex));
    CUDA_CHECK(cudaFree(devicePageTable));
    CUDA_CHECK(cudaFree(devicePool));
    CUDA_CHECK(cudaFree(deviceCounters));
    CUDA_CHECK(cudaFree(devicePageUse));
    CUDA_CHECK(cudaFree(devicePass));
    CUDA_CHECK(cudaFree(deviceAll));
    CUDA_CHECK(cudaFree(deviceKeep));
    if (compare) {
        CUDA_CHECK(cudaFree(refPool));
        CUDA_CHECK(cudaFree(refPageTable));
        CUDA_CHECK(cudaFree(refCounters));
        CUDA_CHECK(cudaFree(refPageUse));
        CUDA_CHECK(cudaFree(refPass));
        CUDA_CHECK(cudaFree(refAll));
        CUDA_CHECK(cudaFree(refKeep));
    }

    // ---- 6. Save --------------------------------------------------------------------
    const std::string bmpName = outputBase + ".bmp";
    const std::string ppmName = outputBase + ".ppm";
    const std::string pngName = outputBase + ".png";
    if (!saveBMP(bmpName, pixels, width, height)) {
        std::cerr << "Failed to write " << bmpName << "\n";
        return EXIT_FAILURE;
    }
    if (!savePPM(ppmName, pixels, width, height)) {
        std::cerr << "Failed to write " << ppmName << "\n";
        return EXIT_FAILURE;
    }
    if (!stbi_write_png(pngName.c_str(), width, height, 3, pixels.data(), width * 3)) {
        std::cerr << "Failed to write " << pngName << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "Timing (ms): load " << loadMs << ", initial tile fill " << pool.fillMs
              << ", BVH " << bvhMs << ", upload " << uploadMs << ", render " << renderMs
              << ", tile streaming " << streamMs << "\n";
    std::cout << "Last pass: texture tile lookups " << counters[0] << ", missing at wanted mip: " << counters[1]
              << " (" << (counters[0] ? 100.0 * counters[1] / counters[0] : 0.0) << "%), average fallback "
              << (counters[1] ? static_cast<double>(counters[2]) / counters[1] : 0.0) << " mip levels\n";
    std::cout << "Saved: " << bmpName << ", " << ppmName << ", " << pngName << "\n";
    return EXIT_SUCCESS;
}
