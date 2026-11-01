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
#include <string>
#include <vector>
#include <chrono>

#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"
#include "third_party/mini_json.h"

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

// glTF metallic-roughness material. A texture object of 0 means "no texture".
struct PbrMaterial {
    Vec3 baseColor;
    float metallic;
    Vec3 emissive;
    float roughness;
    float normalScale;
    cudaTextureObject_t baseTex;
    cudaTextureObject_t metalRoughTex;   // G = roughness, B = metallic
    cudaTextureObject_t emissiveTex;
    cudaTextureObject_t occlusionTex;    // R = ambient occlusion
    cudaTextureObject_t normalTex;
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
};

struct Scene {
    Camera camera;
    const Sphere* spheres;
    int sphereCount;
    const BVHNode* nodes;
    const Triangle* triangles;
    int nodeCount;
    const PbrMaterial* materials;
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

__device__ inline Vec3 sampleRGB(cudaTextureObject_t tex, float u, float v) {
    float4 c = tex2D<float4>(tex, u, v);
    return Vec3(c.x, c.y, c.z);
}

// Evaluates the glTF material at the hit point (textures, normal map), adds emission to
// `radiance` and samples the next direction. Returns false if the path should terminate.
__device__ bool scatterPbr(const Scene& scene, const Ray& ray, const HitRecord& hit,
                           uint32_t* rng, Vec3& throughput, Vec3& radiance, Ray& next) {
    const Triangle& tri = scene.triangles[hit.triangle];
    const PbrMaterial& mat = scene.materials[tri.material];
    const float b1 = hit.b1, b2 = hit.b2, w0 = 1.0f - b1 - b2;

    const float u = w0 * tri.u[0] + b1 * tri.u[1] + b2 * tri.u[2];
    const float v = w0 * tri.v[0] + b1 * tri.v[1] + b2 * tri.v[2];

    Vec3 N = (w0 * tri.n[0] + b1 * tri.n[1] + b2 * tri.n[2]).normalized();
    if (N.dot(hit.normal) < 0.0f) N = -N;

    Vec3 base = mat.baseColor;
    if (mat.baseTex) base = base * sampleRGB(mat.baseTex, u, v);
    float metallic = mat.metallic, roughness = mat.roughness;
    if (mat.metalRoughTex) {
        Vec3 mr = sampleRGB(mat.metalRoughTex, u, v);
        roughness *= mr.y;
        metallic *= mr.z;
    }
    Vec3 emissive = mat.emissive;
    if (mat.emissiveTex) emissive = emissive * sampleRGB(mat.emissiveTex, u, v);
    float ao = mat.occlusionTex ? sampleRGB(mat.occlusionTex, u, v).x : 1.0f;

    if (mat.normalTex) {
        // Tangent frame from the UV parameterisation of the triangle.
        Vec3 e1 = tri.p[1] - tri.p[0], e2 = tri.p[2] - tri.p[0];
        float du1 = tri.u[1] - tri.u[0], dv1 = tri.v[1] - tri.v[0];
        float du2 = tri.u[2] - tri.u[0], dv2 = tri.v[2] - tri.v[0];
        float det = du1 * dv2 - du2 * dv1;
        if (fabsf(det) > 1.0e-20f) {
            float r = 1.0f / det;
            Vec3 T = (e1 * dv2 - e2 * dv1) * r;
            Vec3 dPdv = (e2 * du1 - e1 * du2) * r;
            T = (T - N * N.dot(T)).normalized();
            Vec3 B = N.cross(T);
            // glTF normal maps use +Y = up in the image, i.e. decreasing v.
            if (B.dot(-dPdv) < 0.0f) B = -B;
            Vec3 c = sampleRGB(mat.normalTex, u, v);
            Vec3 nt((c.x * 2.0f - 1.0f) * mat.normalScale, (c.y * 2.0f - 1.0f) * mat.normalScale,
                    c.z * 2.0f - 1.0f);
            N = (T * nt.x + B * nt.y + N * nt.z).normalized();
        }
    }

    radiance += throughput * emissive;

    const Vec3 dir = ray.direction.normalized();
    const float cosTheta = fminf(fmaxf((-dir).dot(N), 0.0f), 1.0f);
    const float fresnel = schlickReflectance(cosTheta, 1.0f / 1.5f);  // F0 = 0.04 dielectric coat

    Vec3 scattered;
    if (randomFloat(rng) < metallic) {
        scattered = reflect(dir, N) + roughness * roughness * randomInUnitSphere(rng);
        throughput = throughput * base;
    } else if (randomFloat(rng) < fresnel) {
        scattered = reflect(dir, N) + roughness * roughness * randomInUnitSphere(rng);
    } else {
        scattered = N + randomUnitVector(rng);
        if (scattered.lengthSquared() < 1.0e-12f) scattered = N;
        throughput = throughput * base * ao;
    }
    if (scattered.dot(hit.normal) <= 0.0f) return false;
    next = Ray(hit.point + 0.001f * hit.normal, scattered);
    return true;
}

__device__ Vec3 tracePath(Ray ray, const Scene& scene, int maxDepth, uint32_t* rngState) {
    Vec3 radiance(0, 0, 0);
    Vec3 throughput(1, 1, 1);

    for (int depth = 0; depth < maxDepth; ++depth) {
        HitRecord hit;
        if (!hitWorld(scene, ray, 0.001f, 1.0e30f, hit)) {
            radiance += throughput * skyColor(ray);
            break;
        }

        if (hit.materialType == MAT_PBR) {
            Ray next;
            if (!scatterPbr(scene, ray, hit, rngState, throughput, radiance, next)) break;
            ray = next;
        }
        else if (hit.materialType == MAT_DIFFUSE) {
            Vec3 scatterDirection = hit.normal + randomUnitVector(rngState);
            if (scatterDirection.lengthSquared() < 1.0e-12f) {
                scatterDirection = hit.normal;
            }
            ray = Ray(hit.point + 0.001f * hit.normal, scatterDirection);
            throughput = throughput * hit.albedo;
        }
        else if (hit.materialType == MAT_METAL) {
            Vec3 reflected = reflect(ray.direction.normalized(), hit.normal);
            Vec3 scattered = reflected + hit.fuzz * randomInUnitSphere(rngState);
            if (scattered.dot(hit.normal) <= 0.0f) break;
            ray = Ray(hit.point + 0.001f * hit.normal, scattered);
            throughput = throughput * hit.albedo;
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

__global__ void renderKernel(unsigned char* rgb, int width, int height, int samplesPerPixel,
                             int maxDepth, Scene scene) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int pixelIndex = y * width + x;
    uint32_t seed = static_cast<uint32_t>(pixelIndex) * 747796405u + 2891336453u;
    if (seed == 0) seed = 1u;

    const Camera& cam = scene.camera;
    Vec3 pixelColor(0, 0, 0);
    for (int s = 0; s < samplesPerPixel; ++s) {
        float u = (static_cast<float>(x) + randomFloat(&seed)) / static_cast<float>(width);
        // The output buffer is top-down; invert y to make the sky appear at the top.
        float v = (static_cast<float>(height - 1 - y) + randomFloat(&seed)) / static_cast<float>(height);
        Vec3 direction = cam.lowerLeft + u * cam.horizontal + v * cam.vertical - cam.origin;
        pixelColor += tracePath(Ray(cam.origin, direction), scene, maxDepth, &seed);
    }

    pixelColor = pixelColor / static_cast<float>(samplesPerPixel);
    // Simple gamma-2 correction.
    float r = sqrtf(fmaxf(pixelColor.x, 0.0f));
    float g = sqrtf(fmaxf(pixelColor.y, 0.0f));
    float b = sqrtf(fmaxf(pixelColor.z, 0.0f));

    rgb[3 * pixelIndex + 0] = static_cast<unsigned char>(256.0f * clamp01(r));
    rgb[3 * pixelIndex + 1] = static_cast<unsigned char>(256.0f * clamp01(g));
    rgb[3 * pixelIndex + 2] = static_cast<unsigned char>(256.0f * clamp01(b));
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

// ---------------------------------------------------------------------------------------
// Host side: textures
// ---------------------------------------------------------------------------------------

struct TextureStore {
    std::map<int, cudaTextureObject_t> objects;   // glTF texture index -> texture object
    std::vector<cudaArray_t> arrays;
    double decodeMs = 0.0;
    double uploadMs = 0.0;
    size_t bytes = 0;
};

static cudaTextureObject_t loadTexture(const GltfFile& g, int textureIndex, bool srgb, TextureStore& store) {
    auto found = store.objects.find(textureIndex);
    if (found != store.objects.end()) return found->second;

    const int source = g.doc["textures"][textureIndex]["source"].get<int>();
    const std::string path = g.directory + g.doc["images"][source]["uri"].get<std::string>();

    auto t0 = std::chrono::steady_clock::now();
    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &channels, 4);
    if (!pixels) {
        std::cerr << "Failed to decode " << path << ": " << stbi_failure_reason() << "\n";
        std::exit(EXIT_FAILURE);
    }
    auto t1 = std::chrono::steady_clock::now();

    cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
    cudaArray_t array = nullptr;
    CUDA_CHECK(cudaMallocArray(&array, &desc, w, h));
    CUDA_CHECK(cudaMemcpy2DToArray(array, 0, 0, pixels, static_cast<size_t>(w) * 4,
                                   static_cast<size_t>(w) * 4, h, cudaMemcpyHostToDevice));
    stbi_image_free(pixels);

    cudaResourceDesc res{};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = array;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB = srgb ? 1 : 0;   // hardware sRGB -> linear on fetch for color textures
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &res, &td, nullptr));
    auto t2 = std::chrono::steady_clock::now();

    store.decodeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    store.uploadMs += std::chrono::duration<double, std::milli>(t2 - t1).count();
    store.bytes += static_cast<size_t>(w) * h * 4;
    store.arrays.push_back(array);
    store.objects[textureIndex] = obj;
    std::cout << "  texture " << path << " (" << w << "x" << h << ", " << (srgb ? "sRGB" : "linear") << ")\n";
    return obj;
}

static std::vector<PbrMaterial> loadMaterials(const GltfFile& g, TextureStore& store) {
    std::vector<PbrMaterial> out;
    auto texIndex = [](const json& j, const char* key) -> int {
        return j.contains(key) ? j[key]["index"].get<int>() : -1;
    };
    if (g.doc.contains("materials")) {
        for (const json& m : g.doc["materials"]) {
            PbrMaterial pm{};
            pm.baseColor = Vec3(1, 1, 1);
            pm.metallic = 1.0f;
            pm.roughness = 1.0f;
            pm.normalScale = 1.0f;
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
            if (baseTex >= 0) pm.baseTex = loadTexture(g, baseTex, true, store);
            if (mrTex >= 0) pm.metalRoughTex = loadTexture(g, mrTex, false, store);
            if (emTex >= 0) pm.emissiveTex = loadTexture(g, emTex, true, store);
            if (aoTex >= 0) pm.occlusionTex = loadTexture(g, aoTex, false, store);
            if (nmTex >= 0) pm.normalTex = loadTexture(g, nmTex, false, store);
            out.push_back(pm);
        }
    }
    // Fallback material for primitives without one (glTF default: white, fully metallic/rough).
    PbrMaterial def{};
    def.baseColor = Vec3(0.8f, 0.8f, 0.8f);
    def.metallic = 0.0f;
    def.roughness = 1.0f;
    def.normalScale = 1.0f;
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

static double msSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char** argv) {
    int width = 800;
    int height = 450;
    int samplesPerPixel = 32;
    std::string outputBase = "gpu_path_tracer";
    std::string modelPath = "DamagedHelmet.gltf";

    if (argc > 1) width = std::atoi(argv[1]);
    if (argc > 2) height = std::atoi(argv[2]);
    if (argc > 3) samplesPerPixel = std::atoi(argv[3]);
    if (argc > 4) outputBase = argv[4];
    if (argc > 5) modelPath = argv[5];
    Vec3 viewDir(0.35f, 0.15f, 1.0f);   // direction from the model towards the camera
    if (argc > 8) viewDir = Vec3(static_cast<float>(std::atof(argv[6])), static_cast<float>(std::atof(argv[7])),
                                 static_cast<float>(std::atof(argv[8])));

    if (width < 1 || height < 1 || samplesPerPixel < 1 || width > 16384 || height > 16384) {
        std::cerr << "Usage: " << argv[0] << " [width] [height] [samples_per_pixel] [output_base] [model.gltf]\n";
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

    TextureStore textures;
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

    std::cout << "Triangles: " << triangles.size() << ", BVH nodes: " << nodes.size()
              << ", materials: " << materials.size() << ", textures: " << textures.objects.size() << "\n";

    // ---- 4. Upload ------------------------------------------------------------------
    auto tUpload = std::chrono::steady_clock::now();
    Sphere* deviceSpheres = nullptr;
    BVHNode* deviceNodes = nullptr;
    Triangle* deviceTriangles = nullptr;
    PbrMaterial* deviceMaterials = nullptr;
    unsigned char* devicePixels = nullptr;
    const size_t pixelBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    std::vector<unsigned char> pixels(pixelBytes);

    CUDA_CHECK(cudaMalloc(&deviceSpheres, sizeof(hostSpheres)));
    CUDA_CHECK(cudaMemcpy(deviceSpheres, hostSpheres, sizeof(hostSpheres), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceNodes, nodes.size() * sizeof(BVHNode)));
    CUDA_CHECK(cudaMemcpy(deviceNodes, nodes.data(), nodes.size() * sizeof(BVHNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceTriangles, triangles.size() * sizeof(Triangle)));
    CUDA_CHECK(cudaMemcpy(deviceTriangles, triangles.data(), triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&deviceMaterials, materials.size() * sizeof(PbrMaterial)));
    CUDA_CHECK(cudaMemcpy(deviceMaterials, materials.data(), materials.size() * sizeof(PbrMaterial), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&devicePixels, pixelBytes));
    const double uploadMs = msSince(tUpload) + textures.uploadMs;

    Scene scene{};
    scene.camera = cam;
    scene.spheres = deviceSpheres;
    scene.sphereCount = sphereCount;
    scene.nodes = deviceNodes;
    scene.nodeCount = static_cast<int>(nodes.size());
    scene.triangles = deviceTriangles;
    scene.materials = deviceMaterials;

    // ---- 5. Render ------------------------------------------------------------------
    std::cout << "Rendering " << width << "x" << height
              << ", " << samplesPerPixel << " samples/pixel, max depth " << maxDepth << "...\n";
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    renderKernel<<<grid, block>>>(devicePixels, width, height, samplesPerPixel, maxDepth, scene);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpuMilliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuMilliseconds, start, stop));
    CUDA_CHECK(cudaMemcpy(pixels.data(), devicePixels, pixelBytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(devicePixels));
    CUDA_CHECK(cudaFree(deviceSpheres));
    CUDA_CHECK(cudaFree(deviceNodes));
    CUDA_CHECK(cudaFree(deviceTriangles));
    CUDA_CHECK(cudaFree(deviceMaterials));
    for (auto& kv : textures.objects) CUDA_CHECK(cudaDestroyTextureObject(kv.second));
    for (cudaArray_t a : textures.arrays) CUDA_CHECK(cudaFreeArray(a));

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

    std::cout << "Timing (ms): load+decode " << loadMs << " (texture decode " << textures.decodeMs
              << "), BVH " << bvhMs << ", upload " << uploadMs << ", render " << gpuMilliseconds << "\n";
    std::cout << "Texture memory: " << textures.bytes / (1024.0 * 1024.0) << " MiB\n";
    std::cout << "Saved: " << bmpName << ", " << ppmName << ", " << pngName << "\n";
    return EXIT_SUCCESS;
}
