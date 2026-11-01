// A small, standalone CUDA Path Tracer.
// Each CUDA thread renders one pixel; each pixel traces multiple random paths.
// No external rendering libraries or CURAND dependency is required.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>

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
    MAT_DIELECTRIC = 2
};

struct Sphere {
    Vec3 center;
    float radius;
    int materialType;
    Vec3 albedo;
    float fuzz;
    float refractiveIndex;
};

struct HitRecord {
    Vec3 point;
    Vec3 normal;       // Always oriented against the incident ray.
    float t;
    bool frontFace;
    int materialType;
    Vec3 albedo;
    float fuzz;
    float refractiveIndex;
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

__device__ inline bool refract(const Vec3& uv, const Vec3& n, float eta, Vec3& refracted) {
    float cosTheta = fminf((-uv).dot(n), 1.0f);
    Vec3 perpendicular = eta * (uv + cosTheta * n);
    float parallelSq = 1.0f - perpendicular.lengthSquared();
    if (parallelSq < 0.0f) return false;
    Vec3 parallel = -sqrtf(fmaxf(0.0f, parallelSq)) * n;
    refracted = perpendicular + parallel;
    return true;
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

__device__ bool hitWorld(const Sphere* spheres, int sphereCount, const Ray& ray,
                         float tMin, float tMax, HitRecord& closestRecord) {
    HitRecord temp;
    bool hitAnything = false;
    float closestSoFar = tMax;

    for (int i = 0; i < sphereCount; ++i) {
        if (hitSphere(spheres[i], ray, tMin, closestSoFar, temp)) {
            hitAnything = true;
            closestSoFar = temp.t;
            closestRecord = temp;
        }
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

__device__ Vec3 tracePath(Ray ray, const Sphere* spheres, int sphereCount,
                          int maxDepth, uint32_t* rngState) {
    Vec3 radiance(0, 0, 0);
    Vec3 throughput(1, 1, 1);

    for (int depth = 0; depth < maxDepth; ++depth) {
        HitRecord hit;
        if (!hitWorld(spheres, sphereCount, ray, 0.001f, 1.0e30f, hit)) {
            radiance += throughput * skyColor(ray);
            break;
        }

        if (hit.materialType == MAT_DIFFUSE) {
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
        else { // Dielectric / glass
            float eta = hit.frontFace ? (1.0f / hit.refractiveIndex) : hit.refractiveIndex;
            Vec3 unitDirection = ray.direction.normalized();
            float cosTheta = fminf((-unitDirection).dot(hit.normal), 1.0f);
            float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
            bool cannotRefract = eta * sinTheta > 1.0f;
            Vec3 direction;

            if (cannotRefract || schlickReflectance(cosTheta, eta) > randomFloat(rngState)) {
                direction = reflect(unitDirection, hit.normal);
            } else {
                Vec3 refracted;
                if (refract(unitDirection, hit.normal, eta, refracted)) {
                    direction = refracted;
                } else {
                    direction = reflect(unitDirection, hit.normal);
                }
            }
            ray = Ray(hit.point + 0.001f * direction, direction);
            // Ideal glass has no albedo attenuation in this simple demo.
        }
    }

    return radiance;
}

__device__ inline float clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 0.999f);
}

__global__ void renderKernel(unsigned char* rgb, int width, int height, int samplesPerPixel,
                             int maxDepth, const Sphere* spheres, int sphereCount) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int pixelIndex = y * width + x;
    uint32_t seed = static_cast<uint32_t>(pixelIndex) * 747796405u + 2891336453u;
    if (seed == 0) seed = 1u;

    const float aspectRatio = static_cast<float>(width) / static_cast<float>(height);
    const float viewportHeight = 2.0f;
    const float viewportWidth = aspectRatio * viewportHeight;
    const Vec3 cameraOrigin(0.0f, 0.0f, 0.0f);
    const Vec3 horizontal(viewportWidth, 0.0f, 0.0f);
    const Vec3 vertical(0.0f, viewportHeight, 0.0f);
    const Vec3 lowerLeft = cameraOrigin - horizontal * 0.5f - vertical * 0.5f - Vec3(0, 0, 1.0f);

    Vec3 pixelColor(0, 0, 0);
    for (int s = 0; s < samplesPerPixel; ++s) {
        float u = (static_cast<float>(x) + randomFloat(&seed)) / static_cast<float>(width);
        // The output buffer is top-down; invert y to make the sky appear at the top.
        float v = (static_cast<float>(height - 1 - y) + randomFloat(&seed)) / static_cast<float>(height);
        Vec3 direction = lowerLeft + u * horizontal + v * vertical - cameraOrigin;
        pixelColor += tracePath(Ray(cameraOrigin, direction), spheres, sphereCount, maxDepth, &seed);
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

int main(int argc, char** argv) {
    int width = 800;
    int height = 450;
    int samplesPerPixel = 32;
    std::string outputBase = "gpu_path_tracer";

    if (argc > 1) width = std::atoi(argv[1]);
    if (argc > 2) height = std::atoi(argv[2]);
    if (argc > 3) samplesPerPixel = std::atoi(argv[3]);
    if (argc > 4) outputBase = argv[4];

    if (width < 1 || height < 1 || samplesPerPixel < 1 || width > 16384 || height > 16384) {
        std::cerr << "Usage: " << argv[0] << " [width] [height] [samples_per_pixel] [output_base]\n";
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
    std::cout << "Rendering " << width << "x" << height
              << ", " << samplesPerPixel << " samples/pixel, max depth " << maxDepth << "...\n";

    // Ground + diffuse sphere + metal sphere + dielectric (glass) sphere.
    const Sphere hostSpheres[] = {
        { Vec3(0.0f, -100.5f, -1.0f), 100.0f, MAT_DIFFUSE, Vec3(0.78f, 0.78f, 0.78f), 0.0f, 1.5f },
        { Vec3(0.0f, 0.0f, -1.0f),    0.5f, MAT_DIFFUSE, Vec3(0.75f, 0.25f, 0.20f), 0.0f, 1.5f },
        { Vec3(-1.0f, 0.0f, -1.0f),   0.5f, MAT_METAL,   Vec3(0.82f, 0.84f, 0.88f), 0.08f, 1.5f },
        { Vec3(1.0f, 0.0f, -1.0f),    0.5f, MAT_DIELECTRIC, Vec3(1.0f, 1.0f, 1.0f), 0.0f, 1.5f }
    };
    constexpr int sphereCount = static_cast<int>(sizeof(hostSpheres) / sizeof(hostSpheres[0]));

    Sphere* deviceSpheres = nullptr;
    unsigned char* devicePixels = nullptr;
    const size_t pixelBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    std::vector<unsigned char> pixels(pixelBytes);

    CUDA_CHECK(cudaMalloc(&deviceSpheres, sizeof(hostSpheres)));
    CUDA_CHECK(cudaMemcpy(deviceSpheres, hostSpheres, sizeof(hostSpheres), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&devicePixels, pixelBytes));

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    renderKernel<<<grid, block>>>(devicePixels, width, height, samplesPerPixel, maxDepth,
                                  deviceSpheres, sphereCount);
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

    const std::string bmpName = outputBase + ".bmp";
    const std::string ppmName = outputBase + ".ppm";
    if (!saveBMP(bmpName, pixels, width, height)) {
        std::cerr << "Failed to write " << bmpName << "\n";
        return EXIT_FAILURE;
    }
    if (!savePPM(ppmName, pixels, width, height)) {
        std::cerr << "Failed to write " << ppmName << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "GPU render time: " << gpuMilliseconds << " ms\n";
    std::cout << "Saved: " << bmpName << " (open this in Windows) and " << ppmName << "\n";
    return EXIT_SUCCESS;
}
