#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace forge {
using std::max;
using std::min;
constexpr float pi = 3.14159265359f;
struct V {
    float x, y, z;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator*(float k) const { return {x * k, y * k, z * k}; }
    V operator*(V b) const { return {x * b.x, y * b.y, z * b.z}; }
};
inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V unit(V a) { return a * (1.f / std::sqrt(max(1.e-12f, dot(a, a)))); }
inline float sat(float a) { return std::clamp(a, 0.f, 1.f); }
inline float fract(float x) { return x - std::floor(x); }
inline float smooth(float a, float b, float x) {
    float t = sat((x - a) / (b - a));
    return t * t * (3 - 2 * t);
}
template <class T> inline T mix(T a, T b, float t) { return a + (b - a) * t; }
inline float sq(float a) { return a * a; }
inline float noise(int x, int y) {
    uint32_t k = uint32_t(x) * 172553233u + uint32_t(y) * 837914507u;
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    return float(k ^ (k >> 16)) * (1.f / 4294967296.f);
}
inline float value(float x, float y) {
    int i = int(std::floor(x)), j = int(std::floor(y));
    float a = smooth(0, 1, x - i), b = smooth(0, 1, y - j);
    return mix(mix(noise(i, j), noise(i + 1, j), a), mix(noise(i, j + 1), noise(i + 1, j + 1), a), b);
}
struct Vertex {
    V p, n;
    float u, v, paint;
    V tangent;
};
struct Face {
    int a, b, c, material;
};
struct Material {
    V base, shade;
    float kind, group, line, casts, pattern, repeat;
    V dye;
};
static_assert(sizeof(Material) == 15 * sizeof(float) && sizeof(Vertex) == 12 * sizeof(float) &&
              sizeof(Face) == 4 * sizeof(int32_t));
enum Kind { PLAIN, SKIN, FACE, HAIR, GOLD, WAVE, JACQUARD, OBI, STROKE, SILK, WOOD, LINING, WASH };
struct Camera {
    V origin, right, down, forward;
    float scale;
    int w, h;
    V project(V p) const {
        V d = p - origin;
        return {dot(d, right) * scale + w * .5f - .5f, dot(d, down) * scale + h * .5f - .5f,
                dot(d, forward)};
    }
    V unproject(int x, int y, float depth) const {
        return right * ((x + .5f - w * .5f) / scale) + down * ((y + .5f - h * .5f) / scale) +
               forward * depth + origin;
    }
};
struct Pixel {
    float z = -1.e6f;
    int id = -1;
    float b = 0, c = 0;
};
} // namespace forge
