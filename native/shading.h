#pragma once
#include "math.h"

namespace forge {
// Staggered rows of nested arcs. Pick the nearest overlapping scale on the cloth.
inline float wave(float x, float y, float spacing, float aa) {
    x /= spacing;
    y /= spacing;
    int row = int(std::floor(4 * y));
    float d = 1.f;
    for (int k = 3; k >= 0; --k) {
        float dx = fract(x + .5f * (row + k) + .5f) - .5f;
        float dy = (row + k) * .25f - y;
        float d2 = dx * dx + dy * dy;
        if (d2 <= .3125f) {
            d = std::sqrt(d2);
            break;
        }
    }
    float phase = std::abs(fract((.559017f - d) * 7.15f) - .23f);
    return 1 - smooth(.125f - aa, .162f + aa, phase);
}

// Rhombic coordinates in the equilateral triangle lattice. In a triangle
// its medians (two equal barycentric components) meet at a hemp-leaf node.
inline float hemp(float x, float y, float size, float aa) {
    float b = y / (size * .433012702f), a = 2 * x / size - .5f * b;
    a = fract(a);
    b = fract(b);
    if (a + b > 1) {
        a = 1 - a;
        b = 1 - b;
    }
    float c = 1 - a - b;
    float lo = min({a, b, c});
    float hi = max({a, b, c});
    float mid = 1.f - lo - hi;
    float edge = min(lo * .4330127f, (mid - lo) * .25f);
    float stroke = .007f + .009f * smooth(.06f, .12f, mid - lo);
    return 1 - smooth(stroke - aa, stroke + aa, edge);
}

inline V shade(Material m, V pos, V n, V tangent, V view, V light, float occlusion, float u, float v,
               float paint, float pixel) {
    V c = m.base;
    float nl = dot(n, light), nv = std::abs(dot(view, n));
    float lit = smooth(-.25f, -.18f, nl);
    float sun = 1 - occlusion;
    V half = unit(view + light);
    float h = sat(dot(half, n));
    switch (int(m.kind)) {
    case FACE: {
        float tint = std::exp(-sq((std::abs(u) - 36) / 17.1f) - sq((v - 195) / 10.8f));
        c = mix(c, V{249, 139, 104}, .34f * tint);
        c = mix(c, m.shade, .17f * (1 - lit) + .15f * smooth(.25f, .74f, occlusion));
        c = mix(c, V{255, 212, 168}, .14f * h);
        float jaw = smooth(.62f, .71f, n.y) * smooth(260.f, 264.f, v + .014f * u * u);
        c = mix(c, V{127, 72, 46}, jaw * .92f);
        break;
    }
    case SKIN:
        if (pos.y < 122.f) {
            float bounce = smooth(.64f, -.32f, n.z);
            sun = mix(sun, 1.f, .48f * bounce);
        }
        c = mix(m.shade, c, mix(.82f, 1.f, lit) * (.09f + .91f * smooth(.22f, .58f, sun)));
        if (pos.y > 69.f && pos.y < 102.f) {
            float valley = smooth(.31f, .51f, n.z) * smooth(.66f, .38f, sun);
            c = mix(c, V{107, 64, 45}, .83f * valley);
        }
        break;
    case HAIR: {
        V fiber = unit(tangent - n * dot(tangent, n));
        int group = int(m.group);
        float strand = u * (group == 14 ? 219 : 314);
        float fine = value(strand, 3.4f * v);
        float comb = value(strand * .225f, 6 * v);
        float sparkle = smooth(.29f, .94f, fine * .77f + comb * .38f);
        float longitude = 2 * pi * u;
        float transverse = std::sin(longitude);
        float clumps = value(strand * .121f + 14.2f, 9.f * v);
        float jitter = .123f * (fine - .5f) + .038f * (comb - .5f) + .055f * (clumps - .5f);
        sparkle *= .48f + .66f * smooth(.11f, .76f, clumps);
        float along = dot(fiber, half);
        float glossy = .22f * std::exp(-sq((along + 2 * jitter) * 20.f)) * smooth(.4f, .97f, h);
        float reflect = smooth(.04f, .85f, nv) * (.9f + .1f * sun);
        float phase = v + jitter + .029f * along;
        if (group == 14) {
            phase -= .064f * transverse;
            float flip = value(7.f * u, 2.f * v) - .5f;
            phase += .073f * flip;
            glossy += reflect * (1.07f * std::exp(-sq((phase - .553f) * 31.f)) +
                                 .32f * std::exp(-sq((phase - .751f) * 52.f)) +
                                 .47f * std::exp(-sq((phase - .288f) * 58.f)));
        } else if (group == 15) {
            phase += .018f * std::cos(longitude) - .08f * sq(transverse);
            float side = smooth(.42f, .98f, std::abs(transverse));
            glossy += side * reflect * 1.02f *
                      std::exp(-sq((phase - .31f + .18f * std::cos(longitude)) * 36.f));
            glossy +=
                reflect * (1.f - .82f * side) *
                (std::exp(-sq((phase - .252f) * 56.f)) + .82f * std::exp(-sq((phase - .409f) * 54.f)));
        } else if (group == 16) {
            glossy += reflect * std::exp(-sq((phase - .439f) * 48.f));
        }
        float filament = smooth(.76f, .95f, fine) * smooth(.25f, .78f, comb);
        c = mix(m.shade, m.base, sat(.27f + nl * .24f + .62f * fine) * (.6f + .4f * sun));
        c = c + V{188, 121, 86} * (glossy * sparkle + .15f * filament);
        break;
    }
    case GOLD: {
        float shine = sat(.43f + .46f * nl + .11f * nv);
        c = mix(m.shade, c, shine);
        c = mix(c, V{248, 176, 77}, .66f * smooth(.67f, .76f, nl));
        c = mix(c, V{255, 231, 160}, smooth(.944f, .991f, h));
        c = mix(c, V{234, 150, 64}, .71f * smooth(.55f, .12f, nv));
        c = c * (.67f + .33f * sun) * (.975f + .05f * value(pos.y * 9, pos.x * 6 + pos.z * 8));
        break;
    }
    case WAVE:
    case JACQUARD:
    case OBI: {
        bool kimono = int(m.kind) == WAVE;
        bool belt = int(m.kind) == OBI;
        float size = m.repeat;
        float slub = value(u * 2.f, v * 2.f);
        u += .35f * (slub - .5f) + .33f * value(.18f * u, .17f * v);
        v += .32f * (slub - .5f) + .4f * value(.15f * u, .13f * v);
        float pattern = 0;
        if (m.pattern == 1)
            pattern = wave(u, v, size, min(.4f, 2.4f * pixel / size));
        if (m.pattern == 2)
            pattern = hemp(u, v, size, .001f + .47f * pixel / size);
        V dye = m.dye;
        c = mix(c, dye, pattern * (kimono ? .91f : (belt ? .7f : .41f)));
        if (kimono && m.pattern == 1) {
            float ridge = wave(u + .03f, v - .97f, size, min(.38f, 1.7f * pixel / size));
            c = mix(c, V{255, 227, 192}, ridge * .48f);
        }
        float amount = (1 - lit) * .38f + .05f * (1 - nl);
        float depth = kimono ? .72f : .54f;
        c = mix(c, m.shade, mix(amount, depth, occlusion));
        c = c * (.933f + .134f * slub);
        if (!kimono)
            c = c * (.78f + .22f * smooth(.02f, .24f, nl));
        break;
    }
    case WASH: {
        float cloud = value(pos.x * .015f, pos.y * .015f);
        float pigment = .15f + .55f * smooth(223.f, -50.f, pos.y) + .24f * cloud;
        c = mix(m.shade, m.base, pigment) * (.962f + .077f * value(pos.x * 1.8f, pos.y * 1.9f));
        break;
    }
    case WOOD:
        c = mix(m.shade, c, (.3f + .6f * lit + .1f * value(pos.y * 2, pos.z * .3f)) * sun);
        break;
    case SILK:
        c = mix(m.shade, c, (.18f + .6f * lit + .22f * nl) * (.42f + .58f * sun));
        c = mix(c, V{251, 153, 81}, .54f * smooth(.95f, .99f, h));
        break;
    case STROKE:
        c = mix(c, m.shade, .55f * (1 - lit));
        break;
    case EMISSIVE: {
        float core = smooth(.05f, .75f, nv);
        c = mix(m.shade, m.base, core);
        break;
    }
    case WATER: {
        float rip1 = value(pos.x * .06f, pos.z * .24f);
        float rip2 = value(pos.x * .14f + 5.1f, pos.z * .38f + 2.3f);
        float glint = smooth(.72f, .92f, .6f * rip1 + .4f * rip2);
        c = mix(m.shade, m.base, .35f + .45f * rip1 + .2f * lit);
        c = mix(c, V{245, 240, 226}, glint * .38f);
        break;
    }
    default:
        c = mix(m.shade, c, (.25f + .75f * lit) * (.38f + .62f * sun));
    }
    return c * paint;
}

inline V apply_local_lights(V c, Material m, V pos, V n, const LocalLight *lights, int n_lights) {
    if (!lights || n_lights <= 0 || int(m.kind) == EMISSIVE || int(m.kind) == WASH)
        return c;
    V albedo = m.base * (1.f / 255.f);
    V tint = V{.35f, .35f, .35f} + albedo * .65f;
    for (int i = 0; i < n_lights; i++) {
        const LocalLight &lt = lights[i];
        V diff = lt.pos - pos;
        float d2 = dot(diff, diff);
        if (d2 >= lt.radius * lt.radius || d2 < 1.e-8f)
            continue;
        float d = std::sqrt(d2);
        V ldir = diff * (1.f / d);
        float att = sq(1.f - d / lt.radius);
        if (lt.cos_outer > -1.5f) {
            float cos_ang = dot(ldir * (-1.f), lt.dir);
            att *= smooth(lt.cos_outer, lt.cos_inner, cos_ang);
        }
        if (att <= 1.e-5f)
            continue;
        float ndl = max(0.f, dot(n, ldir));
        // Stylized two-band NPR cel illumination from local point/spot lights.
        float band = .32f * smooth(.02f, .22f, ndl) + .68f * smooth(.36f, .54f, ndl);
        c = c + lt.color * tint * (att * band * lt.intensity);
    }
    return c;
}

inline V paper(float x, float y) {
    float grain = (value(x * .042f, y * .042f) - .5f) * 5 + (value(x * .27f, y * .26f) - .5f) * 2;
    return V{254, 206, 169} + V{.7f, 1.f, 1.f} * grain;
}
} // namespace forge
