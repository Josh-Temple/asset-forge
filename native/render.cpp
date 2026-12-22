#include "shading.h"

namespace forge {
constexpr int TILE = 32;

struct ClipVert {
    float cx, cy, vd;
    float b, c;
};

struct ScreenTri {
    V a, b, c; // (sx, sy, 1/vd)
    float ba, ca, bb, cb, bc, cc;
    int face_id;
};

static std::vector<Pixel> rasterize_perspective(const Camera &cam, const Vertex *vertices, int nv,
                                                const Face *faces, int nf, const Material *materials,
                                                bool shadow) {
    int w = cam.w, h = cam.h, cols = (w + TILE - 1) / TILE, rows = (h + TILE - 1) / TILE;
    std::vector<V> cam_pos(nv);
    for (int i = 0; i < nv; i++) {
        V d = vertices[i].p - cam.origin;
        cam_pos[i] = {dot(d, cam.right), dot(d, cam.down), cam.distance - dot(d, cam.forward)};
    }
    std::vector<ScreenTri> tris;
    tris.reserve(nf);
    std::vector<std::vector<int>> bins(cols * rows);
    std::vector<Pixel> buffer(w * h);

    auto emit = [&](const ClipVert &v0, const ClipVert &v1, const ClipVert &v2, int face_id) {
        float inv0 = 1.f / v0.vd, inv1 = 1.f / v1.vd, inv2 = 1.f / v2.vd;
        V a{v0.cx * cam.focal * inv0 + w * .5f - .5f, v0.cy * cam.focal * inv0 + h * .5f - .5f, inv0};
        V b{v1.cx * cam.focal * inv1 + w * .5f - .5f, v1.cy * cam.focal * inv1 + h * .5f - .5f, inv1};
        V c{v2.cx * cam.focal * inv2 + w * .5f - .5f, v2.cy * cam.focal * inv2 + h * .5f - .5f, inv2};
        int x0 = max(0, int(std::ceil(min({a.x, b.x, c.x}))));
        int y0 = max(0, int(std::ceil(min({a.y, b.y, c.y}))));
        int x1 = min(w - 1, int(std::floor(max({a.x, b.x, c.x}))));
        int y1 = min(h - 1, int(std::floor(max({a.y, b.y, c.y}))));
        if (x1 < x0 || y1 < y0)
            return;
        int tid = int(tris.size());
        tris.push_back({a, b, c, v0.b, v0.c, v1.b, v1.c, v2.b, v2.c, face_id});
        for (int y = y0 / TILE; y <= y1 / TILE; y++)
            for (int x = x0 / TILE; x <= x1 / TILE; x++)
                bins[y * cols + x].push_back(tid);
    };

    const float near_z = cam.near;
    for (int i = 0; i < nf; i++) {
        Face f = faces[i];
        const Material &mat = materials[f.material];
        if (mat.alpha < .999f)
            continue;
        if (shadow && !mat.casts)
            continue;
        V p0 = cam_pos[f.a], p1 = cam_pos[f.b], p2 = cam_pos[f.c];
        bool in0 = p0.z >= near_z, in1 = p1.z >= near_z, in2 = p2.z >= near_z;
        if (!in0 && !in1 && !in2)
            continue;
        ClipVert cv[3] = {
            {p0.x, p0.y, p0.z, 0.f, 0.f},
            {p1.x, p1.y, p1.z, 1.f, 0.f},
            {p2.x, p2.y, p2.z, 0.f, 1.f},
        };
        if (in0 && in1 && in2) {
            emit(cv[0], cv[1], cv[2], i);
            continue;
        }
        ClipVert poly[4];
        int count = 0;
        for (int e = 0; e < 3; e++) {
            const ClipVert &cur = cv[e];
            const ClipVert &nxt = cv[(e + 1) % 3];
            bool cin = cur.vd >= near_z, nin = nxt.vd >= near_z;
            if (cin)
                poly[count++] = cur;
            if (cin != nin) {
                float t = (near_z - cur.vd) / (nxt.vd - cur.vd);
                poly[count++] = {
                    mix(cur.cx, nxt.cx, t),
                    mix(cur.cy, nxt.cy, t),
                    near_z,
                    mix(cur.b, nxt.b, t),
                    mix(cur.c, nxt.c, t),
                };
            }
        }
        if (count >= 3)
            emit(poly[0], poly[1], poly[2], i);
        if (count == 4)
            emit(poly[0], poly[2], poly[3], i);
    }

#pragma omp parallel for schedule(dynamic, 4)
    for (int tile = 0; tile < cols * rows; tile++) {
        int left = tile % cols * TILE, top = tile / cols * TILE;
        int right = min(left + TILE, w) - 1, bottom = min(top + TILE, h) - 1;
        for (int tid : bins[tile]) {
            const ScreenTri &tri = tris[tid];
            V a = tri.a, b = tri.b, c = tri.c;
            int x0 = max(left, int(std::ceil(min({a.x, b.x, c.x}))));
            int y0 = max(top, int(std::ceil(min({a.y, b.y, c.y}))));
            int x1 = min(right, int(std::floor(max({a.x, b.x, c.x}))));
            int y1 = min(bottom, int(std::floor(max({a.y, b.y, c.y}))));
            V ab = b - a, ac = c - a;
            float det = ab.x * ac.y - ac.x * ab.y;
            if (std::abs(det) < 1.e-9f)
                continue;
            float inv = 1.f / det;
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    float dx = x - a.x, dy = y - a.y;
                    float s = (dx * ac.y - dy * ac.x) * inv, t = (dy * ab.x - dx * ab.y) * inv;
                    if (s < -.00001f || t < -.00001f || s + t > 1.00001f)
                        continue;
                    float u0 = 1.f - s - t;
                    float inv_vd = u0 * a.z + s * b.z + t * c.z;
                    if (inv_vd <= 0.f)
                        continue;
                    float vd = 1.f / inv_vd;
                    float cz = cam.distance - vd;
                    Pixel &cur = buffer[y * w + x];
                    if (cz > cur.z) {
                        float w0 = u0 * a.z * vd, w1 = s * b.z * vd, w2 = t * c.z * vd;
                        float fb = w0 * tri.ba + w1 * tri.bb + w2 * tri.bc;
                        float fc = w0 * tri.ca + w1 * tri.cb + w2 * tri.cc;
                        cur = {cz, tri.face_id, fb, fc};
                    }
                }
            }
        }
    }
    return buffer;
}

// Bin faces in index order. Tiles are independent, including when depth ties.
static std::vector<Pixel> rasterize(const Camera &cam, const Vertex *vertices, int nv, const Face *faces,
                                    int nf, const Material *materials, bool shadow) {
    if (cam.perspective())
        return rasterize_perspective(cam, vertices, nv, faces, nf, materials, shadow);
    int w = cam.w, h = cam.h, cols = (w + TILE - 1) / TILE, rows = (h + TILE - 1) / TILE;
    std::vector<V> points(nv);
    std::vector<std::vector<int>> bins(cols * rows);
    std::vector<Pixel> buffer(w * h);
    for (int i = 0; i < nv; i++)
        points[i] = cam.project(vertices[i].p);
    for (int i = 0; i < nf; i++) {
        Face f = faces[i];
        const Material &mat = materials[f.material];
        if (mat.alpha < .999f)
            continue;
        if (shadow && !mat.casts)
            continue;
        V a = points[f.a], b = points[f.b], c = points[f.c];
        int x0 = max(0, int(std::ceil(min({a.x, b.x, c.x}))));
        int y0 = max(0, int(std::ceil(min({a.y, b.y, c.y}))));
        int x1 = min(w - 1, int(std::floor(max({a.x, b.x, c.x}))));
        int y1 = min(h - 1, int(std::floor(max({a.y, b.y, c.y}))));
        if (x1 < x0 || y1 < y0)
            continue;
        for (int y = y0 / TILE; y <= y1 / TILE; y++)
            for (int x = x0 / TILE; x <= x1 / TILE; x++)
                bins[y * cols + x].push_back(i);
    }
#pragma omp parallel for schedule(dynamic, 4)
    for (int tile = 0; tile < cols * rows; tile++) {
        int left = tile % cols * TILE, top = tile / cols * TILE;
        int right = min(left + TILE, w) - 1, bottom = min(top + TILE, h) - 1;
        for (int i : bins[tile]) {
            Face f = faces[i];
            V a = points[f.a], b = points[f.b], c = points[f.c];
            int x0 = max(left, int(std::ceil(min({a.x, b.x, c.x}))));
            int y0 = max(top, int(std::ceil(min({a.y, b.y, c.y}))));
            int x1 = min(right, int(std::floor(max({a.x, b.x, c.x}))));
            int y1 = min(bottom, int(std::floor(max({a.y, b.y, c.y}))));
            b = b - a;
            c = c - a;
            float det = b.x * c.y - c.x * b.y;
            if (std::abs(det) < 1.e-9f)
                continue;
            float inv = 1.f / det;
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    float dx = x - a.x, dy = y - a.y;
                    float s = (dx * c.y - dy * c.x) * inv, t = (dy * b.x - dx * b.y) * inv;
                    if (s < -.00001f || t < -.00001f || s + t > 1.00001f)
                        continue;
                    float z = a.z + s * b.z + t * c.z;
                    Pixel &cur = buffer[y * w + x];
                    if (z > cur.z)
                        cur = {z, i, s, t};
                }
            }
        }
    }
    return buffer;
}

inline float visibility_test(const Camera &lamp, const float *zmap, V pos, V n, bool skin) {
    V p = lamp.project(pos);
    float slope = std::abs(dot(n, lamp.forward));
    float depth = p.z + .26f + min(2.6f, (1.f - slope) / (lamp.scale * max(.09f, slope)));
    int x = int(std::floor(p.x)), y = int(std::floor(p.y));
    if (x < 0 || y < 0 || x + 1 >= lamp.w || y + 1 >= lamp.h)
        return 0;
    auto sample = [&](int i, int j, float d) {
        const float *r = &zmap[(y + j) * lamp.w + x + i];
        return mix(mix(float(r[0] > d), float(r[1] > d), p.x - x),
                   mix(float(r[lamp.w] > d), float(r[lamp.w + 1] > d), p.x - x), p.y - y);
    };
    if (!skin || x < 2 || y < 2 || x + 3 >= lamp.w || y + 3 >= lamp.h)
        return sample(0, 0, depth);
    float nz = dot(n, lamp.forward);
    float inv = (nz < 0 ? -1.f : 1.f) / (max(.15f, slope) * lamp.scale);
    float dx = dot(n, lamp.right) * inv, dy = dot(n, lamp.down) * inv;
    float shade = 0;
    for (int j = -2; j <= 2; j++)
        for (int i = -2; i <= 2; i++)
            shade +=
                (3 - std::abs(i)) * (3 - std::abs(j)) * sample(i, j, depth - i * dx - j * dy + .12f);
    return shade / 81.f;
}

inline float boundary(const Pixel &a, const Pixel &b, const Face *faces, const Material *mats,
                      float scale) {
    if (a.id == b.id)
        return 0;
    if (a.id < 0 || b.id < 0) {
        const Material &m = mats[faces[max(a.id, b.id)].material];
        return m.line < .48f ? (.13f + .67f * m.line) : 1.2f;
    }
    Material m = mats[faces[a.id].material], n = mats[faces[b.id].material];
    const Material &top = a.z > b.z ? m : n;
    if (top.line < .48f)
        return 0;
    float delta = std::abs(a.z - b.z);
    if (delta > 2.f + 3.f / scale)
        return max(m.line, n.line) * .97f;
    if (m.group != n.group)
        return min(m.line, n.line) * .77f;
    return 0.f;
}

inline uint8_t byte(float c) { return uint8_t(std::clamp(c + .5f, 0.f, 255.f)); }

inline V sample_texture(const uint8_t *tex_buf, const TexInfo &ti, float u, float v) {
    float fu = fract(u) * (ti.w - 1);
    float fv = fract(v) * (ti.h - 1);
    int x0 = int(std::floor(fu)), y0 = int(std::floor(fv));
    int x1 = min(ti.w - 1, x0 + 1), y1 = min(ti.h - 1, y0 + 1);
    float tx = fu - x0, ty = fv - y0;
    auto px = [&](int x, int y) {
        const uint8_t *p = tex_buf + ti.offset + 3 * (y * ti.w + x);
        return V{float(p[0]), float(p[1]), float(p[2])};
    };
    return mix(mix(px(x0, y0), px(x1, y0), tx), mix(px(x0, y1), px(x1, y1), tx), ty);
}

inline V sample_reflection(const uint8_t *refl_buf, int rw, int rh, float fx, float fy) {
    float sx = std::clamp(fx, 0.f, float(rw - 1));
    float sy = std::clamp(fy, 0.f, float(rh - 1));
    int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
    int x1 = min(rw - 1, x0 + 1), y1 = min(rh - 1, y0 + 1);
    float tx = sx - x0, ty = sy - y0;
    auto px = [&](int x, int y) {
        const uint8_t *p = refl_buf + 3 * (y * rw + x);
        return V{float(p[0]), float(p[1]), float(p[2])};
    };
    return mix(mix(px(x0, y0), px(x1, y0), tx), mix(px(x0, y1), px(x1, y1), tx), ty);
}

extern "C" int render_v2(const Vertex *verts, int nv, const Face *faces, int nf, const Material *mats,
                         const float *params, int w, int h, int ss, int shadow_size, uint8_t *image,
                         float *shadows, int reuse, const uint8_t *tex_buf, const TexInfo *tex_info,
                         const LocalLight *lights, int n_lights, const uint8_t *refl_buf, int refl_w,
                         int refl_h) try {
    V vec[5];
    for (int i = 0; i < 5; ++i)
        vec[i] = {params[i * 3], params[i * 3 + 1], params[i * 3 + 2]};
    Camera cam{vec[0], vec[1], vec[2], vec[3], params[15] * ss, w * ss, h * ss};
    float fov_deg = params[17];
    float eff_scale = params[15];
    if (fov_deg > 0.f) {
        cam.focal = (cam.h * .5f) / std::tan(fov_deg * (pi / 360.f));
        cam.distance = params[18] > 0.f ? params[18] : (cam.focal / max(1.e-4f, cam.scale));
        cam.near = max(.01f, params[19]);
        if (params[18] > 0.f)
            eff_scale = cam.focal / (cam.distance * ss);
    }
    V light = unit(vec[4]);
    V right = unit(cross({0, 1, 0}, light));
    V shadow_center = {params[20], params[21], params[22]};
    float shadow_extent = max(1.f, params[23]);
    Camera lamp{shadow_center,           right,       cross(light, right), light,
                shadow_size / shadow_extent, shadow_size, shadow_size};
    float *zmap = shadows;
    V fill = unit({.23f, -.48f, -.86f});
    V across = unit(cross({0, 1, 0}, fill));
    Camera bounce{shadow_center,           across,      cross(fill, across), fill,
                  shadow_size / shadow_extent, shadow_size, shadow_size};
    float *fillmap = shadows + shadow_size * shadow_size;
    if (!reuse) {
        auto bake = [&](const Camera &c, float *out) {
            auto buffer = rasterize(c, verts, nv, faces, nf, mats, true);
            for (int i = 0; i < shadow_size * shadow_size; i++)
                out[i] = buffer[i].z;
        };
        bake(lamp, zmap);
        bake(bounce, fillmap);
    }
    auto gb = rasterize(cam, verts, nv, faces, nf, mats, false);
    const int width = cam.w, height = cam.h;
    std::vector<float> pen(width * height);
    float penScale = params[16] * ss * (.62f + .32f * std::sqrt(max(1.e-4f, eff_scale)));
#pragma omp parallel for
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int i = y * width + x;
            float seed = 0;
            for (int offset : {-1, 1, width, -width}) {
                float local = cam.perspective()
                                  ? cam.local_scale(max(gb[i].z, gb[i + offset].z))
                                  : cam.scale;
                seed = max(seed, boundary(gb[i], gb[i + offset], faces, mats, local));
            }
            if (!seed)
                continue;
            float depth = max({gb[i].z, gb[i - 1].z, gb[i + 1].z, gb[i - width].z, gb[i + width].z});
            V p = cam.unproject(x, y, depth);
            float pressure = .84f + .32f * value((p.x + .63f * p.z) / 9, p.y / 9);
            pen[i] = seed * penScale * .5f * pressure;
        }
    }
    int radius = int(std::ceil(penScale * .72f));
    std::vector<float> brush(width * height);
#pragma omp parallel for
    for (int y = 0; y < height; y++) {
        float *row = &brush[y * width];
        for (int ky = max(1, y - radius); ky <= min(height - 2, y + radius); ky++) {
            const float *seeds = &pen[ky * width];
            float dy2 = sq(float(ky - y));
            for (int kx = 1; kx < width - 1; kx++) {
                float p = seeds[kx];
                if (p <= 0 || p * p <= dy2)
                    continue;
                int r = int(p);
                for (int x = max(0, kx - r); x <= min(width - 1, kx + r); x++)
                    row[x] = max(row[x], sat(p - std::sqrt(dy2 + sq(float(kx - x)))));
            }
        }
    }
    pen.clear();
    pen.shrink_to_fit();

    // Helper to shade a single surface fragment (shared by opaque and transparent passes).
    auto shade_fragment = [&](int face_id, float r, float t, float cz, int x, int y,
                              V &out_normal) -> V {
        Face f = faces[face_id];
        Material m = mats[f.material];
        Vertex a = verts[f.a], b = verts[f.b], d = verts[f.c];
        float s = 1 - r - t;
        V n = unit(a.n * s + b.n * r + d.n * t);
        V pos = cam.unproject(x, y, cz);
        V view = cam.view_dir(pos);
        if (dot(n, view) < 0)
            n = n * (-1);
        out_normal = V{.5f + .5f * dot(n, cam.right), .5f - .5f * dot(n, cam.down),
                       .5f + .5f * dot(n, cam.forward)};
        float front = smooth(-.53f, .53f, n.z);
        bool skin = m.kind == FACE || m.kind == SKIN;
        float back = front < 1 ? visibility_test(bounce, fillmap, pos, n, skin) : 0;
        float direct = front > 0 ? visibility_test(lamp, zmap, pos, n, skin) : 0;
        float shadow = mix(back, direct, front);
        V key = mix(fill, light, front);
        V tangent = a.tangent * s + b.tangent * r + d.tangent * t;
        float u = a.u * s + b.u * r + d.u * t;
        if (int(m.kind) == HAIR && max({a.u, b.u, d.u}) - min({a.u, b.u, d.u}) > .5f)
            u += (a.u < .5f) * s + (b.u < .5f) * r + (d.u < .5f) * t;
        float vv = a.v * s + b.v * r + d.v * t;
        if (tex_buf && tex_info && tex_info[f.material].w > 0 && tex_info[f.material].h > 0) {
            V tex_col = sample_texture(tex_buf, tex_info[f.material], u, vv);
            m.base = tex_col;
            m.shade = tex_col * .58f;
        }
        V c = shade(m, pos, n, tangent, view, key, shadow, u, vv,
                    a.paint * s + b.paint * r + d.paint * t, 1.f / cam.local_scale(cz));
        if (int(m.kind) == WATER && refl_buf && refl_w > 0 && refl_h > 0) {
            float nv = std::abs(dot(view, n));
            float rx = (value(pos.x * .08f, pos.z * .22f) - .5f) * 10.f;
            float ry = (value(pos.x * .15f + 7.f, pos.z * .35f) - .5f) * 3.f;
            float sx = (float(x) / ss) * (float(refl_w) / w) + rx;
            float sy = (float(y) / ss) * (float(refl_h) / h) + ry;
            V refl = sample_reflection(refl_buf, refl_w, refl_h, sx, sy);
            float fresnel = mix(.30f, .76f, sq(1.f - nv));
            c = mix(c, refl, fresnel);
        }
        c = apply_local_lights(c, m, pos, n, lights, n_lights);
        if (params[28] > params[27] && int(m.kind) != EMISSIVE && int(m.kind) != WASH) {
            float dist = cam.perspective() ? max(0.f, cam.distance - cz) : max(0.f, -cz);
            float fog_t = smooth(params[27], params[28], dist);
            c = mix(c, V{params[24], params[25], params[26]}, fog_t);
        }
        return c;
    };

    // Check if any transparent faces exist.
    std::vector<int> transp_faces;
    for (int i = 0; i < nf; i++) {
        if (mats[faces[i].material].alpha < .999f)
            transp_faces.push_back(i);
    }

    if (transp_faces.empty()) {
#pragma omp parallel for schedule(dynamic, 8)
        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                V beauty = {}, normal = {};
                float ink = 0, coverage = 0;
                for (int yy = 0; yy < ss; yy++)
                    for (int xx = 0; xx < ss; xx++) {
                        int x = i * ss + xx, y = j * ss + yy, k = y * width + x;
                        const Pixel &sample = gb[k];
                        V c;
                        bool stroke = false;
                        if (sample.id < 0) {
                            c = paper(float(x) / ss, float(y) / ss);
                        } else {
                            V nrm = {};
                            c = shade_fragment(sample.id, sample.b, sample.c, sample.z, x, y, nrm);
                            normal = normal + nrm;
                            stroke = int(mats[faces[sample.id].material].kind) == STROKE;
                            coverage += 1;
                        }
                        float mark = brush[k];
                        ink += stroke ? 1.f : mark;
                        beauty = beauty + mix(c, {30, 17, 12}, mark);
                    }
                float inv = 1.f / (ss * ss);
                float grain = 3.4f * (noise(i, j) - .5f);
                beauty = beauty * inv + V{grain, grain, grain};
                normal = normal * (255.f * inv);
                uint8_t *o = image + 8 * (j * w + i);
                o[0] = byte(beauty.x);
                o[1] = byte(beauty.y);
                o[2] = byte(beauty.z);
                o[3] = byte(255 * (1 - ink * inv));
                o[4] = byte(normal.x);
                o[5] = byte(normal.y);
                o[6] = byte(normal.z);
                o[7] = byte(255 * coverage * inv);
            }
        return 0;
    }

    // Full-resolution shaded buffer so back-to-front transparent faces blend cleanly over opaque pixels.
    std::vector<V> col_buf(width * height);
    std::vector<V> nrm_buf(width * height);
    std::vector<float> ink_buf(width * height);
    std::vector<float> cov_buf(width * height);
#pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int k = y * width + x;
            const Pixel &sample = gb[k];
            V c, nrm = {};
            bool stroke = false;
            float cov = 0.f;
            if (sample.id < 0) {
                c = paper(float(x) / ss, float(y) / ss);
            } else {
                c = shade_fragment(sample.id, sample.b, sample.c, sample.z, x, y, nrm);
                stroke = int(mats[faces[sample.id].material].kind) == STROKE;
                cov = 1.f;
            }
            float mark = brush[k];
            col_buf[k] = mix(c, {30, 17, 12}, mark);
            nrm_buf[k] = nrm;
            ink_buf[k] = stroke ? 1.f : mark;
            cov_buf[k] = cov;
        }
    }

    // Sort transparent faces back-to-front by camera-space centroid depth (ascending cz).
    std::vector<std::pair<float, int>> sorted_tf;
    sorted_tf.reserve(transp_faces.size());
    for (int fi : transp_faces) {
        Face f = faces[fi];
        V cent = (verts[f.a].p + verts[f.b].p + verts[f.c].p) * (1.f / 3.f);
        float cz = dot(cent - cam.origin, cam.forward);
        sorted_tf.push_back({cz, fi});
    }
    std::stable_sort(sorted_tf.begin(), sorted_tf.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });

    int cols = (width + TILE - 1) / TILE, rows = (height + TILE - 1) / TILE;
    std::vector<ScreenTri> t_tris;
    std::vector<std::vector<int>> t_bins(cols * rows);
    if (cam.perspective()) {
        std::vector<V> cam_pos(nv);
        for (int i = 0; i < nv; i++) {
            V d = verts[i].p - cam.origin;
            cam_pos[i] = {dot(d, cam.right), dot(d, cam.down), cam.distance - dot(d, cam.forward)};
        }
        auto emit_t = [&](const ClipVert &v0, const ClipVert &v1, const ClipVert &v2, int face_id) {
            float inv0 = 1.f / v0.vd, inv1 = 1.f / v1.vd, inv2 = 1.f / v2.vd;
            V a{v0.cx * cam.focal * inv0 + width * .5f - .5f,
                v0.cy * cam.focal * inv0 + height * .5f - .5f, inv0};
            V b{v1.cx * cam.focal * inv1 + width * .5f - .5f,
                v1.cy * cam.focal * inv1 + height * .5f - .5f, inv1};
            V c{v2.cx * cam.focal * inv2 + width * .5f - .5f,
                v2.cy * cam.focal * inv2 + height * .5f - .5f, inv2};
            int x0 = max(0, int(std::ceil(min({a.x, b.x, c.x}))));
            int y0 = max(0, int(std::ceil(min({a.y, b.y, c.y}))));
            int x1 = min(width - 1, int(std::floor(max({a.x, b.x, c.x}))));
            int y1 = min(height - 1, int(std::floor(max({a.y, b.y, c.y}))));
            if (x1 < x0 || y1 < y0)
                return;
            int tid = int(t_tris.size());
            t_tris.push_back({a, b, c, v0.b, v0.c, v1.b, v1.c, v2.b, v2.c, face_id});
            for (int y = y0 / TILE; y <= y1 / TILE; y++)
                for (int x = x0 / TILE; x <= x1 / TILE; x++)
                    t_bins[y * cols + x].push_back(tid);
        };
        const float near_z = cam.near;
        for (const auto &entry : sorted_tf) {
            int fi = entry.second;
            Face f = faces[fi];
            V p0 = cam_pos[f.a], p1 = cam_pos[f.b], p2 = cam_pos[f.c];
            bool in0 = p0.z >= near_z, in1 = p1.z >= near_z, in2 = p2.z >= near_z;
            if (!in0 && !in1 && !in2)
                continue;
            ClipVert cv[3] = {
                {p0.x, p0.y, p0.z, 0.f, 0.f},
                {p1.x, p1.y, p1.z, 1.f, 0.f},
                {p2.x, p2.y, p2.z, 0.f, 1.f},
            };
            if (in0 && in1 && in2) {
                emit_t(cv[0], cv[1], cv[2], fi);
                continue;
            }
            ClipVert poly[4];
            int count = 0;
            for (int e = 0; e < 3; e++) {
                const ClipVert &cur = cv[e], &nxt = cv[(e + 1) % 3];
                bool cin = cur.vd >= near_z, nin = nxt.vd >= near_z;
                if (cin)
                    poly[count++] = cur;
                if (cin != nin) {
                    float tt = (near_z - cur.vd) / (nxt.vd - cur.vd);
                    poly[count++] = {mix(cur.cx, nxt.cx, tt), mix(cur.cy, nxt.cy, tt), near_z,
                                     mix(cur.b, nxt.b, tt), mix(cur.c, nxt.c, tt)};
                }
            }
            if (count >= 3)
                emit_t(poly[0], poly[1], poly[2], fi);
            if (count == 4)
                emit_t(poly[0], poly[2], poly[3], fi);
        }
    } else {
        std::vector<V> pts(nv);
        for (int i = 0; i < nv; i++)
            pts[i] = cam.project(verts[i].p);
        for (const auto &entry : sorted_tf) {
            int fi = entry.second;
            Face f = faces[fi];
            V a = pts[f.a], b = pts[f.b], c = pts[f.c];
            int x0 = max(0, int(std::ceil(min({a.x, b.x, c.x}))));
            int y0 = max(0, int(std::ceil(min({a.y, b.y, c.y}))));
            int x1 = min(width - 1, int(std::floor(max({a.x, b.x, c.x}))));
            int y1 = min(height - 1, int(std::floor(max({a.y, b.y, c.y}))));
            if (x1 < x0 || y1 < y0)
                continue;
            int tid = int(t_tris.size());
            t_tris.push_back({a, b, c, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, fi});
            for (int y = y0 / TILE; y <= y1 / TILE; y++)
                for (int x = x0 / TILE; x <= x1 / TILE; x++)
                    t_bins[y * cols + x].push_back(tid);
        }
    }

#pragma omp parallel for schedule(dynamic, 4)
    for (int tile = 0; tile < cols * rows; tile++) {
        int left = tile % cols * TILE, top = tile / cols * TILE;
        int right_x = min(left + TILE, width) - 1, bottom = min(top + TILE, height) - 1;
        for (int tid : t_bins[tile]) {
            const ScreenTri &tri = t_tris[tid];
            V a = tri.a, b = tri.b, c = tri.c;
            int x0 = max(left, int(std::ceil(min({a.x, b.x, c.x}))));
            int y0 = max(top, int(std::ceil(min({a.y, b.y, c.y}))));
            int x1 = min(right_x, int(std::floor(max({a.x, b.x, c.x}))));
            int y1 = min(bottom, int(std::floor(max({a.y, b.y, c.y}))));
            V ab = b - a, ac = c - a;
            float det = ab.x * ac.y - ac.x * ab.y;
            if (std::abs(det) < 1.e-9f)
                continue;
            float inv_det = 1.f / det;
            float alpha = sat(mats[faces[tri.face_id].material].alpha);
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    float dx = x - a.x, dy = y - a.y;
                    float s = (dx * ac.y - dy * ac.x) * inv_det;
                    float t = (dy * ab.x - dx * ab.y) * inv_det;
                    if (s < -.00001f || t < -.00001f || s + t > 1.00001f)
                        continue;
                    float cz, fb, fc;
                    if (cam.perspective()) {
                        float u0 = 1.f - s - t;
                        float inv_vd = u0 * a.z + s * b.z + t * c.z;
                        if (inv_vd <= 0.f)
                            continue;
                        float vd = 1.f / inv_vd;
                        cz = cam.distance - vd;
                        float w0 = u0 * a.z * vd, w1 = s * b.z * vd, w2 = t * c.z * vd;
                        fb = w0 * tri.ba + w1 * tri.bb + w2 * tri.bc;
                        fc = w0 * tri.ca + w1 * tri.cb + w2 * tri.cc;
                    } else {
                        cz = a.z + s * ab.z + t * ac.z;
                        fb = s;
                        fc = t;
                    }
                    int k = y * width + x;
                    if (cz <= gb[k].z)
                        continue;
                    V nrm = {};
                    V frag = shade_fragment(tri.face_id, fb, fc, cz, x, y, nrm);
                    col_buf[k] = mix(col_buf[k], frag, alpha);
                    nrm_buf[k] = mix(nrm_buf[k], nrm, alpha);
                    cov_buf[k] = min(1.f, cov_buf[k] + alpha * (1.f - cov_buf[k]));
                }
            }
        }
    }

#pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            V beauty = {}, normal = {};
            float ink = 0, coverage = 0;
            for (int yy = 0; yy < ss; yy++)
                for (int xx = 0; xx < ss; xx++) {
                    int k = (j * ss + yy) * width + (i * ss + xx);
                    beauty = beauty + col_buf[k];
                    normal = normal + nrm_buf[k];
                    ink += ink_buf[k];
                    coverage += cov_buf[k];
                }
            float inv = 1.f / (ss * ss);
            float grain = 3.4f * (noise(i, j) - .5f);
            beauty = beauty * inv + V{grain, grain, grain};
            normal = normal * (255.f * inv);
            uint8_t *o = image + 8 * (j * w + i);
            o[0] = byte(beauty.x);
            o[1] = byte(beauty.y);
            o[2] = byte(beauty.z);
            o[3] = byte(255 * (1 - ink * inv));
            o[4] = byte(normal.x);
            o[5] = byte(normal.y);
            o[6] = byte(normal.z);
            o[7] = byte(255 * coverage * inv);
        }
    return 0;
} catch (...) {
    return -1;
}

extern "C" int render_ex(const Vertex *verts, int nv, const Face *faces, int nf, const Material *mats,
                         const float *params, int w, int h, int ss, int shadow_size, uint8_t *image,
                         float *shadows, int reuse, const uint8_t *tex_buf, const TexInfo *tex_info) {
    return render_v2(verts, nv, faces, nf, mats, params, w, h, ss, shadow_size, image, shadows, reuse,
                     tex_buf, tex_info, nullptr, 0, nullptr, 0, 0);
}

extern "C" int render(const Vertex *verts, int nv, const Face *faces, int nf, const Material *mats,
                      const float *params, int w, int h, int ss, int shadow_size, uint8_t *image,
                      float *shadows, int reuse) {
    return render_v2(verts, nv, faces, nf, mats, params, w, h, ss, shadow_size, image, shadows, reuse,
                     nullptr, nullptr, nullptr, 0, nullptr, 0, 0);
}
} // namespace forge
