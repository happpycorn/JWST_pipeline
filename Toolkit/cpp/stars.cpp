#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
// Copy of n159/render.cpp with two additions: the spike angle is an argument and
// the empirical texture turns with it. first = 29.15 reproduces the N159 render.
// All coordinates use the top-left origin of the final mosaic.
struct Source {
    double x, y, f, t;
};
// Linear light and light weighted by stellar tint, before the RGB transform.
struct LC {
    float l, c;
};
struct Point {
    float f, t, w, s, z, core, extent;
    double x, y;
};
inline float sq(float x) { return x * x; }
inline float smooth(float x) {
    x = clamp(x, 0.f, 1.f);
    return x * x * (3 - 2 * x);
}
extern "C" void render(LC *img, int width, int height, int left, int top, const Source *p,
                       int count, const float *tex, const float *env, double first_axis,
                       int nthread) {
    const float turn = float(4 * (29.15 - first_axis));
    // Keep source order fixed. OpenMP workers own disjoint 128-row bands.
    vector<Point> stars;
    for (int i = 0; i < count; i++) {
        double f = p[i].f;
        if (f <= 0)
            continue;
        double z = f / (1 + f / 410000) / (200000 / (1 + 200000. / 410000));
        double g = pow(z, .36);
        double core = 7.65 * pow(1 + f / (12000 * (1 + f / 185000)), .52) * .87 * .87;
        double extent = max({48., g * 240., sqrt(core * pow(f / 1e-7, .25))});
        stars.push_back({float(f), float(p[i].t), sq(f / (f + 95000)), float(g), float(z),
                         float(core), float(extent), p[i].x, p[i].y});
    }
    float table[32769];
    for (int i = 0; i <= 32768; i++)
        table[i] = expf(-i * (1.f / 2048));
#pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (int low = top; low < top + height; low += 128) {
        int high = min(low + 128, top + height);
        for (const auto &a : stars) {
            double x = a.x, y = a.y;
            int lim = int(ceil(a.extent));
            if (y < low - lim || y > high + lim || x < left - lim || x > left + width + lim)
                continue;
            // The empirical V2 wing has 300 half-pixel radii and 240 angular bins per sextant.
            float weight = 1.096f / a.s;
            for (int v = max(low, int(y) - lim); v < min(high, int(y) + lim + 1); v++) {
                float dy = v - y;
                for (int u = max(left, int(x) - lim); u < min(left + width, int(x) + lim + 1);
                     u++) {
                    float dx = u - x;
                    float r2 = sq(dx) + sq(dy);
                    float m = 1.f / (1 + r2 / a.core);
                    float center =
                        a.f * (sq(sq(m)) + .016f * sq(max(0.f, 1 - r2 / 2304) / (1 + r2 / 12)));
                    float glow = 0;
                    if (r2 < sq(a.s * 240)) {
                        float r = sqrtf(r2) * weight;
                        float az = atan2f(dy, dx) * (720.f / M_PI) - turn;
                        // Match the 1/32-pixel interpolation grid of OpenCV remap.
                        int t = int(nearbyintf(az * 32)) + 2400 * 32;
                        int i = (t >> 5) % 240;
                        float h = (t & 31) * (1.f / 32);
                        float k = min(2 * r, 299.f);
                        int b = int(nearbyintf(k * 32)), j = b >> 5;
                        float g = (b & 31) * (1.f / 32);
                        const float *row = tex + i * 300;
                        const float *other = tex + ((i + 1) % 240) * 300;
                        int jj = (j + 1) % 300;
                        float wave = ((1 - g) * row[j] + g * row[jj]) * (1 - h) +
                                     ((1 - g) * other[j] + g * other[jj]) * h;
                        int m = min(298, int(k));
                        float profile = env[m] + (k - m) * (env[m + 1] - env[m]);
                        float wing = min(
                            .967f, profile + clamp(1.65f * wave, -.26f * profile, .35f * profile));
                        glow = 15.f * sinhf(5 * wing) * (a.z / 1.27f) * expf(-sq(sq(r / 121.f)));
                    }
                    auto &o = img[(v - top) * width + u - left];
                    o.l += center + glow;
                    o.c += (center + .75f * glow) * a.t;
                }
            }
        }
        // Three primary axes, then the weaker strut pair. Scan the dominant
        // coordinate so a near-vertical ray never requires a steep slope.
        for (int axis = 0; axis < 4; axis++) {
            double ang = -(first_axis + axis * 60 - (axis == 3 ? 30 : 0)) * M_PI / 180;
            double c = cos(ang), s = sin(ang);
            bool flip = abs(c) < abs(s);
            if (flip)
                swap(c, s);
            int lo = flip ? low : left, hi = flip ? high : left + width;
            int edge = flip ? left : low, last = flip ? left + width : high;
            double ratio = s / c;
            for (const auto &a : stars) {
                double x = flip ? a.y : a.x, y = flip ? a.x : a.y;
                float f = .425f * a.f * (axis == 3 ? .105f : 1.f);
                float gain = 1.9f * (1 + 2 * a.w);
                // Skip contributions below display precision, taper long rays like V6.
                const float tol = 1.e-5f;
                double out = min(2560., sqrt(double(f * (gain + a.w) / tol)) + 12);
                if (y < edge - abs(s) * out - 22 || y > last + abs(s) * out + 22 || x < lo - out ||
                    x > hi + out)
                    continue;
                int first = max(lo, int(floor(x - out * abs(c))));
                int end = min(hi, int(ceil(x + out * abs(c))) + 1);
                double h1 = x + (edge - 22 - y) / ratio, h2 = x + (last + 22 - y) / ratio;
                first = max(first, int(floor(min(h1, h2))));
                end = min(end, int(ceil(max(h1, h2))) + 1);
                for (int u = first; u < end; u++) {
                    double yc = y + (u - x) * ratio;
                    float r0 = abs((u - x) / c);
                    float sig = .88f + .00044f * r0;
                    float peak = f * (gain + a.w) / sq(r0 + 7);
                    bool base = axis != 3 && r0 < 172 * a.s && a.w * f / sq(r0 + 7) > 1.e-7f;
                    float reach = base ? 2.25f : sig;
                    float n =
                        reach * min(5.65f, sqrtf(max(1.f, 2.f * logf(peak / tol) + .4f))) / abs(c);
                    for (int v = max(edge, int(ceil(yc - n)));
                         v < min(last, int(floor(yc + n)) + 1); v++) {
                        float d = (v - yc) * c;
                        float r = abs(float((u - x) / c) + float((v - yc) * s));
                        float val = f / sq(r + 7);
                        float z = sq(d / (.88f + .00044f * r));
                        float amp = gain * table[min(32768, int(1024 * z + .5f))];
                        if (base)
                            amp += .95f * a.w *
                                   table[min(32768, int(1024 * sq(d / 2.25f) +
                                                        2048 * sq(r / (40 * a.s)) + .5f))];
                        val *= amp;
                        if (val < tol)
                            continue;
                        if (r > 1950)
                            val *= 1 - smooth((r - 1950) / 610);
                        auto &o = img[((flip ? u : v) - top) * width + (flip ? v : u) - left];
                        o.l += val;
                        o.c += val * a.t;
                    }
                }
            }
        }
    }
}
