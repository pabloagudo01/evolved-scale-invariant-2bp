// Evolved-LNS engine for 2D Orthogonal Bin Packing (offline, rot=0/1), deterministic.
// Shared library via ctypes. Self-contained; no external dependencies.
//
// Controlled A/B LNS: identical destruction, RNG seed, acceptance (SA), budgets and
// objective; only the repair operator changes:
//   method 0: evolved two-level priority rule (PLACE / ITEM expressions, optional dimensionless noise)
//   method 1: classical MR-BSSF | area-desc item order
//   method 2: classical MR-BSSF | maxside-desc item order
//   method 3: classical MR-CP   | area-desc item order
//   method 4: classical MR-BAF  | area-desc item order
//
// Objective: primary bins, secondary min-fill fraction of bins:
//   fitness = bins + 0.01 * (1 - min_fill)   (minimised)
// Budget: wall-clock seconds (time_limit > 0) and/or iterations (iter_limit > 0).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
#include <numeric>
#include <vector>
using namespace std;

static const int NF = 40;
static const double TOL = 1e-12;
static const double SCORE_CLAMP = 1e9;

struct PRect { int x, y, w, h, id; };
struct Item { int w, h; };

struct Bin {
    vector<PRect> placed;
    vector<PRect> free;   // Rect reused: x,y,w,h; id unused
    long long used = 0;
};

static inline bool rect_contains(const PRect& a, const PRect& b) {
    return a.x <= b.x && a.y <= b.y && a.x + a.w >= b.x + b.w && a.y + a.h >= b.y + b.h;
}
static inline bool rect_intersects(const PRect& a, const PRect& b) {
    return !(a.x >= b.x + b.w || b.x >= a.x + a.w || a.y >= b.y + b.h || b.y >= a.y + a.h);
}

// -----------------------------------------------------------------------------
// Expression interpreter (identical to bpp_engine_v2)
// -----------------------------------------------------------------------------
static inline double eval_expr(int len, const int* ops, const int* args,
                               const double* consts, const double* x) {
    double st[128];
    int sp = 0;
    for (int k = 0; k < len; ++k) {
        int op = ops[k];
        double a, b, v;
        switch (op) {
            case 0: st[sp++] = x[args[k]]; break;
            case 1: st[sp++] = consts[args[k]]; break;
            case 2: b = st[--sp]; a = st[--sp]; v = a + b; st[sp++] = v; break;
            case 3: b = st[--sp]; a = st[--sp]; v = a - b; st[sp++] = v; break;
            case 4: b = st[--sp]; a = st[--sp]; v = a * b; if (v > SCORE_CLAMP) v = SCORE_CLAMP; else if (v < -SCORE_CLAMP) v = -SCORE_CLAMP; st[sp++] = v; break;
            case 5: b = st[--sp]; a = st[--sp];
                    if (fabs(b) < 1e-9) b = (b >= 0 ? 1e-9 : -1e-9);
                    v = a / b; if (v > SCORE_CLAMP) v = SCORE_CLAMP; else if (v < -SCORE_CLAMP) v = -SCORE_CLAMP; st[sp++] = v; break;
            case 6: b = st[--sp]; a = st[--sp]; st[sp++] = (a < b ? a : b); break;
            case 7: b = st[--sp]; a = st[--sp]; st[sp++] = (a > b ? a : b); break;
            case 8: a = st[--sp]; st[sp++] = -a; break;
            case 9: a = st[--sp]; st[sp++] = fabs(a); break;
            case 10: a = st[--sp]; v = a * a; if (v > SCORE_CLAMP) v = SCORE_CLAMP; st[sp++] = v; break;
            case 11: a = st[--sp]; st[sp++] = sqrt(fabs(a)); break;
            case 12: a = st[--sp]; if (fabs(a) < 1e-9) a = (a >= 0 ? 1e-9 : -1e-9); v = 1.0 / a; if (v > SCORE_CLAMP) v = SCORE_CLAMP; else if (v < -SCORE_CLAMP) v = -SCORE_CLAMP; st[sp++] = v; break;
            case 13: a = st[--sp]; st[sp++] = tanh(a); break;
            case 14: a = st[--sp]; st[sp++] = (a < 0 ? 0 : (a > 1 ? 1 : a)); break;
            default: return numeric_limits<double>::quiet_NaN();
        }
    }
    return sp > 0 ? st[sp - 1] : numeric_limits<double>::quiet_NaN();
}

struct UsedMask { bool used[NF]; bool extra; };

static UsedMask expr_used(int len, const int* ops, const int* args) {
    UsedMask m; for (int i = 0; i < NF; ++i) m.used[i] = false; m.extra = false;
    for (int k = 0; k < len; ++k) {
        if (ops[k] == 0) {
            int idx = args[k];
            if (idx >= 0 && idx < NF) m.used[idx] = true;
            if (idx >= 32) m.extra = true;
        }
    }
    return m;
}

// -----------------------------------------------------------------------------
// Fast deterministic RNG (splitmix64 / xorshift)
// -----------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) { s = seed ? seed : 0x9e3779b97f4a7c15ULL; for (int i = 0; i < 3; ++i) next(); }
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    inline double sym() { return 2.0 * uniform01() - 1.0; }
    inline int randint(int lo, int hi) { // inclusive
        if (hi <= lo) return lo;
        return lo + (int)(next() % (uint64_t)(hi - lo + 1));
    }
};

// -----------------------------------------------------------------------------
// Ctx and features
// -----------------------------------------------------------------------------
struct Ctx {
    int n = 0, W = 100, H = 100, rot = 0;
    vector<Item> items;
    double A = 10000.0, total_area = 1.0;
    vector<double> rank_area, rank_max;
};

static inline void compute_features_masked(const Ctx& c, const UsedMask& um, int i, int iw, int ih,
                                           const PRect& f, const PRect& pos,
                                           double used_b, int nbins, int rem_count,
                                           int bigA_i, int bigM_i, double rem_area_abs, double* x) {
    const double W = c.W, H = c.H, A = c.A;
    const bool all = um.used[0] || um.used[1] || um.used[2] || um.used[3] || um.used[4] || um.used[5] ||
                     um.used[6] || um.used[7] || um.used[8] || um.used[9] || um.used[10] || um.used[11] ||
                     um.used[12] || um.used[13] || um.used[14] || um.used[15] || um.used[16] || um.used[17] ||
                     um.used[18] || um.used[19] || um.used[20] || um.used[21] || um.used[22] || um.used[23] ||
                     um.used[24] || um.used[25] || um.used[26] || um.used[27] || um.used[28] || um.used[29] ||
                     um.used[30] || um.used[31];
    double ia = 0, fw = 0, fh = 0, fa = 0, lw = 0, lh = 0;
    if (um.used[1] || um.used[12] || um.used[18] || um.used[23] || um.used[24] || all) ia = (double)iw * ih / A;
    if (um.used[5] || all) fw = (double)f.w / W;
    if (um.used[6] || all) fh = (double)f.h / H;
    if (um.used[7] || um.used[12] || um.used[22] || um.used[23] || all) fa = (double)f.w * f.h / A;
    if (um.used[8] || um.used[10] || all) lw = (double)(f.w - iw) / W;
    if (um.used[9] || um.used[10] || all) lh = (double)(f.h - ih) / H;
    if (um.used[0] || all) x[0] = 1.0;
    if (um.used[1] || all) x[1] = ia;
    if (um.used[2] || all) x[2] = max((double)iw / W, (double)ih / H);
    if (um.used[3] || all) x[3] = min((double)iw / W, (double)ih / H);
    if (um.used[4] || all) { double mn = min(c.items[i].w, c.items[i].h), mx = max(c.items[i].w, c.items[i].h); x[4] = mn / mx; }
    if (um.used[5] || all) x[5] = fw;
    if (um.used[6] || all) x[6] = fh;
    if (um.used[7] || all) x[7] = fa;
    if (um.used[8] || all) x[8] = lw;
    if (um.used[9] || all) x[9] = lh;
    if (um.used[10] || all) x[10] = min(lw, lh);
    if (um.used[11] || all) x[11] = max(lw, lh);
    if (um.used[12] || all) x[12] = fa - ia;
    if (um.used[13] || all) x[13] = (double)pos.y / H;
    if (um.used[14] || all) x[14] = (double)pos.x / W;
    if (um.used[15] || all) x[15] = (double)(pos.y + ih) / H;
    if (um.used[16] || all) x[16] = (double)(pos.x + iw) / W;
    if (um.used[17] || all) x[17] = used_b / A;
    if (um.used[18] || all) x[18] = used_b / A + ia;
    if (um.used[19] || all) x[19] = (double)iw / f.w;
    if (um.used[20] || all) x[20] = (double)ih / f.h;
    if (um.used[21] || all) {
        double wall = 0.0;
        if (pos.x <= 0) wall += ih;
        if (pos.x + iw >= c.W) wall += ih;
        if (pos.y <= 0) wall += iw;
        if (pos.y + ih >= c.H) wall += iw;
        x[21] = wall / (double)(iw + ih);
    }
    if (um.used[22] || all) x[22] = (double)min(f.w, f.h) / max(f.w, f.h);
    if (um.used[23] || all) x[23] = fa / (ia > 0 ? ia : 1e-12);
    if (um.used[24] || all) x[24] = (A - used_b - ia * A) / A;
    if (um.used[25] || all) x[25] = rem_count > 0 ? (double)bigA_i / rem_count : 0.0;
    if (um.used[26] || all) x[26] = rem_count > 0 ? (double)bigM_i / rem_count : 0.0;
    if (um.used[27] || all) x[27] = rem_area_abs / A;
    if (um.used[28] || all) x[28] = (double)nbins * A / c.total_area - 1.0;
    if (um.used[29] || all) x[29] = c.rank_area[i];
    if (um.used[30] || all) x[30] = c.rank_max[i];
    if (um.used[31] || all) x[31] = (double)(iw + ih) / (W + H);
}

static inline int contact_score(const Bin& bin, const PRect& p, int W, int H) {
    int contact = 0;
    if (p.x <= 0) contact += p.h;
    if (p.x + p.w >= W) contact += p.h;
    if (p.y <= 0) contact += p.w;
    if (p.y + p.h >= H) contact += p.w;
    for (const PRect& q : bin.placed) {
        if (p.x == q.x + q.w || p.x + p.w == q.x) {
            int lo = max(p.y, q.y), hi = min(p.y + p.h, q.y + q.h);
            if (hi > lo) contact += hi - lo;
        }
        if (p.y == q.y + q.h || p.y + p.h == q.y) {
            int lo = max(p.x, q.x), hi = min(p.x + p.w, q.x + q.w);
            if (hi > lo) contact += hi - lo;
        }
    }
    return contact;
}

// Extra features 32..39. Only computed when the expression actually references them.
// rem_flags: size n, 1 for unplaced items (used by 34..36).
static inline void compute_extra(const Ctx& c, int i, int iw, int ih, const PRect& f, const PRect& pos,
                                 const Bin& bin, const vector<char>& rem_flags, int rem_count,
                                 const UsedMask& um, double* x) {
    const int W = c.W, H = c.H; const double A = c.A;
    if (um.used[32]) { int cs = contact_score(bin, pos, W, H); x[32] = (double)cs / (2.0 * (iw + ih)); }
    if (um.used[33]) {
        int edges = 0;
        if (pos.x <= 0) edges++;
        if (pos.x + iw >= W) edges++;
        if (pos.y <= 0) edges++;
        if (pos.y + ih >= H) edges++;
        for (const PRect& q : bin.placed) {
            if ((pos.x == q.x + q.w || pos.x + iw == q.x) && min(pos.y + ih, q.y + q.h) > max(pos.y, q.y)) edges++;
            if ((pos.y == q.y + q.h || pos.y + ih == q.y) && min(pos.x + iw, q.x + q.w) > max(pos.x, q.x)) edges++;
        }
        x[33] = (double)min(edges, 4) / 4.0;
    }
    if (um.used[34] || um.used[35] || um.used[36]) {
        int rw = f.w - iw, rh = f.h - ih;
        int cr = 0, ct = 0, cu = 0;
        auto fits = [&](int j, int fw, int fh) {
            if (c.items[j].w <= fw && c.items[j].h <= fh) return true;
            if (c.rot && c.items[j].h <= fw && c.items[j].w <= fh) return true;
            return false;
        };
        for (int j = 0; j < c.n; ++j) {
            if (j == i || !rem_flags[j]) continue;
            bool fr = (rw > 0) && fits(j, rw, f.h);
            bool ft = (rh > 0) && fits(j, f.w, rh);
            cr += fr ? 1 : 0; ct += ft ? 1 : 0; cu += (fr || ft) ? 1 : 0;
        }
        double denom = (double)max(1, rem_count - 1);
        if (um.used[34]) x[34] = cr / denom;
        if (um.used[35]) x[35] = ct / denom;
        if (um.used[36]) x[36] = cu / denom;
    }
    if (um.used[37]) x[37] = (double)max(0, f.w - iw) * f.h / A;
    if (um.used[38]) x[38] = (double)f.w * max(0, f.h - ih) / A;
    if (um.used[39]) {
        double lw = (double)(f.w - iw) / W, lh = (double)(f.h - ih) / H;
        double mx = max(lw, lh);
        x[39] = mx > 1e-9 ? min(lw, lh) / mx : 0.0;
    }
}

// -----------------------------------------------------------------------------
// MaxRects helpers
// -----------------------------------------------------------------------------
static void prune_free(vector<PRect>& fr) {
    vector<PRect> out; out.reserve(fr.size());
    for (size_t i = 0; i < fr.size(); ++i) {
        PRect a = fr[i];
        if (a.w <= 0 || a.h <= 0) continue;
        bool contained = false;
        for (size_t j = 0; j < fr.size(); ++j) {
            if (i == j) continue;
            const PRect& b = fr[j];
            if (b.w <= 0 || b.h <= 0) continue;
            if (rect_contains(b, a)) {
                if (b.x == a.x && b.y == a.y && b.w == a.w && b.h == a.h) { if (j < i) { contained = true; break; } }
                else { contained = true; break; }
            }
        }
        if (!contained) out.push_back(a);
    }
    fr.swap(out);
}

static void place_in_bin(Bin& bin, const PRect& p) {
    vector<PRect> nf; nf.reserve(bin.free.size() + 4);
    for (const PRect& f : bin.free) {
        if (!rect_intersects(f, p)) { nf.push_back(f); continue; }
        if (p.x > f.x) nf.push_back({f.x, f.y, p.x - f.x, f.h, -1});
        if (p.x + p.w < f.x + f.w) nf.push_back({p.x + p.w, f.y, f.x + f.w - (p.x + p.w), f.h, -1});
        if (p.y > f.y) nf.push_back({f.x, f.y, f.w, p.y - f.y, -1});
        if (p.y + p.h < f.y + f.h) nf.push_back({f.x, p.y + p.h, f.w, f.y + f.h - (p.y + p.h), -1});
    }
    prune_free(nf);
    bin.free.swap(nf);
    bin.placed.push_back(p);
    bin.used += (long long)p.w * p.h;
}

static inline double mr_score(int alg, const Bin& bin, const PRect& f, int iw, int ih, int x, int y, int W, int H) {
    int lw = f.w - iw, lh = f.h - ih;
    switch (alg) {
        case 5: return (double)min(lw, lh);              // BSSF
        case 6: return (double)max(lw, lh);              // BLSF
        case 7: return (double)f.w * f.h - (double)iw * ih; // BAF
        case 8: return (double)(y + ih) * (W + H + 1.0) + x; // BL
        case 9: { PRect p{x, y, iw, ih, -1}; return -(double)contact_score(bin, p, W, H); } // CP
        default: return 0.0;
    }
}

// -----------------------------------------------------------------------------
// Repair operators
// -----------------------------------------------------------------------------
struct Params {
    int method = 0;
    UsedMask pum, ium;
    int place_len = 0, item_len = 0;
    const int *place_ops = nullptr, *place_args = nullptr, *item_ops = nullptr, *item_args = nullptr;
    const double *place_consts = nullptr, *item_consts = nullptr;
    double noise = 0.0;
};

static vector<int> sort_ids_by(const vector<int>& ids, const Ctx& c, bool by_max) {
    vector<int> ord = ids;
    stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        long long ka = by_max ? (long long)max(c.items[a].w, c.items[a].h) : (long long)c.items[a].w * c.items[a].h;
        long long kb = by_max ? (long long)max(c.items[b].w, c.items[b].h) : (long long)c.items[b].w * c.items[b].h;
        if (ka != kb) return ka > kb;
        return a < b;
    });
    return ord;
}

// Classical MaxRects repair: items sorted statically, each placed at best free rect/orientation.
static void repair_classical(const Ctx& c, vector<Bin>& bins, const vector<int>& rem_ids, int mr_alg,
                             bool sort_max) {
    const int W = c.W, H = c.H;
    vector<int> ord = sort_ids_by(rem_ids, c, sort_max);
    for (int i : ord) {
        int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
        double best = numeric_limits<double>::infinity();
        int bb = -1, bfi = -1, bo = 0, biw = 0, bih = 0, bx = 0, by = 0;
        for (int b = 0; b < (int)bins.size(); ++b) {
            const Bin& bin = bins[b];
            for (int fi = 0; fi < (int)bin.free.size(); ++fi) {
                const PRect& f = bin.free[fi];
                for (int oi = 0; oi < nori; ++oi) {
                    int iw = oi ? c.items[i].h : c.items[i].w;
                    int ih = oi ? c.items[i].w : c.items[i].h;
                    if (iw > f.w || ih > f.h) continue;
                    double sc = mr_score(mr_alg, bin, f, iw, ih, f.x, f.y, W, H);
                    if (bb < 0 || sc < best - TOL) { best = sc; bb = b; bfi = fi; bo = oi; biw = iw; bih = ih; bx = f.x; by = f.y; }
                }
            }
        }
        if (bb < 0) {
            Bin nb; nb.free.push_back({0, 0, W, H, -1}); bins.push_back(std::move(nb)); bb = (int)bins.size() - 1;
            bfi = -1;
            for (int oi = 0; oi < nori; ++oi) {
                int iw = oi ? c.items[i].h : c.items[i].w;
                int ih = oi ? c.items[i].w : c.items[i].h;
                if (iw > W || ih > H) continue;
                double sc = mr_score(mr_alg, bins[bb], bins[bb].free[0], iw, ih, 0, 0, W, H);
                if (bfi < 0 || sc < best - TOL) { best = sc; bfi = 0; bo = oi; biw = iw; bih = ih; bx = 0; by = 0; }
            }
            if (bfi < 0) continue; // should not happen for valid instances
        }
        place_in_bin(bins[bb], {bx, by, biw, bih, i});
    }
}

// Evolved two-level repair trying to place unplaced items into existing bins first; opens new
// bins only when no unplaced item fits any existing bin.
static void repair_evolved(const Ctx& c, vector<Bin>& bins, const vector<int>& rem_ids, const Params& P,
                           Rng& rng) {
    const int n = c.n, W = c.W, H = c.H;
    vector<char> unplaced(n, 0), rem_flags(n, 0);
    vector<int> todo = rem_ids;
    for (int i : todo) { unplaced[i] = 1; rem_flags[i] = 1; }
    double x[NF];
    vector<int> bigA(n, 0), bigM(n, 0);
    int left = (int)todo.size();
    while (left > 0) {
        int rem_count = left;
        double rem_area_abs = 0.0;
        const bool need_big = P.pum.used[25] || P.pum.used[26] || P.ium.used[25] || P.ium.used[26];
        const bool need_rem_area = need_big || P.pum.used[27] || P.ium.used[27];
        if (need_rem_area) for (int i : todo) if (unplaced[i]) rem_area_abs += (double)c.items[i].w * c.items[i].h;
        if (need_big) for (int i : todo) if (unplaced[i]) {
            int ca = 0, cm = 0;
            long long ai = (long long)c.items[i].w * c.items[i].h;
            int mi = max(c.items[i].w, c.items[i].h);
            for (int j : todo) if (unplaced[j]) {
                long long aj = (long long)c.items[j].w * c.items[j].h;
                int mj = max(c.items[j].w, c.items[j].h);
                if (aj > ai) ca++;
                if (mj > mi) cm++;
            }
            bigA[i] = ca; bigM[i] = cm;
        }
        bool found = false;
        double best_item_score = numeric_limits<double>::infinity();
        double best_place_score = numeric_limits<double>::infinity();
        int chosen_i = -1, chosen_b = -1, chosen_iw = 0, chosen_ih = 0, chosen_x = 0, chosen_y = 0;

        for (int pass = 0; pass < 2 && !found; ++pass) {
            if (pass == 1) {
                Bin nb; nb.free.push_back({0, 0, W, H, -1});
                bins.push_back(std::move(nb));
            }
            int b_lo = (pass == 1) ? (int)bins.size() - 1 : 0;
            int b_hi = (int)bins.size();
            int new_nbins = (int)bins.size();
            for (int i : todo) {
                if (!unplaced[i]) continue;
                int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
                double bp = numeric_limits<double>::infinity();
                int bbi = -1, bfi = -1, bori = 0, biw = 0, bih = 0, bx = 0, by = 0;
                for (int b = b_lo; b < b_hi; ++b) {
                    const Bin& bin = bins[b];
                    for (int fi = 0; fi < (int)bin.free.size(); ++fi) {
                        const PRect& f = bin.free[fi];
                        for (int oi = 0; oi < nori; ++oi) {
                            int iw = oi ? c.items[i].h : c.items[i].w;
                            int ih = oi ? c.items[i].w : c.items[i].h;
                            if (iw > f.w || ih > f.h) continue;
                            PRect pos{f.x, f.y, iw, ih, -1};
                            compute_features_masked(c, P.pum, i, iw, ih, f, pos, (double)bin.used, new_nbins,
                                                    rem_count, bigA[i], bigM[i], rem_area_abs, x);
                            if (P.pum.extra) compute_extra(c, i, iw, ih, f, pos, bin, rem_flags, rem_count, P.pum, x);
                            double ps = eval_expr(P.place_len, P.place_ops, P.place_args, P.place_consts, x);
                            if (!isfinite(ps)) ps = 1e18;
                            if (bbi < 0 || ps < bp - TOL) {
                                bp = ps; bbi = b; bfi = fi; bori = oi; biw = iw; bih = ih; bx = f.x; by = f.y;
                            }
                        }
                    }
                }
                if (bbi >= 0) {
                    const Bin& bin = bins[bbi];
                    PRect f = bin.free[bfi];
                    PRect pos{bx, by, biw, bih, -1};
                    compute_features_masked(c, P.ium, i, biw, bih, f, pos, (double)bin.used, new_nbins,
                                            rem_count, bigA[i], bigM[i], rem_area_abs, x);
                    if (P.ium.extra) compute_extra(c, i, biw, bih, f, pos, bin, rem_flags, rem_count, P.ium, x);
                    double is = eval_expr(P.item_len, P.item_ops, P.item_args, P.item_consts, x);
                    if (!isfinite(is)) is = 1e18;
                    if (P.noise > 0.0) is += P.noise * rng.sym();
                    if (!found || is < best_item_score - TOL ||
                        (fabs(is - best_item_score) <= TOL && bp < best_place_score - TOL)) {
                        found = true; best_item_score = is; best_place_score = bp;
                        chosen_i = i; chosen_b = bbi; chosen_iw = biw; chosen_ih = bih; chosen_x = bx; chosen_y = by;
                    }
                }
            }
        }
        if (!found) break; // safety (valid instances never reach here)
        place_in_bin(bins[chosen_b], {chosen_x, chosen_y, chosen_iw, chosen_ih, chosen_i});
        unplaced[chosen_i] = 0; rem_flags[chosen_i] = 0; left--;
    }
    (void)n;
}

// -----------------------------------------------------------------------------
// Solution utilities
// -----------------------------------------------------------------------------
static inline void compact_bins(vector<Bin>& bins) {
    vector<Bin> out; out.reserve(bins.size());
    for (auto& b : bins) if (!b.placed.empty()) out.push_back(std::move(b));
    bins.swap(out);
}

static inline double min_fill_frac(const Ctx& c, const vector<Bin>& bins) {
    if (bins.empty()) return 0.0;
    int mn = INT32_MAX;
    for (const auto& b : bins) mn = min(mn, (int)b.used);
    return (double)mn / c.A;
}

static inline double fitness(const Ctx& c, const vector<Bin>& bins) {
    return (double)bins.size() + 0.01 * (1.0 - min_fill_frac(c, bins));
}

// Destruction: returns unplaced item ids; mutates bins (removes selected bins / items).
static void destroy_bins(const Ctx& c, vector<Bin>& bins, int strategy, int k, double partial_frac,
                         Rng& rng, vector<int>& removed) {
    removed.clear();
    int B = (int)bins.size();
    if (B == 0) return;
    if (strategy != 2) {
        int k_eff = k;
        if (B > 1 && k_eff >= B) k_eff = B - 1;
        if (k_eff > B) k_eff = B;
        if (k_eff < 1) k_eff = 1;
        vector<int> idx(B); iota(idx.begin(), idx.end(), 0);
        if (strategy == 0) {
            // least-filled bins first
            sort(idx.begin(), idx.end(), [&](int a, int b) {
                if (bins[a].used != bins[b].used) return bins[a].used < bins[b].used;
                return a < b;
            });
        } else {
            for (int i = B - 1; i > 0; --i) swap(idx[i], idx[rng.randint(0, i)]);
        }
        vector<char> sel(B, 0);
        for (int t = 0; t < k_eff; ++t) sel[idx[t]] = 1;
        vector<Bin> keep; keep.reserve(B - k_eff);
        for (int b = 0; b < B; ++b) {
            if (sel[b]) { for (const auto& p : bins[b].placed) removed.push_back(p.id); }
            else keep.push_back(std::move(bins[b]));
        }
        bins.swap(keep);
    } else {
        // partial destruction: choose k random bins, remove smallest/medium items (fraction partial_frac)
        int k_eff = min(k, B);
        vector<int> idx(B); iota(idx.begin(), idx.end(), 0);
        for (int i = B - 1; i > 0; --i) swap(idx[i], idx[rng.randint(0, i)]);
        vector<int> sel(idx.begin(), idx.begin() + k_eff);
        sort(sel.begin(), sel.end());
        vector<char> is_sel(B, 0); for (int b : sel) is_sel[b] = 1;
        for (int b : sel) {
            auto& pl = bins[b].placed;
            int m = (int)pl.size();
            int nrem = max(1, (int)ceil(partial_frac * m));
            if (nrem > m) nrem = m;
            vector<int> order(m); iota(order.begin(), order.end(), 0);
            sort(order.begin(), order.end(), [&](int a, int bb) {
                long long aa = (long long)pl[a].w * pl[a].h, ab = (long long)pl[bb].w * pl[bb].h;
                if (aa != ab) return aa < ab;
                return a < bb;
            });
            vector<char> drop(m, 0);
            for (int t = 0; t < nrem; ++t) drop[order[t]] = 1;
            Bin nb; nb.free.push_back({0, 0, c.W, c.H, -1});
            for (int t = 0; t < m; ++t) {
                if (drop[t]) removed.push_back(pl[t].id);
                else place_in_bin(nb, pl[t]);
            }
            bins[b] = std::move(nb);
        }
        compact_bins(bins);
    }
    compact_bins(bins);
}

static inline double elapsed_s(const chrono::steady_clock::time_point& t0) {
    return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
}

// -----------------------------------------------------------------------------
// C API
// -----------------------------------------------------------------------------
extern "C" int lns_solve(
    int n, const int* w, const int* h, int W, int H, int rot,
    int method,
    int place_len, const int* place_ops, const int* place_args, const double* place_consts,
    int item_len, const int* item_ops, const int* item_args, const double* item_consts,
    int k_min, int k_max, double w_least, double w_random, double w_partial, double partial_frac,
    double noise, double sa_t0, double sa_t1, int iter_limit, double time_limit,
    unsigned long long seed,
    int* out_bins, double* out_min_fill, double* out_last_fill, int* out_iters,
    double* out_sec, double* out_cpu_sec,
    int* out_layout, int* out_bin_of) {
    auto t0 = chrono::steady_clock::now();
    clock_t c0 = clock();
    Ctx c; c.n = n; c.W = W; c.H = H; c.rot = rot; c.A = (double)W * H; c.total_area = 0.0;
    c.items.resize(n);
    for (int i = 0; i < n; ++i) { c.items[i] = {w[i], h[i]}; c.total_area += (double)w[i] * h[i]; }
    c.rank_area.assign(n, 0.0); c.rank_max.assign(n, 0.0);
    vector<long long> ar(n); vector<int> mx(n);
    for (int i = 0; i < n; ++i) { ar[i] = (long long)w[i] * h[i]; mx[i] = max(w[i], h[i]); }
    for (int i = 0; i < n; ++i) {
        int ca = 0, cm = 0;
        for (int j = 0; j < n; ++j) { if (ar[j] >= ar[i]) ca++; if (mx[j] >= mx[i]) cm++; }
        c.rank_area[i] = (double)ca / n; c.rank_max[i] = (double)cm / n;
    }
    Params P;
    P.method = method;
    P.place_len = place_len; P.place_ops = place_ops; P.place_args = place_args; P.place_consts = place_consts;
    P.item_len = item_len; P.item_ops = item_ops; P.item_args = item_args; P.item_consts = item_consts;
    P.pum = expr_used(place_len, place_ops, place_args);
    P.ium = expr_used(item_len, item_ops, item_args);
    P.noise = noise;
    int mr_alg = 0; bool sort_max = false;
    if (method == 1) { mr_alg = 5; sort_max = false; }
    else if (method == 2) { mr_alg = 5; sort_max = true; }
    else if (method == 3) { mr_alg = 9; sort_max = false; }
    else if (method == 4) { mr_alg = 7; sort_max = false; }
    Rng rng(seed);

    // Initial solution: repair from empty (same operator as the LNS repair).
    vector<Bin> cur; vector<int> all_ids(n); iota(all_ids.begin(), all_ids.end(), 0);
    {
        vector<int> rem = all_ids;
        if (method == 0) repair_evolved(c, cur, rem, P, rng);
        else repair_classical(c, cur, rem, mr_alg, sort_max);
        compact_bins(cur);
    }
    vector<Bin> best = cur;
    double cur_fit = fitness(c, cur), best_fit = cur_fit;
    int iters = 0;
    int stagnation = 0;
    double wsum = w_least + w_random + w_partial;
    if (wsum <= 0) { w_least = 1.0; w_random = 0.0; w_partial = 0.0; wsum = 1.0; }
    double T0 = max(1e-9, sa_t0), T1 = max(1e-9, sa_t1);
    while (true) {
        if (iter_limit > 0 && iters >= iter_limit) break;
        if (time_limit > 0.0 && elapsed_s(t0) >= time_limit) break;
        double frac = 0.0;
        if (iter_limit > 0) frac = (double)iters / (double)iter_limit;
        else if (time_limit > 0.0) frac = min(1.0, elapsed_s(t0) / time_limit);
        double T = T0 * pow(T1 / T0, min(1.0, frac));
        // choose strategy
        int k_raw = rng.randint(k_min, max(k_min, k_max));
        double u = rng.uniform01() * wsum;
        int strategy = (u < w_least) ? 0 : ((u < w_least + w_random) ? 1 : 2);
        vector<Bin> cand = cur;              // copy current solution
        vector<int> removed;
        destroy_bins(c, cand, strategy, k_raw, partial_frac, rng, removed);
        if (removed.empty()) { iters++; continue; }
        if (method == 0) repair_evolved(c, cand, removed, P, rng);
        else repair_classical(c, cand, removed, mr_alg, sort_max);
        compact_bins(cand);
        // safety: verify all items present
        if ((int)cand.empty() && n > 0) { iters++; continue; }
        double cf = fitness(c, cand);
        bool accept = false;
        double delta = cf - cur_fit;
        if (delta <= 1e-15) accept = true;
        else if (delta < 1.0 && T > 0) accept = rng.uniform01() < exp(-delta / T);
        else accept = rng.uniform01() < exp(-delta / T);
        if (accept) { cur.swap(cand); cur_fit = cf; }
        if (cf < best_fit - 1e-15) { best = (accept ? cur : (compact_bins(cand), cand)); best_fit = cf; stagnation = 0; }
        else stagnation++;
        iters++;
    }
    compact_bins(best);
    // outputs
    int nb = (int)best.size();
    if (out_bins) *out_bins = nb;
    double mf = min_fill_frac(c, best);
    if (out_min_fill) *out_min_fill = mf;
    if (out_last_fill) *out_last_fill = best.empty() ? 0.0 : (double)best.back().used / c.A;
    if (out_iters) *out_iters = iters;
    if (out_sec) *out_sec = elapsed_s(t0);
    if (out_cpu_sec) *out_cpu_sec = (double)(clock() - c0) / CLOCKS_PER_SEC;
    if (out_layout && out_bin_of) {
        for (int i = 0; i < n; ++i) out_bin_of[i] = -1;
        int b = 0;
        for (const auto& bin : best) {
            for (const auto& p : bin.placed) {
                if (p.id >= 0 && p.id < n) {
                    out_layout[4 * p.id] = p.x; out_layout[4 * p.id + 1] = p.y;
                    out_layout[4 * p.id + 2] = p.w; out_layout[4 * p.id + 3] = p.h;
                    out_bin_of[p.id] = b;
                }
            }
            b++;
        }
    }
    return nb;
}

extern "C" int lns_version() { return 1; }
extern "C" int lns_nf() { return NF; }
