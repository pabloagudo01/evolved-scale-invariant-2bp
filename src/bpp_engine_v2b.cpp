// 2D Orthogonal Bin Packing engine (offline, optional 90-degree rotation).
// Shared library via ctypes. Deterministic. No external dependencies.
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
using namespace std;

static const int NF = 40;
static const double EPS = 1e-12;
static const double SCORE_CLAMP = 1e9;

struct Rect { int x, y, w, h; };
struct Item { int w, h; };

static inline bool rect_contains(const Rect& a, const Rect& b) {
    return a.x <= b.x && a.y <= b.y && a.x + a.w >= b.x + b.w && a.y + a.h >= b.y + b.h;
}
static inline bool rect_intersects(const Rect& a, const Rect& b) {
    return !(a.x >= b.x + b.w || b.x >= a.x + a.w || a.y >= b.y + b.h || b.y >= a.y + a.h);
}

// -----------------------------------------------------------------------------
// Expression interpreter
// ops:
// 0 push feature[arg]   1 push const[arg]   2 add   3 sub   4 mul   5 div
// 6 min                 7 max              8 neg   9 abs   10 square
// 11 sqrt(abs)          12 inv (safe)       13 tanh  14 clamp unit [0,1]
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

// -----------------------------------------------------------------------------
// Instance context and feature extraction
// -----------------------------------------------------------------------------
struct Ctx {
    int n = 0, W = 100, H = 100, rot = 0;
    vector<Item> items;
    double A = 10000.0, total_area = 1.0;
    vector<double> rank_area, rank_max, abs_area;
};

static inline void compute_features(const Ctx& c, int i, int iw, int ih,
                                    const Rect& f, const Rect& pos,
                                    double used_b, int nbins,
                                    int rem_count, int frac_big_area_num,
                                    int frac_big_max_num, double rem_area_abs,
                                    double* x) {
    const double W = c.W, H = c.H, A = c.A;
    double ia = (double)iw * ih / A;
    double fw = (double)f.w / W, fh = (double)f.h / H;
    double fa = (double)f.w * f.h / A;
    double lw = (double)(f.w - iw) / W;
    double lh = (double)(f.h - ih) / H;
    double fill_before = used_b / A;
    // wall contact
    double wall = 0.0;
    if (pos.x <= 0) wall += ih;
    if (pos.x + iw >= c.W) wall += ih;
    if (pos.y <= 0) wall += iw;
    if (pos.y + ih >= c.H) wall += iw;
    wall /= (double)(iw + ih);
    double minab = (double)min(c.items[i].w, c.items[i].h);
    double maxab = (double)max(c.items[i].w, c.items[i].h);
    double imax = max((double)iw / W, (double)ih / H);
    double imin = min((double)iw / W, (double)ih / H);

    x[0] = 1.0;
    x[1] = ia;
    x[2] = imax;
    x[3] = imin;
    x[4] = minab / maxab;
    x[5] = fw;
    x[6] = fh;
    x[7] = fa;
    x[8] = lw;
    x[9] = lh;
    x[10] = min(lw, lh);
    x[11] = max(lw, lh);
    x[12] = fa - ia;
    x[13] = (double)pos.y / H;
    x[14] = (double)pos.x / W;
    x[15] = (double)(pos.y + ih) / H;
    x[16] = (double)(pos.x + iw) / W;
    x[17] = fill_before;
    x[18] = fill_before + ia;
    x[19] = (double)iw / f.w;
    x[20] = (double)ih / f.h;
    x[21] = wall;
    x[22] = (double)min(f.w, f.h) / max(f.w, f.h);
    x[23] = fa / (ia > 0 ? ia : 1e-12);
    x[24] = (A - used_b - ia * A) / A;
    x[25] = rem_count > 0 ? (double)frac_big_area_num / rem_count : 0.0;
    x[26] = rem_count > 0 ? (double)frac_big_max_num / rem_count : 0.0;
    x[27] = rem_area_abs / A;
    x[28] = (double)nbins * A / c.total_area - 1.0;
    x[29] = c.rank_area[i];
    x[30] = c.rank_max[i];
    x[31] = (double)(iw + ih) / (W + H);
}

// -----------------------------------------------------------------------------
// MaxRects core
// -----------------------------------------------------------------------------
struct Bin {
    vector<Rect> placed;
    vector<Rect> free;
    long long used = 0;
};

static void prune_free(vector<Rect>& fr) {
    // Remove zero/negative and contained duplicates.
    vector<Rect> out;
    out.reserve(fr.size());
    for (size_t i = 0; i < fr.size(); ++i) {
        Rect a = fr[i];
        if (a.w <= 0 || a.h <= 0) continue;
        bool contained = false;
        for (size_t j = 0; j < fr.size(); ++j) {
            if (i == j) continue;
            const Rect& b = fr[j];
            if (b.w <= 0 || b.h <= 0) continue;
            if (rect_contains(b, a)) {
                // identical: keep only lowest index
                if (b.x == a.x && b.y == a.y && b.w == a.w && b.h == a.h) {
                    if (j < i) { contained = true; break; }
                } else { contained = true; break; }
            }
        }
        if (!contained) out.push_back(a);
    }
    fr.swap(out);
}

static void place_in_bin(Bin& bin, const Rect& p, int W, int H) {
    vector<Rect> nf;
    nf.reserve(bin.free.size() + 4);
    for (const Rect& f : bin.free) {
        if (!rect_intersects(f, p)) { nf.push_back(f); continue; }
        if (p.x > f.x) nf.push_back({f.x, f.y, p.x - f.x, f.h});
        if (p.x + p.w < f.x + f.w) nf.push_back({p.x + p.w, f.y, f.x + f.w - (p.x + p.w), f.h});
        if (p.y > f.y) nf.push_back({f.x, f.y, f.w, p.y - f.y});
        if (p.y + p.h < f.y + f.h) nf.push_back({f.x, p.y + p.h, f.w, f.y + f.h - (p.y + p.h)});
    }
    prune_free(nf);
    bin.free.swap(nf);
    bin.placed.push_back(p);
    bin.used += (long long)p.w * p.h;
    (void)W; (void)H;
}

static inline int contact_score(const Bin& bin, const Rect& p, int W, int H) {
    int contact = 0;
    if (p.x <= 0) contact += p.h;
    if (p.x + p.w >= W) contact += p.h;
    if (p.y <= 0) contact += p.w;
    if (p.y + p.h >= H) contact += p.w;
    for (const Rect& q : bin.placed) {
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

// score for MaxRects variants. alg: 5 BSSF, 6 BLSF, 7 BAF, 8 BL, 9 CP
static inline double mr_score(int alg, const Bin& bin, const Rect& f, int iw, int ih,
                              int x, int y, int W, int H) {
    int lw = f.w - iw, lh = f.h - ih;
    switch (alg) {
        case 5: return (double)min(lw, lh);
        case 6: return (double)max(lw, lh);
        case 7: return (double)f.w * f.h - (double)iw * ih;
        case 8: return (double)(y + ih) * (W + H + 1.0) + x;
        case 9: return -(double)contact_score(bin, {x, y, iw, ih}, W, H);
        default: return 0.0;
    }
}


static bool expr_uses_extra(int len, const int* ops, const int* args) {
    for (int k = 0; k < len; ++k) if (ops[k] == 0 && args[k] >= 32) return true;
    return false;
}

static inline bool item_fits_rect(const Ctx& c, int j, int fw, int fh) {
    if (c.items[j].w <= fw && c.items[j].h <= fh) return true;
    if (c.rot && c.items[j].h <= fw && c.items[j].w <= fh) return true;
    return false;
}

// Extra features 32..39, computed on demand (cheap in item_expr, expensive in place_expr).
static inline void compute_extra(const Ctx& c, int i, int iw, int ih,
                                 const Rect& f, const Rect& pos, const Bin& bin,
                                 const vector<char>& rem, int rem_count, double* x) {
    const int W = c.W, H = c.H;
    const double A = c.A;
    // 32: full contact perimeter / max possible perimeter
    int cs = contact_score(bin, pos, W, H);
    x[32] = (double)cs / (2.0 * (iw + ih));
    // 33: number of touched edges (wall or placed) / 4
    int edges = 0;
    if (pos.x <= 0) edges++;
    if (pos.x + iw >= W) edges++;
    if (pos.y <= 0) edges++;
    if (pos.y + ih >= H) edges++;
    for (const Rect& q : bin.placed) {
        if ((pos.x == q.x + q.w || pos.x + iw == q.x) &&
            min(pos.y + ih, q.y + q.h) > max(pos.y, q.y)) edges++;
        if ((pos.y == q.y + q.h || pos.y + ih == q.y) &&
            min(pos.x + iw, q.x + q.w) > max(pos.x, q.x)) edges++;
    }
    x[33] = (double)min(edges, 4) / 4.0;
    // strips after placing at bottom-left of f
    int rw = f.w - iw, rh = f.h - ih;
    int cr = 0, ct = 0, cu = 0;
    for (int j = 0; j < c.n; ++j) {
        if (j == i || !rem[j]) continue;
        bool fr = (rw > 0) && item_fits_rect(c, j, rw, f.h);
        bool ft = (rh > 0) && item_fits_rect(c, j, f.w, rh);
        cr += fr ? 1 : 0; ct += ft ? 1 : 0; cu += (fr || ft) ? 1 : 0;
    }
    double denom = (double)max(1, rem_count - 1);
    x[34] = cr / denom;
    x[35] = ct / denom;
    x[36] = cu / denom;
    x[37] = (double)max(0, rw) * f.h / A;
    x[38] = (double)f.w * max(0, rh) / A;
    double lw = (double)rw / W, lh = (double)rh / H;
    double mx = max(lw, lh);
    x[39] = mx > 1e-9 ? min(lw, lh) / mx : 0.0;
}

// -----------------------------------------------------------------------------
// Rule evaluator
// -----------------------------------------------------------------------------
static double eval_rule_impl(const Ctx& c, int place_len, const int* place_ops, const int* place_args, const double* place_consts,
                             int item_len, const int* item_ops, const int* item_args, const double* item_consts,
                             int* out_bins, double* out_last_area) {
    const int n = c.n, W = c.W, H = c.H;
    vector<char> rem(n, 1);
    vector<Bin> bins;
    bins.reserve(n);
    bool place_extra = expr_uses_extra(place_len, place_ops, place_args);
    bool item_extra = expr_uses_extra(item_len, item_ops, item_args);
    double x[NF];
    int placed = 0;
    int bins_used = 0;

    while (placed < n) {
        int rem_count = n - placed;
        double rem_area_abs = 0.0;
        int bigA_cnt[128], bigM_cnt[128];
        // n can exceed 128 in canonical tests; allocate dynamically if needed
        vector<int> bigA(n, 0), bigM(n, 0);
        for (int i = 0; i < n; ++i) if (rem[i]) {
            rem_area_abs += (double)c.items[i].w * c.items[i].h;
            int ca = 0, cm = 0;
            long long ai = (long long)c.items[i].w * c.items[i].h;
            int mi = max(c.items[i].w, c.items[i].h);
            for (int j = 0; j < n; ++j) if (rem[j]) {
                long long aj = (long long)c.items[j].w * c.items[j].h;
                int mj = max(c.items[j].w, c.items[j].h);
                if (aj > ai) ca++;
                if (mj > mi) cm++;
            }
            bigA[i] = ca; bigM[i] = cm;
        }
        (void)bigA_cnt; (void)bigM_cnt;

        // Try existing bins first.
        bool found = false;
        double best_item_score = numeric_limits<double>::infinity();
        double best_place_score = numeric_limits<double>::infinity();
        int chosen_i = -1, chosen_b = -1, chosen_fi = -1, chosen_ori = 0;
        int chosen_iw = 0, chosen_ih = 0, chosen_x = 0, chosen_y = 0;

        for (int pass = 0; pass < 2 && !found; ++pass) {
            // pass 0: existing bins; pass 1: open one new bin (only if no existing candidate)
            int b_lo = 0, b_hi = (int)bins.size();
            if (pass == 1) {
                if (!bins.empty()) { /* all existing had no placement for any item */ }
                Bin nb;
                nb.free.push_back({0, 0, W, H});
                bins.push_back(nb);
                b_lo = (int)bins.size() - 1; b_hi = (int)bins.size();
                int new_nbins = (int)bins.size();
                // recompute consecutive arrays for features
                for (int i = 0; i < n; ++i) if (rem[i]) {
                    double bi = -1.0, bp = numeric_limits<double>::infinity();
                    int bbi = -1, bfi = -1, bori = 0, biw = 0, bih = 0, bx = 0, by = 0;
                    int oris[2] = {0, 1};
                    int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
                    for (int oi = 0; oi < nori; ++oi) {
                        int iw = oris[oi] ? c.items[i].h : c.items[i].w;
                        int ih = oris[oi] ? c.items[i].w : c.items[i].h;
                        const Bin& b = bins[b_lo];
                        const Rect& f = b.free[0];
                        if (iw > f.w || ih > f.h) continue;
                        Rect pos = {f.x, f.y, iw, ih};
                        compute_features(c, i, iw, ih, f, pos, b.used, new_nbins, rem_count,
                                         bigA[i], bigM[i], rem_area_abs, x);
                        if (place_extra) compute_extra(c, i, iw, ih, f, pos, b, rem, rem_count, x);
                        double ps = eval_expr(place_len, place_ops, place_args, place_consts, x);
                        if (!isfinite(ps)) ps = 1e18;
                        double tol = 1e-12;
                        if (bi < 0 || ps < bp - tol) {
                            bi = 0.0; bp = ps; bbi = b_lo; bfi = 0; bori = oi; biw = iw; bih = ih; bx = f.x; by = f.y;
                        }
                    }
                    if (bbi >= 0) {
                        Rect f = bins[bbi].free[bfi];
                        Rect pos = {bx, by, biw, bih};
                        compute_features(c, i, biw, bih, f, pos, bins[bbi].used, new_nbins, rem_count,
                                         bigA[i], bigM[i], rem_area_abs, x);
                        if (item_extra) compute_extra(c, i, biw, bih, f, pos, bins[bbi], rem, rem_count, x);
                        double is = eval_expr(item_len, item_ops, item_args, item_consts, x);
                        if (!isfinite(is)) is = 1e18;
                        if (!found || is < best_item_score - 1e-12 ||
                            (fabs(is - best_item_score) <= 1e-12 && bp < best_place_score - 1e-12)) {
                            found = true;
                            best_item_score = is; best_place_score = bp;
                            chosen_i = i; chosen_b = bbi; chosen_fi = bfi; chosen_ori = bori;
                            chosen_iw = biw; chosen_ih = bih; chosen_x = bx; chosen_y = by;
                        }
                    }
                }
                break;
            }
            // pass 0
            for (int i = 0; i < n; ++i) if (rem[i]) {
                double bi = -1.0, bp = numeric_limits<double>::infinity();
                int bbi = -1, bfi = -1, bori = 0, biw = 0, bih = 0, bx = 0, by = 0;
                int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
                for (int b = b_lo; b < b_hi; ++b) {
                    const Bin& bin = bins[b];
                    for (int fi = 0; fi < (int)bin.free.size(); ++fi) {
                        const Rect& f = bin.free[fi];
                        for (int oi = 0; oi < nori; ++oi) {
                            int iw = oi ? c.items[i].h : c.items[i].w;
                            int ih = oi ? c.items[i].w : c.items[i].h;
                            if (iw > f.w || ih > f.h) continue;
                            Rect pos = {f.x, f.y, iw, ih};
                            compute_features(c, i, iw, ih, f, pos, bin.used, (int)bins.size(), rem_count,
                                             bigA[i], bigM[i], rem_area_abs, x);
                            if (place_extra) compute_extra(c, i, iw, ih, f, pos, bin, rem, rem_count, x);
                            double ps = eval_expr(place_len, place_ops, place_args, place_consts, x);
                            if (!isfinite(ps)) ps = 1e18;
                            if (bi < 0 || ps < bp - 1e-12) {
                                bi = 0.0; bp = ps; bbi = b; bfi = fi; bori = oi; biw = iw; bih = ih; bx = f.x; by = f.y;
                            }
                        }
                    }
                }
                if (bbi >= 0) {
                    Rect f = bins[bbi].free[bfi];
                    Rect pos = {bx, by, biw, bih};
                    compute_features(c, i, biw, bih, f, pos, bins[bbi].used, (int)bins.size(), rem_count,
                                     bigA[i], bigM[i], rem_area_abs, x);
                    if (item_extra) compute_extra(c, i, biw, bih, f, pos, bins[bbi], rem, rem_count, x);
                    double is = eval_expr(item_len, item_ops, item_args, item_consts, x);
                    if (!isfinite(is)) is = 1e18;
                    if (!found || is < best_item_score - 1e-12 ||
                        (fabs(is - best_item_score) <= 1e-12 && bp < best_place_score - 1e-12)) {
                        found = true;
                        best_item_score = is; best_place_score = bp;
                        chosen_i = i; chosen_b = bbi; chosen_fi = bfi; chosen_ori = bori;
                        chosen_iw = biw; chosen_ih = bih; chosen_x = bx; chosen_y = by;
                    }
                }
            }
        }
        if (!found) return 1e9; // should not happen
        Rect p = {chosen_x, chosen_y, chosen_iw, chosen_ih};
        place_in_bin(bins[chosen_b], p, W, H);
        rem[chosen_i] = 0;
        placed++;
        bins_used = (int)bins.size();
    }
    if (out_bins) *out_bins = bins_used;
    if (out_last_area) {
        double last = 0.0;
        if (!bins.empty()) last = (double)bins.back().used / c.A;
        *out_last_area = last;
    }
    return bins_used + 0.01 * (out_last_area ? 0.0 : 0.0); // caller reads outputs
}

// Evaluate rule, returning fitness = bins + 0.01 * last_bin_area_frac (continuous tie-breaker)
extern "C" double eval_rule(int n, const int* w, const int* h, int W, int H, int rot,
                            int place_len, const int* place_ops, const int* place_args, const double* place_consts,
                            int item_len, const int* item_ops, const int* item_args, const double* item_consts,
                            int* out_bins, double* out_last_area) {
    Ctx c; c.n = n; c.W = W; c.H = H; c.rot = rot;
    c.items.resize(n);
    c.A = (double)W * H;
    c.total_area = 0.0;
    for (int i = 0; i < n; ++i) {
        c.items[i] = {w[i], h[i]};
        c.total_area += (double)w[i] * h[i];
    }
    c.abs_area.resize(n);
    c.rank_area.resize(n); c.rank_max.resize(n);
    vector<long long> ar(n);
    vector<int> mx(n);
    for (int i = 0; i < n; ++i) { ar[i] = (long long)w[i] * h[i]; mx[i] = max(w[i], h[i]); }
    for (int i = 0; i < n; ++i) {
        int ca = 0, cm = 0;
        for (int j = 0; j < n; ++j) {
            if (ar[j] >= ar[i]) ca++;
            if (mx[j] >= mx[i]) cm++;
        }
        c.rank_area[i] = (double)ca / n;
        c.rank_max[i] = (double)cm / n;
    }
    int ob = n; double ola = 0.0;
    eval_rule_impl(c, place_len, place_ops, place_args, place_consts,
                   item_len, item_ops, item_args, item_consts, &ob, &ola);
    if (out_bins) *out_bins = ob;
    if (out_last_area) *out_last_area = ola;
    return ob + 0.01 * ola;
}

// Version that returns a sparse placement layout for independent Python validation.
// out_layout must have capacity 4*n: [x,y,w,h] per item (original item index order).
extern "C" int eval_rule_layout(int n, const int* w, const int* h, int W, int H, int rot,
                                int place_len, const int* place_ops, const int* place_args, const double* place_consts,
                                int item_len, const int* item_ops, const int* item_args, const double* item_consts,
                                int* out_bins, double* out_last_area, int* out_layout, int* out_bin_of) {
    // Re-run rule logic with layout capture (kept separate for clarity; same decisions).
    Ctx c; c.n = n; c.W = W; c.H = H; c.rot = rot;
    c.items.resize(n);
    c.A = (double)W * H; c.total_area = 0.0;
    for (int i = 0; i < n; ++i) { c.items[i] = {w[i], h[i]}; c.total_area += (double)w[i] * h[i]; }
    c.abs_area.resize(n); c.rank_area.resize(n); c.rank_max.resize(n);
    vector<long long> ar(n); vector<int> mx(n);
    for (int i = 0; i < n; ++i) { ar[i] = (long long)w[i] * h[i]; mx[i] = max(w[i], h[i]); }
    for (int i = 0; i < n; ++i) {
        int ca = 0, cm = 0;
        for (int j = 0; j < n; ++j) { if (ar[j] >= ar[i]) ca++; if (mx[j] >= mx[i]) cm++; }
        c.rank_area[i] = (double)ca / n; c.rank_max[i] = (double)cm / n;
    }
    vector<char> rem(n, 1);
    vector<Bin> bins; vector<int> item_bin(n, -1), item_x(n, 0), item_y(n, 0), item_ow(n, 0), item_oh(n, 0);
    bool place_extra = expr_uses_extra(place_len, place_ops, place_args);
    bool item_extra = expr_uses_extra(item_len, item_ops, item_args);
    double x[NF]; int placed = 0;
    while (placed < n) {
        int rem_count = n - placed; double rem_area_abs = 0.0;
        vector<int> bigA(n, 0), bigM(n, 0);
        for (int i = 0; i < n; ++i) if (rem[i]) {
            rem_area_abs += (double)c.items[i].w * c.items[i].h;
            int ca = 0, cm = 0; long long ai = (long long)c.items[i].w * c.items[i].h; int mi = max(c.items[i].w, c.items[i].h);
            for (int j = 0; j < n; ++j) if (rem[j]) {
                long long aj = (long long)c.items[j].w * c.items[j].h; int mj = max(c.items[j].w, c.items[j].h);
                if (aj > ai) ca++; if (mj > mi) cm++;
            }
            bigA[i] = ca; bigM[i] = cm;
        }
        bool found = false; double best_item_score = numeric_limits<double>::infinity(), best_place_score = numeric_limits<double>::infinity();
        int chosen_i = -1, chosen_b = -1, chosen_fi = -1, chosen_ori = 0, chosen_iw = 0, chosen_ih = 0, chosen_x = 0, chosen_y = 0;
        for (int pass = 0; pass < 2 && !found; ++pass) {
            int b_lo = 0, b_hi = (int)bins.size();
            if (pass == 1) {
                Bin nb; nb.free.push_back({0, 0, W, H}); bins.push_back(nb);
                b_lo = (int)bins.size() - 1; b_hi = (int)bins.size();
            }
            int new_nbins = (int)bins.size();
            for (int i = 0; i < n; ++i) if (rem[i]) {
                double bp = numeric_limits<double>::infinity();
                int bbi = -1, bfi = -1, bori = 0, biw = 0, bih = 0, bx = 0, by = 0;
                int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
                for (int b = b_lo; b < b_hi; ++b) {
                    const Bin& bin = bins[b];
                    for (int fi = 0; fi < (int)bin.free.size(); ++fi) {
                        const Rect& f = bin.free[fi];
                        for (int oi = 0; oi < nori; ++oi) {
                            int iw = oi ? c.items[i].h : c.items[i].w; int ih = oi ? c.items[i].w : c.items[i].h;
                            if (iw > f.w || ih > f.h) continue;
                            Rect pos = {f.x, f.y, iw, ih};
                            compute_features(c, i, iw, ih, f, pos, bin.used, new_nbins, rem_count, bigA[i], bigM[i], rem_area_abs, x);
                            if (place_extra) compute_extra(c, i, iw, ih, f, pos, bin, rem, rem_count, x);
                            double ps = eval_expr(place_len, place_ops, place_args, place_consts, x);
                            if (!isfinite(ps)) ps = 1e18;
                            if (bbi < 0 || ps < bp - 1e-12) {
                                bp = ps; bbi = b; bfi = fi; bori = oi; biw = iw; bih = ih; bx = f.x; by = f.y;
                            }
                        }
                    }
                }
                if (bbi >= 0) {
                    Rect f = bins[bbi].free[bfi]; Rect pos = {bx, by, biw, bih};
                    compute_features(c, i, biw, bih, f, pos, bins[bbi].used, new_nbins, rem_count, bigA[i], bigM[i], rem_area_abs, x);
                    if (item_extra) compute_extra(c, i, biw, bih, f, pos, bins[bbi], rem, rem_count, x);
                    double is = eval_expr(item_len, item_ops, item_args, item_consts, x);
                    if (!isfinite(is)) is = 1e18;
                    if (!found || is < best_item_score - 1e-12 || (fabs(is - best_item_score) <= 1e-12 && bp < best_place_score - 1e-12)) {
                        found = true; best_item_score = is; best_place_score = bp;
                        chosen_i = i; chosen_b = bbi; chosen_fi = bfi; chosen_ori = bori;
                        chosen_iw = biw; chosen_ih = bih; chosen_x = bx; chosen_y = by;
                    }
                }
            }
        }
        if (!found) return -1;
        Rect p = {chosen_x, chosen_y, chosen_iw, chosen_ih};
        item_bin[chosen_i] = chosen_b; item_x[chosen_i] = p.x; item_y[chosen_i] = p.y; item_ow[chosen_i] = p.w; item_oh[chosen_i] = p.h;
        place_in_bin(bins[chosen_b], p, W, H);
        rem[chosen_i] = 0; placed++;
    }
    if (out_bins) *out_bins = (int)bins.size();
    if (out_last_area) *out_last_area = bins.empty() ? 0.0 : (double)bins.back().used / c.A;
    if (out_layout) for (int i = 0; i < n; ++i) {
        out_layout[4*i] = item_x[i]; out_layout[4*i+1] = item_y[i]; out_layout[4*i+2] = item_ow[i]; out_layout[4*i+3] = item_oh[i];
        if (out_bin_of) out_bin_of[i] = item_bin[i];
    }
    return (int)bins.size();
}

// -----------------------------------------------------------------------------
// Classical baselines
// -----------------------------------------------------------------------------
static double run_maxrects(const Ctx& c, int alg, const vector<int>& order,
                           int* out_bins, double* out_last_area, int* layout, int* bin_of) {
    const int n = c.n, W = c.W, H = c.H;
    vector<Bin> bins; vector<int> ib(n, -1), ix(n, 0), iy(n, 0), iwv(n, 0), ihv(n, 0);
    for (int idx = 0; idx < n; ++idx) {
        int i = order[idx];
        int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
        double best = numeric_limits<double>::infinity();
        int bb = -1, bfi = -1, bo = 0, biw = 0, bih = 0, bx = 0, by = 0;
        for (int b = 0; b < (int)bins.size(); ++b) {
            const Bin& bin = bins[b];
            for (int fi = 0; fi < (int)bin.free.size(); ++fi) {
                const Rect& f = bin.free[fi];
                for (int oi = 0; oi < nori; ++oi) {
                    int iw = oi ? c.items[i].h : c.items[i].w; int ih = oi ? c.items[i].w : c.items[i].h;
                    if (iw > f.w || ih > f.h) continue;
                    double sc = mr_score(alg, bin, f, iw, ih, f.x, f.y, W, H);
                    if (bb < 0 || sc < best - 1e-12) { best = sc; bb = b; bfi = fi; bo = oi; biw = iw; bih = ih; bx = f.x; by = f.y; }
                }
            }
        }
        if (bb < 0) {
            Bin nb; nb.free.push_back({0, 0, W, H}); bins.push_back(nb); bb = (int)bins.size() - 1;
            for (int oi = 0; oi < nori; ++oi) {
                int iw = oi ? c.items[i].h : c.items[i].w; int ih = oi ? c.items[i].w : c.items[i].h;
                if (iw > W || ih > H) continue;
                double sc = mr_score(alg, bins[bb], bins[bb].free[0], iw, ih, 0, 0, W, H);
                if (bfi < 0 || sc < best - 1e-12) { best = sc; bfi = 0; bo = oi; biw = iw; bih = ih; bx = 0; by = 0; }
            }
            if (bfi < 0) return -1; // infeasible item
        }
        Rect p = {bx, by, biw, bih};
        place_in_bin(bins[bb], p, W, H);
        ib[i] = bb; ix[i] = bx; iy[i] = by; iwv[i] = biw; ihv[i] = bih;
    }
    if (out_bins) *out_bins = (int)bins.size();
    if (out_last_area) *out_last_area = bins.empty() ? 0.0 : (double)bins.back().used / c.A;
    if (layout) for (int i = 0; i < n; ++i) { layout[4*i]=ix[i]; layout[4*i+1]=iy[i]; layout[4*i+2]=iwv[i]; layout[4*i+3]=ihv[i]; if (bin_of) bin_of[i]=ib[i]; }
    return (int)bins.size();
}

// Shelf heuristics: kind 1 NFDH, 2 FFDH, 3 BFDH (v2b: rotation-aware when c.rot=1; rotates only as fallback in shelf)
static int run_shelf(const Ctx& c, int kind, const vector<int>& order, double* out_last_area, int* layout, int* bin_of) {
    const int n = c.n, W = c.W, H = c.H;
    struct Shelf { int y, h, used_w; };
    struct SBin { int top; vector<Shelf> shelves; long long used; };
    vector<SBin> bins;
    vector<int> ib(n, -1), ix(n, 0), iy(n, 0), iwv(n, 0), ihv(n, 0);
    for (int idx = 0; idx < n; ++idx) {
        int i = order[idx];
        int iw = c.items[i].w, ih = c.items[i].h;
        int nori = (c.rot && iw != ih) ? 2 : 1;
        bool placed = false;
        if (kind == 2) {
            // First-Fit Decreasing Height
            for (int bi = 0; bi < (int)bins.size() && !placed; ++bi) {
                for (int si = 0; si < (int)bins[bi].shelves.size() && !placed; ++si) {
                    Shelf& s = bins[bi].shelves[si];
                    for (int oi = 0; oi < nori; ++oi) {
                        int pw = oi ? ih : iw, ph = oi ? iw : ih;
                        if (ph <= s.h && s.used_w + pw <= W) {
                            int px = s.used_w; s.used_w += pw; bins[bi].used += (long long)pw * ph;
                            ib[i] = bi; ix[i] = px; iy[i] = s.y; iwv[i] = pw; ihv[i] = ph; placed = true; break;
                        }
                    }
                }
            }
        } else if (kind == 3) {
            // Best-Fit Decreasing Height: shelf minimizing residual height, then residual width
            int bb = -1, bs = -1, bw = 0, bh = 0; double bkey = numeric_limits<double>::infinity();
            for (int bi = 0; bi < (int)bins.size(); ++bi) {
                for (int si = 0; si < (int)bins[bi].shelves.size(); ++si) {
                    Shelf& s = bins[bi].shelves[si];
                    for (int oi = 0; oi < nori; ++oi) {
                        int pw = oi ? ih : iw, ph = oi ? iw : ih;
                        if (ph <= s.h && s.used_w + pw <= W) {
                            double key = (double)(s.h - ph) * 100000.0 + (double)(W - s.used_w - pw);
                            if (bb < 0 || key < bkey - 1e-12) { bkey = key; bb = bi; bs = si; bw = pw; bh = ph; }
                        }
                    }
                }
            }
            if (bb >= 0) {
                Shelf& s = bins[bb].shelves[bs];
                int px = s.used_w; s.used_w += bw; bins[bb].used += (long long)bw * bh;
                ib[i] = bb; ix[i] = px; iy[i] = s.y; iwv[i] = bw; ihv[i] = bh; placed = true;
            }
        } else {
            // Next-Fit Decreasing Height
            if (!bins.empty()) {
                Shelf& s = bins.back().shelves.back();
                for (int oi = 0; oi < nori && !placed; ++oi) {
                    int pw = oi ? ih : iw, ph = oi ? iw : ih;
                    if (ph <= s.h && s.used_w + pw <= W) {
                        int px = s.used_w; s.used_w += pw; bins.back().used += (long long)pw * ph;
                        ib[i] = (int)bins.size()-1; ix[i] = px; iy[i] = s.y; iwv[i] = pw; ihv[i] = ph; placed = true;
                    }
                }
            }
        }
        if (placed) continue;
        // Open a new shelf: prefer original orientation, rotate only if it does not fit unrotated
        int ow = 0, oh = 0;
        if (iw <= W && ih <= H) { ow = iw; oh = ih; }
        else if (nori == 2 && ih <= W && iw <= H) { ow = ih; oh = iw; }
        else return -1;
        int tb = -1;
        if (kind == 2) {
            for (int bi = 0; bi < (int)bins.size(); ++bi) if (bins[bi].top + oh <= H) { tb = bi; break; }
        } else if (kind == 3) {
            double best_rem = numeric_limits<double>::infinity();
            for (int bi = 0; bi < (int)bins.size(); ++bi) if (bins[bi].top + oh <= H) {
                double rem = (double)(H - (bins[bi].top + oh));
                if (tb < 0 || rem < best_rem) { best_rem = rem; tb = bi; }
            }
        } else {
            if (!bins.empty() && bins.back().top + oh <= H) tb = (int)bins.size() - 1;
        }
        if (tb < 0) { SBin nb; nb.top = 0; nb.used = 0; bins.push_back(nb); tb = (int)bins.size() - 1; }
        Shelf s; s.y = bins[tb].top; s.h = oh; s.used_w = ow;
        bins[tb].shelves.push_back(s); bins[tb].top += oh; bins[tb].used += (long long)ow * oh;
        ib[i] = tb; ix[i] = 0; iy[i] = s.y; iwv[i] = ow; ihv[i] = oh;
    }
    if (out_last_area) *out_last_area = bins.empty() ? 0.0 : (double)bins.back().used / c.A;
    if (layout) for (int i = 0; i < n; ++i) { layout[4*i]=ix[i]; layout[4*i+1]=iy[i]; layout[4*i+2]=iwv[i]; layout[4*i+3]=ihv[i]; if (bin_of) bin_of[i]=ib[i]; }
    return (int)bins.size();
}

// Fix: guillotine layout needs oriented dims; redo cleanly with local iwv/ihv.
static int run_guillotine2(const Ctx& c, int variant, const vector<int>& order, double* out_last_area, int* layout, int* bin_of) {
    const int n = c.n, W = c.W, H = c.H;
    struct GBin { vector<Rect> free; long long used = 0; };
    vector<GBin> bins; vector<int> ib(n, -1), ix(n, 0), iy(n, 0), iwv(n, 0), ihv(n, 0);
    for (int idx = 0; idx < n; ++idx) {
        int i = order[idx];
        int nori = (c.rot && c.items[i].w != c.items[i].h) ? 2 : 1;
        double best = numeric_limits<double>::infinity(); int bb=-1,bfi=-1,bo=0,biw=0,bih=0;
        for (int b=0;b<(int)bins.size();++b) for (int fi=0;fi<(int)bins[b].free.size();++fi) {
            const Rect& f=bins[b].free[fi];
            for (int oi=0;oi<nori;++oi) {
                int iw=oi?c.items[i].h:c.items[i].w, ih=oi?c.items[i].w:c.items[i].h;
                if (iw>f.w||ih>f.h) continue;
                int lw=f.w-iw, lh=f.h-ih;
                double sc=(variant==0)?(double)min(lw,lh):((double)f.w*f.h-(double)iw*ih);
                if (bb<0||sc<best-1e-12){best=sc;bb=b;bfi=fi;bo=oi;biw=iw;bih=ih;}
            }
        }
        if (bb<0) {
            GBin nb; nb.free.push_back({0,0,W,H}); bins.push_back(nb); bb=(int)bins.size()-1;
            for (int oi=0;oi<nori;++oi){int iw=oi?c.items[i].h:c.items[i].w, ih=oi?c.items[i].w:c.items[i].h; if(iw>W||ih>H)continue; int lw=W-iw,lh=H-ih; double sc=(variant==0)?(double)min(lw,lh):((double)W*H-(double)iw*ih); if(bfi<0||sc<best-1e-12){best=sc;bfi=0;bo=oi;biw=iw;bih=ih;}}
            if(bfi<0) return -1;
        }
        Rect f=bins[bb].free[bfi]; int lw=f.w-biw, lh=f.h-bih;
        vector<Rect> rest; for(int k=0;k<(int)bins[bb].free.size();++k) if(k!=bfi) rest.push_back(bins[bb].free[k]);
        bool useA = (variant==0) ? (lw<=lh) : (lw>lh);
        if(useA){ if(lw>0) rest.push_back({f.x+biw,f.y,lw,f.h}); if(lh>0) rest.push_back({f.x,f.y+bih,biw,lh}); }
        else { if(lh>0) rest.push_back({f.x,f.y+bih,f.w,lh}); if(lw>0) rest.push_back({f.x+biw,f.y,lw,bih}); }
        prune_free(rest); bins[bb].free.swap(rest); bins[bb].used += (long long)biw*bih;
        ib[i]=bb; ix[i]=f.x; iy[i]=f.y; iwv[i]=biw; ihv[i]=bih;
    }
    if(out_last_area)*out_last_area=bins.empty()?0.0:(double)bins.back().used/c.A;
    if(layout) for(int i=0;i<n;++i){layout[4*i]=ix[i];layout[4*i+1]=iy[i];layout[4*i+2]=iwv[i];layout[4*i+3]=ihv[i];if(bin_of)bin_of[i]=ib[i];}
    return (int)bins.size();
}

static vector<int> make_order(const Ctx& c, int sort_id) {
    int n = c.n; vector<int> ord(n); for (int i=0;i<n;++i) ord[i]=i;
    auto key = [&](int i)->double {
        const Item& it=c.items[i];
        switch(sort_id){
            case 0: return (double)it.w*it.h; // area desc
            case 1: return (double)max(it.w,it.h); // max side desc
            case 2: return (double)it.h; // height desc
            case 3: return (double)it.w; // width desc
            case 4: return (double)it.w+it.h; // perimeter desc
            case 5: return (double)min(it.w,it.h); // min side desc
            default: return (double)it.w*it.h;
        }
    };
    stable_sort(ord.begin(), ord.end(), [&](int a,int b){ double ka=key(a),kb=key(b); if (ka!=kb) return ka>kb; return a<b; });
    return ord;
}

// alg ids:
// 1 NFDH, 2 FFDH, 3 BFDH, 4 Guillotine-SLAS(BSSF), 5 Guillotine-LLAS(BAF),
// 5..9 MaxRects? Keep distinct numbering:
// 10 MaxRects-BSSF, 11 MaxRects-BLSF, 12 MaxRects-BAF, 13 MaxRects-BL, 14 MaxRects-CP
static int compute_baseline(const Ctx& c, int alg, int sort_id, const vector<int>* custom_order,
                            int* out_bins, double* out_last_area, int* layout, int* bin_of) {
    vector<int> ord = custom_order ? *custom_order : make_order(c, sort_id);
    if (custom_order) { ord = *custom_order; }
    // if rotation allowed, sort order based on original dims is fine but we sort inside for default
    int nb=0; double la=0;
    if (alg == 1 || alg == 2 || alg == 3) {
        if (custom_order) {
            // shelf custom order still needs height sorted; use as given
        }
        nb = run_shelf(c, alg, ord, &la, layout, bin_of);
    } else if (alg == 4) nb = run_guillotine2(c, 0, ord, &la, layout, bin_of);
    else if (alg == 5) nb = run_guillotine2(c, 1, ord, &la, layout, bin_of);
    else {
        int mr = alg - 10; // 0..4 -> score alg 5..9
        // For custom order MR, alg should be 10..14
        nb = (int)run_maxrects(c, 5 + mr, ord, &nb, &la, layout, bin_of);
    }
    if (out_bins) *out_bins = nb;
    if (out_last_area) *out_last_area = la;
    return nb;
}

extern "C" double eval_baseline(int n, const int* w, const int* h, int W, int H, int rot,
                                int alg, int sort_id, int* out_bins, double* out_last_area) {
    Ctx c; c.n=n; c.W=W; c.H=H; c.rot=rot; c.items.resize(n); c.A=(double)W*H; c.total_area=0;
    for(int i=0;i<n;++i){c.items[i]={w[i],h[i]}; c.total_area+=(double)w[i]*h[i];}
    c.rank_area.assign(n,0); c.rank_max.assign(n,0); c.abs_area.resize(n);
    int ob=n; double ola=0;
    compute_baseline(c, alg, sort_id, nullptr, &ob, &ola, nullptr, nullptr);
    if(out_bins)*out_bins=ob; if(out_last_area)*out_last_area=ola;
    return ob + 0.01*ola;
}

extern "C" int eval_baseline_layout(int n, const int* w, const int* h, int W, int H, int rot,
                                    int alg, int sort_id, const int* order,
                                    int* out_bins, double* out_last_area, int* out_layout, int* out_bin_of) {
    Ctx c; c.n=n; c.W=W; c.H=H; c.rot=rot; c.items.resize(n); c.A=(double)W*H; c.total_area=0;
    for(int i=0;i<n;++i){c.items[i]={w[i],h[i]}; c.total_area+=(double)w[i]*h[i];}
    c.rank_area.assign(n,0); c.rank_max.assign(n,0); c.abs_area.resize(n);
    vector<int> custom;
    if (order) { custom.assign(order, order+n); }
    int ob=n; double ola=0;
    compute_baseline(c, alg, sort_id, order ? &custom : nullptr, &ob, &ola, out_layout, out_bin_of);
    if(out_bins)*out_bins=ob; if(out_last_area)*out_last_area=ola;
    return ob;
}

extern "C" int engine_version() { return 1; }
extern "C" int engine_nf() { return NF; }
