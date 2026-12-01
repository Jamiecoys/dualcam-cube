/* Fast C99 beam step for dualcam.decode.beam.
 * Exact match for the NumPy implementation: k-way merge of (L, n_slices) streams
 * in descending base-score order, Zobrist deduplication, bound() pruning, and
 * min-heap tracking of the beam floor.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t n_cells;
    const double *logs;      /* n_cells * 6 */
    const uint8_t *stickers; /* 4 * n_cells */
    const double *turns;     /* 4 */
    double garbage;
} FaceSpec;

typedef struct {
    uint8_t state[54];
    uint64_t hash;
    double total;
    double emitted;
    int32_t parent;
    int32_t length;
    int32_t seq;
    uint32_t order;
} ScoredCand;

typedef struct {
    int32_t L;
    int32_t s_idx;       /* index into group's seq list */
    int32_t p;           /* current parent index 0..tries-1 */
    int32_t tries;
    int32_t n_group_seqs;
    const int32_t *group_seqs;
    const uint8_t *gathers; /* S * 54 */
    double penalty;         /* move_cost * L + slice_cost * n_slices */
    double base;            /* scores[p] - penalty */
} Stream;

static inline double logaddexp_d(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double m = a > b ? a : b;
    double d = a < b ? a - b : b - a;
    return m + log1p(exp(d));
}

static double score_state(const uint8_t *state, int32_t n_faces, const FaceSpec *faces, double keep) {
    double total = 0.0;
    for (int32_t f = 0; f < n_faces; f++) {
        const FaceSpec *fc = &faces[f];
        const int32_t nc = fc->n_cells;
        double best_rot = -INFINITY;
        for (int r = 0; r < 4; r++) {
            double s = fc->turns[r];
            const uint8_t *st = fc->stickers + r * nc;
            for (int32_t c = 0; c < nc; c++) {
                s += fc->logs[c * 6 + state[st[c]]];
            }
            if (s > best_rot) best_rot = s;
        }
        total += logaddexp_d(best_rot + keep, fc->garbage);
    }
    return total;
}

typedef struct {
    uint64_t *keys;
    uint8_t *used;
    size_t cap;
    size_t count;
} HashSet;

static int hashset_init(HashSet *hs, size_t cap) {
    hs->keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    hs->used = (uint8_t *)calloc(cap, 1);
    if (!hs->keys || !hs->used) {
        free(hs->keys);
        free(hs->used);
        return -1;
    }
    hs->cap = cap;
    hs->count = 0;
    return 0;
}

static void hashset_free(HashSet *hs) {
    free(hs->keys);
    free(hs->used);
}

static int hashset_insert(HashSet *hs, uint64_t h) {
    if (hs->count * 2 >= hs->cap) {
        size_t new_cap = hs->cap * 2;
        uint64_t *nk = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
        uint8_t *nu = (uint8_t *)calloc(new_cap, 1);
        if (!nk || !nu) {
            free(nk);
            free(nu);
            return -1;
        }
        size_t mask = new_cap - 1;
        for (size_t i = 0; i < hs->cap; i++) {
            if (hs->used[i]) {
                uint64_t k = hs->keys[i];
                size_t pos = (size_t)(k ^ (k >> 33)) & mask;
                while (nu[pos]) pos = (pos + 1) & mask;
                nu[pos] = 1;
                nk[pos] = k;
            }
        }
        free(hs->keys);
        free(hs->used);
        hs->keys = nk;
        hs->used = nu;
        hs->cap = new_cap;
    }
    size_t mask = hs->cap - 1;
    size_t pos = (size_t)(h ^ (h >> 33)) & mask;
    while (hs->used[pos]) {
        if (hs->keys[pos] == h) return 0; /* already present */
        pos = (pos + 1) & mask;
    }
    hs->used[pos] = 1;
    hs->keys[pos] = h;
    hs->count++;
    return 1;
}

static inline void minheap_push(double *heap, int32_t *len, int32_t cap, double val) {
    if (*len < cap) {
        int32_t i = (*len)++;
        heap[i] = val;
        while (i > 0) {
            int32_t p = (i - 1) >> 1;
            if (heap[p] <= heap[i]) break;
            double tmp = heap[p];
            heap[p] = heap[i];
            heap[i] = tmp;
            i = p;
        }
    } else if (val > heap[0]) {
        heap[0] = val;
        int32_t i = 0, n = *len;
        while (1) {
            int32_t l = (i << 1) + 1;
            int32_t r = l + 1;
            int32_t s = i;
            if (l < n && heap[l] < heap[s]) s = l;
            if (r < n && heap[r] < heap[s]) s = r;
            if (s == i) break;
            double tmp = heap[i];
            heap[i] = heap[s];
            heap[s] = tmp;
            i = s;
        }
    }
}

static int stream_cmp_better(const Stream *a, const Stream *b) {
    if (a->base != b->base) return a->base > b->base;
    if (a->L != b->L) return a->L < b->L;
    if (a->p != b->p) return a->p < b->p;
    return a->s_idx < b->s_idx;
}

static int cmp_scored_desc(const void *pa, const void *pb) {
    const ScoredCand *a = (const ScoredCand *)pa;
    const ScoredCand *b = (const ScoredCand *)pb;
    if (a->total != b->total) return a->total > b->total ? -1 : 1;
    return a->order < b->order ? -1 : (a->order > b->order ? 1 : 0);
}

/* Returns number of output states (<= beam), or -1 on OOM. */
int32_t beam_step(
    const uint8_t *states,
    const double *scores,
    int32_t n_states,
    int32_t beam,
    int32_t top,
    const int32_t *tries,         /* top + 1 */
    const int32_t *n_seqs,        /* top + 1 */
    const uint8_t *const *gathers,/* top + 1 pointers to S*54 */
    const int32_t *const *slices, /* top + 1 pointers to S */
    double move_cost,
    double slice_cost,
    const uint64_t *zobrist,      /* 54 * 6 */
    int32_t n_faces,
    const FaceSpec *faces,
    double keep,
    double weight,
    double bound_val,
    /* outputs (preallocated for `beam` items) */
    uint8_t *out_states,
    uint64_t *out_hashes,
    double *out_scores,
    double *out_emitted,
    int32_t *out_parent,
    int32_t *out_length,
    int32_t *out_seq
) {
    /* Build streams grouped by (L, n_slices) */
    Stream streams[32];
    int32_t n_streams = 0;
    int32_t *seq_bufs[32];
    int32_t n_bufs = 0;

    for (int32_t L = 0; L <= top; L++) {
        int32_t t = tries[L];
        int32_t S = n_seqs[L];
        if (t <= 0 || S <= 0) continue;
        const int32_t *sl = slices[L];
        int32_t max_sl = 0;
        for (int32_t i = 0; i < S; i++) {
            if (sl[i] > max_sl) max_sl = sl[i];
        }
        if (slice_cost == 0.0 || max_sl == 0) {
            int32_t *buf = (int32_t *)malloc((size_t)S * sizeof(int32_t));
            if (!buf) goto oom;
            for (int32_t i = 0; i < S; i++) buf[i] = i;
            seq_bufs[n_bufs++] = buf;
            Stream *st = &streams[n_streams++];
            st->L = L;
            st->s_idx = 0;
            st->p = 0;
            st->tries = t;
            st->n_group_seqs = S;
            st->group_seqs = buf;
            st->gathers = gathers[L];
            st->penalty = move_cost * L;
            st->base = scores[0] - st->penalty;
        } else {
            for (int32_t sv = 0; sv <= max_sl; sv++) {
                int32_t cnt = 0;
                for (int32_t i = 0; i < S; i++) {
                    if (sl[i] == sv) cnt++;
                }
                if (cnt == 0) continue;
                int32_t *buf = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
                if (!buf) goto oom;
                int32_t j = 0;
                for (int32_t i = 0; i < S; i++) {
                    if (sl[i] == sv) buf[j++] = i;
                }
                seq_bufs[n_bufs++] = buf;
                Stream *st = &streams[n_streams++];
                st->L = L;
                st->s_idx = sv;
                st->p = 0;
                st->tries = t;
                st->n_group_seqs = cnt;
                st->group_seqs = buf;
                st->gathers = gathers[L];
                st->penalty = move_cost * L + slice_cost * sv;
                st->base = scores[0] - st->penalty;
            }
        }
    }

    HashSet hs;
    size_t init_cap = 1 << 14;
    while (init_cap < (size_t)beam * 8) init_cap <<= 1;
    if (hashset_init(&hs, init_cap) != 0) goto oom;

    double *heap = (double *)malloc((size_t)beam * sizeof(double));
    int32_t heap_len = 0;

    size_t kept_cap = (size_t)beam * 4;
    size_t kept_len = 0;
    ScoredCand *kept = (ScoredCand *)malloc(kept_cap * sizeof(ScoredCand));
    if (!heap || !kept) {
        free(heap);
        free(kept);
        hashset_free(&hs);
        goto oom;
    }

    uint32_t order_counter = 0;
    while (n_streams > 0) {
        /* Find best stream (small array <= ~15 elements: linear scan is fastest) */
        int32_t best_s = 0;
        for (int32_t i = 1; i < n_streams; i++) {
            if (stream_cmp_better(&streams[i], &streams[best_s])) best_s = i;
        }
        Stream *st = &streams[best_s];
        double base = st->base;
        if (heap_len >= beam && base + bound_val + 1e-6 <= heap[0]) {
            break; /* All remaining streams have base <= this, so none can enter the beam */
        }

        const uint8_t *p_state = states + (size_t)st->p * 54;
        for (int32_t j = 0; j < st->n_group_seqs; j++) {
            int32_t seq_id = st->group_seqs[j];
            const uint8_t *g = st->gathers + (size_t)seq_id * 54;
            uint8_t cand[54];
            uint64_t h = 0;
            for (int i = 0; i < 54; i++) {
                uint8_t c = p_state[g[i]];
                cand[i] = c;
                h += zobrist[i * 6 + c];
            }
            int ins = hashset_insert(&hs, h);
            if (ins < 0) {
                free(heap);
                free(kept);
                hashset_free(&hs);
                goto oom;
            }
            if (ins == 0) continue;

            double em = weight * score_state(cand, n_faces, faces, keep);
            double tot = base + em;
            uint32_t ord = order_counter++;
            if (!isfinite(tot)) continue;
            if (heap_len < beam || tot > heap[0]) {
                minheap_push(heap, &heap_len, beam, tot);
                if (kept_len == kept_cap) {
                    kept_cap *= 2;
                    ScoredCand *nk = (ScoredCand *)realloc(kept, kept_cap * sizeof(ScoredCand));
                    if (!nk) {
                        free(heap);
                        free(kept);
                        hashset_free(&hs);
                        goto oom;
                    }
                    kept = nk;
                }
                ScoredCand *dst = &kept[kept_len++];
                memcpy(dst->state, cand, 54);
                dst->hash = h;
                dst->total = tot;
                dst->emitted = em;
                dst->parent = st->p;
                dst->length = st->L;
                dst->seq = seq_id;
                dst->order = ord;
            }
        }

        st->p++;
        if (st->p < st->tries) {
            st->base = scores[st->p] - st->penalty;
        } else {
            streams[best_s] = streams[--n_streams];
        }
    }

    qsort(kept, kept_len, sizeof(ScoredCand), cmp_scored_desc);
    int32_t out_n = (int32_t)kept_len < beam ? (int32_t)kept_len : beam;
    for (int32_t i = 0; i < out_n; i++) {
        memcpy(out_states + (size_t)i * 54, kept[i].state, 54);
        out_hashes[i] = kept[i].hash;
        out_scores[i] = kept[i].total;
        out_emitted[i] = kept[i].emitted;
        out_parent[i] = kept[i].parent;
        out_length[i] = kept[i].length;
        out_seq[i] = kept[i].seq;
    }

    free(heap);
    free(kept);
    hashset_free(&hs);
    for (int32_t i = 0; i < n_bufs; i++) free(seq_bufs[i]);
    return out_n;

oom:
    for (int32_t i = 0; i < n_bufs; i++) free(seq_bufs[i]);
    return -1;
}
