// banded subsequence DTW for the signal-consensus proof of concept.
// a: backbone window (n points), b: other read segment (m points). Free start and end in b. Band: |j - (off + i)| <= B.
// cost = |a_i - b_j| ; steps: diagonal (free), horizontal/vertical (+pen). Writes jpath[i] = mean matched j on row i (or -1).
#include <stdlib.h>
#include <math.h>
#include <string.h>
int dtw_band(const float *a, int n, const float *b, int m, int off, int B, float pen, float *jpath, float *total) {
    int W = 2 * B + 1; unsigned char *mv = (unsigned char *)malloc((size_t)n * W);
    float *prev = (float *)malloc(W * sizeof(float)), *cur = (float *)malloc(W * sizeof(float)); if (!mv || !prev || !cur) return -1;
    const float INF = 1e30f;
    for (int i = 0; i < n; i++) {
        int c = off + i;                       // band centre in b
        for (int k = 0; k < W; k++) {
            int j = c - B + k; float v = INF; unsigned char d = 0;
            if (j >= 0 && j < m) {
                float cost = fabsf(a[i] - b[j]);
                if (i == 0) { v = cost; d = 3; }
                else {
                    int pc = off + i - 1;      // previous row centre
                    int kd = (j - 1) - (pc - B), kv = j - (pc - B);   // diagonal (i-1,j-1), vertical (i-1,j)
                    float best = INF; unsigned char bd = 0;
                    if (kd >= 0 && kd < W && prev[kd] < INF) { best = prev[kd]; bd = 0; }
                    if (kv >= 0 && kv < W && prev[kv] < INF && prev[kv] + pen < best) { best = prev[kv] + pen; bd = 1; }
                    if (k > 0 && cur[k - 1] < INF && cur[k - 1] + pen < best) { best = cur[k - 1] + pen; bd = 2; }   // horizontal (i,j-1)
                    if (best < INF) { v = best + cost; d = bd; }
                }
            }
            cur[k] = v; mv[(size_t)i * W + k] = d;
        }
        float *t = prev; prev = cur; cur = t;
    }
    // best end on last row
    int kb = -1; float bv = INF; for (int k = 0; k < W; k++) if (prev[k] < bv) { bv = prev[k]; kb = k; }
    if (kb < 0) { free(mv); free(prev); free(cur); return -2; }
    *total = bv; for (int i = 0; i < n; i++) jpath[i] = -1.0f;
    int i = n - 1, k = kb; float *sum = (float *)calloc(n, sizeof(float)); int *cnt = (int *)calloc(n, sizeof(int));
    while (i >= 0 && k >= 0 && k < W) {
        int j = off + i - B + k; sum[i] += j; cnt[i]++;
        unsigned char d = mv[(size_t)i * W + k];
        if (d == 3) break;
        if (d == 0) { int pc = off + i - 1; k = (j - 1) - (pc - B); i--; }
        else if (d == 1) { int pc = off + i - 1; k = j - (pc - B); i--; }
        else k = k - 1;
    }
    for (int r = 0; r < n; r++) if (cnt[r]) jpath[r] = sum[r] / cnt[r];
    free(sum); free(cnt); free(mv); free(prev); free(cur); return 0;
}
