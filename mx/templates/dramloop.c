// Template: ACT x WEI matmul through native DRAM loops (A, B, C in DRAM, BF16 out), as NC-column chunks x KT-deep
// K-tiles (split-K accumulate, C stored on the last K-tile). e4m3s x e4m3s runs one plain LOOP_WS with scales loaded
// up front; every other pair runs loop-managed scales and weight codebooks. ARES=1 (single act): A K-tiles stay in
// the scratchpad and the loops stream only B.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "include/gemmini_testutils.h"
#include "include/mx_test_common.h"
#define MX_A_PACKED (!MX_SINGLE(ACT))
#define MX_B_PACKED (!MX_SINGLE(WEI))
#if !MX_SINGLE(ACT) && MX_CODE(ACT) != 2
#define MX_A_LUT (MX_CODE(ACT) == 0 ? 8 : 6)
#endif
#if !MX_SINGLE(WEI) && MX_CODE(WEI) != 2
#define MX_B_LUT (MX_CODE(WEI) == 0 ? 8 : 6)
#endif
#include "include/mx_data.h"
#include "include/mx_perf.h"

#ifndef NC
#define NC 0   // 0: the widest N-chunk / deepest K-tile that fits the accumulator / scratchpad
#endif
#ifndef KT
#define KT 0
#endif
#ifndef ARES
#define ARES 0
#endif

// quad operands (fp4, or 8/6-bit through a LUT) pack 2 rows per byte and cover 2*DIM; e4m3s covers DIM
#define A_SINGLE MX_SINGLE(ACT)
#define B_SINGLE MX_SINGLE(WEI)
#define A_FP4 (MX_CODE(ACT) == 2)
#define B_FP4 (MX_CODE(WEI) == 2)
#define A_LUTD (!A_SINGLE && !A_FP4)
#define B_LUTD (!B_SINGLE && !B_FP4)
#define USE_LUT (A_LUTD || B_LUTD)
#define G (USE_LUT ? 1 : 0)
#define ALT (A_FP4 ? MX_ALT(WEI) : MX_ALT(ACT))
#define WDIFF ((A_FP4 || B_FP4) ? 0 : (MX_ALT(ACT) ^ MX_ALT(WEI)))
#define A_RW (A_SINGLE ? 1 : 2)   // rows per A tile row / DIM
#define B_CW (B_SINGLE ? 1 : 2)
#define B_PITCH (MATMUL_N / B_CW)  // B row pitch in bytes
#define PLAIN (A_SINGLE && B_SINGLE)

#if (NC && (MATMUL_N % NC || NC % (B_CW * DIM))) || (KT && (MATMUL_K % KT || KT % DIM || KT % 32)) || \
    MATMUL_M % (A_RW * DIM)
#error "dramloop: NC / KT must divide N / K into whole mesh tiles and scale blocks"
#endif
#if PLAIN && (NC || KT)
#error "dramloop: e4m3s x e4m3s runs one loop over the whole matmul (no nc / kt)"
#endif
#if ARES && !A_SINGLE
#error "dramloop: ARES needs a single-throughput activation"
#endif

static uint16_t C_hw[MATMUL_M][MATMUL_N] __attribute__((aligned(64)));
static uint8_t A_sc[MATMUL_GK][MATMUL_M] __attribute__((aligned(64)));
static uint8_t B_sc[MATMUL_GK][MATMUL_N] __attribute__((aligned(64)));
static uint32_t scale_sink[512] __attribute__((aligned(32)));
#if A_LUTD
static uint32_t A_lut_al[sizeof(A_lut) / 4] __attribute__((aligned(64)));
#endif
#if B_LUTD
static uint32_t B_lut_al[sizeof(B_lut) / 4] __attribute__((aligned(64)));
#endif

int main() {
  memset(C_hw, 0, sizeof(C_hw));
  mx_data_init();
  memcpy(A_sc, A_scales_row, sizeof(A_sc));
  memcpy(B_sc, B_scales_col, sizeof(B_sc));
  int nc = NC ? NC : MATMUL_N, kt = KT ? KT : MATMUL_K;
  // auto: halve the N-chunk until its C fits half the accumulator (and its weight codebooks one LUT half), then
  // the K-tile until A and B fit the scratchpad
#define ACC_FIT(n) (MATMUL_M * (n) / (A_RW * B_CW * DIM) <= ACC_ROWS / 2 && !(B_LUTD && ((n) >> G) > 32))
#define SPAD_FIT(n, k) (ARES ? MATMUL_M * MATMUL_K / DIM + 2 * (k) * (n) / (B_CW * DIM) <= BANK_NUM * BANK_ROWS \
                             : MATMUL_M * (k) / (A_RW * DIM) + (k) * (n) / (B_CW * DIM) <= BANK_NUM * BANK_ROWS / 2)
  if (!PLAIN && !NC)
    while (!ACC_FIT(nc) && (nc / 2) % (B_CW * DIM) == 0) nc /= 2;
  if (!PLAIN && !KT)
    while (!SPAD_FIT(nc, kt) && (kt / 2) % DIM == 0 && (kt / 2) % 32 == 0) kt /= 2;
  const int nk = MATMUL_K / kt, I = MATMUL_M / (A_RW * DIM), J = nc / (B_CW * DIM), K = kt / DIM;
  // A-resident layout: every A K-tile at rows [0, a_total), then two B buffers
  const int blk = I * K * DIM, a_total = MATMUL_M * MATMUL_K / DIM, b_rows = kt * nc / (B_CW * DIM);
  if (!PLAIN && (!ACC_FIT(nc) || !SPAD_FIT(nc, kt))) {
    printf(MX_TEST ": nc=%d kt=%d does not fit dim%d\n", nc, kt, DIM);
    return 1;
  }

  gemmini_flush(0);
  mx_config_ex_ws(MX_OUT_BF16, MX_CODE(WEI), MX_CODE(ACT), ALT, WDIFF, USE_LUT);
#if A_LUTD
  // act codebooks: loaded flat once, shared by every loop
  memcpy(A_lut_al, A_lut, sizeof(A_lut));
  gemmini_mx_load_lut_dt((uint64_t) A_lut_al, MATMUL_M >> G, 1, MX_CODE(ACT) == 0 ? 8 : 6);
#endif
#if B_LUTD
  memcpy(B_lut_al, B_lut, sizeof(B_lut));
#endif
#if PLAIN
  gemmini_mx_load_scales((uint64_t) A_sc, sizeof(A_sc), 0);
  gemmini_mx_load_scales((uint64_t) B_sc, sizeof(B_sc), 1);
  gemmini_mxquant_config_mvout((uint64_t) scale_sink, I, J, K, 0, 0, 1);
#else
  gemmini_mxquant_config_mvout(0, 1, 1, 1, 0, 0, G);
  gemmini_fence();
#endif

  gemmini_extended3_config_ld(MATMUL_K, MVIN_SCALE_IDENTITY, false, 0);   // A [M][K] or [M/2][K] row pairs
  gemmini_extended3_config_ld(B_PITCH, MVIN_SCALE_IDENTITY, false, 1);    // B [K][N] or [K][N/2]
  gemmini_config_st(A_RW * MATMUL_N * sizeof(uint16_t));                  // a quad acc row holds 2 C rows

  mx_perf_t perf = {0};
  mx_perf_ctr_start(&perf);
  MX_PERF_MARK(perf.t0);
  perf.t_ld = perf.t0;
  int loops = 0;
#if PLAIN
  gemmini_loop_ws(I, J, K, 0, 0, 0, A_in, B_in, NULL, C_hw, MATMUL_K, B_PITCH, 0, MATMUL_N,
                  false, false, false, false, false, NO_ACTIVATION, 1, 1, false);
  loops = 1;
#else
#if A_SINGLE
#define A_DATA A_in
#else
#define A_DATA A_in_hw
#endif
#if B_LUTD
#define B_LUT_AT(c) ((uint8_t *) B_lut_al + (((c) * nc) >> G) * sizeof(B_lut[0]))
#else
#define B_LUT_AT(c) 0
#endif
  for (int c = 0; c < MATMUL_N / nc; c++)
    for (int t = 0; t < nk; t++, loops++) {
#if ARES
      if (c == 0)   // A K-tile t: row tile i, k-tiles k..k+w-1 per mvin, at t*blk + (i*K + k)*DIM
        for (int k = 0; k < K; k += MAX_BLOCK_LEN)
          for (int i = 0; i < I; i++) {
            const int w = K - k < MAX_BLOCK_LEN ? K - k : MAX_BLOCK_LEN;
            gemmini_extended_mvin((uint8_t *) A_in + i * DIM * MATMUL_K + t * kt + k * DIM,
                                  t * blk + (i * K + k) * DIM, DIM * w, DIM);
          }
      ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (uint64_t) (t * blk), (uint64_t) (a_total + ((loops & 1) + 1) * b_rows),
                               k_LOOP_WS_CONFIG_SPAD_AB)
      const int h = 0;
      const uint8_t *a_dram = NULL;
#else
      const int h = 1 + (loops & 1);
      const uint8_t *a_dram = (uint8_t *) A_DATA + t * kt;
#endif
      gemmini_loop_ws_mx_lut(I, J, K,
                             a_dram, (uint8_t *) B_in + t * kt * B_PITCH + c * nc / B_CW,
                             t == nk - 1 ? (void *) &C_hw[0][c * nc] : NULL,
                             MATMUL_K, B_PITCH, MATMUL_N,
                             &A_sc[t * kt / 32][0], &B_sc[t * kt / 32][c * nc], MATMUL_M, MATMUL_N,
                             0, B_LUT_AT(c), t > 0, h, h);
    }
#endif
  gemmini_fence();
  MX_PERF_MARK(perf.t_ex);
  mx_perf_ctr_stop(&perf);
  perf.t_st = perf.t_ex;   // the loops store C themselves

  int errors = 0;
  mx_checksum(MX_TEST, C_hw, sizeof(C_hw));
#if MX_CHECK
  for (int i = 0; i < MATMUL_M; i++)
    for (int j = 0; j < MATMUL_N; j++)
      if (C_hw[i][j] != C_out_bf16[i][j] && errors++ < 16)
        printf("MISMATCH @(%d,%d) HW=0x%04x EXP=0x%04x\n", i, j, C_hw[i][j], C_out_bf16[i][j]);
#endif
  mx_perf_report(MX_TEST, MATMUL_M, MATMUL_N, MATMUL_K, DIM, &perf);
  printf(MX_TEST " %dx%dx%d dim%d nc=%d kt=%d (%d loops): %s (%d mismatches)\n", MATMUL_M, MATMUL_N, MATMUL_K, DIM,
         nc, kt, loops, !MX_CHECK ? "ran" : errors ? "FAILED" : "PASSED", errors);
  return errors != 0;
}
