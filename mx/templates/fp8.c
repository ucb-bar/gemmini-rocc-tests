// Template: fp8 (E4M3) WS matmul, any MxNxK. OUT_FP8=1: requantized FP8 + E8M0 scales, else BF16.
// DRAM_MVOUT=1: BF16 read from the accumulator, else from the internal scratchpad.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef BAREMETAL
#include <sys/mman.h>
#include <stdlib.h>
#endif

#include "include/gemmini_testutils.h"
#include "include/mx_data.h"
#include "include/mx_perf.h"

#ifndef OUT_FP8
#define OUT_FP8 0
#endif
#ifndef DRAM_MVOUT
#define DRAM_MVOUT 0
#endif
#ifndef MVIN_WIDE
#define MVIN_WIDE 0   // 1: one mvin per MAX_BLOCK_LEN k-tiles
#endif

#if MATMUL_M % DIM || MATMUL_N % DIM || MATMUL_K % DIM
#error "fp8: M, N and K must be multiples of DIM"
#endif
#if OUT_FP8 && DRAM_MVOUT
#error "fp8: DRAM_MVOUT reads BF16 from the accumulator; requant output lives in the scratchpad"
#endif

#define ADDR_LEN 32
#define BF16_PER_WORD 4
#define OUT_COLS (MATMUL_N / BF16_PER_WORD)

typedef uint8_t  elem_t;
typedef uint64_t out_t;   // 4x bf16 packed per word

// largest power-of-2 k-tile count per mvin that fits MAX_BLOCK_LEN and divides t
static int mvin_tiles(int t) {
  int n = 1;
  if (MVIN_WIDE)
    while (n * 2 <= MAX_BLOCK_LEN && t % (n * 2) == 0) n *= 2;
  return n;
}

static int popcount8(uint8_t x) {
  int c = 0;
  for (; x; x >>= 1) c += x & 1;
  return c;
}

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall");
    return 1;
  }
#endif

  static out_t C_hw[MATMUL_M][OUT_COLS];
  static uint32_t scale_factors[MATMUL_M * MATMUL_N / 32 / 4 + 1] __attribute__((aligned(32)));
  memset(C_hw, 0, sizeof(C_hw));
  mx_data_init();

  int tiles_I = MATMUL_M / DIM;
  int tiles_J = MATMUL_N / DIM;
  int tiles_K = MATMUL_K / DIM;

  uint32_t a_base = 0;
  uint32_t b_base = BANK_NUM * BANK_ROWS - tiles_K * tiles_J * DIM;
  uint32_t acc_addr = (1u << (ADDR_LEN - 1));
  int SPAD_DEST = a_base + tiles_I * tiles_K * DIM;   // just past A

  mx_perf_t perf = {0};
  gemmini_flush(0);
  gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, ACC_SCALE_IDENTITY, 1, 1, 0, 0, false, 0, 0,
                              OUT_FP8 ? 0 : 3, 0);

  MX_PERF_MARK(perf.t0);
  gemmini_mx_load_scales((uint64_t)&A_scales_row, sizeof(A_scales_row), 0);
  gemmini_mx_load_scales((uint64_t)&B_scales_col, sizeof(B_scales_col), 1);
  gemmini_fence();
  MX_PERF_MARK(perf.t_sc);
  mx_perf_ld_ctr_start(&perf);

  // A [M][K]: tile (i,k) -> a_base + (i*tiles_K + k)*DIM
  int ta = mvin_tiles(tiles_K);
  gemmini_config_ld(MATMUL_K * sizeof(elem_t));
  for (int i = 0; i < tiles_I; i++)
    for (int k = 0; k < tiles_K; k += ta)
      gemmini_extended_mvin((elem_t *) A_in + i * DIM * MATMUL_K + k * DIM,
                            a_base + (i * tiles_K + k) * DIM, DIM * ta, DIM);
  mx_perf_ld_ctr_read(perf.ld_a);
  MX_PERF_MARK(perf.t_lda);

  // B [K][N]: tile (k,j) -> b_base + (k*tiles_J + j)*DIM
  int tb = mvin_tiles(tiles_J);
  gemmini_config_ld(MATMUL_N * sizeof(elem_t));
  for (int k = 0; k < tiles_K; k++)
    for (int j = 0; j < tiles_J; j += tb)
      gemmini_extended_mvin((elem_t *) B_in + k * DIM * MATMUL_N + j * DIM,
                            b_base + (k * tiles_J + j) * DIM, DIM * tb, DIM);

  gemmini_config_st(OUT_FP8 ? sizeof(out_t) : OUT_COLS * sizeof(out_t));
  gemmini_mxquant_config_mvout((uint64_t)scale_factors, tiles_I, tiles_J, tiles_K, 0, 0, 1);

  // 0x38: output to the internal scratchpad at SPAD_DEST; 0xb8: skip it, output stays in the accumulator
  uint32_t out_dest = DRAM_MVOUT ? acc_addr : SPAD_DEST;
  uint32_t out_flag = DRAM_MVOUT ? 0xb8 : 0x38;

  mx_perf_ld_ctr_read(perf.ld_b);
  MX_PERF_MARK(perf.t_ld);
  mx_perf_ctr_start(&perf);
  gemmini_loop_ws_spad(
      tiles_I, tiles_J, tiles_K,
      0, 0, 0,
      a_base,
      BANK_NUM * BANK_ROWS,
      0,
      out_dest,
      false, false,
      false, false, false,
      NO_ACTIVATION,
      0, 0,
      false,
      out_flag);
  MX_PERF_MARK(perf.t_ex);
  mx_perf_ctr_stop(&perf);

  gemmini_fence();
#if DRAM_MVOUT
  // fp8 acc layout: one acc tile = a 2*DIM x 2*DIM C block; mvout rows count C rows (2 per acc row)
  gemmini_config_st(OUT_COLS * sizeof(out_t));
  for (int I = 0; I < tiles_I / 2; I++)
    for (int J = 0; J < (tiles_J + 1) / 2; J++)
      gemmini_extended_mvout((void *) &C_hw[I * 2 * DIM][J * 2 * DIM / BF16_PER_WORD],
                             acc_addr + (I * ((tiles_J + 1) / 2) + J) * DIM, DIM, 2 * DIM);
#else
  // flat spad->DRAM readback of the row-major output (BF16: 2 bytes/elem, FP8: 1)
  gemmini_config_st(DIM * sizeof(uint8_t));
  uint8_t *c_base = (uint8_t *) C_hw;
  int total_spad_rows = MATMUL_M * MATMUL_N * (OUT_FP8 ? 1 : 2) / DIM;
  for (int r = 0; r < total_spad_rows; r += DIM)
    gemmini_extended_mvout(c_base + r * DIM, SPAD_DEST + r, DIM, DIM);
#endif
  gemmini_fence();
  MX_PERF_MARK(perf.t_st);

  int errors = 0;
  mx_checksum(MX_TEST, C_hw, OUT_FP8 ? MATMUL_M * MATMUL_N : sizeof(C_hw));
#if MX_CHECK
#if OUT_FP8
  int diff1 = 0, diff2 = 0, diff3plus = 0;
  uint8_t *hw_bytes = (uint8_t *) C_hw;
  for (int i = 0; i < MATMUL_M; i++)
    for (int j = 0; j < MATMUL_N; j++) {
      uint8_t got = hw_bytes[i * MATMUL_N + j], exp = C_out[i][j];
      if (got != exp) {
        if (errors++ < 16) printf("Output[%d][%d], Got: %x, Exp: %x\n", i, j, got, exp);
        int bits = popcount8(got ^ exp);
        if (bits == 1) diff1++; else if (bits == 2) diff2++; else diff3plus++;
      }
    }
  // E8M0 block scales: one byte per row per 32 output columns
  int scale_errors = 0;
  uint8_t *sf_bytes = (uint8_t *) scale_factors;
  for (int i = 0; i < MATMUL_M; i++)
    for (int b = 0; b < MATMUL_GN; b++) {
      uint8_t got = sf_bytes[b * MATMUL_M + i], exp = C_scales_out[i][b];
      if (got != exp && scale_errors++ < 16) printf("Scale[%d][%d], Got: %x, Exp: %x\n", i, b, got, exp);
    }
  if (errors == 0 && scale_errors == 0) {
    printf("fp8 WS requant test PASSED (codes and scales both exact).\n");
  } else {
    printf("fp8 WS requant test FAILED: %d code, %d scale mismatches.\n", errors, scale_errors);
    printf("  differ by 1 bit: %d, 2 bits: %d, 3+ bits: %d\n", diff1, diff2, diff3plus);
  }
  errors += scale_errors;
#else
  for (int i = 0; i < MATMUL_M; i++)
    for (int j = 0; j < OUT_COLS; j++)
      for (int lane = 0; lane < BF16_PER_WORD; lane++) {
        uint16_t got = (C_hw[i][j] >> (lane * 16)) & 0xFFFF;
        uint16_t exp = C_out_bf16[i][j * BF16_PER_WORD + lane];
        if (got != exp && errors++ < 16)
          printf("MISMATCH @(%d,%d) HW=0x%04x EXP=0x%04x\n", i, j * BF16_PER_WORD + lane, got, exp);
      }
  if (errors == 0)
    printf("fp8 WS matmul test PASSED (no mismatches).\n");
  else
    printf("fp8 WS matmul test FAILED with %d mismatches.\n", errors);
#endif
#endif

  mx_perf_report(MX_TEST, MATMUL_M, MATMUL_N, MATMUL_K, DIM, &perf);
  mx_perf_report_load(MX_TEST, (int)(sizeof(A_scales_row) + sizeof(B_scales_col)),
                      MATMUL_M * MATMUL_K, MATMUL_K * MATMUL_N, &perf);

#ifndef BAREMETAL
  exit(errors != 0);
#else
  return errors != 0;
#endif
}
