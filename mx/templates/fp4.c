// Template: fp4 (E2M1) WS matmul, any MxNxK. OUT_FP4=1: requantized FP4 + E8M0 scales, else BF16.
// fp4 runs quad: one tile covers 2*DIM rows x 2*DIM cols, K-depth DIM.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef BAREMETAL
#include <sys/mman.h>
#include <stdlib.h>
#endif

#include "include/gemmini_testutils.h"
#define MX_A_PACKED 1
#define MX_B_PACKED 1
#include "include/mx_data.h"

#ifndef OUT_FP4
#define OUT_FP4 0
#endif

#if MATMUL_M % (2 * DIM) || MATMUL_N % (2 * DIM) || MATMUL_K % DIM
#error "fp4: M and N must be multiples of 2*DIM, K of DIM"
#endif

#define ADDR_LEN 32
#define BF16_PER_WORD 4
#define OUT_COLS (MATMUL_N / BF16_PER_WORD)

typedef uint8_t  elem_t;
typedef uint64_t out_t;   // 4x bf16 packed per word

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

  int tiles_I = MATMUL_M / DIM / 2;
  int tiles_J = MATMUL_N / DIM / 2;
  int tiles_K = MATMUL_K / DIM;

  uint32_t a_base = 0;
  uint32_t b_base = BANK_NUM * BANK_ROWS - tiles_K * tiles_J * DIM;
  int SPAD_DEST = a_base + tiles_I * tiles_K * DIM;   // just past A

  gemmini_flush(0);
  gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, ACC_SCALE_IDENTITY, 1, 1, 0, 0, false, 2, 2,
                              OUT_FP4 ? 2 : 3, 0);

  gemmini_mx_load_scales((uint64_t)&A_scales_row, sizeof(A_scales_row), 0);
  gemmini_mx_load_scales((uint64_t)&B_scales_col, sizeof(B_scales_col), 1);
  gemmini_fence();

  // A_in_hw [M/2][K] (2 rows per byte): tile (i,k) -> a_base + (i*tiles_K + k)*DIM
  gemmini_config_ld(MATMUL_K * sizeof(elem_t));
  for (int i = 0; i < tiles_I; i++)
    for (int k = 0; k < tiles_K; k++)
      gemmini_extended_mvin((elem_t *) A_in_hw + i * DIM * MATMUL_K + k * DIM,
                            a_base + (i * tiles_K + k) * DIM, DIM, DIM);

  // B_in [K][N/2] (2 cols per byte): tile (k,j) -> b_base + (k*tiles_J + j)*DIM
  gemmini_config_ld(MATMUL_N * sizeof(elem_t) / 2);
  for (int k = 0; k < tiles_K; k++)
    for (int j = 0; j < tiles_J; j++)
      gemmini_extended_mvin((elem_t *) B_in + k * DIM * MATMUL_N / 2 + j * DIM,
                            b_base + (k * tiles_J + j) * DIM, DIM, DIM);

  gemmini_config_st(OUT_FP4 ? sizeof(out_t) : OUT_COLS * sizeof(out_t));
  gemmini_mxquant_config_mvout((uint64_t)scale_factors, tiles_I, tiles_J, tiles_K, 0, 0, 1);

  gemmini_loop_ws_spad(
      tiles_I, tiles_J, tiles_K,
      0, 0, 0,
      a_base,
      BANK_NUM * BANK_ROWS,
      0,
      SPAD_DEST,
      false, false,
      false, false, false,
      NO_ACTIVATION,
      0, 0,
      false,
      0x38);

  // flat spad->DRAM readback of the row-major output (BF16: 2 bytes/elem, FP4: 2 elems/byte)
  gemmini_fence();
  gemmini_config_st(DIM * sizeof(uint8_t));
  uint8_t *c_base = (uint8_t *) C_hw;
  int total_spad_rows = OUT_FP4 ? MATMUL_M * MATMUL_N / 2 / DIM : MATMUL_M * MATMUL_N * 2 / DIM;
  for (int r = 0; r < total_spad_rows; r += DIM)
    gemmini_extended_mvout(c_base + r * DIM, SPAD_DEST + r, DIM, DIM);
  gemmini_fence();

  int errors = 0;
  mx_checksum(MX_TEST, C_hw, OUT_FP4 ? MATMUL_M * MATMUL_N / 2 : sizeof(C_hw));
#if MX_CHECK
#if OUT_FP4
  // C_out [M/2][N]: two output rows packed per byte (low, high nibble)
  int diff1 = 0, diff2 = 0, diff3plus = 0;
  uint8_t *hw_bytes = (uint8_t *) C_hw;
  for (int i = 0; i < MATMUL_M / 2; i++)
    for (int j = 0; j < MATMUL_N; j++)
      for (int sh = 0; sh < 8; sh += 4) {
        uint8_t got = (hw_bytes[i * MATMUL_N + j] >> sh) & 0xF, exp = (C_out[i][j] >> sh) & 0xF;
        if (got != exp) {
          if (errors++ < 16) printf("C_out[%d][%d]: got: %x, exp: %x \n", i, j, got, exp);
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
    printf("fp4 WS requant test PASSED (no mismatches).\n");
  } else {
    printf("fp4 WS requant test FAILED: %d code, %d scale mismatches.\n", errors, scale_errors);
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
    printf("fp4 WS bf16 test PASSED (no mismatches).\n");
  else
    printf("fp4 WS bf16 test FAILED with %d mismatches.\n", errors);
#endif
#endif

#ifndef BAREMETAL
  exit(errors != 0);
#else
  return errors != 0;
#endif
}
