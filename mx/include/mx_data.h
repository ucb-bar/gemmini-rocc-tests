// Test data for the MX templates. With MX_DATA_H (a generated golden data header, make GOLDEN=1) its inputs and
// expected outputs are used and MX_CHECK = 1. Without it the inputs are declared here at MATMUL_M x MATMUL_N x
// MATMUL_K and filled with deterministic pseudo-random codes by mx_data_init(); MX_CHECK = 0 and the test only reports
// a checksum of its output (equal on Spike, RTL and FireSim for the same binary).
//
// The template describes its operands before including this file:
//   MX_A_PACKED / MX_B_PACKED   1: A [M/2][K] (A_in_hw) / B [K][N/2], two 4-bit codes per byte; 0: one 8-bit code
//   MX_A_LUT / MX_B_LUT / MX_C_LUT   codebook entry bits (6 or 8) of A_lut / B_lut / C_lut, 0 = none
//   MX_CHAIN    1: a second matmul C1 @ B2 (B2_in, B2_scales_col; C1_lut, B2_lut, C2_lut with the LUTs)
//   MX_BF16_IN  name of a BF16 [M][N] input tile (a previous matmul's output the test starts from)
#ifndef MX_DATA_INCLUDE_H
#define MX_DATA_INCLUDE_H

#include <stdint.h>
#include <stdio.h>

#ifdef MX_DATA_H
#include MX_DATA_H
#define MX_CHECK 1
static inline void mx_data_init(void) {}
#else
#define MX_CHECK 0

#ifndef MX_A_PACKED
#define MX_A_PACKED 0
#endif
#ifndef MX_B_PACKED
#define MX_B_PACKED 0
#endif
#ifndef MX_A_LUT
#define MX_A_LUT 0
#endif
#ifndef MX_B_LUT
#define MX_B_LUT 0
#endif
#ifndef MX_C_LUT
#define MX_C_LUT 0
#endif
#ifndef MX_CHAIN
#define MX_CHAIN 0
#endif

#define MATMUL_GK (MATMUL_K / 32)
#define MATMUL_GN (MATMUL_N / 32)
#define LUT_GROUPS_A (MATMUL_M >> 1)
#define LUT_GROUPS_B (MATMUL_N >> 1)
#define MX_LUT_WORDS(bits) ((bits) == 8 ? 4 : 3)   // one codebook: 16 entries of 6 or 8 bits
#define MX_B_COLS (MX_B_PACKED ? MATMUL_N / 2 : MATMUL_N)

static uint8_t A_scales_row[MATMUL_GK][MATMUL_M] __attribute__((aligned(64)));
static uint8_t B_scales_col[MATMUL_GK][MATMUL_N] __attribute__((aligned(64)));
#if MX_A_PACKED
static uint8_t A_in_hw[MATMUL_M / 2][MATMUL_K] __attribute__((aligned(64)));
#else
static uint8_t A_in[MATMUL_M][MATMUL_K] __attribute__((aligned(64)));
#endif
static uint8_t B_in[MATMUL_K][MX_B_COLS] __attribute__((aligned(64)));
#if MX_A_LUT
static uint32_t A_lut[MATMUL_M >> 1][MX_LUT_WORDS(MX_A_LUT)] __attribute__((aligned(64)));
#endif
#if MX_B_LUT
static uint32_t B_lut[MATMUL_N >> 1][MX_LUT_WORDS(MX_B_LUT)] __attribute__((aligned(64)));
#endif
#if MX_C_LUT
static uint32_t C_lut[MATMUL_M >> 1][MX_LUT_WORDS(MX_C_LUT)] __attribute__((aligned(64)));
#endif
#if MX_CHAIN
static uint8_t B2_in[MATMUL_N][MX_B_COLS] __attribute__((aligned(64)));
static uint8_t B2_scales_col[MATMUL_GN][MATMUL_N] __attribute__((aligned(64)));
#if MX_C_LUT
#define C1_lut C_lut
static uint32_t C2_lut[MATMUL_M >> 1][MX_LUT_WORDS(MX_C_LUT)] __attribute__((aligned(64)));
#endif
#if MX_B_LUT
static uint32_t B2_lut[MATMUL_N >> 1][MX_LUT_WORDS(MX_B_LUT)] __attribute__((aligned(64)));
#endif
#endif

#ifdef MX_BF16_IN
static uint16_t MX_BF16_IN[MATMUL_M][MATMUL_N] __attribute__((aligned(64)));
#endif

static uint32_t mx_lcg = 0x2545f491u;
static inline uint32_t mx_rnd(void) { mx_lcg = mx_lcg * 1103515245u + 12345u; return mx_lcg >> 8; }

// 8-bit codes are masked to 0x77: finite in every 8-bit format (no E4M3 NaN, no E5M2 Inf/NaN)
static void mx_fill(void *p, unsigned n, uint8_t mask) {
  for (unsigned i = 0; i < n; i++) ((uint8_t *) p)[i] = (uint8_t) mx_rnd() & mask;
}
static void mx_fill_scales(void *p, unsigned n) {   // E8M0 2^[-2, 2]
  for (unsigned i = 0; i < n; i++) ((uint8_t *) p)[i] = (uint8_t) (125 + mx_rnd() % 5);
}

static void mx_data_init(void) {
#ifdef MX_BF16_IN
  for (unsigned i = 0; i < MATMUL_M * MATMUL_N; i++)   // finite BF16, |x| in 2^[-8, 8)
    ((uint16_t *) MX_BF16_IN)[i] = (uint16_t) ((mx_rnd() & 1) << 15 | (119 + mx_rnd() % 16) << 7 | (mx_rnd() & 0x7f));
#endif
  mx_fill_scales(A_scales_row, sizeof(A_scales_row));
  mx_fill_scales(B_scales_col, sizeof(B_scales_col));
#if MX_A_PACKED
  mx_fill(A_in_hw, sizeof(A_in_hw), 0xff);
#else
  mx_fill(A_in, sizeof(A_in), 0x77);
#endif
  mx_fill(B_in, sizeof(B_in), MX_B_PACKED ? 0xff : 0x77);
#if MX_A_LUT
  mx_fill(A_lut, sizeof(A_lut), MX_A_LUT == 8 ? 0x77 : 0xff);
#endif
#if MX_B_LUT
  mx_fill(B_lut, sizeof(B_lut), MX_B_LUT == 8 ? 0x77 : 0xff);
#endif
#if MX_C_LUT
  mx_fill(C_lut, sizeof(C_lut), MX_C_LUT == 8 ? 0x77 : 0xff);
#endif
#if MX_CHAIN
  mx_fill(B2_in, sizeof(B2_in), MX_B_PACKED ? 0xff : 0x77);
  mx_fill_scales(B2_scales_col, sizeof(B2_scales_col));
#if MX_C_LUT
  mx_fill(C2_lut, sizeof(C2_lut), MX_C_LUT == 8 ? 0x77 : 0xff);
#endif
#if MX_B_LUT
  mx_fill(B2_lut, sizeof(B2_lut), MX_B_LUT == 8 ? 0x77 : 0xff);
#endif
#endif
}
#endif

// FNV-1a over an output buffer; printed by every test so unchecked runs can still be compared across targets
static inline void mx_checksum(const char *name, const void *p, unsigned n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned i = 0; i < n; i++) h = (h ^ ((const uint8_t *) p)[i]) * 0x100000001b3ull;
  printf("CHECKSUM %s %016llx%s\n", name, (unsigned long long) h, MX_CHECK ? "" : " (not checked: no golden)");
}

#endif
