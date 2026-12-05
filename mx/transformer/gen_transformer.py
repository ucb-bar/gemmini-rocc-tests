#!/usr/bin/env python3
"""Generate the transformer kernels' data headers (llama_mlp.c / llama_attention.c) from a layer capture.

    ./capture.py --random --d 256 --h 64 --nf 128 --seq 64 --out /tmp/layer.npz      # or --model <HF id>
    ./gen_transformer.py --capture /tmp/layer.npz --params ../sample_params.yaml --tag _d256 mlp attn

Host stages (RMSNorm, SiLU, RoPE, softmax, MX quantize) mirror mx/include/mx_host.h bit for bit
(mx/golden/host_math.py and mx_quantize below); mesh stages run through the bit-exact mesh model at the
hardware's precision (--params), so every golden in the header is exact. Writes llama_mlp<tag>.h /
llama_attn<tag>.h next to this script; add a tests.txt line (data=mx/transformer/<file>) to build it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE
sys.path.insert(0, str(HERE.parent / "golden"))

import gen_plain as G  # noqa: E402  -- bf16_bits(), _rows(), _run_mesh()
import precision  # noqa: E402
from capture import reference_attn, reference_mlp  # noqa: E402
from formats import FORMATS, requant  # noqa: E402
from host_math import rmsnorm, rope, silu, softmax_causal  # noqa: E402

FMT = FORMATS["fp8"]
BLOCK = 32
DIM = 16
STAMP = "// golden precision: "

E4M3_MAG = np.array([(m / 512.0) if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
                     for e in range(16) for m in range(8)][:0x7F], np.float32)   # codes 0..0x7E


def mx_quantize(V: np.ndarray, *, axis: str, f=FMT):
    """mx_quantize_rows / mx_quantize_cols of mx_host.h: per 32-block X = 2^floor(log2(max(amax, FLT_EPSILON))),
    code = E4M3(v / X) nearest, ties to even, saturating. Returns (codes, scales, P = decoded codes);
    scales are [M][K/32] for axis="row", [R/32][C] for axis="col"."""
    V = np.asarray(V, np.float32)
    B = V if axis == "row" else V.T
    R, C = B.shape
    blk = B.reshape(R, C // BLOCK, BLOCK)
    amax = np.maximum(np.abs(blk).max(axis=-1), np.float32(1.1920929e-7))
    s = np.clip(np.floor(np.log2(amax.astype(np.float64))).astype(np.int64) + 127, 0, 254)
    v = (blk * np.ldexp(np.float32(1), -(s - 127))[..., None].astype(np.float32)).astype(np.float32)
    a = np.abs(v)
    lo = np.clip(np.searchsorted(E4M3_MAG, a, side="right") - 1, 0, 0x7E)
    hi = np.minimum(lo + 1, 0x7E)
    d_lo, d_hi = a - E4M3_MAG[lo], E4M3_MAG[hi] - a
    code = np.where((d_hi < d_lo) | ((d_hi == d_lo) & (lo & 1 == 1)), hi, lo)
    code = np.where(a >= E4M3_MAG[0x7E], 0x7E, code)
    code = (code | np.where(v < 0, 0x80, 0)).astype(np.uint8)   # -0 encodes as +0 (-ffast-math drops signbit)
    P = np.where(code & 0x80, -1, 1) * E4M3_MAG[code & 0x7F]
    codes, P = code.reshape(R, C), P.reshape(R, C).astype(np.float32)
    scales = s.astype(np.uint8)
    if axis == "row":
        return codes, scales, P
    return np.ascontiguousarray(codes.T), np.ascontiguousarray(scales.T), np.ascontiguousarray(P.T)


def mesh(A_P, A_scales, B_P, B_scales):
    """One matmul through the bit-exact mesh model, at the --params precision."""
    return G._run_mesh(A_P, A_scales, B_P, B_scales, FMT, DIM)


#: Tensors carrying a hidden-size axis, and which axis that is. `rope_cos`/`rope_sin` are indexed by
#: head dim, not by D, so they are deliberately absent. `ref_mlp`/`ref_attn` are absent too: a sliced
#: reference is not the slice of a reference, so they are RECOMPUTED (see `slice_capture`).
_D_AXIS = {"h_pre": 1, "h_mid": 1, "h_out": 1, "w_in_ln": 0, "w_post_ln": 0,
           "Wq": 0, "Wk": 0, "Wv": 0, "Wg": 0, "Wu": 0, "Wo": 1, "Wd": 1}


def slice_capture(cap: dict, d: int) -> dict:
    """The same real layer with the hidden size cut to the first `d` features.

    Why this is honest, and exactly how far. The full-D capture already grades PARTIAL SUMS: `Wo`
    covers 1 of 32 heads and `Wd` covers F of 5632 neurons, with the fp32 reference truncated the
    same way (capture.py). Cutting D extends that truncation to the
    two axes it had left whole:

      * RMSNorm's mean is now over `d` features, not 2048 -- so `xn` is NOT the real llama
        normalized activation, and this is the one quantity a D-slice stops being exact;
      * Q/K/V and gate/up become partial sums over `d` of 2048 input features, joining `Wo`/`Wd`;
      * `Wo`/`Wd` lose output columns, so the result is a `d`-wide slice of the layer output.

    Every OPERAND is still a real llama value at its real index, and `reference_{attn,mlp}` are
    recomputed from the sliced tensors rather than sliced from the stored full-D references, so the
    fp32 grade describes exactly what the device computes. What this buys is the point: the host's
    fp32 glue is 99.9% of the cycles and scales linearly in D, so d=256 is ~8x less RTL simulation
    for a chain with every structural feature of the full one intact.
    """
    D = int(cap["meta_d_model"])
    if d == D:
        return cap
    if not 0 < d <= D:
        raise SystemExit(f"--d {d} out of range: the capture has D={D}")
    if d % 32:
        raise SystemExit(f"--d {d} must be a multiple of 32 (the E8M0 block)")

    out = dict(cap)
    for key, axis in _D_AXIS.items():
        out[key] = np.ascontiguousarray(cap[key][:d] if axis == 0 else cap[key][..., :d])
    out["meta_d_model"] = np.array(d)

    eps = float(cap["meta_rms_eps"])
    out["ref_mlp"] = reference_mlp(out, eps)
    out["ref_attn"] = reference_attn(out, eps)
    return out


def _exactness_note_mlp(cap: dict, D: int, F: int) -> str:
    """The MLP's equivalent of `_exactness_note`."""
    full = int(cap["meta_d_model_full"])
    if not _sliced(cap, D):
        return (f"// gate/up are EXACT real llama values (the projection input is the full {D});\n"
                f"// down_proj is an honest PARTIAL SUM over the {F} captured neurons, and REF_MLP is\n"
                f"// truncated the same way.")
    return (f"// NOT the model's own values. Every weight is real and at its real index, but the\n"
            f"// hidden axis is cut to {D} of {full}: RMSNorm normalizes over {D} features and\n"
            f"// gate/up are partial sums over {D} of {full} inputs, on top of down_proj's existing\n"
            f"// truncation to {F} neurons. REF_MLP is recomputed on the SAME slice, so it grades\n"
            f"// what the device computes; this is a structural test, not a model result.")


def bf16_exact(x: np.ndarray, what: str) -> np.ndarray:
    """BF16 bit patterns for `x`, asserting the round trip is LOSSLESS.

    The model was loaded in bfloat16, so its weights and activations are exactly representable and
    baking them as 2 bytes costs nothing. If that ever stops being true the assertion says so rather
    than quietly halving the precision of an operand.
    """
    bits = G.bf16_bits(x)
    back = (bits.astype(np.uint32) << 16).view(np.float32).reshape(x.shape)
    if not np.array_equal(back, x.astype(np.float32)):
        i = int(np.argmax((back != x).ravel()))
        raise AssertionError(f"{what} is not exactly BF16 at flat index {i}: "
                             f"{x.ravel()[i]!r} -> {back.ravel()[i]!r}")
    return bits


def build_mlp(cap: dict) -> dict:
    """The whole MLP chain: host stages in fp32, mesh stages through the datapath model."""
    eps = float(cap["meta_rms_eps"])
    h_mid, w_ln = cap["h_mid"], cap["w_post_ln"]
    Wg, Wu, Wd = cap["Wg"], cap["Wu"], cap["Wd"]
    M, D = h_mid.shape
    F = Wg.shape[1]
    print(f"  shape  M={M} D={D} F={F}   layer={int(cap['meta_layer'])} "
          f"neurons [{int(cap['meta_neuron0'])}, {int(cap['meta_neuron0']) + F})")

    # --- host stage 0: RMSNorm, then MX-quantize as the mesh's A operand ---
    xn = rmsnorm(h_mid, w_ln, eps)
    xn_codes, xn_scales, xn_P = mx_quantize(xn, axis="row", f=FMT)          # scales [M][D/32]

    # --- mesh stages 1 and 2: the two projections, BF16 out (the host consumes them in fp32) ---
    Wg_codes, Wg_scales, Wg_P = mx_quantize(Wg, axis="col", f=FMT)          # scales [D/32][F]
    Wu_codes, Wu_scales, Wu_P = mx_quantize(Wu, axis="col", f=FMT)
    t0 = time.time()
    G_bf16 = mesh(xn_P, xn_scales, Wg_P, Wg_scales)
    U_bf16 = mesh(xn_P, xn_scales, Wu_P, Wu_scales)
    print(f"  mesh   G,U {G_bf16.shape} |max|={np.abs(G_bf16).max():.6g},"
          f"{np.abs(U_bf16).max():.6g}   ({time.time() - t0:.1f}s)")

    # --- host stage 3: SwiGLU on the values the device actually produced, then quantize ---
    h = silu(G_bf16) * U_bf16
    h_codes, h_scales, h_P = mx_quantize(h, axis="row", f=FMT)              # scales [M][F/32]

    # --- mesh stage 4: down_proj ---
    Wd_codes, Wd_scales, Wd_P = mx_quantize(Wd, axis="col", f=FMT)          # scales [F/32][D]
    t0 = time.time()
    Y_bf16 = mesh(h_P, h_scales, Wd_P, Wd_scales)
    print(f"  mesh   Y {Y_bf16.shape} |max|={np.abs(Y_bf16).max():.6g}   ({time.time() - t0:.1f}s)")

    # --- host stage 5: the residual ---
    out = h_mid + Y_bf16

    ref = cap["ref_mlp"]
    rel = float(np.linalg.norm(Y_bf16 - ref) / np.linalg.norm(ref))
    print(f"  grade  MX chain vs fp32 reference: rel_fro = {100 * rel:.4f}%")

    return dict(M=M, D=D, F=F, eps=eps, rel=rel,
                h_mid=h_mid, w_ln=w_ln,
                xn_codes=xn_codes, xn_scales=xn_scales,
                Wg_codes=Wg_codes, Wg_scales=Wg_scales,
                Wu_codes=Wu_codes, Wu_scales=Wu_scales,
                Wd_codes=Wd_codes, Wd_scales=Wd_scales,
                G_bf16=G_bf16, U_bf16=U_bf16,
                h_codes=h_codes, h_scales=h_scales,
                Y_bf16=Y_bf16, ref=ref, out=out + 0.0)


def _sliced(cap: dict, D: int) -> bool:
    return D != int(cap["meta_d_model_full"])


def _hidden_note(cap: dict, D: int) -> str:
    """How to describe the hidden axis in a generated header: full, or a stated slice."""
    full = int(cap["meta_d_model_full"])
    if not _sliced(cap, D):
        return f"hidden size {D} kept FULL"
    return (f"hidden size SLICED to the first {D} of {full} -- RMSNorm normalizes over {D}\n"
            f"// features and every projection is a partial sum over them, with the fp32 reference\n"
            f"// recomputed the same way (gen_transformer.slice_capture)")


def _d_comment(cap: dict, D: int) -> str:
    """The trailing comment on `#define LLAMA_D`. A slice must not call itself full."""
    full = int(cap["meta_d_model_full"])
    return "hidden size (full)" if not _sliced(cap, D) else f"hidden size (SLICED from {full})"


def _exactness_note(cap: dict, D: int, what: str, heads: int) -> str:
    """What the header may honestly claim about the projections it carries.

    At the full D the projection input is the whole residual stream, so the projected values ARE the
    model's own. Under a D-slice they are not: the normalization and the reduction both run over a
    subset, so the values are internally consistent real arithmetic on real weights -- but not the
    numbers TinyLlama computes.
    """
    full = int(cap["meta_d_model_full"])
    if not _sliced(cap, D):
        return (f"// {what} are EXACT real llama values -- the projection input is the full {D} --\n"
                f"// so S is the real score matrix for this head. Y is that head's own contribution\n"
                f"// to the layer output, an honest partial sum over 1 of {heads} heads, and the\n"
                f"// reference is truncated the same way.")
    return (f"// NOT the model's own values. Every WEIGHT and every input activation is real and at\n"
            f"// its real index, but the hidden axis is cut to {D} of {full}: RMSNorm normalizes over\n"
            f"// {D} features rather than {full}, so `xn` is not llama's normalized activation, and\n"
            f"// {what} are partial sums over {D} of {full} input features -- so S is not the real\n"
            f"// score matrix. Y is a {D}-wide slice of one of {heads} heads' contribution. The fp32\n"
            f"// reference is recomputed on the SAME slice, so it grades exactly what the device\n"
            f"// computes; this header is a structural test of the datapath, not a model result.")


def emit_mlp(cap: dict, d: dict, tag: str = "") -> Path:
    M, D, F = d["M"], d["D"], d["F"]
    GD, GF = D // BLOCK, F // BLOCK
    path = DATA / f"llama_mlp{tag}.h"
    guard = f"INCLUDE_LLAMA_MLP{tag.upper()}_H"
    r = G._rows
    with open(path, "w") as fh:
        fh.write(STAMP + PREC + "\n" + f"""// GENERATED by mx/transformer/gen_transformer.py mlp -- do not edit by hand.
//
// A REAL TinyLlama MLP, back to back, at llama dimensions. Captured from one real forward pass by
// mx/transformer/capture.py: layer {int(cap['meta_layer'])}, FFN neurons
// [{int(cap['meta_neuron0'])}, {int(cap['meta_neuron0']) + F}) of {int(cap['meta_intermediate'])},
// {M} real tokens of wikitext2, {_hidden_note(cap, D)}. Quantized as mx_host.h does
// (quantize_mx_block32, block 32, {FMT.name}); mesh goldens from fp8_matmul_model.tiled_matmul_hwlike
// at the datapath's own precision schedule.
//
//   host   xn = rmsnorm(h_mid, w_post_ln)   fp32 -> MX codes + E8M0
//   mesh   G  = Xn @ Wg     [{M},{D}]x[{D},{F}] -> bf16
//   mesh   U  = Xn @ Wu
//   host   h  = silu(G) * U                 fp32 -> MX codes + E8M0
//   mesh   Y  = H  @ Wd     [{M},{F}]x[{F},{D}] -> bf16
//   host   out = h_mid + Y
//
{_exactness_note_mlp(cap, D, F)}
// The MX chain
// modelled here lands at rel_fro {100 * d['rel']:.4f}% of that fp32 reference.
#ifndef {guard}
#define {guard}

#include <stdint.h>

#define LLAMA_M   {M}      // tokens
#define LLAMA_D   {D}      // {_d_comment(cap, D)}
#define LLAMA_F   {F}      // FFN neurons captured
#define LLAMA_GD  {GD}      // D / 32, E8M0 blocks along the hidden axis
#define LLAMA_GF  {GF}      // F / 32
#define LLAMA_RMS_EPS {d['eps']:.10g}f

// ---- host inputs: the residual stream entering the MLP, and the RMSNorm weight ----
// BF16 bit patterns, LOSSLESS -- the model itself is bfloat16.
static const uint16_t H_MID_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(bf16_exact(d['h_mid'], 'h_mid'), 4)}
}};

static const uint16_t W_POST_LN_BF16[LLAMA_D] __attribute__((aligned(64))) = {{
    {", ".join("0x%04x" % int(v) for v in bf16_exact(d['w_ln'], 'w_post_ln'))}
}};

// ---- mesh operands: gate_proj and up_proj weights, [D][F] fp8 codes ----
static const uint8_t WG_IN[LLAMA_D][LLAMA_F] __attribute__((aligned(64))) = {{
{r(d['Wg_codes'], 2)}
}};

// B-side scales: per column, per 32-element K group -- b_off = group * N + col
static const uint8_t WG_SCALES_COL[LLAMA_GD][LLAMA_F] __attribute__((aligned(64))) = {{
{r(d['Wg_scales'], 2)}
}};

static const uint8_t WU_IN[LLAMA_D][LLAMA_F] __attribute__((aligned(64))) = {{
{r(d['Wu_codes'], 2)}
}};

static const uint8_t WU_SCALES_COL[LLAMA_GD][LLAMA_F] __attribute__((aligned(64))) = {{
{r(d['Wu_scales'], 2)}
}};

// ---- mesh operand: down_proj weight, [F][D] ----
static const uint8_t WD_IN[LLAMA_F][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['Wd_codes'], 2)}
}};

static const uint8_t WD_SCALES_COL[LLAMA_GF][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['Wd_scales'], 2)}
}};

// ---- golden for the HOST stages: what the reference fp32 produced, quantized ----
// Not a pass criterion -- the C computes its own and reports how many bytes differ. Expected 0:
// e4m3 keeps 3 mantissa bits, which absorbs a last-ulp difference between newlib and numpy.
static const uint8_t XN_CODES[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['xn_codes'], 2)}
}};

// A-side scales: per row, per 32-element K group -- a_off = group * M + row (the TRANSPOSE of the
// [M][GD] layout the quantizer produces).
static const uint8_t XN_SCALES_ROW[LLAMA_GD][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['xn_scales'].T, 2)}
}};

static const uint8_t H_CODES[LLAMA_M][LLAMA_F] __attribute__((aligned(64))) = {{
{r(d['h_codes'], 2)}
}};

static const uint8_t H_SCALES_ROW[LLAMA_GF][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['h_scales'].T, 2)}
}};

// ---- golden for the MESH stages: bit-exact, given the operand codes above ----
static const uint16_t G_OUT_BF16[LLAMA_M][LLAMA_F] __attribute__((aligned(64))) = {{
{r(G.bf16_bits(d['G_bf16']), 4)}
}};

static const uint16_t U_OUT_BF16[LLAMA_M][LLAMA_F] __attribute__((aligned(64))) = {{
{r(G.bf16_bits(d['U_bf16']), 4)}
}};

static const uint16_t Y_OUT_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(G.bf16_bits(d['Y_bf16']), 4)}
}};

// ---- fp32 reference (bf16-rounded, ~0.4% -- far finer than the ~5% MX error it grades) ----
// The SLICED computation in fp32: same neurons, same truncated reduction as the device.
static const uint16_t REF_MLP_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(G.bf16_bits(d['ref']), 4)}
}};

// h_mid + REF_MLP: the residual-stream output of this MLP slice.
static const uint16_t REF_OUT_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(G.bf16_bits(d['h_mid'] + d['ref']), 4)}
}};

#endif // {guard}
""")
    return path


# --- attention -----------------------------------------------------------------------------------
#
# Six matmuls on the mesh, with the host in three of the five seams:
#
#   host   xn = rmsnorm(h_pre, w_in_ln)                     -> MX
#   mesh   Q, K, V = Xn @ Wq/Wk/Wv    [M,D]x[D,H] -> bf16   (Xn resident across all three)
#   host   RoPE on Q and K; K is TRANSPOSED here, because mx_loop_ws_spad ignores the transpose
#          bits that gemmini_loop_ws_spad's signature carries (gemmini.cc:1144 does `(void)rs1`)
#   mesh   S = Q @ K^T                [M,H]x[H,M] -> bf16
#   host   S/sqrt(H), causal mask, softmax                  -> MX
#   mesh   O = P @ V                  [M,M]x[M,H] -> FP8 REQUANT, tiled, straight to the scratchpad
#   mesh   Y = O @ Wo                 [M,H]x[H,D] -> bf16   <- O and its scales read IN PLACE
#   host   out = h_pre + Y
#
# The last seam is the point of this kernel: no host op sits between `P@V` and `O@Wo`, so the
# intermediate never leaves the device. The requantizer writes O into the scratchpad in the
# operand-A tiled layout and its E8M0 codes into the act-scale window, and o_proj reads both where
# they already are. That is the one place a real attention layer can use the chain path, and it is
# why O is requantized to FP8 here while every other intermediate comes back as BF16.


def _softmax_causal_bf16(S_bf16: np.ndarray, head_dim: int) -> np.ndarray:
    """1/sqrt(H), causal mask, row softmax -- in fp32 over the values the mesh actually produced."""
    return softmax_causal(S_bf16.astype(np.float32) / np.sqrt(np.float32(head_dim)))


def build_attn(cap: dict) -> dict:
    eps = float(cap["meta_rms_eps"])
    h_pre, w_ln = cap["h_pre"], cap["w_in_ln"]
    Wq, Wk, Wv, Wo = cap["Wq"], cap["Wk"], cap["Wv"], cap["Wo"]
    cos, sin = cap["rope_cos"], cap["rope_sin"]
    M, D = h_pre.shape
    H = Wq.shape[1]
    print(f"  shape  M={M} D={D} H={H}   layer={int(cap['meta_layer'])} "
          f"head={int(cap['meta_head'])} (kv head {int(cap['meta_kv_head'])})")

    # --- host: RMSNorm ---
    xn = rmsnorm(h_pre, w_ln, eps)
    xn_codes, xn_scales, xn_P = mx_quantize(xn, axis="row", f=FMT)

    # --- mesh: the three projections, Xn resident ---
    qkv = {}
    for name, W in (("Q", Wq), ("K", Wk), ("V", Wv)):
        w_codes, w_scales, w_P = mx_quantize(W, axis="col", f=FMT)
        qkv[name] = dict(codes=w_codes, scales=w_scales,
                         out=mesh(xn_P, xn_scales, w_P, w_scales))
    print(f"  mesh   Q,K,V {qkv['Q']['out'].shape} |max|="
          f"{np.abs(qkv['Q']['out']).max():.4g},{np.abs(qkv['K']['out']).max():.4g},"
          f"{np.abs(qkv['V']['out']).max():.4g}")

    # --- host: RoPE, then the operands for S = Q @ K^T ---
    q_rope = rope(qkv["Q"]["out"], cos, sin)
    k_rope = rope(qkv["K"]["out"], cos, sin)
    q_codes, q_scales, q_P = mx_quantize(q_rope, axis="row", f=FMT)          # A: [M][H], [M][H/32]
    kt = np.ascontiguousarray(k_rope.T)                                     # [H][M]
    kt_codes, kt_scales, kt_P = mx_quantize(kt, axis="col", f=FMT)           # B: [H][M], [H/32][M]

    # --- mesh: the scores ---
    S_bf16 = mesh(q_P, q_scales, kt_P, kt_scales)

    # --- host: scale, mask, softmax; V becomes a B operand ---
    P = _softmax_causal_bf16(S_bf16, H)
    p_codes, p_scales, p_P = mx_quantize(P, axis="row", f=FMT)               # A: [M][M], [M][M/32]
    v_codes, v_scales, v_P = mx_quantize(qkv["V"]["out"], axis="col", f=FMT)  # B: [M][H], [M/32][H]

    # --- mesh: O = P @ V, requantized to FP8 by the hardware (this is the resident operand) ---
    O_bf16 = mesh(p_P, p_scales, v_P, v_scales)
    o_codes, o_scales, o_P = requant(O_bf16, FMT)                        # [M][H], [M][H/32]
    print(f"  mesh   O = P@V requant: peak code 0x{int(np.max(o_codes & 0x7F)):02X}, "
          f"E8M0 {int(o_scales.min())}..{int(o_scales.max())}")

    # --- mesh: o_proj, reading O and its scales in place ---
    wo_codes, wo_scales, wo_P = mx_quantize(Wo, axis="col", f=FMT)
    Y_bf16 = mesh(o_P, o_scales, wo_P, wo_scales)

    ref = cap["ref_attn"]
    rel = float(np.linalg.norm(Y_bf16 - ref) / np.linalg.norm(ref))
    print(f"  grade  MX chain vs fp32 reference: rel_fro = {100 * rel:.4f}%")

    return dict(M=M, D=D, H=H, eps=eps, rel=rel, h_pre=h_pre, w_ln=w_ln, cos=cos, sin=sin,
                xn_codes=xn_codes, xn_scales=xn_scales,
                qkv=qkv, q_rope=q_rope, k_rope=k_rope,
                q_codes=q_codes, q_scales=q_scales,
                kt_codes=kt_codes, kt_scales=kt_scales,
                S_bf16=S_bf16, P=P, p_codes=p_codes, p_scales=p_scales,
                v_codes=v_codes, v_scales=v_scales,
                O_bf16=O_bf16, o_codes=o_codes, o_scales=o_scales,
                wo_codes=wo_codes, wo_scales=wo_scales,
                Y_bf16=Y_bf16, ref=ref)


def _f32_rows(a: np.ndarray) -> str:
    """fp32 bit patterns, as C initializer rows. Used where BF16 would not be lossless."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ",\n".join("    { " + ", ".join("0x%08x" % int(v) for v in row) + " }" for row in u)


def emit_attn(cap: dict, d: dict, tag: str = "") -> Path:
    M, D, H = d["M"], d["D"], d["H"]
    GD, GH, GM = D // BLOCK, H // BLOCK, M // BLOCK
    path = DATA / f"llama_attn{tag}.h"
    guard = f"INCLUDE_LLAMA_ATTN{tag.upper()}_H"
    r = G._rows
    b = G.bf16_bits
    with open(path, "w") as fh:
        fh.write(STAMP + PREC + "\n" + f"""// GENERATED by mx/transformer/gen_transformer.py attn -- do not edit by hand.
//
// A REAL TinyLlama attention head, back to back, at llama dimensions. Captured from one real
// forward pass by mx/transformer/capture.py: layer {int(cap['meta_layer'])},
// query head {int(cap['meta_head'])} of {int(cap['meta_n_heads'])} (GQA kv head
// {int(cap['meta_kv_head'])} of {int(cap['meta_n_kv_heads'])}), {M} real tokens of wikitext2,
// {_hidden_note(cap, D)}. Quantized as mx_host.h does (block 32, {FMT.name}); mesh goldens from
// fp8_matmul_model.tiled_matmul_hwlike at the datapath's own precision schedule.
//
//   host   xn = rmsnorm(h_pre, w_in_ln)      -> MX
//   mesh   Q,K,V = Xn @ Wq/Wk/Wv   [{M},{D}]x[{D},{H}] -> bf16   (Xn resident for all three)
//   host   RoPE on Q and K, and the K TRANSPOSE (the MX loop ignores the transpose bits)
//   mesh   S = Q @ K^T             [{M},{H}]x[{H},{M}] -> bf16
//   host   S/sqrt({H}), causal mask, softmax -> MX
//   mesh   O = P @ V               [{M},{M}]x[{M},{H}] -> FP8 requant, TILED, in the scratchpad
//   mesh   Y = O @ Wo              [{M},{H}]x[{H},{D}] -> bf16, O read IN PLACE
//   host   out = h_pre + Y
//
{_exactness_note(cap, D, "Q/K/V", int(cap['meta_n_heads']))}
// The MX chain modelled here lands at rel_fro {100 * d['rel']:.4f}% of that fp32 reference.
#ifndef {guard}
#define {guard}

#include <stdint.h>

#define LLAMA_M   {M}      // tokens (also the causal context)
#define LLAMA_D   {D}      // {_d_comment(cap, D)}
#define LLAMA_H   {H}      // head dim
#define LLAMA_GD  {GD}      // D / 32
#define LLAMA_GH  {GH}      // H / 32
#define LLAMA_GM  {GM}      // M / 32
#define LLAMA_RMS_EPS {d['eps']:.10g}f

// ---- host inputs ----
static const uint16_t H_PRE_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(bf16_exact(d['h_pre'], 'h_pre'), 4)}
}};

static const uint16_t W_IN_LN_BF16[LLAMA_D] __attribute__((aligned(64))) = {{
    {", ".join("0x%04x" % int(v) for v in bf16_exact(d['w_ln'], 'w_in_ln'))}
}};

// The model's own rotary tables for these positions, as fp32 bit patterns -- transformers computes
// them in fp32 and they need not be exactly BF16, so they are not forced through it.
static const uint32_t ROPE_COS_F32[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{_f32_rows(d['cos'])}
}};

static const uint32_t ROPE_SIN_F32[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{_f32_rows(d['sin'])}
}};

// ---- mesh operands: the four projection weights ----
static const uint8_t WQ_IN[LLAMA_D][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['Q']['codes'], 2)}
}};

static const uint8_t WQ_SCALES_COL[LLAMA_GD][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['Q']['scales'], 2)}
}};

static const uint8_t WK_IN[LLAMA_D][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['K']['codes'], 2)}
}};

static const uint8_t WK_SCALES_COL[LLAMA_GD][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['K']['scales'], 2)}
}};

static const uint8_t WV_IN[LLAMA_D][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['V']['codes'], 2)}
}};

static const uint8_t WV_SCALES_COL[LLAMA_GD][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['qkv']['V']['scales'], 2)}
}};

static const uint8_t WO_IN[LLAMA_H][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['wo_codes'], 2)}
}};

static const uint8_t WO_SCALES_COL[LLAMA_GH][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['wo_scales'], 2)}
}};

// ---- goldens for the HOST stages (reported, not a pass criterion) ----
static const uint8_t XN_CODES[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(d['xn_codes'], 2)}
}};

static const uint8_t XN_SCALES_ROW[LLAMA_GD][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['xn_scales'].T, 2)}
}};

// Q after RoPE, as the mesh's A operand.
static const uint8_t Q_CODES[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['q_codes'], 2)}
}};

static const uint8_t Q_SCALES_ROW[LLAMA_GH][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['q_scales'].T, 2)}
}};

// K after RoPE AND transposed, as the mesh's B operand: [H][M], scales [H/32][M].
static const uint8_t KT_IN[LLAMA_H][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['kt_codes'], 2)}
}};

static const uint8_t KT_SCALES_COL[LLAMA_GH][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['kt_scales'], 2)}
}};

// The softmax output, as the mesh's A operand.
static const uint8_t P_CODES[LLAMA_M][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['p_codes'], 2)}
}};

static const uint8_t P_SCALES_ROW[LLAMA_GM][LLAMA_M] __attribute__((aligned(64))) = {{
{r(d['p_scales'].T, 2)}
}};

// V as the mesh's B operand: blocked along the token axis, one scale per (group, head-dim column).
static const uint8_t V_IN[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['v_codes'], 2)}
}};

static const uint8_t V_SCALES_COL[LLAMA_GM][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['v_scales'], 2)}
}};

// ---- goldens for the MESH stages: bit-exact, given the operand codes above ----
static const uint16_t Q_OUT_BF16[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(b(d['qkv']['Q']['out']), 4)}
}};

static const uint16_t K_OUT_BF16[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(b(d['qkv']['K']['out']), 4)}
}};

static const uint16_t V_OUT_BF16[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(b(d['qkv']['V']['out']), 4)}
}};

static const uint16_t S_OUT_BF16[LLAMA_M][LLAMA_M] __attribute__((aligned(64))) = {{
{r(b(d['S_bf16']), 4)}
}};

// O = P @ V as the REQUANTIZER emits it: FP8 codes plus one E8M0 byte per row per 32 output
// columns. These are what must be resident in the scratchpad and in the act-scale window for
// o_proj to read them in place -- C1_out / C1_scales_out in matmul_tiled_fp8_64x64_chain.c terms.
static const uint8_t O_OUT[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(d['o_codes'], 2)}
}};

static const uint8_t O_SCALES_OUT[LLAMA_M][LLAMA_GH] __attribute__((aligned(64))) = {{
{r(d['o_scales'], 2)}
}};

static const uint16_t O_OUT_BF16[LLAMA_M][LLAMA_H] __attribute__((aligned(64))) = {{
{r(b(d['O_bf16']), 4)}
}};

static const uint16_t Y_OUT_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(b(d['Y_bf16']), 4)}
}};

// ---- fp32 reference, truncated to this head exactly as the device is ----
static const uint16_t REF_ATTN_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(b(d['ref']), 4)}
}};

static const uint16_t REF_OUT_BF16[LLAMA_M][LLAMA_D] __attribute__((aligned(64))) = {{
{r(b(d['h_pre'] + d['ref']), 4)}
}};

#endif // {guard}
""")
    return path


def main() -> int:
    global PREC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", default=["mlp", "attn"], help="mlp, attn (default: both)")
    ap.add_argument("--capture", type=Path, required=True, help="layer capture .npz (capture.py)")
    ap.add_argument("--params", default=str(HERE.parent / "sample_params.yaml"),
                    help="hardware params YAML: the mesh precision the goldens are made at")
    ap.add_argument("--d", type=int, default=None, help="cut the hidden size to the first D features")
    ap.add_argument("--tag", default="", help="header name suffix, e.g. _d256 -> llama_mlp_d256.h")
    a = ap.parse_args()
    precision.load(a.params)
    prod, acc = precision.for_dim(DIM)
    fmt = lambda p: "{" + ",".join(f"{{{e},{m}}}" for e, m in p) + "}"
    PREC = f"MESH_PROD_PRECISION {fmt(prod)} MESH_ACC_PRECISION {fmt(acc)}"

    with np.load(a.capture) as z:
        cap = {k: z[k] for k in z.files}
    cap["_path"], cap["meta_d_model_full"] = a.capture, cap["meta_d_model"]
    if a.d is not None:
        cap = slice_capture(cap, a.d)
    for target in a.targets:
        p = emit_mlp(cap, build_mlp(cap), a.tag) if target == "mlp" else emit_attn(cap, build_attn(cap), a.tag)
        print(f"wrote {p}  ({p.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
