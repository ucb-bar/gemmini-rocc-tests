#!/usr/bin/env python3
"""Capture one decoder layer for the transformer kernels: activations, weights, RoPE tables, fp32 references.

    h_pre      [S][D]     residual stream entering the layer (attention's input)
    h_mid      [S][D]     residual stream after attention (the MLP's input)
    w_in_ln    [D]        input_layernorm weight
    w_post_ln  [D]        post_attention_layernorm weight
    Wq,Wk,Wv   [D][H]     one query head and its GQA kv head, [in][out]
    Wo         [H][D]     o_proj columns for that head
    Wg,Wu      [D][F]     gate_proj / up_proj for neurons [n0, n0+F)
    Wd         [F][D]     down_proj for those neurons
    rope_cos   [S][H]     rotary tables for these positions
    rope_sin   [S][H]
    ref_mlp    [S][D]     fp32 reference of the sliced MLP
    ref_attn   [S][D]     fp32 reference of the head through its slice of o_proj

Two sources:
    --model <HuggingFace id>   one real forward pass over wikitext2 (needs torch, transformers, datasets; downloads)
    --random                   seeded random bf16 tensors of the given sizes (no download)

    ./capture.py --random --d 256 --h 64 --nf 128 --seq 64
    ./capture.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --layer 5 --nf 64 --seq 32
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

WIKITEXT2 = ("Salesforce/wikitext", "wikitext-2-raw-v1")


# --- fp32 references over the captured slice ------------------------------------------------------

def rmsnorm(h, w, eps):
    h = h.astype(np.float32)
    inv = 1.0 / np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return (h * inv * w.astype(np.float32)).astype(np.float32)


def silu(x):
    x = x.astype(np.float32)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[:, half:], x[:, :half]], axis=-1)
    return (x * cos + rot * sin).astype(np.float32)


def softmax_causal(s):
    S = s.shape[0]
    s = np.where(np.triu(np.ones((S, S), dtype=bool), k=1), -np.inf, s.astype(np.float32))
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def reference_mlp(t, eps):
    xn = rmsnorm(t["h_mid"], t["w_post_ln"], eps)
    return ((silu(xn @ t["Wg"]) * (xn @ t["Wu"])) @ t["Wd"]).astype(np.float32)


def reference_attn(t, eps):
    xn = rmsnorm(t["h_pre"], t["w_in_ln"], eps)
    q = rope(xn @ t["Wq"], t["rope_cos"], t["rope_sin"])
    k = rope(xn @ t["Wk"], t["rope_cos"], t["rope_sin"])
    s = (q @ k.T) / np.sqrt(np.float32(q.shape[-1]))
    return (softmax_causal(s) @ (xn @ t["Wv"]) @ t["Wo"]).astype(np.float32)


def rope_tables(seq, H, theta):
    inv = 1.0 / (theta ** (np.arange(0, H, 2, dtype=np.float64) / H))
    emb = np.concatenate([np.outer(np.arange(seq, dtype=np.float64), inv)] * 2, axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


# --- sources --------------------------------------------------------------------------------------

def bf16(x):
    """Round to the BF16 grid (RNE), kept as float32: the kernels take BF16 inputs."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def from_random(a):
    rng = np.random.default_rng(a.seed)
    D, H, F, S = a.d, a.h, a.nf, a.seq
    w = lambda *s: bf16(rng.standard_normal(s) * 0.02)
    t = {"h_pre": bf16(rng.standard_normal((S, D))), "h_mid": bf16(rng.standard_normal((S, D))),
         "w_in_ln": bf16(1 + 0.1 * rng.standard_normal(D)), "w_post_ln": bf16(1 + 0.1 * rng.standard_normal(D)),
         "Wq": w(D, H), "Wk": w(D, H), "Wv": w(D, H), "Wo": w(H, D), "Wg": w(D, F), "Wu": w(D, F), "Wd": w(F, D)}
    t["rope_cos"], t["rope_sin"] = rope_tables(S, H, 10000.0)
    meta = dict(model_id="random", layer=0, seq=S, head=0, kv_head=0, neuron0=0, nf=F, d_model=D, head_dim=H,
                n_heads=1, n_kv_heads=1, intermediate=F, rms_eps=1e-5)
    return t, meta


def from_model(a):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).eval()
    cfg = model.config
    D, H = cfg.hidden_size, cfg.hidden_size // cfg.num_attention_heads
    kv_head = a.head // (cfg.num_attention_heads // cfg.num_key_value_heads)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    ids = tok("\n\n".join(load_dataset(*WIKITEXT2, split="test")["text"]), return_tensors="pt").input_ids
    ids = ids[:, a.tok0:a.tok0 + a.seq]

    layer, grab = model.model.layers[a.layer], {}
    pre = lambda n: (lambda _m, x: grab.setdefault(n, x[0].detach()[0].float().cpu().numpy()))
    hs = [layer.register_forward_pre_hook(pre("h_pre")),
          layer.post_attention_layernorm.register_forward_pre_hook(pre("h_mid"))]
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()

    W = lambda m: m.weight.detach().float().cpu().numpy()
    q0, k0, n0, nf = a.head * H, kv_head * H, a.neuron0, a.nf
    sa, mlp = layer.self_attn, layer.mlp
    t = {"h_pre": grab["h_pre"], "h_mid": grab["h_mid"],
         "w_in_ln": W(layer.input_layernorm), "w_post_ln": W(layer.post_attention_layernorm),
         "Wq": W(sa.q_proj)[q0:q0 + H].T, "Wk": W(sa.k_proj)[k0:k0 + H].T, "Wv": W(sa.v_proj)[k0:k0 + H].T,
         "Wo": W(sa.o_proj)[:, q0:q0 + H].T, "Wg": W(mlp.gate_proj)[n0:n0 + nf].T,
         "Wu": W(mlp.up_proj)[n0:n0 + nf].T, "Wd": W(mlp.down_proj)[:, n0:n0 + nf].T}
    rp = getattr(cfg, "rope_parameters", None)
    theta = float(rp["rope_theta"]) if isinstance(rp, dict) and "rope_theta" in rp else float(getattr(cfg, "rope_theta", 1e4))
    t["rope_cos"], t["rope_sin"] = rope_tables(a.seq, H, theta)
    meta = dict(model_id=a.model, layer=a.layer, seq=a.seq, head=a.head, kv_head=kv_head, neuron0=n0, nf=nf,
                d_model=D, head_dim=H, n_heads=cfg.num_attention_heads, n_kv_heads=cfg.num_key_value_heads,
                intermediate=cfg.intermediate_size, rms_eps=float(cfg.rms_norm_eps))
    return {k: np.ascontiguousarray(v, np.float32) for k, v in t.items()}, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="HuggingFace model id (Llama-style)")
    src.add_argument("--random", action="store_true", help="seeded random tensors, no download")
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--head", type=int, default=0, help="query head; its GQA kv head is derived")
    ap.add_argument("--neuron0", type=int, default=0, help="first FFN neuron")
    ap.add_argument("--nf", type=int, default=64, help="FFN neurons (multiple of 32)")
    ap.add_argument("--seq", type=int, default=32, help="tokens (multiple of 32)")
    ap.add_argument("--tok0", type=int, default=0, help="first wikitext2 token (--model)")
    ap.add_argument("--d", type=int, default=256, help="hidden size (--random)")
    ap.add_argument("--h", type=int, default=64, help="head dim (--random)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True, help="output .npz")
    a = ap.parse_args()
    if a.nf % 32 or a.seq % 32:
        raise SystemExit("--nf and --seq must be multiples of 32 (the E8M0 block)")

    t, meta = from_random(a) if a.random else from_model(a)
    eps = float(meta["rms_eps"])
    t["ref_mlp"], t["ref_attn"] = reference_mlp(t, eps), reference_attn(t, eps)
    np.savez(a.out, **t, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
    print(f"wrote {a.out}  D={meta['d_model']} H={meta['head_dim']} F={a.nf} S={a.seq}")


if __name__ == "__main__":
    main()
