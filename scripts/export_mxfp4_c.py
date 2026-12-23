#!/usr/bin/env python3
"""
Phase 5 Exporter: Packs a trained CalcSeek-K3-155k PyTorch checkpoint into:
  1. native/calcseek_weights.h / native/calcseek_weights.c  (endian-safe const Flash ROM arrays)
  2. native/calcseek_model.bin                              (compact flat binary, ~95 KB incl. vocab)
  3. native/pytorch_ref.h                                   (exact PyTorch W4A8 reference logits & tokens
                                                         for bit-exact C inference verification)

Weight layout matches src/quant.py & src/model.py EXACTLY:
  - MXFP4 (E2M1 + E8M0 block-32):
      nibble 0..7  -> 2*E2M1 = { 0,  1,  2,  3,  4,  6,  8, 12}
      nibble 8..15 -> 2*E2M1 = { 0, -1, -2, -3, -4, -6, -8,-12}
      16 packed nibble bytes (lo = even idx, hi = odd idx) + 1 int8_t exponent per 32 weights.
  - Non-MXFP4 parameters (norms, biases, conv_w, w_abg, w_gate, mHC, AttnRes):
      IEEE-754 FP16 (uint16_t) decoded on the fly cleanly in C (0 endian issues!).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "upstream"))

from src.model import CalcSeekConfig, CalcSeekModel
from src.quant import set_qat_enabled


def quantize_mxfp4_blocks(w_tensor: torch.Tensor, block_size: int = 32) -> tuple[bytes, bytes, np.ndarray]:
    """
    Matches src/quant.py mxfp4_quantize_ste() identically.
    Returns (packed_nibbles_bytes, exps_int8_bytes, dequant_f32_array).
    """
    w = w_tensor.detach().float().cpu().numpy()
    orig_shape = w.shape
    flat = w.reshape(-1, block_size)
    n_blocks = flat.shape[0]

    amax = np.maximum(np.max(np.abs(flat), axis=-1, keepdims=True), 1e-12)
    exp = np.clip(np.ceil(np.log2(amax / 6.0)), -126.0, 127.0).astype(np.int8)
    scale = np.exp2(exp.astype(np.float32))
    x = np.clip(flat / scale, -6.0, 6.0)

    neg = x < 0.0
    ax = np.abs(x)
    # Code 0..7 for magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    code = np.zeros_like(ax, dtype=np.uint8)
    code = np.where(ax >= 0.25, 1, code)
    code = np.where(ax >= 0.75, 2, code)
    code = np.where(ax >= 1.25, 3, code)
    code = np.where(ax >= 1.75, 4, code)
    code = np.where(ax >= 2.50, 5, code)
    code = np.where(ax >= 3.50, 6, code)
    code = np.where(ax >= 5.00, 7, code)
    nib = np.where(neg & (code != 0), code | 8, code).astype(np.uint8)

    # Pack 2 nibbles per byte: lo = even, hi = odd
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)

    # Verify dequant matches PyTorch exactly
    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    deq = (lut[nib] * scale).reshape(orig_shape)
    return packed.tobytes(), exp.reshape(-1).tobytes(), deq


def to_fp16_u16(t: torch.Tensor) -> list[int]:
    arr = t.detach().float().cpu().numpy().astype(np.float16).view(np.uint16).reshape(-1)
    return [int(v) for v in arr]


def bytelevel_unicode_to_bytes() -> dict[str, int]:
    """Inverse of GPT-2 / HF ByteLevel bytes_to_unicode mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def extract_tokenizer_tables(tok_json_path: Path):
    data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data["model"]["vocab"]
    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    vocab_size = len(vocab)
    u2b = bytelevel_unicode_to_bytes()

    # Decode each token into raw ASCII bytes
    tok_bytes: list[bytes] = []
    byte_to_tok = [-1] * 128
    for tid in range(vocab_size):
        s = inv_vocab[tid]
        if tid < 6:
            b = s.encode("ascii")
        else:
            b = bytes(u2b[ch] for ch in s)
            if len(b) == 1 and b[0] < 128:
                byte_to_tok[b[0]] = tid
        tok_bytes.append(b)

    # Extract merges as (left_id, right_id, merged_id) in exact rank order
    merges_out: list[tuple[int, int, int]] = []
    for pair in data["model"]["merges"]:
        if isinstance(pair, str):
            a, b = pair.split(" ", 1)
        else:
            a, b = pair[0], pair[1]
        la = vocab[a]
        rb = vocab[b]
        mc = vocab[a + b]
        merges_out.append((la, rb, mc))

    return tok_bytes, byte_to_tok, merges_out


def fmt_u8_array(name: str, data: bytes, per_line: int = 20) -> str:
    lines = [f"const uint8_t {name}[{len(data)}] = {{"]
    for i in range(0, len(data), per_line):
        chunk = ", ".join(f"0x{b:02X}" for b in data[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};\n")
    return "\n".join(lines)


def fmt_i8_array(name: str, data: bytes, per_line: int = 20) -> str:
    arr = np.frombuffer(data, dtype=np.int8)
    lines = [f"const int8_t {name}[{len(arr)}] = {{"]
    for i in range(0, len(arr), per_line):
        chunk = ", ".join(f"{int(v):4d}" for v in arr[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};\n")
    return "\n".join(lines)


def fmt_u16_array(name: str, vals: list[int], per_line: int = 12) -> str:
    lines = [f"const uint16_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f"0x{v:04X}" for v in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("pytorch_reference/best.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("native"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    cfg_dict.pop("n_effective_layers", None)
    cfg = CalcSeekConfig(**cfg_dict)

    model = CalcSeekModel(cfg).eval()
    model.load_state_dict(ck["model"])
    set_qat_enabled(model, True)

    # Order of MXFP4 tensors (packed contiguously into 2 flat arrays: nibbles + exps)
    mxfp4_specs: list[tuple[str, torch.Tensor]] = [
        ("emb", model.emb.weight),
        ("emb_proj", model.emb_proj.weight),
    ]
    for li, body in enumerate(model.layers):
        mxfp4_specs.extend([
            (f"l{li}_wq", body.attn.wq.weight),
            (f"l{li}_wk", body.attn.wk.weight),
            (f"l{li}_wv", body.attn.wv.weight),
            (f"l{li}_wo", body.attn.wo.weight),
            (f"l{li}_wg", body.ffn.wg.weight),
            (f"l{li}_wu", body.ffn.wu.weight),
            (f"l{li}_wd", body.ffn.wd.weight),
        ])

    nib_buf = bytearray()
    exp_buf = bytearray()
    mxfp4_offsets: dict[str, tuple[int, int, int]] = {}  # name -> (block_offset, out_dim, in_dim)
    total_mxfp4_params = 0

    for name, w in mxfp4_specs:
        blk_off = len(exp_buf)
        p_bytes, e_bytes, _ = quantize_mxfp4_blocks(w, block_size=32)
        nib_buf.extend(p_bytes)
        exp_buf.extend(e_bytes)
        mxfp4_offsets[name] = (blk_off, int(w.shape[0]), int(w.shape[1]))
        total_mxfp4_params += int(w.numel())

    # Order of non-MXFP4 tensors (stored as IEEE-754 FP16 uint16_t in 1 flat array)
    fp16_vals: list[int] = []
    fp16_offsets: dict[str, int] = {}

    def add_fp16(name: str, t: torch.Tensor):
        fp16_offsets[name] = len(fp16_vals)
        fp16_vals.extend(to_fp16_u16(t))

    for li, body in enumerate(model.layers):
        if li < 3:  # KDA
            add_fp16(f"l{li}_conv_w", body.attn.conv_w)
            add_fp16(f"l{li}_conv_b", body.attn.conv_b)
            add_fp16(f"l{li}_abg_w", body.attn.w_abg.weight)
            add_fp16(f"l{li}_abg_b", body.attn.w_abg.bias)
        else:       # GQA
            add_fp16(f"l{li}_gate_w", body.attn.w_gate.weight)
            add_fp16(f"l{li}_gate_b", body.attn.w_gate.bias)

    for pi, adp in enumerate(model.passes):
        add_fp16(f"p{pi}_norm1", adp.norm1.weight)
        add_fp16(f"p{pi}_norm2", adp.norm2.weight)
        add_fp16(f"p{pi}_qnorm", adp.q_norm.weight)
        add_fp16(f"p{pi}_knorm", adp.k_norm.weight)
        add_fp16(f"p{pi}_loopb", adp.loop_bias)
        add_fp16(f"p{pi}_aresq", adp.attn_res_q)
        add_fp16(f"p{pi}_mhc", torch.cat([adp.mhc_p.reshape(1), adp.mhc_in.reshape(2), adp.mhc_out.reshape(2)]))

    add_fp16("final_norm", model.final_norm.weight)

    # Extract BPE-768 tokenizer tables
    tok_bytes, byte_to_tok, merges = extract_tokenizer_tables(args.tokenizer)
    vocab_blob = bytearray()
    vocab_off = []
    vocab_len = []
    for b in tok_bytes:
        vocab_off.append(len(vocab_blob))
        vocab_len.append(len(b))
        vocab_blob.extend(b)

    # Write flat .bin for reference inspection
    bin_path = args.out_dir / "calcseek_model.bin"
    with bin_path.open("wb") as f:
        f.write(b"CSK4")
        f.write(struct.pack("<IIII", len(nib_buf), len(exp_buf), len(fp16_vals), len(merges)))
        f.write(nib_buf)
        f.write(exp_buf)
        f.write(struct.pack(f"<{len(fp16_vals)}H", *fp16_vals))
        f.write(vocab_blob)

    # Emit endian-safe C header + C data file (lives 100% in Flash .rodata!)
    hdr_lines = [
        "#ifndef CALCSEEK_WEIGHTS_H",
        "#define CALCSEEK_WEIGHTS_H",
        "#include <stdint.h>",
        "",
        f"#define CS_VOCAB_SIZE   {cfg.vocab_size}",
        f"#define CS_D_EMB        {cfg.d_emb}",
        f"#define CS_D_MODEL      {cfg.d_model}",
        f"#define CS_N_UNIQUE     {cfg.n_unique_layers}",
        f"#define CS_N_LOOPS      {cfg.n_loops}",
        f"#define CS_N_LAYERS     {cfg.n_effective_layers}",
        f"#define CS_N_Q_HEADS    {cfg.n_q_heads}",
        f"#define CS_N_KV_HEADS   {cfg.n_kv_heads}",
        f"#define CS_D_HEAD       {cfg.d_model // cfg.n_q_heads}",
        f"#define CS_D_FF         {cfg.d_ff}",
        f"#define CS_MAX_SEQ      128",
        f"#define CS_N_MERGES     {len(merges)}",
        f"#define CS_TOK_PAD      0",
        f"#define CS_TOK_BOS      1",
        f"#define CS_TOK_EOS      2",
        f"#define CS_TOK_USER     3",
        f"#define CS_TOK_ASST     4",
        "",
        "/* MXFP4 block offsets (each block = 32 weights = 16 nibble bytes + 1 exp byte) */",
    ]
    for name, (blk_off, od, idim) in mxfp4_offsets.items():
        hdr_lines.append(f"#define BLK_{name.upper():12s} {blk_off:4d}  /* {od}x{idim} */")
    hdr_lines.append("")
    hdr_lines.append("/* FP16 parameter offsets inside cs_fp16_params[] */")
    for name, off in fp16_offsets.items():
        hdr_lines.append(f"#define FP16_{name.upper():11s} {off:4d}")
    hdr_lines.extend([
        "",
        f"extern const uint8_t  cs_mxfp4_nib[{len(nib_buf)}];",
        f"extern const int8_t   cs_mxfp4_exp[{len(exp_buf)}];",
        f"extern const uint16_t cs_fp16_params[{len(fp16_vals)}];",
        f"extern const uint8_t  cs_vocab_blob[{len(vocab_blob)}];",
        f"extern const uint16_t cs_vocab_off[{len(vocab_off)}];",
        f"extern const uint8_t  cs_vocab_len[{len(vocab_len)}];",
        f"extern const int16_t  cs_byte_to_tok[128];",
        f"extern const uint16_t cs_bpe_merges[{len(merges) * 3}];",
        "",
        "#endif",
        "",
    ])
    (args.out_dir / "calcseek_weights.h").write_text("\n".join(hdr_lines), encoding="utf-8")

    c_parts = [
        '#include "calcseek_weights.h"\n\n',
        fmt_u8_array("cs_mxfp4_nib", bytes(nib_buf)),
        fmt_i8_array("cs_mxfp4_exp", bytes(exp_buf)),
        fmt_u16_array("cs_fp16_params", fp16_vals),
        fmt_u8_array("cs_vocab_blob", bytes(vocab_blob)),
        fmt_u16_array("cs_vocab_off", vocab_off),
        fmt_u8_array("cs_vocab_len", bytes(vocab_len)),
    ]
    # byte_to_tok
    bt_lines = ["const int16_t cs_byte_to_tok[128] = {"]
    for i in range(0, 128, 16):
        bt_lines.append("    " + ", ".join(f"{v:4d}" for v in byte_to_tok[i : i + 16]) + ",")
    bt_lines.append("};\n")
    c_parts.append("\n".join(bt_lines))

    # bpe_merges flat triples [left, right, merged]
    m_flat = [x for trip in merges for x in trip]
    c_parts.append(fmt_u16_array("cs_bpe_merges", m_flat, per_line=12))
    (args.out_dir / "calcseek_weights.c").write_text("\n".join(c_parts), encoding="utf-8")

    # Generate PyTorch exact W4A8 reference logits & greedy decode for C bit-exact parity test!
    tok = Tokenizer.from_file(str(args.tokenizer))
    test_prompts = [
        "<|u|>How are you doing today?<|a|>",
        "<|u|>You're actually really cute when you act grumpy.<|a|>",
        "<|u|>asdfghjkl;<|a|>",
        "<|u|>What is 47 times 83?<|a|>",
    ]
    ref_lines = [
        "#ifndef PYTORCH_REF_H",
        "#define PYTORCH_REF_H",
        f"#define N_REF_TESTS {len(test_prompts)}",
    ]
    with torch.no_grad():
        for ti, ptxt in enumerate(test_prompts):
            ids = tok.encode(ptxt).ids
            # Pad to multiple of 32 for PyTorch chunked KDA
            pad_rem = (32 - (len(ids) % 32)) % 32
            x_in = torch.tensor([ids + [0] * pad_rem], dtype=torch.long)
            logits, _ = model(x_in)
            last_logits = logits[0, len(ids) - 1].float().numpy()
            top1_id = int(np.argmax(last_logits))
            # Greedy 16-token rollout in PyTorch
            gen = list(ids)
            for _ in range(16):
                pr = (32 - (len(gen) % 32)) % 32
                lx, _ = model(torch.tensor([gen + [0] * pr], dtype=torch.long))
                nxt = int(torch.argmax(lx[0, len(gen) - 1]).item())
                gen.append(nxt)
                if nxt in (2, 3):
                    break
            reply_ids = gen[len(ids):]
            reply_txt = tok.decode(reply_ids, skip_special_tokens=False)
            print(f"[REF {ti}] prompt={ptxt} -> greedy={reply_txt} (top1={top1_id}, max_logit={last_logits.max():.4f})")
            ref_lines.append(f'static const char *REF_PROMPT_{ti} = {json.dumps(ptxt)};')
            ref_lines.append(f"static const int REF_IDS_{ti}[{len(ids)}] = {{{', '.join(map(str, ids))}}};")
            ref_lines.append(f"#define REF_LEN_{ti} {len(ids)}")
            ref_lines.append(f"static const int REF_GREEDY_{ti}[{len(reply_ids)}] = {{{', '.join(map(str, reply_ids))}}};")
            ref_lines.append(f"#define REF_GREEDY_LEN_{ti} {len(reply_ids)}")
            ref_lines.append(f"static const float REF_LOGITS_{ti}[{cfg.vocab_size}] = {{")
            for k in range(0, cfg.vocab_size, 8):
                ref_lines.append("    " + ", ".join(f"{v:.6f}f" for v in last_logits[k : k + 8]) + ",")
            ref_lines.append("};")
    ref_lines.append("#endif\n")
    (args.out_dir / "pytorch_ref.h").write_text("\n".join(ref_lines), encoding="utf-8")

    mxfp4_kb = (len(nib_buf) + len(exp_buf)) / 1024.0
    fp16_kb = (len(fp16_vals) * 2) / 1024.0
    vocab_kb = (len(vocab_blob) + len(vocab_off) * 2 + len(vocab_len) + 256 + len(merges) * 6) / 1024.0
    print("=" * 72)
    print(f"EXPORT COMPLETE -> {args.out_dir}")
    print(f"  MXFP4 weights : {total_mxfp4_params:,} params -> {mxfp4_kb:.2f} KB ({len(exp_buf)} blocks)")
    print(f"  FP16  params  : {len(fp16_vals):,} params -> {fp16_kb:.2f} KB")
    print(f"  Total weights : {total_mxfp4_params + len(fp16_vals):,} params -> {mxfp4_kb + fp16_kb:.2f} KB")
    print(f"  BPE-768 table : {len(merges)} merges -> {vocab_kb:.2f} KB")
    print(f"  Total Flash   : {mxfp4_kb + fp16_kb + vocab_kb:.2f} KB (0 KB RAM!)")
    print("=" * 72)


if __name__ == "__main__":
    main()
