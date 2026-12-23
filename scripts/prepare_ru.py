import argparse, json, random
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ART = ROOT / "artifacts"
OUT = ROOT / "data" / "shards_ru"
SPECIAL = ["<|pad|>", "<|u|>", "<|a|>", "<|e|>"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--val-ratio", type=float, default=.02)
    args = ap.parse_args()
    texts = []
    for p in sorted(RAW.rglob("*.txt")):
        t = p.read_text(encoding="utf-8", errors="ignore")
        if t.strip(): texts.append(t)
    for p in sorted(RAW.rglob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                t = json.loads(line).get("text", "")
                if isinstance(t, str) and t.strip(): texts.append(t)
            except Exception:
                pass
    if not texts: raise SystemExit("No Russian training text found")
    random.Random(42).shuffle(texts)
    cut = max(1, int(len(texts) * (1 - args.val_ratio)))
    train_texts, val_texts = texts[:cut], texts[cut:] or texts[-1:]
    ART.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2,
        special_tokens=SPECIAL + ["<|unk|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(train_texts, trainer=trainer)
    tok.save(str(ART / "tokenizer_ru.json"))
    (ART / "config_ru.json").write_text(json.dumps({"vocab_size": tok.get_vocab_size(), "preset": "A4_kimi_kda_hybrid", "tokenizer": "tokenizer_ru.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
    import numpy as np
    def encode(items):
        ids = []
        for t in items: ids.extend(tok.encode(t).ids); ids.extend(tok.encode("\n").ids)
        return ids
    train_ids, val_ids = encode(train_texts), encode(val_texts)
    for old in OUT.glob("train_*.bin"): old.unlink()
    chunk = 2_000_000
    for i in range(0, len(train_ids), chunk):
        np.asarray(train_ids[i:i+chunk], dtype=np.uint16).tofile(OUT / f"train_{i//chunk:05d}.bin")
    for name in ("val_chat.bin", "val_prose.bin"):
        np.asarray(val_ids, dtype=np.uint16).tofile(OUT / name)
    print(f"Tokenizer {tok.get_vocab_size()} tokens; train {len(train_ids)} tokens; validation {len(val_ids)}")
if __name__ == "__main__": main()
