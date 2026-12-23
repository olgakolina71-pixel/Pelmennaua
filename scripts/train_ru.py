from pathlib import Path
import argparse, subprocess, sys, shutil, json

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--run-name", default="ustm1_ru")
    p.add_argument("--preset", default="A4_kimi_kda_hybrid")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()
    trainer = UP / "scripts" / "train.py"
    if not trainer.exists(): raise SystemExit("Upstream trainer not found")
    cfg = ROOT / "artifacts" / "config_ru.json"
    tok = ROOT / "artifacts" / "tokenizer_ru.json"
    if not cfg.exists() or not tok.exists(): raise SystemExit("Russian tokenizer/config missing")
    source = trainer.read_text(encoding="utf-8")
    marker = "cfg = make_preset(args.preset)"
    if marker not in source: raise SystemExit("Upstream trainer interface changed; adaptation required")
    patched = source.replace(marker, marker + '\n    cfg.vocab_size = int(json.loads(Path("artifacts/config_ru.json").read_text(encoding="utf-8"))["vocab_size"])')
    if "import json" not in patched: patched = patched.replace("import argparse", "import argparse\nimport json", 1)
    trainer.write_text(patched, encoding="utf-8")
    cmd = [sys.executable, str(trainer), "--preset", args.preset, "--run-name", args.run_name,
           "--data-dir", str(ROOT / "data" / "shards_ru"), "--tokenizer", str(tok),
           "--out-dir", str(ROOT / "runs"), "--tokens", str(args.tokens),
           "--batch-size", str(args.batch_size), "--seq-len", str(args.seq_len)]
    if args.no_compile: cmd.append("--no-compile")
    subprocess.run(cmd, cwd=ROOT, check=True)
    run = ROOT / "runs" / args.run_name
    candidates = list(run.glob("best*.pt")) + list(run.glob("latest.pt"))
    if candidates: shutil.copy2(candidates[0], ROOT / "artifacts" / "ustm_ru.pt")
    else: raise SystemExit("Training finished but no checkpoint was found")
if __name__ == "__main__": main()
