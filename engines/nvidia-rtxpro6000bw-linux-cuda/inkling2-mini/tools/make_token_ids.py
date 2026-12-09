#!/usr/bin/env python3
"""Make token id files (JSON lists) with the tokenizer of the checkpoint, so that this engine and the reference
engines read the same ids.

Usage:
  make_token_ids.py --model-dir DIR --out IDS.json --chat "user text"           (chat template, generation prompt)
  make_token_ids.py --model-dir DIR --out IDS.json --text-file FILE [--skip N] [--tokens N]   (plain text)

The C++ tokenizer and chat template of the engine are a later step: stage 1 reads token id files.
This file is a measurement tool with no unit test (it needs the tokenizer files of the checkpoint).
"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat")
    ap.add_argument("--text-file")
    ap.add_argument("--skip", type=int, default=0, help="characters to skip at the start of the text file")
    ap.add_argument("--tokens", type=int, default=0, help="keep this number of tokens (0: all)")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if args.chat is not None:
        ids = tok.apply_chat_template([{"role": "user", "content": args.chat}], tokenize=True, add_generation_prompt=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
    elif args.text_file:
        text = open(args.text_file, encoding="utf-8").read()[args.skip:]
        if args.tokens:
            text = text[: args.tokens * 12]
        ids = tok(text, add_special_tokens=False)["input_ids"]
    else:
        ap.error("give --chat or --text-file")
    ids = [int(x) for x in ids]
    if args.tokens:
        ids = ids[: args.tokens]
    json.dump(ids, open(args.out, "w"))
    print(f"make_token_ids: {len(ids)} tokens -> {args.out}; first ids {ids[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
