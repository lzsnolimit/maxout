#!/usr/bin/env python3
"""Measurement C: make the fixed token sequences (teacher-forced inputs).

21 sequences of 512..2048 tokens (7 from each of the three data files of baselines/data) and 3 sequences of
16,384 tokens (two from long_context_source.txt, one from pisub.json). The text is tokenised with tokenizer.json of the model, with no special tokens
and no chat template. Output: seqs.json {"tokenizer": ..., "seqs": [{"name", "source", "ids": [...]}, ...]}.

Usage: c_make_seqs.py DATA_DIR TOKENIZER_JSON OUT_JSON
"""
import hashlib
import json
import os
import sys

from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines"))
sys.path.insert(0, "/content/mx/baselines")
import bench_http  # noqa: E402  (window, chain_transcript, Data)

LENS = [512, 768, 1024, 1280, 1536, 1792, 2048]
LONG = 16384


def main():
    data_dir, tok_path, out_path = sys.argv[1:4]
    tok = Tokenizer.from_file(tok_path)
    data = bench_http.Data(data_dir)

    def cut(text, n):
        ids = tok.encode(text, add_special_tokens=False).ids
        assert len(ids) >= n, (len(ids), n)
        return ids[:n]

    # Agent sessions: the transcripts without the system prompt (9 of the 10 sessions have the same system
    # prompt; with it the sequences would be prefixes of each other). Sequence i starts with session i.
    transcripts, systems = [], []
    for chain in data.chains:
        system, transcript = bench_http.chain_transcript(chain, 400000)
        systems.append(system)
        transcripts.append(transcript)
    agent_text = ["\n\n".join(transcripts[i:] + transcripts[:i]) for i in range(len(transcripts))]
    agent_long = systems[0] + "\n\n" + agent_text[0]
    seqs = []
    for i, n in enumerate(LENS):
        seqs.append({"name": "corpus_%d_%d" % (i, n), "source": "realistic_mixed_corpus.txt",
                     "ids": cut(bench_http.window(data.corpus, 50021 * i + 997, n * 12), n)})
        seqs.append({"name": "source_%d_%d" % (i, n), "source": "long_context_source.txt",
                     "ids": cut(bench_http.window(data.source, 70001 * i + 313, n * 12), n)})
        seqs.append({"name": "agent_%d_%d" % (i, n), "source": "pisub.json",
                     "ids": cut(agent_text[(i + 1) % len(agent_text)][:n * 12], n)})
    # the corpus file is too short for 16,384 tokens: two windows of the source file are used
    seqs.append({"name": "source_long_%d" % LONG, "source": "long_context_source.txt",
                 "ids": cut(bench_http.window(data.source, len(data.source) // 5, LONG * 12), LONG)})
    seqs.append({"name": "source2_long_%d" % LONG, "source": "long_context_source.txt",
                 "ids": cut(bench_http.window(data.source, 3 * len(data.source) // 5, LONG * 12), LONG)})
    seqs.append({"name": "agent_long_%d" % LONG, "source": "pisub.json",
                 "ids": cut(agent_long[:LONG * 12], LONG)})
    # no sequence may be a prefix of another one (prefix cache of the server)
    for a in seqs:
        for b in seqs:
            assert a is b or a["ids"][:256] != b["ids"][:256], (a["name"], b["name"])
    for s in seqs:
        s["n"] = len(s["ids"])
        s["sha256"] = hashlib.sha256((",".join(map(str, s["ids"]))).encode()).hexdigest()[:16]
    with open(tok_path, "rb") as f:
        tok_sha = hashlib.sha256(f.read()).hexdigest()
    with open(out_path, "w") as f:
        json.dump({"tokenizer_json_sha256": tok_sha, "special_tokens": "none added", "seqs": seqs}, f)
    for s in seqs:
        print(s["name"], s["n"], s["sha256"], "max_id", max(s["ids"]))
    assert len({s["sha256"] for s in seqs}) == len(seqs)


if __name__ == "__main__":
    main()
