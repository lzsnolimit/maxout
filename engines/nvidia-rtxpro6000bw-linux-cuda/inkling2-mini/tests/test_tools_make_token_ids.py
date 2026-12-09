"""Unit tests of tools/make_token_ids.py with a fake transformers module (no checkpoint)."""
import json
import runpy
import sys
import types

import pytest

from test_meas_fakes import TOOLS

SCRIPT = str(TOOLS / "make_token_ids.py")


class Enc:
    """Like a transformers BatchEncoding: attribute and item access."""

    def __init__(self, ids):
        self.input_ids = ids

    def __getitem__(self, k):
        return getattr(self, k)


class FakeTok:
    calls = []
    chat_reply = None

    def __init__(self, d):
        self.dir = d

    @classmethod
    def from_pretrained(cls, d):
        cls.calls.append(("load", d))
        return cls(d)

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        self.calls.append(("chat", msgs, tokenize, add_generation_prompt))
        return self.chat_reply

    def __call__(self, text, add_special_tokens):
        self.calls.append(("text", text, add_special_tokens))
        return {"input_ids": [ord(c) for c in text]}


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    FakeTok.calls = []
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeTok))

    def go(*args, chat_reply=None):
        FakeTok.chat_reply = chat_reply
        out = tmp_path / "ids.json"
        monkeypatch.setattr(sys, "argv", ["make_token_ids.py", "--model-dir", "/m", "--out", str(out)] + list(args))
        with pytest.raises(SystemExit) as e:
            runpy.run_path(SCRIPT, run_name="__main__")
        text = capsys.readouterr()
        return e.value.code, (json.loads(out.read_text()) if out.exists() else None), text
    return go


@pytest.mark.parametrize("reply", [[7, 8, 9], {"input_ids": [7, 8, 9]}, Enc([7, 8, 9])])
def test_chat_template_reply_forms(run, reply):
    code, ids, text = run("--chat", "hi there", "--tokens", "2", chat_reply=reply)
    assert code == 0 and ids == [7, 8]
    assert FakeTok.calls == [("load", "/m"), ("chat", [{"role": "user", "content": "hi there"}], True, True)]
    assert "make_token_ids: 2 tokens ->" in text.out and "first ids [7, 8]" in text.out


def test_text_file_skip_and_token_limit(run, tmp_path):
    src = tmp_path / "t.txt"
    src.write_text("abcdefghijklmnopqrstuvwxyz" * 3, encoding="utf-8")
    code, ids, _ = run("--text-file", str(src), "--skip", "2", "--tokens", "3")
    assert code == 0 and ids == [ord("c"), ord("d"), ord("e")]
    # the text is cut to tokens x 12 characters before the tokenizer, without special tokens
    assert FakeTok.calls[1] == ("text", ("abcdefghijklmnopqrstuvwxyz" * 3)[2:2 + 36], False)


def test_text_file_all_tokens(run, tmp_path):
    src = tmp_path / "t.txt"
    src.write_text("xyz", encoding="utf-8")
    code, ids, _ = run("--text-file", str(src))
    assert code == 0 and ids == [ord("x"), ord("y"), ord("z")]


def test_no_input_is_a_usage_error(run):
    code, ids, text = run()
    assert code == 2 and ids is None and "give --chat or --text-file" in text.err


def test_import_runs_nothing(run):
    from test_meas_fakes import load
    mod = load(SCRIPT, "make_token_ids_t")
    assert callable(mod.main) and FakeTok.calls == []
