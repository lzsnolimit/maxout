"""Shared fakes of the tests of tools/ and tools/meas/: a small numpy-backed torch, and a loader of tool files.

torch, vllm, transformers, tokenizers and safetensors do not exist on the development machine. The fake torch here
has only the operations that the tested files use, with the same results as torch for these inputs (FP32/FP64
arithmetic, BF16 as the high 16 bits of FP32). The test cases at the end of this file check the fake itself.
"""
import collections
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest

sys.dont_write_bytecode = True
ENGINE = pathlib.Path(__file__).resolve().parent.parent
TOOLS = ENGINE / "tools"
MEAS = TOOLS / "meas"
HOOK = MEAS / "hook"


def load(path, name):
    """Import a tool file as a new module object (no package, no cache entry in sys.modules)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# fake torch
# ---------------------------------------------------------------------------

class DType:
    def __init__(self, name, np_dtype):
        self.name, self.np = name, np_dtype

    def __repr__(self):
        return "torch." + self.name


BF16 = DType("bfloat16", np.float32)        # values are kept as FP32 numbers that BF16 can hold
DTYPES = {n: DType(n, d) for n, d in (("float32", np.float32), ("float64", np.float64), ("int16", np.int16),
                                       ("int32", np.int32), ("int64", np.int64), ("uint8", np.uint8),
                                       ("bool", np.bool_), ("float8_e4m3fn", np.float32))}
DTYPES["bfloat16"] = BF16
BY_NP = {np.dtype(np.float32): DTYPES["float32"], np.dtype(np.float64): DTYPES["float64"],
         np.dtype(np.int16): DTYPES["int16"], np.dtype(np.int32): DTYPES["int32"],
         np.dtype(np.int64): DTYPES["int64"], np.dtype(np.uint8): DTYPES["uint8"], np.dtype(np.bool_): DTYPES["bool"]}
TopK = collections.namedtuple("TopK", "values indices")


def bits_to_bf16(bits):
    """int16 BF16 bits -> FP32 values."""
    return (np.asarray(bits).astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_to_bits(vals):
    """FP32 values (exact in BF16) -> int16 bits."""
    return (np.ascontiguousarray(vals, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.int16)


def _arr(x):
    return x.a if isinstance(x, FT) else x


class FT:
    """A tensor: numpy array a and torch dtype."""

    def __init__(self, a, dtype=None):
        a = np.asarray(a)
        self.dtype = dtype if dtype is not None else BY_NP[a.dtype]
        self.a = a
        self.device = "cpu"

    # shape and access
    @property
    def shape(self):
        return self.a.shape

    def __len__(self):
        return len(self.a)

    def __getitem__(self, k):
        k = tuple(_arr(x) for x in k) if isinstance(k, tuple) else _arr(k)
        return FT(self.a[k], self.dtype)

    def __setitem__(self, k, v):
        self.a[_arr(k)] = _arr(v)

    def __int__(self):
        return int(self.a.reshape(-1)[0]) if self.a.size == 1 else int(self.a)

    def __float__(self):
        return float(self.a)

    def __bool__(self):
        return bool(self.a)

    def item(self):
        return self.a.item()

    # conversions
    def to(self, x):
        if isinstance(x, DType):
            if x is BF16:
                return FT(bits_to_bf16(bf16_to_bits(self.a.astype(np.float32))), BF16)
            return FT(self.a.astype(x.np), x)
        return self

    def float(self):
        return FT(self.a.astype(np.float32))

    def double(self):
        return FT(self.a.astype(np.float64))

    def long(self):
        return FT(self.a.astype(np.int64))

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], DType):
            d = shape[0]
            if d is BF16:
                assert self.dtype.name == "int16"
                return FT(bits_to_bf16(self.a), BF16)
            if d.name == "int16" and self.dtype is BF16:
                return FT(bf16_to_bits(self.a))
            return FT(self.a.view(d.np), d)
        return FT(self.a.reshape(shape), self.dtype)

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self.a.copy()

    def flatten(self):
        return FT(self.a.reshape(-1), self.dtype)

    def t(self):
        return FT(self.a.T, self.dtype)

    def new_full(self, shape, v):
        return FT(np.full(shape, v, dtype=self.a.dtype), self.dtype)

    # reductions
    def abs(self):
        return FT(np.abs(self.a), self.dtype)

    def amax(self, d):
        return FT(self.a.max(axis=d), self.dtype)

    def max(self):
        return FT(self.a.max(), self.dtype)

    def sum(self, d=None):
        r = self.a.sum(axis=d)
        return FT(r if self.a.dtype != np.bool_ else np.asarray(r, dtype=np.int64))

    def any(self, d):
        return FT(self.a.any(axis=d))

    def exp(self):
        return FT(np.exp(self.a), self.dtype)

    def argmax(self):
        return FT(np.asarray(int(np.argmax(self.a)), dtype=np.int64))

    def topk(self, k, dim=-1):
        idx = np.argsort(-self.a, axis=dim, kind="stable")
        idx = np.take(idx, np.arange(k), axis=dim)
        return TopK(FT(np.take_along_axis(self.a, idx, axis=dim), self.dtype), FT(idx.astype(np.int64)))

    # arithmetic
    def _op(self, o, f):
        r = f(self.a, _arr(o))
        return FT(r)

    def __sub__(self, o):
        return self._op(o, np.subtract)

    def __add__(self, o):
        return self._op(o, np.add)

    def __mul__(self, o):
        return self._op(o, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self._op(o, np.divide)

    def __matmul__(self, o):
        return self._op(o, np.matmul)

    def __eq__(self, o):
        return self._op(o, np.equal)

    def __ne__(self, o):
        return self._op(o, np.not_equal)

    def __invert__(self):
        return FT(~self.a)

    __hash__ = object.__hash__


class NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_torch(cuda=False):
    """A new fake torch module. t.calls counts the calls of the cuda functions."""
    t = types.ModuleType("torch")
    t.__version__ = "0.0-fake"
    for n, d in DTYPES.items():
        setattr(t, n, d)
    t.long = DTYPES["int64"]
    t.Tensor = FT
    t.calls = collections.Counter()

    def counted(name, ret=None):
        def f(*a, **k):
            t.calls[name] += 1
            return ret
        return f

    t.cuda = types.SimpleNamespace(is_available=lambda: cuda, synchronize=counted("synchronize"),
                                   set_per_process_memory_fraction=counted("fraction"),
                                   memory_allocated=lambda: 3 * 2**30, max_memory_allocated=lambda: 5 * 2**30,
                                   empty_cache=counted("empty_cache"))
    t.no_grad = NoGrad
    t.from_numpy = lambda a: FT(a)
    t.tanh = lambda x: FT(np.tanh(x.a))

    def log_softmax(x, d):
        m = x.a.max(axis=d, keepdims=True)
        return FT(x.a - m - np.log(np.exp(x.a - m).sum(axis=d, keepdims=True)))

    t.log_softmax = log_softmax
    t.zeros = lambda n, dtype=None, device=None: FT(np.zeros(n, dtype=(dtype or DTYPES["float32"]).np), dtype)
    t.zeros_like = lambda x: FT(np.zeros_like(x.a), x.dtype)
    t.equal = lambda a, b: a.shape == b.shape and bool(np.array_equal(a.a, b.a))
    t.stack = lambda xs: FT(np.stack([x.a for x in xs]), xs[0].dtype)
    t.tensor = lambda v, device=None, dtype=None: FT(np.asarray(v, dtype=(dtype or DTYPES["int64"]).np), dtype)
    t.topk = lambda x, k: x.topk(k)
    return t


# ---------------------------------------------------------------------------
# checks of the fake
# ---------------------------------------------------------------------------

def test_fake_bf16_bits_round_trip():
    vals = np.array([1.0, -2.5, 0.0078125, 3.0e38], dtype=np.float32)
    vals = bits_to_bf16(bf16_to_bits(vals))
    t = make_torch()
    h = t.from_numpy(bf16_to_bits(vals)).view(t.bfloat16)
    assert h.dtype is t.bfloat16
    assert np.array_equal(h.float().numpy(), vals)
    assert np.array_equal(h.view(t.int16).numpy(), bf16_to_bits(vals))
    assert t.from_numpy(np.array([1.0, 2.0], dtype=np.float32)).to(t.bfloat16).dtype is t.bfloat16


def test_fake_topk_softmax_and_reductions():
    t = make_torch()
    x = FT(np.array([[1.0, 3.0, 2.0, 3.0]], dtype=np.float32))
    top = x.topk(2, 1)
    assert top.indices.numpy().tolist() == [[1, 3]] and top.values.numpy().tolist() == [[3.0, 3.0]]
    p = t.log_softmax(x.double(), 1)
    assert abs(np.exp(p.numpy()).sum() - 1.0) < 1e-12
    b = FT(np.array([True, False, True]))
    assert int(b.sum()) == 2 and b.sum().dtype.name == "int64"
    assert x.view(2, 2).shape == (2, 2) and x.view(t.int32).dtype.name == "int32"
    assert x[0].argmax().view(1, 1).shape == (1, 1) and int(x[0].argmax()) == 1
    assert float(FT(np.float32(2.5))) == 2.5 and bool(FT(np.bool_(True)))
    assert (~(x == 3.0)).numpy().tolist() == [[True, False, True, False]] and (x != 3.0).numpy()[0, 0]
    assert t.equal(x, x) and not t.equal(x, x[:, :2])
    with t.no_grad():
        assert (2 * x + x - x).numpy().tolist() == [[2.0, 6.0, 4.0, 6.0]]
    for name in ("synchronize", "fraction", "empty_cache"):
        getattr(t.cuda, {"fraction": "set_per_process_memory_fraction"}.get(name, name))()
    assert t.calls == {"synchronize": 1, "fraction": 1, "empty_cache": 1}
    assert t.zeros(3).dtype.name == "float32" and t.zeros(3, dtype=t.bool).dtype is t.bool
    assert t.tensor([1, 2]).dtype.name == "int64" and len(t.tensor([1, 2])) == 2
    with pytest.raises(AssertionError):
        x.view(t.bfloat16)
