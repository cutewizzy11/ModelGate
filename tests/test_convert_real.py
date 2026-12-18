"""Interop tests against the real torch and safetensors libraries (skipped when not installed).

Each checkpoint is written by the real torch.save, converted by ModelGate WITHOUT importing torch
inside the converter, then read back with the official safetensors loader and compared.
"""
import os
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import load_file
except ImportError:                                                  # pragma: no cover
    torch = None

from modelgate import ConvertError, convert


@unittest.skipIf(torch is None, "torch and safetensors not installed")
class RealTorchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def p(self, name):
        return os.path.join(self.tmp.name, name)

    def roundtrip(self, state, name="m", **kw):
        torch.save(state, self.p(name + ".pt"))
        convert(self.p(name + ".pt"), self.p(name + ".safetensors"), **kw)
        return load_file(self.p(name + ".safetensors"))

    def test_state_dict_of_a_real_module(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 2))
        out = self.roundtrip(model.state_dict())
        ref = model.state_dict()
        self.assertEqual(set(out), {k for k, v in ref.items()})
        for k, v in ref.items():
            self.assertTrue(torch.equal(out[k], v), k)
            self.assertEqual(out[k].dtype, v.dtype)

    def test_dtypes_scalars_empty_and_views(self):
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        state = {
            "f16": torch.tensor([1.5, 2.5], dtype=torch.float16), "bf16": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
            "f64": torch.tensor([1.25], dtype=torch.float64), "i64": torch.tensor([-1, 2 ** 40]),
            "i8": torch.tensor([-3, 4], dtype=torch.int8), "u8": torch.tensor([200], dtype=torch.uint8),
            "flag": torch.tensor([True, False]), "scalar": torch.tensor(3.5), "empty": torch.zeros(0, 4),
            "row": base[1], "col": base[:, 1], "transposed": base.t(), "every_other": base[:, ::2],
        }
        out = self.roundtrip(state)
        for k, v in state.items():
            self.assertTrue(torch.equal(out[k], v), k)
            self.assertEqual(out[k].dtype, v.dtype, k)
            self.assertEqual(tuple(out[k].shape), tuple(v.shape), k)

    def test_checkpoint_dict_with_optimizer_state_picks_the_model(self):
        model = torch.nn.Linear(3, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        out = self.roundtrip({"epoch": 3, "model_state_dict": model.state_dict(), "optimizer": opt.state_dict()})
        self.assertEqual(set(out), {"weight", "bias"})

    def test_a_malicious_checkpoint_made_with_real_torch_is_refused(self):
        class Evil:
            def __reduce__(self):
                return os.system, ("echo pwned",)
        torch.save({"w": torch.zeros(2), "x": Evil()}, self.p("evil.pt"))
        with self.assertRaises(ConvertError) as cm:
            convert(self.p("evil.pt"), self.p("evil.safetensors"))
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(self.p("evil.safetensors")))


if __name__ == "__main__":
    unittest.main()
