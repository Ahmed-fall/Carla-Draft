import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_internvl2_model_module():
    repo_root = Path(__file__).resolve().parents[1]
    # Prefer vendored self-contained copy; fall back to nested third_party/simlingo.
    candidates = [
        repo_root / "simlingo" / "simlingo_training" / "models" / "encoder" / "internvl2_model.py",
        repo_root / "third_party" / "simlingo" / "simlingo_training" / "models" / "encoder" / "internvl2_model.py",
    ]
    mod_path = next((p for p in candidates if p.exists()), candidates[0])
    spec = importlib.util.spec_from_file_location("simlingo_internvl2_model_phase1_test", mod_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Minimal stubs for imports used by the module.
    # transformers is not required for replace_placeholder_tokens tests.
    if "transformers" not in sys.modules:
        import types

        transformers_stub = types.ModuleType("transformers")
        class _AutoModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise RuntimeError("AutoModel.from_pretrained should not be called in this unit test")
        transformers_stub.AutoModel = _AutoModel
        sys.modules["transformers"] = transformers_stub
    spec.loader.exec_module(module)
    return module


class _FakeTokenizer:
    def __init__(self, img_context_id=999, additional_special_tokens_ids=None):
        self.img_context_token_id = img_context_id
        self.additional_special_tokens_ids = additional_special_tokens_ids or [990]
        self.convert_tokens_to_ids_calls = []

    def convert_tokens_to_ids(self, token):
        self.convert_tokens_to_ids_calls.append(token)
        if token == "<IMG_CONTEXT>":
            return self.img_context_token_id
        return 0


class _FakeProcessor:
    def __init__(self, img_context_id=999):
        self.tokenizer = _FakeTokenizer(img_context_id=img_context_id)


class _FakeInternVL2Model:
    def __init__(self, tokens_per_tile=256, hidden=8, dtype=torch.float32):
        self.tokens_per_tile = tokens_per_tile
        self.hidden = hidden
        self.dtype = dtype
        self.last_pixel_values_shape = None
        self.call_count = 0
        self.config = type("Cfg", (), {"output_attentions": False, "output_hidden_states": False, "use_return_dict": True})()

    def extract_feature(self, pixel_values):
        # pixel_values: [BS*NP, C, H, W]
        self.last_pixel_values_shape = tuple(pixel_values.shape)
        self.call_count += 1
        bs_np = pixel_values.shape[0]
        # deterministic per-tile features for leakage/mapping checks
        base = torch.arange(bs_np * self.tokens_per_tile * self.hidden, dtype=self.dtype).reshape(bs_np, self.tokens_per_tile, self.hidden)
        # encode tile index into first element so samples/tiles are distinguishable
        for i in range(bs_np):
            base[i, :, 0] = i + 1
        return base


class _FakeWPEncoder:
    class _MLP0:
        weight = torch.zeros(1)

    mlp = [_MLP0()]

    def __call__(self, coords):
        # not used in these tests
        return coords


def _make_module(tokens_per_tile=256, hidden=8, img_context_id=999):
    m = _load_internvl2_model_module()
    inst = object.__new__(m.LingoInternVLModel)
    torch.nn.Module.__init__(inst)
    inst.model = _FakeInternVL2Model(tokens_per_tile=tokens_per_tile, hidden=hidden)
    inst.processor = _FakeProcessor(img_context_id=img_context_id)
    inst.num_embeddings = 999999
    inst.use_global_img = False
    return inst


def _build_inputs(batch_size=2, seq_len=20, hidden=8, img_context_id=999, placeholders_per_sample=None):
    if placeholders_per_sample is None:
        placeholders_per_sample = [4, 4]
    assert len(placeholders_per_sample) == batch_size
    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    inputs_embeds = torch.zeros((batch_size, seq_len, hidden), dtype=torch.float32)
    # mark sample-specific base values to detect cross-sample leakage
    for b in range(batch_size):
        inputs_embeds[b] = 1000 * (b + 1)
        for i in range(placeholders_per_sample[b]):
            input_ids[b, 2 + i] = img_context_id
    adaptor_dict = {
        "language_inputs": inputs_embeds.clone(),
        "language__ids": input_ids.clone(),
        "inputs": inputs_embeds.clone(),
        "inputs_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        "perm": torch.zeros((batch_size, 2), dtype=torch.long),
    }
    return adaptor_dict


def test_replace_placeholder_tokens_per_sample_assignment_no_leakage():
    """Two samples, same NP/placeholder count: each sample gets only its own visual features."""
    inst = _make_module(tokens_per_tile=2, hidden=4, img_context_id=999)
    adaptor = _build_inputs(batch_size=2, seq_len=10, hidden=4, img_context_id=999, placeholders_per_sample=[4, 4])

    pixel_values = torch.randn(2, 1, 2, 3, 8, 8)  # [BS,T,NP,C,H,W], NP=2, tokens_per_tile=2 => 4 tokens/sample
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=_FakeWPEncoder())

    emb = out["language_inputs"]
    ids = out["language__ids"]
    # Sample 0 selected positions should contain tile features 1 and 2 (encoded in channel 0)
    sel0 = ids[0] == 999
    sel1 = ids[1] == 999
    assert sel0.sum().item() == 4
    assert sel1.sum().item() == 4
    assert torch.allclose(emb[0, sel0, 0], torch.tensor([1., 1., 2., 2.]))
    assert torch.allclose(emb[1, sel1, 0], torch.tensor([3., 3., 4., 4.]))
    # Non-selected positions remain sample-specific original values (no cross-sample leakage)
    assert torch.all(emb[0, ~sel0] == 1000)
    assert torch.all(emb[1, ~sel1] == 2000)
    # Final propagated inputs should also contain same per-sample result
    assert torch.allclose(out["inputs"][0], emb[0])
    assert torch.allclose(out["inputs"][1], emb[1])


def test_replace_placeholder_tokens_mismatch_raises_with_sample_and_counts():
    inst = _make_module(tokens_per_tile=2, hidden=4, img_context_id=999)
    # sample 1 expects 5 placeholders but visual provides 4 tokens
    adaptor = _build_inputs(batch_size=2, seq_len=10, hidden=4, img_context_id=999, placeholders_per_sample=[4, 5])
    pixel_values = torch.randn(2, 1, 2, 3, 8, 8)  # 4 visual tokens per sample

    with pytest.raises(ValueError) as exc:
        inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=_FakeWPEncoder())
    msg = str(exc.value)
    assert "sample 1" in msg
    assert "placeholders=5" in msg
    assert "visual_tokens=4" in msg


def test_replace_placeholder_tokens_no_truncation_fallback_on_mismatch():
    inst = _make_module(tokens_per_tile=2, hidden=4, img_context_id=999)
    adaptor = _build_inputs(batch_size=1, seq_len=10, hidden=4, img_context_id=999, placeholders_per_sample=[5])
    pixel_values = torch.randn(1, 1, 2, 3, 8, 8)  # 4 visual tokens
    original = adaptor["language_inputs"].clone()

    with pytest.raises(ValueError):
        inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=_FakeWPEncoder())
    # Ensure no partial assignment/truncation happened to the original tensor object.
    assert torch.equal(adaptor["language_inputs"], original)


def test_replace_placeholder_tokens_accepts_5d_input_fixed_np_vanilla():
    inst = _make_module(tokens_per_tile=2, hidden=4, img_context_id=999)
    adaptor = _build_inputs(batch_size=2, seq_len=10, hidden=4, img_context_id=999, placeholders_per_sample=[4, 4])
    pixel_values = torch.randn(2, 2, 3, 8, 8)  # [BS,NP,C,H,W] legacy 5D
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=_FakeWPEncoder())
    emb = out["language_inputs"]
    ids = out["language__ids"]
    assert torch.allclose(emb[0, ids[0] == 999, 0], torch.tensor([1., 1., 2., 2.]))
    assert torch.allclose(emb[1, ids[1] == 999, 0], torch.tensor([3., 3., 4., 4.]))


def test_replace_placeholder_tokens_rejects_ambiguous_4d_when_not_divisible():
    inst = _make_module(tokens_per_tile=2, hidden=4, img_context_id=999)
    adaptor = _build_inputs(batch_size=2, seq_len=10, hidden=4, img_context_id=999, placeholders_per_sample=[4, 4])
    # total tiles = 3, not divisible by batch size 2
    pixel_values = torch.randn(3, 3, 8, 8)
    with pytest.raises(ValueError) as exc:
        inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=_FakeWPEncoder())
    assert "Cannot infer per-sample tile count" in str(exc.value)
