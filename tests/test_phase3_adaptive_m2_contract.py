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
    spec = importlib.util.spec_from_file_location("simlingo_internvl2_model_phase3_test", mod_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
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
    def __init__(self):
        self.additional_special_tokens_ids = [990]
    def convert_tokens_to_ids(self, token):
        return 999 if token == "<IMG_CONTEXT>" else 0

class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class _FakePatchifier(torch.nn.Module):
    def __init__(self, n_tokens=3):
        super().__init__()
        self.n_tokens = n_tokens
        self.calls = []
    def forward(self, images, ego_state=None, target_points=None, rho=1.0):
        self.calls.append({"shape": tuple(images.shape), "rho": rho})
        b = images.shape[0]
        # return projected 896-d tokens
        tokens = torch.ones((b, self.n_tokens, 8), dtype=torch.float32) * float(len(self.calls))
        return (tokens, torch.ones((b, self.n_tokens), dtype=torch.long), {"num_tokens": self.n_tokens})


def _make_inst():
    m = _load_internvl2_model_module()
    inst = object.__new__(m.LingoInternVLModel)
    torch.nn.Module.__init__(inst)
    inst.model = type("M", (), {})()
    inst.model.vision_model = type("V", (), {})()
    inst.model.mlp1 = object()
    inst.model.config = type("Cfg", (), {"output_attentions": False, "output_hidden_states": False, "use_return_dict": True})()
    inst.processor = _FakeProcessor()
    inst.num_embeddings = 999999
    inst.use_global_img = False
    inst.vision_tokenizer_mode = "adaptive_m2"
    inst._m2_dense_reference = None
    inst._m2_patchifier = _FakePatchifier(n_tokens=3)
    inst.m2_rho = 0.7
    inst.m2_selection_mode = "legacy_budgeted_topk"
    inst.m2_decision_head_arch = "legacy_global"
    inst.m2_return_projected_tokens = True
    inst._last_visual_token_counts = None
    return inst


def test_adaptive_mode_rejected_when_unknown():
    m = _load_internvl2_model_module()
    inst = object.__new__(m.LingoInternVLModel)
    torch.nn.Module.__init__(inst)
    inst.vision_tokenizer_mode = "bad"
    with pytest.raises(ValueError):
        inst._get_vision_tokenizer_mode()


def test_adaptive_mode_per_sample_variable_counts_and_no_leakage():
    inst = _make_inst()
    # 2 samples, 1 tile each, 3 tokens per tile => 3 placeholders per sample
    input_ids = torch.tensor([[999,999,999,1,1],[999,999,999,1,1]], dtype=torch.long)
    inputs_embeds = torch.zeros((2,5,8), dtype=torch.float32)
    inputs_embeds[0] = 100
    inputs_embeds[1] = 200
    adaptor = {
        "language_inputs": inputs_embeds.clone(),
        "language__ids": input_ids.clone(),
        "inputs": inputs_embeds.clone(),
        "inputs_mask": torch.ones((2,5), dtype=torch.long),
        "perm": torch.zeros((2,2), dtype=torch.long),
    }
    pixel_values = torch.randn(2,1,1,3,8,8)
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=None)
    emb = out["language_inputs"]
    # sample 0 got first call value 1, sample 1 got second call value 2
    assert torch.all(emb[0,:3] == 1.0)
    assert torch.all(emb[1,:3] == 2.0)
    assert torch.all(emb[0,3:] == 100)
    assert torch.all(emb[1,3:] == 200)
    assert inst._last_visual_token_counts[0]["visual_tokens"] == 3
    assert inst._last_visual_token_counts[1]["visual_tokens"] == 3


def test_adaptive_mode_overflow_mismatch_raises():
    """Visual tokens exceeding placeholder budget must still raise (cannot expand sequence safely)."""
    inst = _make_inst()
    # 5 placeholders but fake patchifier will produce only 3 visual tokens per sample by default;
    # make overflow by using 2 placeholders with 3 visual tokens.
    input_ids = torch.tensor([[999,999,1,1,1]], dtype=torch.long) # expects 2
    inputs_embeds = torch.zeros((1,5,8), dtype=torch.float32)
    adaptor = {
        "language_inputs": inputs_embeds.clone(),
        "language__ids": input_ids.clone(),
        "inputs": inputs_embeds.clone(),
        "inputs_mask": torch.ones((1,5), dtype=torch.long),
        "perm": torch.zeros((1,2), dtype=torch.long),
    }
    pixel_values = torch.randn(1,1,1,3,8,8)
    with pytest.raises(ValueError) as exc:
        inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=None)
    assert "sample 0" in str(exc.value)
    assert "placeholders=2" in str(exc.value)
    assert "visual_tokens=3" in str(exc.value)
