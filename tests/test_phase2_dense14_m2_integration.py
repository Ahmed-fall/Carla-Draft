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
    spec = importlib.util.spec_from_file_location("simlingo_internvl2_model_phase2_test", mod_path)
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
    def __init__(self, img_context_id=999):
        self.additional_special_tokens_ids = [990]
    def convert_tokens_to_ids(self, token):
        return 999 if token == "<IMG_CONTEXT>" else 0


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class _FakeVisionEmbeddings(torch.nn.Module):
    def forward(self, pixel_values):
        # return [B, 1+N, D] simple deterministic embedding
        b = pixel_values.shape[0]
        n = 4
        d = 8
        out = torch.zeros(b, 1 + n, d)
        out[:, 0, 0] = 1.0  # CLS marker
        for i in range(n):
            out[:, 1 + i, 0] = float(i + 2)
        return out


class _FakeVisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = _FakeVisionEmbeddings()
    def forward(self, pixel_values=None, pixel_embeds=None, output_hidden_states=False, return_dict=True):
        # identity encoder; preserve CLS
        hs = pixel_embeds
        class _Out:
            last_hidden_state = hs
            hidden_states = [hs, hs]
        return _Out()


class _FakeMLP1(torch.nn.Module):
    def forward(self, x):
        # x [B,256,4096] -> [B,256,4] for easy test
        return x[..., :4]


class _FakeInternVLChatModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = _FakeVisionModel()
        self.mlp1 = _FakeMLP1()
        self.select_layer = -1
        self.downsample_ratio = 0.5
        self.ps_version = "v2"
        self.extract_feature_calls = 0
        self.pixel_shuffle_calls = 0
        self.config = type("Cfg", (), {"output_attentions": False, "output_hidden_states": False, "use_return_dict": True})()

    def extract_feature(self, pixel_values):
        self.extract_feature_calls += 1
        b = pixel_values.shape[0]
        return torch.full((b, 4, 4), 7.0)

    def pixel_shuffle(self, x, scale_factor=0.5):
        self.pixel_shuffle_calls += 1
        n, h, w, c = x.shape
        x = x.view(n, h, int(w * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
        x = x.permute(0, 2, 1, 3).contiguous()
        return x


def _make_inst(mode="vanilla"):
    m = _load_internvl2_model_module()
    inst = object.__new__(m.LingoInternVLModel)
    torch.nn.Module.__init__(inst)
    inst.model = _FakeInternVLChatModel()
    inst.processor = _FakeProcessor()
    inst.num_embeddings = 999999
    inst.use_global_img = False
    inst.vision_tokenizer_mode = mode
    inst._m2_dense_reference = None
    return inst


def test_default_mode_is_vanilla():
    inst = _make_inst(mode="vanilla")
    assert inst._get_vision_tokenizer_mode() == "vanilla"


def test_invalid_mode_rejected():
    inst = _make_inst(mode="bad_mode")
    with pytest.raises(ValueError) as exc:
        inst._get_vision_tokenizer_mode()
    assert "Unsupported vision_tokenizer_mode" in str(exc.value)


def test_vanilla_path_uses_original_extract_feature():
    inst = _make_inst(mode="vanilla")
    pv = torch.randn(2, 3, 8, 8)
    out = inst._extract_visual_features(pv)
    assert inst.model.extract_feature_calls == 1
    assert tuple(out.shape) == (2, 4, 4)
    assert torch.all(out == 7.0)


def test_dense14_path_does_not_call_extract_feature_and_uses_original_modules():
    inst = _make_inst(mode="dense14_m2")
    # craft input whose embeddings/pixel_shuffle produce deterministic shape [B,4,4]
    pv = torch.randn(2, 3, 8, 8)
    # monkeypatch embeddings to produce 1+16 tokens so 4x4 spatial grid works
    class _Emb(torch.nn.Module):
        def forward(self, pixel_values):
            b = pixel_values.shape[0]
            d = 16
            out = torch.zeros(b, 1 + 16, d)
            return out
    inst.model.vision_model.embeddings = _Emb()
    # mlp1 expects [...,C] after pixel shuffle; return first 4 dims
    class _MLP(torch.nn.Module):
        def forward(self, x):
            return x[..., :4]
    inst.model.mlp1 = _MLP()
    out = inst._extract_visual_features(pv)
    assert inst.model.extract_feature_calls == 0
    assert inst.model.pixel_shuffle_calls == 1
    assert tuple(out.shape) == (2, 4, 4)


def test_replace_placeholder_tokens_dense14_mode_still_inserts_per_sample():
    inst = _make_inst(mode="dense14_m2")
    # make dense14 return 2 tokens per tile, hidden 4
    class _Emb(torch.nn.Module):
        def forward(self, pixel_values):
            b = pixel_values.shape[0]
            # 1 CLS + 4 spatial tokens => 2x2 grid
            out = torch.zeros(b, 1 + 4, 4)
            # encode sample/tile identity in token values through embedding
            for i in range(b):
                out[i, 1:, 0] = float(i + 1)
            return out
    class _MLP(torch.nn.Module):
        def forward(self, x):
            return x.reshape(x.shape[0], -1, x.shape[-1])[..., :4]
    inst.model.vision_model.embeddings = _Emb()
    inst.model.mlp1 = _MLP()
    # override pixel shuffle to keep 2x2 -> 1x1? easier: make it identity on grid and return 4 tokens
    inst.model.pixel_shuffle = lambda x, scale_factor=0.5: x

    input_ids = torch.tensor([[999, 999, 999, 999, 1], [999, 999, 999, 999, 1]], dtype=torch.long)
    inputs_embeds = torch.zeros((2, 5, 4), dtype=torch.float32)
    inputs_embeds[0] = 100
    inputs_embeds[1] = 200
    adaptor = {
        "language_inputs": inputs_embeds.clone(),
        "language__ids": input_ids.clone(),
        "inputs": inputs_embeds.clone(),
        "inputs_mask": torch.ones((2, 5), dtype=torch.long),
        "perm": torch.zeros((2, 2), dtype=torch.long),
    }
    pixel_values = torch.randn(2, 1, 1, 3, 8, 8)  # [BS,T,NP,C,H,W], 1 tile => 4 tokens
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, placeholder_values=[], wp_encoder=None)
    emb = out["language_inputs"]
    assert torch.allclose(emb[0, :4, 0], torch.ones(4))
    assert torch.allclose(emb[1, :4, 0], torch.full((4,), 2.0))
    assert torch.all(emb[0, 4] == 100)
    assert torch.all(emb[1, 4] == 200)


@pytest.mark.skip(reason="Kaggle runtime required: real InternVL2 checkpoint/model")
def test_dense14_runtime_equivalence_against_vanilla_kaggle():
    """Kaggle/manual: load real InternVL2-1B, run vanilla vs dense14_m2 on same pixel_values, assert max abs diff <= tolerance."""
    pass
