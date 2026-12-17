import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_internvl2_model_module():
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / "simlingo" / "simlingo_training" / "models" / "encoder" / "internvl2_model.py",
        repo_root / "third_party" / "simlingo" / "simlingo_training" / "models" / "encoder" / "internvl2_model.py",
    ]
    mod_path = next((p for p in candidates if p.exists()), candidates[0])
    spec = importlib.util.spec_from_file_location("simlingo_internvl2_model_phase3b", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == "<IMG_CONTEXT>"
        return 99


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class _FakePatchifier(torch.nn.Module):
    def __init__(self, n_tokens_per_call):
        super().__init__()
        self.n_tokens_per_call = list(n_tokens_per_call)
        self.i = 0

    def forward(self, images, ego_state=None, target_points=None, rho=1.0):
        b = images.shape[0]
        n = self.n_tokens_per_call[self.i]
        self.i += 1
        return (torch.full((b, n, 4), float(n), dtype=torch.float32), None, {"num_tokens": n})


def _make_inst(n_tokens_per_call):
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
    inst._m2_patchifier = _FakePatchifier(n_tokens_per_call=n_tokens_per_call)
    inst.m2_rho = 0.7
    inst.m2_selection_mode = "legacy_budgeted_topk"
    inst.m2_decision_head_arch = "legacy_global"
    inst.m2_return_projected_tokens = True
    inst._last_visual_token_counts = None
    return inst


def test_adaptive_compaction_different_visual_counts_same_batch():
    # sample0: 2 tiles * 2 tokens = 4 visual tokens; sample1: 2 tiles * 1 token = 2 visual tokens
    inst = _make_inst([2, 1])  # per patchifier call (per tile) returns n tokens for batch
    BS, T, NP, C, H, W = 2, 1, 2, 3, 8, 8
    pixel_values = torch.randn(BS, T, NP, C, H, W)
    # budget 6 placeholders each
    input_ids = torch.tensor([
        [11, 99, 99, 99, 99, 99, 99, 22],
        [33, 99, 99, 99, 99, 99, 99, 44],
    ], dtype=torch.long)
    emb = torch.zeros((2, 8, 4), dtype=torch.float32)
    emb[0, 0, 0] = 11; emb[0, 7, 0] = 22
    emb[1, 0, 0] = 33; emb[1, 7, 0] = 44
    adaptor = {
        "language_inputs": emb.clone(),
        "language_inputs_embeds": emb.clone(),
        "language_attention_mask": torch.ones((2, 8), dtype=torch.long),
        "language_loss_mask": torch.tensor([[0,1,1,1,1,1,1,0],[0,1,1,1,1,1,1,0]], dtype=torch.long),
        "language_position_ids": torch.arange(8).unsqueeze(0).repeat(2, 1),
        "language__ids": input_ids.clone(),
        "language_inputs_ids": input_ids.clone(),
        "inputs": torch.zeros((2, 8, 4), dtype=torch.float32),
        "inputs_embeds": torch.zeros((2, 8, 4), dtype=torch.float32),
        "perm": torch.zeros((2, 2), dtype=torch.long),
    }
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, inputs_embeds=emb.clone(), placeholder_values=[{}, {}], wp_encoder=None)
    e = out["language_inputs"]
    # max kept length = 1 + 4 + 1 = 6 (sample0), sample1 kept 1+2+1=4 then padded to 6
    assert e.shape == (2, 6, 4)
    assert out["language_attention_mask"].shape == (2, 6)
    assert out["language_position_ids"].shape == (2, 6)
    # sample0: text, 4 visual (value 2.0), text
    assert e[0,0,0].item() == 11
    assert torch.allclose(e[0,1:5], torch.full((4,4), 2.0))
    assert e[0,5,0].item() == 22
    assert out["language_attention_mask"][0].tolist() == [1,1,1,1,1,1]
    assert out["language_position_ids"][0].tolist() == [0,1,2,3,4,5]
    # sample1: text, 2 visual (value 1.0), text, pad
    assert e[1,0,0].item() == 33
    assert torch.allclose(e[1,1:3], torch.full((2,4), 1.0))
    assert e[1,3,0].item() == 44
    assert out["language_attention_mask"][1].tolist() == [1,1,1,1,0,0]
    assert out["language_position_ids"][1].tolist() == [0,1,2,3,0,0]
    assert torch.allclose(e[1,4:], torch.zeros((2,4)))
