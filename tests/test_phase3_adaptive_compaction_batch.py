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
    def __init__(self):
        # Must be above any test input id so wp_encoder special-token replacement is not triggered.
        self.additional_special_tokens_ids = [100000]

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
        self.call_count = 0
        self.call_batches = []
        self.call_n_tokens = []

    def forward(self, images, ego_state=None, target_points=None, rho=1.0):
        b = images.shape[0]
        self.call_batches.append(int(b))
        n = self.n_tokens_per_call[self.call_count]
        self.call_count += 1
        self.call_n_tokens.append(int(n))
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
    # 4 patchifier calls total (BS=2, NP=2 tiles each): (s0,t0)=2, (s0,t1)=2, (s1,t0)=1, (s1,t1)=1
    # => sample0 visual tokens = 4, sample1 visual tokens = 2. Placeholder budget = 6 per sample.
    inst = _make_inst([2, 2, 1, 1])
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
    out = inst.replace_placeholder_tokens(adaptor_dict=adaptor, pixel_values=pixel_values, inputs_embeds=None, placeholder_values=[{}, {}], wp_encoder=None)

    # Diagnostics / contract checks (derived from actual patchifier outputs + input ids)
    patchifier = inst._m2_patchifier
    assert patchifier.call_count == 4
    assert patchifier.call_batches == [1, 1, 1, 1]  # one tile per call
    calls_per_sample = NP
    derived_visual = [sum(patchifier.call_n_tokens[i * calls_per_sample:(i + 1) * calls_per_sample]) for i in range(BS)]
    assert derived_visual == [4, 2]  # from actual patchifier return values

    counts = inst._last_visual_token_counts
    assert isinstance(counts, list) and len(counts) == 2
    assert counts[0]["sample_index"] == 0
    assert counts[1]["sample_index"] == 1
    assert counts[0]["placeholders"] == 6
    assert counts[1]["placeholders"] == 6
    # actual visual tokens come from patchifier outputs
    assert counts[0]["visual_tokens"] == derived_visual[0]
    assert counts[1]["visual_tokens"] == derived_visual[1]
    # compaction triggered when visual < placeholders in adaptive_m2
    assert counts[0].get("compressed_placeholders") == counts[0]["placeholders"] - counts[0]["visual_tokens"]
    assert counts[1].get("compressed_placeholders") == counts[1]["placeholders"] - counts[1]["visual_tokens"]

    e = out["language_inputs"]
    # max kept length = 1 + 4 + 1 = 6 (sample0), sample1 kept 1+2+1=4 then padded to 6
    assert e.shape == (2, 6, 4)
    assert out["language_attention_mask"].shape == (2, 6)
    assert out["language_loss_mask"].shape == (2, 6)
    assert out["language_position_ids"].shape == (2, 6)
    assert out["language_inputs_ids"].shape == (2, 6)
    assert out["language__ids"].shape == (2, 6)
    # sample0: text, 4 visual (value 2.0 per call), text
    assert e[0, 0, 0].item() == 11
    assert torch.allclose(e[0, 1:3], torch.full((2, 4), 2.0))
    assert torch.allclose(e[0, 3:5], torch.full((2, 4), 2.0))
    assert e[0, 5, 0].item() == 22
    assert out["language_attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 1]
    # loss mask preserves original token masks: original idx7 (text token) was 0
    assert out["language_loss_mask"][0].tolist() == [0, 1, 1, 1, 1, 0]
    assert out["language_position_ids"][0].tolist() == [0, 1, 2, 3, 4, 5]
    # sample1: text, 2 visual (value 1.0 per call), text, pad
    assert e[1, 0, 0].item() == 33
    assert torch.allclose(e[1, 1:3], torch.full((2, 4), 1.0))
    assert e[1, 3, 0].item() == 44
    assert out["language_attention_mask"][1].tolist() == [1, 1, 1, 1, 0, 0]
    assert out["language_loss_mask"][1].tolist() == [0, 1, 1, 0, 0, 0]
    assert out["language_position_ids"][1].tolist() == [0, 1, 2, 3, 0, 0]
    assert torch.allclose(e[1, 4:], torch.zeros((2, 4)))
