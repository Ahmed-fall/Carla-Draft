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
    spec = importlib.util.spec_from_file_location("simlingo_internvl2_model_phase3", mod_path)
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
    def __init__(self, n_tokens):
        super().__init__()
        self.n_tokens = n_tokens
        self.call_count = 0
        self.call_batches = []
        self.call_n_tokens = []

    def forward(self, images, ego_state=None, target_points=None, rho=1.0):
        b = images.shape[0]
        self.call_count += 1
        self.call_batches.append(int(b))
        self.call_n_tokens.append(int(self.n_tokens))
        return (torch.ones((b, self.n_tokens, 8), dtype=torch.float32), None, {"num_tokens": self.n_tokens})


def _make_inst(n_tokens):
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
    inst._m2_patchifier = _FakePatchifier(n_tokens=n_tokens)
    inst.m2_rho = 0.7
    inst.m2_selection_mode = "legacy_budgeted_topk"
    inst.m2_decision_head_arch = "legacy_global"
    inst.m2_return_projected_tokens = True
    inst._last_visual_token_counts = None
    return inst


def test_adaptive_mode_allows_fewer_visual_tokens_than_placeholder_budget():
    # 2 samples, 2 tiles each -> 2 patchifier calls returning 3 tokens each = 6 tokens per sample.
    # Prompt budget provides 8 placeholders per sample (extra budget). Encoder should compact away 2.
    inst = _make_inst(n_tokens=3)
    BS, T, NP, C, H, W = 2, 1, 2, 3, 448, 448
    pixel_values = torch.randn(BS, T, NP, C, H, W)
    input_ids = torch.tensor([
        [1, 99, 99, 99, 99, 99, 99, 99, 99, 2],
        [1, 99, 99, 99, 99, 99, 99, 99, 99, 3],
    ], dtype=torch.long)
    inputs_embeds = torch.zeros((2, 10, 8), dtype=torch.float32)
    # mark text tokens so we can verify ordering after compaction
    inputs_embeds[:, 0, 0] = 5
    inputs_embeds[:, 9, 0] = 7
    language_inputs = inputs_embeds.clone()
    adaptor_dict = {
        "language_inputs": language_inputs,
        "language_inputs_embeds": language_inputs.clone(),
        "language_attention_mask": torch.ones((2, 10), dtype=torch.long),
        "language_loss_mask": torch.ones((2, 10), dtype=torch.long),
        "language_position_ids": torch.arange(10).unsqueeze(0).repeat(2, 1),
        "language__ids": input_ids.clone(),
        "language_inputs_ids": input_ids.clone(),
        "inputs": torch.zeros((2, 10, 8), dtype=torch.float32),
        "inputs_embeds": torch.zeros((2, 10, 8), dtype=torch.float32),
        "perm": torch.zeros((2, 2), dtype=torch.long),
    }

    out = inst.replace_placeholder_tokens(
        adaptor_dict=adaptor_dict,
        pixel_values=pixel_values,
        inputs_embeds=None,
        placeholder_values=[{}, {}],
        wp_encoder=None,
    )

    # Diagnostics (from actual patchifier outputs / observed internal state)
    patchifier = inst._m2_patchifier
    assert patchifier.call_count == 4  # BS=2 samples * NP=2 tiles
    assert patchifier.call_batches == [1, 1, 1, 1]
    # derive visual tokens per sample from actual patchifier outputs
    # call order in _extract_visual_features_adaptive_m2: for b in samples: for tile in tiles
    calls_per_sample = NP
    derived_visual = [sum(patchifier.call_n_tokens[i * calls_per_sample:(i + 1) * calls_per_sample]) for i in range(BS)]
    assert derived_visual == [6, 6]

    counts = inst._last_visual_token_counts
    assert isinstance(counts, list) and len(counts) == 2
    assert counts[0]["placeholders"] == 8
    assert counts[1]["placeholders"] == 8
    assert counts[0]["visual_tokens"] == derived_visual[0]
    assert counts[1]["visual_tokens"] == derived_visual[1]
    # compaction condition should trigger (adaptive_m2 and visual < placeholders)
    assert counts[0].get("compressed_placeholders") == counts[0]["placeholders"] - counts[0]["visual_tokens"]
    assert counts[1].get("compressed_placeholders") == counts[1]["placeholders"] - counts[1]["visual_tokens"]

    emb = out["language_inputs"]
    # compacted length: 1 (text) + visual_tokens + 1 (text) = 8
    expected_len = 1 + derived_visual[0] + 1
    assert emb.shape == (BS, expected_len, 8)
    assert torch.allclose(emb[0, 1:1 + derived_visual[0]], torch.ones((derived_visual[0], 8)))
    assert torch.allclose(emb[1, 1:1 + derived_visual[1]], torch.ones((derived_visual[1], 8)))
    # text tokens preserved in order
    assert emb[0, 0, 0].item() == 5
    assert emb[0, expected_len - 1, 0].item() == 7
    # all sequence-aligned tensors must share compacted length
    for key in ["language_attention_mask", "language_loss_mask", "language_inputs_ids", "language__ids", "language_position_ids", "language_inputs", "language_inputs_embeds"]:
        assert out[key].shape[1] == expected_len, (key, out[key].shape)
    assert out["inputs"].shape[1] == expected_len
    assert out["inputs_embeds"].shape[1] == expected_len
    assert torch.equal(out["language_position_ids"][0], torch.arange(expected_len))
    assert torch.equal(out["language_position_ids"][1], torch.arange(expected_len))
