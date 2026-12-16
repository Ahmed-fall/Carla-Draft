"""Tiny CPU stand-ins for SimLingo, built from SimLingo's own classes (third_party, pinned commit).

Real code used: DrivingModel.forward, LLM.forward/greedy_sample, AdaptorList, LanguageAdaptor,
DrivingAdaptor, WaypointInputAdaptor, LingoInternVLModel.replace_placeholder_tokens.
Replaced: the InternVL2-1B weights (random 2-layer Qwen2), the ViT (deterministic pooling) and the
tokenizer (character-level, same special tokens and id ordering as SimLingo's tokenizer).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Sequence, Union

import torch
from torch import nn

import pytest

from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable

try:
    ensure_simlingo_importable()
    import pytorch_lightning as pl  # noqa: E402
except (FileNotFoundError, ImportError):
    # Skips every test module that imports these fakes (same rule as tests/calibration, commit 8d89ab8).
    pytest.skip("SimLingo not found: clone third_party/simlingo (see README)", allow_module_level=True)
from simlingo_training.models.adaptors.adaptors import (  # noqa: E402
    AdaptorList,
    DrivingAdaptor,
    LanguageAdaptor,
    WaypointInputAdaptor,
)
from simlingo_training.models.driving import DrivingModel  # noqa: E402
from simlingo_training.models.encoder.internvl2_model import LingoInternVLModel  # noqa: E402
from simlingo_training.models.language_model.llm import LLM  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

TOKENS_PER_TILE = 4  # 2x2 pooled "patches" per tile -> 8 image tokens for 2 tiles
N_TILES = 2
NUM_IMAGE_TOKENS = TOKENS_PER_TILE * N_TILES
TILE_HW = 8  # tiny tiles for engine tests

CHAT_SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<img>", "</img>", "<IMG_CONTEXT>"]
SIMLINGO_ADDED = [
    "<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
    "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>",
]


class CharTokenizer:
    """Greedy longest-match tokenizer over characters plus a few merged pieces.

    Mirrors what the adapter relies on: __call__(text, add_special_tokens=False)["input_ids"],
    decode/batch_decode(skip_special_tokens=True), convert_tokens_to_ids, eos/pad ids and
    additional_special_tokens_ids ordered after every normal token.
    """

    def __init__(self, merges: Sequence[str] = ("ab",)) -> None:
        chars = list(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:,-/?<>|_\n")
        self.vocab: List[str] = chars + list(merges) + CHAT_SPECIALS + SIMLINGO_ADDED
        self.ids: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.special = set(CHAT_SPECIALS + SIMLINGO_ADDED)
        self.eos_token_id = self.ids["<|im_end|>"]
        self.pad_token_id = self.ids["<|endoftext|>"]
        self.additional_special_tokens_ids = [self.ids[t] for t in SIMLINGO_ADDED]
        self._by_len = sorted(self.vocab, key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.ids[token]

    def encode(self, text: str) -> List[int]:
        out, i = [], 0
        while i < len(text):
            for piece in self._by_len:
                if text.startswith(piece, i):
                    out.append(self.ids[piece])
                    i += len(piece)
                    break
            else:
                raise ValueError(f"Cannot tokenize {text[i]!r}")
        return out

    def __call__(self, text: Union[str, List[str]], add_special_tokens: bool = False, **_: object):
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        return {"input_ids": [self.encode(t) for t in text]}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        toks = [self.vocab[i] for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in self.special]
        return "".join(toks)

    def batch_decode(self, batch, skip_special_tokens: bool = False) -> List[str]:
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in batch]


class PoolingViT(nn.Module):
    """Stand-in for InternVL's extract_feature: [N, 3, H, W] -> [N, TOKENS_PER_TILE, hidden]."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(3, hidden)
        self.config = SimpleNamespace(output_attentions=False, output_hidden_states=False, use_return_dict=True)

    def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n, c, h, w = pixel_values.shape
        pooled = pixel_values.reshape(n, c, 2, h // 2, 2, w // 2).mean(dim=(3, 5))  # [N, 3, 2, 2]
        return self.proj(pooled.flatten(2).transpose(1, 2))  # [N, 4, hidden]


def build_tiny_simlingo(seed: int = 0, hidden: int = 32) -> tuple:
    """Return (model, tokenizer) where model is a real DrivingModel instance with tiny parts."""
    torch.manual_seed(seed)
    tok = CharTokenizer()

    qcfg = Qwen2Config(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        tie_word_embeddings=False, attn_implementation="eager",
    )
    llm = LLM.__new__(LLM)
    nn.Module.__init__(llm)
    llm.model = Qwen2ForCausalLM(qcfg).eval()
    llm.model.embed_tokens = llm.model.base_model.embed_tokens
    llm.variant = "tiny-test"
    llm.lora = False
    llm.hidden_size = hidden

    enc = LingoInternVLModel.__new__(LingoInternVLModel)
    nn.Module.__init__(enc)
    enc.model = PoolingViT(hidden)
    enc.processor = tok
    enc.use_global_img = False

    model = DrivingModel.__new__(DrivingModel)
    pl.LightningModule.__init__(model)
    model.processor = tok
    model.tokenizer = tok
    model.predict_language = True
    model.prediction = {}
    model.language_model = llm
    model.vision_model = SimpleNamespace(image_encoder=enc)
    model.enc_module = enc  # registered so .to()/.eval() reach the stand-in ViT
    model.adaptors = AdaptorList(
        language=LanguageAdaptor(llm),
        driving=DrivingAdaptor(hidden, predict_route_as_wps=True, speed_wps_mode="2d"),
    )
    model.wp_encoder = WaypointInputAdaptor(token_size=hidden, hidden_size=16, hidden_size2=16)
    return model.eval(), tok


class MptTemplate:
    """Minimal copy of InternVL's `internlm2-chat` Conversation (SeparatorStyle.MPT) semantics."""

    system_template = "<|im_start|>system\n{system_message}"
    system_message = "SYS"
    roles = ("<|im_start|>user\n", "<|im_start|>assistant\n")
    sep = "<|im_end|>"

    def __init__(self) -> None:
        self.messages: List[list] = []

    def append_message(self, role: str, message) -> None:
        self.messages.append([role, message])

    def get_prompt(self) -> str:
        ret = self.system_template.format(system_message=self.system_message) + self.sep
        for role, message in self.messages:
            ret += role + message + self.sep if message else role
        return ret


def get_conv_template(name: str) -> MptTemplate:
    assert name == "internlm2-chat"
    return MptTemplate()
