"""Scoped key bias and action-attention capture for SimLingo's Qwen2 decoder."""

from contextlib import ExitStack, contextmanager

import torch


def attention_modules(model):
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2Attention,
        Qwen2FlashAttention2,
    )

    layers = [m for m in model.language_model.modules() if isinstance(m, Qwen2Attention)]
    if not layers or any(isinstance(m, Qwen2FlashAttention2) for m in layers):
        raise RuntimeError("Log-Bias and attention capture require Qwen2 eager or SDPA attention")
    return layers


def _causal_mask(hidden):
    length = hidden.shape[1]
    return torch.full((1, 1, length, length), torch.finfo(hidden.dtype).min,
                      device=hidden.device, dtype=hidden.dtype).triu(1)


@contextmanager
def key_bias(model, bias_fn):
    """Add a prompt-prefix bias without changing which keys each query can see."""
    previous_bias = None
    active = False

    def apply(_module, args, kwargs):
        nonlocal previous_bias, active
        bias = bias_fn()
        if bias is not previous_bias:
            active = bias is not None and bool(bias.count_nonzero())
            previous_bias = bias
        if not active:
            return
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        mask = kwargs.get("attention_mask")
        if mask is None:
            mask = _causal_mask(hidden)
        if mask.ndim != 4 or bias.numel() > mask.shape[-1]:
            raise ValueError("Expected a 4-D attention mask covering all biased prompt keys")
        biased = mask.clone()
        biased[..., :bias.numel()] += bias.to(biased)
        return args, {**kwargs, "attention_mask": biased}

    with ExitStack() as stack:
        for layer in attention_modules(model):
            stack.callback(layer.register_forward_pre_hook(apply, with_kwargs=True).remove)
        yield


class AttentionRecorder:
    def __init__(self):
        self.weights = []
        self.armed = False

    def arm(self):
        self.weights.clear()
        self.armed = True

    def enable(self, _module, args, kwargs):
        if self.armed:
            # SDPA can omit the mask for its fused causal kernel. Its eager fallback needs it.
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            mask = kwargs.get("attention_mask")
            if mask is None:
                mask = _causal_mask(hidden)
            return args, {**kwargs, "attention_mask": mask, "output_attentions": True}


@contextmanager
def capture_attention(model, *, query_count=None):
    """Capture one full decoder pass. Optionally retain only the final query rows on CPU."""
    recorder = AttentionRecorder()
    layers = attention_modules(model)

    def save(_module, _args, output):
        if recorder.armed:
            weights = output[1]
            if query_count is not None:
                weights = weights[..., -query_count:, :]
            recorder.weights.append(weights.detach().to(device="cpu", dtype=torch.float32, copy=True))
            recorder.armed = len(recorder.weights) < len(layers)

    with ExitStack() as stack:
        for layer in layers:
            stack.callback(layer.register_forward_pre_hook(recorder.enable, with_kwargs=True).remove)
            stack.callback(layer.register_forward_hook(save).remove)
        yield recorder
