"""Vanilla SimLingo behind the AuditModel protocol (Phase 0).

Everything model-side calls SimLingo's own modules at the pinned commit; nothing in
third_party is modified. Line references are to third_party/simlingo (see docs/m5/step0_recon.md).

- prepare():       training-loader preprocessing (dataset_base.py:457-467, no JPEG re-encode),
                   SimLingo's dynamic_preprocess/build_transform, and the agent's CoT prompt
                   (agent_simlingo.py:535, 564-640).
- generate():      the same calls as DrivingModel.forward (driving.py:119-176): greedy_sample,
                   then the 30 action queries and one full forward.
- teacher_force(): puts a given commentary where generated text would be (prompt + commentary
                   ids [+ EOS]) and runs that same final forward. No sampling anywhere.
"""

from __future__ import annotations

import importlib.util
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from drivesplit.budget import VIT_TOKENS_PER_TILE
from drivesplit.causal.adapters.base import Prepared, Rollout
from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable
from drivesplit.causal.types import Action

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
TARGET_POINT_TOKEN = "<TARGET_POINT>"
SIMLINGO_SPECIAL_TOKENS = [
    "<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
    "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>",
]  # agent_simlingo.py:159
TILE_SIZE = 448
MAX_TILES = 2
DEFAULT_NUM_IMAGE_TOKENS = 512  # 2 tiles x 256 after pixel-unshuffle (agent L605, L636-638)
DEFAULT_MAX_NEW_TOKENS = 100  # driving.py:147

GetConvTemplate = Callable[[str], Any]


# ----------------------------------------------------------------------------- preprocessing
def crop_bottom(rgb: np.ndarray) -> np.ndarray:
    """Remove the bottom 4.8/16 of the image (bonnet), exactly as SimLingo does."""
    h = rgb.shape[0]
    return rgb[: int(h - (h * 4.8) // 16), :, :]


def load_rgb_cropped(path: Union[str, Path]) -> np.ndarray:
    """cv2.imread -> BGR->RGB -> bottom crop (training loader path; files are already JPEG)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image {path}")
    return np.ascontiguousarray(crop_bottom(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))


def tile_image(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> [n_tiles, 3, 448, 448] normalised, using SimLingo's own functions."""
    ensure_simlingo_importable()
    from PIL import Image
    from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess

    transform = build_transform(input_size=TILE_SIZE)
    tiles = dynamic_preprocess(Image.fromarray(rgb), image_size=TILE_SIZE, use_thumbnail=False, max_num=MAX_TILES)
    return torch.stack([transform(t) for t in tiles])


# ----------------------------------------------------------------------------- prompt
def format_speed(speed: float) -> str:
    """Speed text exactly as the agent writes it: f"{round(speed, 1)}" (agent L437, L535)."""
    return f"{round(float(speed), 1)}"


ROUTE_AS = ("target_point", "command")
NAV_COMMANDS = {  # dataset_base.get_navigational_conditioning / agent_simlingo.py L492-499
    1: "go left at the next intersection",
    2: "go right at the next intersection",
    3: "go straight at the next intersection",
    4: "follow the road",
    5: "do a lane change to the left",
    6: "do a lane change to the right",
}
TARGET_POINT_NAVIGATION = f"Target waypoint: {TARGET_POINT_TOKEN}{TARGET_POINT_TOKEN}."


def command_prompt(command: int, next_command: Optional[int], target_point: Sequence[float]) -> str:
    """Command navigation text as SimLingo's training loader builds it (no LMDrive augmentation).

    Distance = int(|target point|) metres; " then <next>" only when the next command differs;
    no distance for "follow the road" (command 4). ``next_command`` None = same as ``command``.
    """
    if int(command) not in NAV_COMMANDS or (next_command is not None and int(next_command) not in NAV_COMMANDS):
        raise ValueError(f"unknown navigation command {command!r} / {next_command!r}; known: {sorted(NAV_COMMANDS)}")
    cmd = NAV_COMMANDS[int(command)]
    nxt = NAV_COMMANDS[int(command if next_command is None else next_command)]
    then = f" then {nxt}" if nxt != cmd else ""
    if int(command) == 4:
        return f"Command: {cmd}{then}."
    dist = int(np.linalg.norm(np.asarray(target_point, dtype=np.float64)))
    return f"Command: {cmd} in {dist} meter{then}."


def build_query(
    speed: float,
    get_conv_template: GetConvTemplate,
    num_image_tokens: int = DEFAULT_NUM_IMAGE_TOKENS,
    navigation: Optional[str] = None,
) -> str:
    """CoT prompt string as built by the agent (L535, L564-640).

    ``navigation`` = the navigation sentence (``command_prompt``); None = target-point navigation.
    """
    nav = TARGET_POINT_NAVIGATION if navigation is None else navigation
    prompt = f"Current speed: {format_speed(speed)} m/s. {nav} What should the ego do next?"
    template = get_conv_template("internlm2-chat")
    template.append_message(template.roles[0], "<image>\n" + prompt)
    template.append_message(template.roles[1], None)  # no prefill (F6)
    query = template.get_prompt()
    system_prompt = template.system_template.replace("{system_message}", template.system_message) + template.sep
    query = query.replace(system_prompt, "")
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_image_tokens + IMG_END_TOKEN
    return query.replace("<image>", image_tokens, 1)


def load_conv_template_fn(conversation_py: Union[str, Path]) -> GetConvTemplate:
    """Import InternVL's conversation.py (as the agent does, L594-598) and return get_conv_template."""
    spec = importlib.util.spec_from_file_location("get_conv_template", str(conversation_py))
    module = importlib.util.module_from_spec(spec)
    sys.modules["get_conv_template"] = module
    spec.loader.exec_module(module)
    return module.get_conv_template


# ----------------------------------------------------------------------------- adapter
@contextmanager
def deterministic_heads(driving: Any):
    """Let SimLingo's action heads run in deterministic mode on CUDA.

    The pinned PyTorch lacks a deterministic float CUDA cumsum. SimLingo runs cumsum immediately
    after each head, so the small head outputs are moved to the CPU. Needed around every call that
    reaches ``get_predictions``, including a direct ``DrivingModel.forward``. No effect on CPU or
    outside deterministic mode.
    """
    with ExitStack() as hooks:
        if torch.are_deterministic_algorithms_enabled():
            for name in driving.order:
                hooks.callback(driving.heads[name].register_forward_hook(lambda _m, _a, out: out.cpu()).remove)
        yield


class SimLingoAdapter:
    """AuditModel for vanilla SimLingo (no token compression; rho/split_mask are ignored)."""

    name = "vanilla"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        get_conv_template: GetConvTemplate,
        *,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.float32,
        num_image_tokens: int = DEFAULT_NUM_IMAGE_TOKENS,
        n_tiles: int = MAX_TILES,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        route_as: str = "target_point",
    ) -> None:
        if route_as not in ROUTE_AS:
            raise ValueError(f"route_as must be one of {ROUTE_AS}, got {route_as!r}")
        ensure_simlingo_importable()
        self.route_as = route_as
        self.model = model
        self.tokenizer = tokenizer
        self.get_conv_template = get_conv_template
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_image_tokens = int(num_image_tokens)
        self.n_tiles = int(n_tiles)
        self.max_new_tokens = int(max_new_tokens)

    # ------------------------------------------------------------------ prepare
    def prepare(self, sample: Any, *, image_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Prepared:
        """FrameRecord (drivesplit.causal.data) -> Prepared.

        ``image_fn`` (e.g. a NOISE/FOG/DARK corruption) is applied to the cropped uint8 RGB image
        (359x1024x3), before SimLingo's resize, tiling and normalisation.
        """
        rgb = load_rgb_cropped(sample.rgb_path)
        if image_fn is not None:
            rgb = image_fn(rgb)
        tiles = tile_image(rgb)
        return self.prepare_tiles(
            sample.frame_id, tiles, speed=sample.speed,
            target_point=sample.target_point, target_point_next=sample.target_point_next,
            command=getattr(sample, "command", None), next_command=getattr(sample, "next_command", None),
        )

    def prepare_tiles(
        self,
        frame_id: str,
        tiles: torch.Tensor,
        *,
        speed: float,
        target_point: Sequence[float],
        target_point_next: Sequence[float],
        command: Optional[int] = None,
        next_command: Optional[int] = None,
    ) -> Prepared:
        """Build a Prepared from already-normalised tiles [n_tiles, 3, H, W] and ego inputs.

        ``route_as="command"``: the navigation sentence is ``command_prompt(command, next_command,
        target_point)`` and there are no <TARGET_POINT> placeholders (the agent passes an empty
        placeholder list, L472-529). The command is kept in ``navigation`` in both modes.
        """
        if tiles.ndim != 4 or tiles.shape[0] != self.n_tiles or tiles.shape[1] != 3:
            raise ValueError(f"Expected tiles [{self.n_tiles}, 3, H, W], got {tuple(tiles.shape)}")
        tps = np.asarray([target_point, target_point_next], dtype=np.float64)
        nav = None if command is None else (int(command), int(command if next_command is None else next_command))
        if self.route_as == "command":
            if nav is None:
                raise ValueError("route_as='command' needs the frame's navigation command")
            query = build_query(speed, self.get_conv_template, self.num_image_tokens,
                                navigation=command_prompt(nav[0], nav[1], tps[0]))
            placeholders: List[Dict[int, np.ndarray]] = []
        else:
            query = build_query(speed, self.get_conv_template, self.num_image_tokens)
            placeholders = [{self.tokenizer.convert_tokens_to_ids(TARGET_POINT_TOKEN): tps}]
        ids = self.tokenizer(query, add_special_tokens=False)["input_ids"]
        return Prepared(
            frame_id=frame_id,
            pixel_values=tiles.unsqueeze(0).unsqueeze(0).contiguous(),  # [B=1, T=1, N, 3, H, W]
            prompt_ids=torch.tensor([ids], dtype=torch.long),
            placeholder_values=placeholders,
            query=query,
            speed_rounded=round(float(speed), 1),
            target_points=tps,
            navigation=nav,
        )

    # ------------------------------------------------------------------ model internals
    def _driving_input(self, prep: Prepared) -> Any:
        from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel

        ids = prep.prompt_ids.to(self.device)
        valid = ids != self.tokenizer.pad_token_id
        ll = LanguageLabel(
            phrase_ids=ids, phrase_valid=valid, phrase_mask=valid,
            placeholder_values=prep.placeholder_values, language_string=[prep.query], loss_masking=None,
        )
        return DrivingInput(
            camera_images=prep.pixel_values.to(self.device, dtype=self.dtype),
            image_sizes=None,
            camera_intrinsics=None,  # unused by DrivingModel.forward
            camera_extrinsics=None,
            vehicle_speed=torch.tensor([[prep.speed_rounded]], device=self.device),  # unused (F3)
            target_point=torch.tensor(prep.target_points[:1], dtype=torch.float32, device=self.device),
            prompt=ll,
            prompt_inference=ll,
        )

    def _prompt_embeds(self, di: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """driving.py:119-128 -> prompt embeddings with image and target-point slots filled."""
        m = self.model
        adaptor_dict = m.adaptors(di, inference=True)
        adaptor_dict = m.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=di.camera_images,
            placeholder_values=di.prompt_inference.placeholder_values,
            wp_encoder=m.wp_encoder,
        )
        return adaptor_dict["language_inputs"][0:1], adaptor_dict["language_inputs_mask"][0:1]

    def _eos_id(self) -> int:
        """Same EOS choice as driving.py:136-141."""
        variant = getattr(self.model.language_model, "variant", "")
        if variant == "OpenGVLab/InternVL2-4B":
            return self.tokenizer.added_tokens_encoder["<|end|>"]
        if variant == "OpenGVLab/InternVL2-2B":
            return self.tokenizer.added_tokens_encoder["<|im_end|>"]
        return self.tokenizer.eos_token_id

    def _action_from(self, input_embeds: torch.Tensor, di: Any) -> Action:
        """driving.py:154-162: append the action queries, one full forward, read the heads."""
        m = self.model
        driving = m.adaptors.driving
        inputs_driving = driving(di)
        concat = torch.cat((input_embeds, inputs_driving["inputs"][0].unsqueeze(0)), dim=1)
        features, logits = m.language_model.forward(concat)
        n = inputs_driving["inputs"].size(1)
        with deterministic_heads(driving):
            preds = driving.get_predictions(features[:, -n:], logits[:, -n:])
        return Action(q_p=preds["route"], q_w=preds["speed_wps"])

    def _rollout(self, action: Action, text: str, ids: List[int], eos: int, prep: Prepared) -> Rollout:
        return Rollout(
            action=action,
            text=text,
            token_ids=tuple(ids),
            eos_reached=bool(ids) and ids[-1] == eos,
            n_tokens_vit=self.n_tiles * VIT_TOKENS_PER_TILE,
            n_tokens_llm=self.num_image_tokens,
            split_mask=prep.split_mask,
        )

    # ------------------------------------------------------------------ AuditModel API
    @torch.no_grad()
    def generate(self, prep: Prepared, *, rho: Optional[float] = None, split_mask: Any = None) -> Rollout:
        """Greedy commentary, then the action queries (identical calls to DrivingModel.forward)."""
        m = self.model
        di = self._driving_input(prep)
        prompt_embeds, mask = self._prompt_embeds(di)
        eos = self._eos_id()
        sampled, input_embeds = m.language_model.greedy_sample(
            prompt_embeds,
            eos_token_id=eos,
            max_new_tokens=self.max_new_tokens,
            input_embed_matrix=m.adaptors.language.embed_tokens.weight,
            logit_matrix=m.adaptors.language.lm_head.weight,
            attention_mask=mask,
        )
        row = sampled[0].tolist()
        ids = row[: row.index(eos) + 1] if eos in row else row
        if input_embeds.shape[1] != prompt_embeds.shape[1] + len(ids):
            raise RuntimeError("greedy_sample returned embeddings that do not match the sampled ids")
        action = self._action_from(input_embeds, di)
        text = self.tokenizer.batch_decode(sampled, skip_special_tokens=True)[0]
        return self._rollout(action, text, ids, eos, prep)

    @torch.no_grad()
    def teacher_force(
        self,
        prep: Prepared,
        commentary: Optional[str] = None,
        *,
        token_ids: Optional[Sequence[int]] = None,
        append_eos: bool = True,
        rho: Optional[float] = None,
        split_mask: Any = None,
    ) -> Rollout:
        """Feed `commentary` (string, tokenised + EOS) or exact `token_ids` as the assistant turn,
        then the action queries, in one forward pass."""
        if (commentary is None) == (token_ids is None):
            raise ValueError("Pass exactly one of `commentary` or `token_ids`")
        eos = self._eos_id()
        if token_ids is not None:
            ids = [int(t) for t in token_ids]
        else:
            ids = list(self.tokenizer(commentary, add_special_tokens=False)["input_ids"])
            if append_eos:
                ids.append(eos)
        di = self._driving_input(prep)
        prompt_embeds, _ = self._prompt_embeds(di)
        input_embeds = prompt_embeds
        if ids:
            ids_t = torch.tensor([ids], dtype=torch.long, device=prompt_embeds.device)
            # Same lookup as greedy_sample (llm.py:232): F.embedding with the input embedding matrix.
            emb = F.embedding(ids_t, self.model.adaptors.language.embed_tokens.weight)
            input_embeds = torch.cat([prompt_embeds, emb], dim=1)
        action = self._action_from(input_embeds, di)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self._rollout(action, text, ids, eos, prep)


# ----------------------------------------------------------------------------- real model loading
def load_simlingo(
    checkpoint: Union[str, Path],
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    hydra_config: Optional[Union[str, Path]] = None,
    pretrained_dir: Optional[Union[str, Path]] = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    route_as: str = "target_point",
) -> SimLingoAdapter:
    """Load the released SimLingo checkpoint the way the agent does (agent_simlingo.py:147-173).

    `checkpoint`: path to the .pt state dict. `hydra_config` defaults to the agent's rule
    <ckpt>/../../../.hydra/config.yaml. `pretrained_dir` holds InternVL2-1B's remote code
    (conversation.py); default: ./pretrained/<variant name>, downloaded if missing.
    """
    ensure_simlingo_importable()
    import hydra
    from omegaconf import OmegaConf
    from transformers import AutoConfig, AutoProcessor

    ckpt = Path(checkpoint)
    cfg_path = Path(hydra_config) if hydra_config else ckpt.parent.parent.parent / ".hydra" / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
    if cfg.data_module.use_global_img:
        raise ValueError("Checkpoint uses a global thumbnail image; the audit assumes 2 tiles (F1).")
    variant = cfg.model.vision_model.variant

    processor = AutoProcessor.from_pretrained(variant, trust_remote_code=True)
    tokenizer = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
    tokenizer.add_special_tokens({"additional_special_tokens": SIMLINGO_SPECIAL_TOKENS})
    tokenizer.padding_side = "left"

    cache_dir = Path(pretrained_dir) if pretrained_dir else Path("pretrained") / variant.split("/")[1]
    conv_py = cache_dir / "conversation.py"
    if not conv_py.exists():
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=variant, local_dir=str(cache_dir))

    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as the agent (L164); weights are cast below
    try:
        model = hydra.utils.instantiate(
            cfg.model, cfg_data_module=cfg.data_module, processor=processor,
            cache_dir=str(cache_dir), _recursive_=False,
        )
    finally:
        torch.set_default_dtype(default_dtype)
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    model = model.to(device=device, dtype=dtype).eval()

    tmp_cfg = AutoConfig.from_pretrained(variant, trust_remote_code=True)
    image_size = tmp_cfg.force_image_size or tmp_cfg.vision_config.image_size
    num_image_token = int((image_size // tmp_cfg.vision_config.patch_size) ** 2 * (tmp_cfg.downsample_ratio**2))

    return SimLingoAdapter(
        model, tokenizer, load_conv_template_fn(conv_py), device=device, dtype=dtype,
        num_image_tokens=num_image_token * MAX_TILES, n_tiles=MAX_TILES, max_new_tokens=max_new_tokens,
        route_as=route_as,
    )
