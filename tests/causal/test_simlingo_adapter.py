"""Tests for the vanilla SimLingo audit adapter (Phase 0, handoff Section 4 + step0_recon.md)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal.adapters.simlingo_adapter import (  # noqa: E402
    SimLingoAdapter,
    build_query,
    command_prompt,
    crop_bottom,
    format_speed,
    load_rgb_cropped,
    tile_image,
)
from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable  # noqa: E402
from drivesplit.causal.determinism import deterministic_mode  # noqa: E402
from drivesplit.causal.metrics import injection_check  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402

ensure_simlingo_importable()
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel  # noqa: E402
from simlingo_training.utils.internvl2_utils import preprocess_image_batch  # noqa: E402

TP = (9.70123, -0.01234)
TPN = (23.6011, 18.5099)


# ======================================================================= preprocessing (F1)
def test_crop_bottom_matches_simlingo_formula() -> None:
    img = np.zeros((512, 1024, 3), dtype=np.uint8)
    assert crop_bottom(img).shape == (512 - int((512 * 4.8) // 16), 1024, 3) == (359, 1024, 3)


def test_load_rgb_cropped_returns_rgb_order(tmp_path: Path) -> None:
    bgr = np.zeros((512, 1024, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in OpenCV BGR order
    p = tmp_path / "f.png"  # lossless so the colour check is exact
    cv2.imwrite(str(p), bgr)
    rgb = load_rgb_cropped(p)
    assert rgb.shape == (359, 1024, 3) and rgb.dtype == np.uint8
    assert (rgb[..., 2] == 255).all() and (rgb[..., 0] == 0).all()


def test_load_rgb_cropped_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_rgb_cropped(tmp_path / "nope.jpg")


def test_tile_image_matches_simlingo_training_preprocessing() -> None:
    rgb = np.random.default_rng(42).integers(0, 256, size=(359, 1024, 3), dtype=np.uint8)
    tiles = tile_image(rgb)
    assert tiles.shape == (2, 3, 448, 448) and tiles.dtype == torch.float32
    chw = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
    ref = preprocess_image_batch([chw], input_size=448, use_global_img=False, max_num_grid=2)["pixel_values"][0]
    assert torch.equal(tiles, ref)


def test_tile_image_mean_pixels_normalise_to_near_zero() -> None:
    mean = np.array([0.485, 0.456, 0.406]) * 255
    rgb = np.broadcast_to(np.round(mean).astype(np.uint8), (359, 1024, 3)).copy()
    assert tile_image(rgb).abs().max() < 0.01  # basis of CAM_BLANK = zeros after normalise


# ======================================================================= prompt (F3, F6)
@pytest.mark.parametrize("speed,text", [(5.04999, "5.0"), (0.0, "0.0"), (12.3456, "12.3"), (7.79, "7.8")])
def test_format_speed_rounds_like_agent(speed: float, text: str) -> None:
    assert format_speed(speed) == text


def test_build_query_matches_agent_template() -> None:
    q = build_query(5.04999, F.get_conv_template, num_image_tokens=4)
    assert q == (
        "<|im_start|>user\n<img>" + "<IMG_CONTEXT>" * 4 + "</img>\n"
        "Current speed: 5.0 m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. "
        "What should the ego do next?<|im_end|><|im_start|>assistant\n"
    )


@pytest.mark.skipif(not os.environ.get("M5_INTERNVL_DIR"), reason="set M5_INTERNVL_DIR to InternVL2-1B files")
def test_build_query_with_real_internvl_template() -> None:
    from drivesplit.causal.adapters.simlingo_adapter import load_conv_template_fn

    get_tpl = load_conv_template_fn(Path(os.environ["M5_INTERNVL_DIR"]) / "conversation.py")
    assert build_query(5.04999, get_tpl, num_image_tokens=4) == build_query(5.04999, F.get_conv_template, 4)


# ======================================================================= engine (F4, F5)
@pytest.fixture(scope="module")
def tiny():
    model, tok = F.build_tiny_simlingo(seed=0)
    return model, tok


def _adapter(tiny, max_new_tokens: int = 12) -> SimLingoAdapter:
    model, tok = tiny
    return SimLingoAdapter(
        model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
        num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=max_new_tokens,
    )


def _prep(adapter: SimLingoAdapter, seed: int = 0, speed: float = 5.04999):
    g = torch.Generator().manual_seed(seed)
    tiles = torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=g)
    return adapter.prepare_tiles(f"frame{seed}", tiles, speed=speed, target_point=TP, target_point_next=TPN)


def test_prepare_tiles_fields(tiny) -> None:
    ad = _adapter(tiny)
    prep = _prep(ad)
    tok = tiny[1]
    assert prep.pixel_values.shape == (1, 1, F.N_TILES, 3, F.TILE_HW, F.TILE_HW)
    assert prep.speed_rounded == 5.0
    ids = prep.prompt_ids[0].tolist()
    assert ids.count(tok.convert_tokens_to_ids("<IMG_CONTEXT>")) == F.NUM_IMAGE_TOKENS
    tp_id = tok.convert_tokens_to_ids("<TARGET_POINT>")
    assert ids.count(tp_id) == 2
    np.testing.assert_allclose(prep.placeholder_values[0][tp_id], np.array([TP, TPN]))
    np.testing.assert_allclose(prep.target_points, np.array([TP, TPN]))


def test_generate_matches_simlingo_drivingmodel_forward(tiny) -> None:
    """Our decomposed generate() must reproduce DrivingModel.forward bit-for-bit."""
    ad = _adapter(tiny, max_new_tokens=100)
    prep = _prep(ad, seed=1)
    model, tok = tiny
    with deterministic_mode(42):
        ours = ad.generate(prep)
        ll = LanguageLabel(
            phrase_ids=prep.prompt_ids, phrase_valid=prep.prompt_ids != tok.pad_token_id,
            phrase_mask=prep.prompt_ids != tok.pad_token_id, placeholder_values=prep.placeholder_values,
            language_string=[prep.query], loss_masking=None,
        )
        di = DrivingInput(
            camera_images=prep.pixel_values.float(), image_sizes=None, camera_intrinsics=None,
            camera_extrinsics=None, vehicle_speed=torch.tensor([[prep.speed_rounded]]),
            target_point=torch.tensor([TP]), prompt=ll, prompt_inference=ll,
        )
        with torch.no_grad():
            speed_wps, route, language = model(di)
    assert torch.equal(torch.from_numpy(ours.action.q_p).float(), route[0].float())
    assert torch.equal(torch.from_numpy(ours.action.q_w).float(), speed_wps[0].float())
    assert ours.text == language[0]


def test_generate_rollout_metadata(tiny) -> None:
    ad = _adapter(tiny, max_new_tokens=5)
    r = ad.generate(_prep(ad))
    assert r.action.q_p.shape == (20, 2) and r.action.q_w.shape == (10, 2)
    assert 1 <= len(r.token_ids) <= 5
    assert r.eos_reached == (r.token_ids[-1] == tiny[1].eos_token_id)
    assert (r.n_tokens_vit, r.n_tokens_llm) == (F.N_TILES * 1024, F.NUM_IMAGE_TOKENS)


def test_truncated_generation_has_no_eos(tiny) -> None:
    ad = _adapter(tiny, max_new_tokens=3)
    r = ad.generate(_prep(ad))
    if r.eos_reached:
        pytest.skip("random tiny model emitted EOS within 3 tokens")
    assert len(r.token_ids) == 3 and tiny[1].eos_token_id not in r.token_ids


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_id_level_reinjection_is_bit_exact(tiny, seed: int) -> None:
    ad = _adapter(tiny, max_new_tokens=20)
    prep = _prep(ad, seed=seed)
    with deterministic_mode(42):
        gen = ad.generate(prep)
        tf = ad.teacher_force(prep, token_ids=gen.token_ids)
    res = injection_check(gen.action, tf.action)
    assert res.passed and res.max_abs_m == 0.0
    assert tf.token_ids == gen.token_ids


def test_eos_forced_generation_reinjects_exactly(tiny) -> None:
    """Force an early EOS by declaring the model's 3rd greedy token to be EOS."""
    model, tok = tiny
    probe = _adapter(tiny, max_new_tokens=3).generate(_prep(_adapter(tiny)))
    old = tok.eos_token_id
    tok.eos_token_id = probe.token_ids[-1]
    try:
        ad = _adapter(tiny, max_new_tokens=50)
        prep = _prep(ad)
        gen = ad.generate(prep)
        assert gen.eos_reached and gen.token_ids[-1] == tok.eos_token_id and len(gen.token_ids) <= 3
        tf = ad.teacher_force(prep, token_ids=gen.token_ids)
        assert injection_check(gen.action, tf.action).max_abs_m == 0.0
    finally:
        tok.eos_token_id = old


def test_teacher_force_string_appends_eos(tiny) -> None:
    ad = _adapter(tiny)
    tok = tiny[1]
    tf = ad.teacher_force(_prep(ad), "slow down.")
    assert list(tf.token_ids) == tok.encode("slow down.") + [tok.eos_token_id]
    assert tf.text == "slow down." and tf.eos_reached


def test_teacher_force_without_eos(tiny) -> None:
    ad = _adapter(tiny)
    tf = ad.teacher_force(_prep(ad), "go", append_eos=False)
    assert list(tf.token_ids) == tiny[1].encode("go") and not tf.eos_reached


def test_teacher_force_empty_commentary_is_eos_only(tiny) -> None:
    ad = _adapter(tiny)
    tf = ad.teacher_force(_prep(ad), "")
    assert list(tf.token_ids) == [tiny[1].eos_token_id]


def test_teacher_force_string_equals_id_path_when_roundtrip_holds(tiny) -> None:
    ad = _adapter(tiny)
    tok = tiny[1]
    prep = _prep(ad)
    ids = tok.encode("stop now.") + [tok.eos_token_id]
    a = ad.teacher_force(prep, "stop now.")
    b = ad.teacher_force(prep, token_ids=ids)
    assert injection_check(a.action, b.action).max_abs_m == 0.0


def test_teacher_force_roundtrip_mismatch_changes_ids(tiny) -> None:
    """'a'+'b' decodes to 'ab', which re-tokenises to the merged piece: the ids differ."""
    ad = _adapter(tiny)
    tok = tiny[1]
    prep = _prep(ad)
    split_ids = [tok.ids["a"], tok.ids["b"], tok.eos_token_id]
    by_ids = ad.teacher_force(prep, token_ids=split_ids)
    by_str = ad.teacher_force(prep, by_ids.text)
    assert by_ids.text == "ab"
    assert list(by_str.token_ids) == [tok.ids["ab"], tok.eos_token_id]
    assert by_str.token_ids != by_ids.token_ids


def test_teacher_force_requires_exactly_one_source(tiny) -> None:
    ad = _adapter(tiny)
    prep = _prep(ad)
    with pytest.raises(ValueError):
        ad.teacher_force(prep)
    with pytest.raises(ValueError):
        ad.teacher_force(prep, "x", token_ids=[1])


def test_commentary_changes_action(tiny) -> None:
    """Sanity: the action queries really attend to the commentary."""
    ad = _adapter(tiny)
    prep = _prep(ad)
    a = ad.teacher_force(prep, "stop.")
    b = ad.teacher_force(prep, "accelerate.")
    assert injection_check(a.action, b.action).max_abs_m > 0.0


def test_prepare_from_record_uses_frame_source_fields(tiny, tmp_path: Path) -> None:
    from drivesplit.causal.data import FrameRecord

    model, tok = tiny
    ad = SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32, num_image_tokens=512)
    img = np.random.default_rng(0).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8)
    p = tmp_path / "0018.png"
    cv2.imwrite(str(p), img)
    rec = FrameRecord(
        frame_id="S/R/0018", scenario="S", route="R", frame=18, rgb_path=p, speed=5.04999,
        target_point=TP, target_point_next=TPN, command=4, commentary="c", commentary_template="t",
        decision_lon="accel", decision_lat="straight",
    )
    prep = ad.prepare(rec)
    assert prep.frame_id == "S/R/0018"
    assert prep.pixel_values.shape == (1, 1, 2, 3, 448, 448)
    assert "Current speed: 5.0 m/s." in prep.query
    assert prep.query.count("<IMG_CONTEXT>") == 512


def test_prepare_applies_image_fn_after_crop_before_tiling(tiny, tmp_path: Path) -> None:
    from drivesplit.causal.data import FrameRecord

    model, tok = tiny
    ad = SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32, num_image_tokens=512)
    img = np.random.default_rng(0).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8)
    p = tmp_path / "0018.png"
    cv2.imwrite(str(p), img)
    rec = FrameRecord(
        frame_id="S/R/0018", scenario="S", route="R", frame=18, rgb_path=p, speed=5.0,
        target_point=TP, target_point_next=TPN, command=4, commentary="c", commentary_template="t",
        decision_lon="accel", decision_lat="straight",
    )
    seen = {}

    def fn(rgb: np.ndarray) -> np.ndarray:
        seen["shape"] = rgb.shape
        return np.zeros_like(rgb)

    blank = ad.prepare(rec, image_fn=fn)
    assert seen["shape"] == (359, 1024, 3)  # cropped, not yet resized
    ref = ad.prepare_tiles("x", tile_image(np.zeros((359, 1024, 3), np.uint8)), speed=5.0,
                           target_point=TP, target_point_next=TPN)
    assert torch.equal(blank.pixel_values, ref.pixel_values)
    assert not torch.equal(blank.pixel_values, ad.prepare(rec).pixel_values)



# ======================================================================= command navigation (metrics.md C.11)
@pytest.mark.parametrize("cmd,nxt,tp,text", [
    (1, 4, (23.7, -4.0), "Command: go left at the next intersection in 24 meter then follow the road."),
    (3, 3, (10.2, 0.0), "Command: go straight at the next intersection in 10 meter."),
    (4, 4, (19.6, 0.0), "Command: follow the road."),
    (4, 1, (8.0, 0.0), "Command: follow the road then go left at the next intersection."),
    (2, None, (5.0, 0.0), "Command: go right at the next intersection in 5 meter."),
])
def test_command_prompt_matches_simlingo_training_loader(cmd, nxt, tp, text) -> None:
    """dataset_base.get_navigational_conditioning: int(|tp|) metres, 'then' only when next differs."""
    assert command_prompt(cmd, nxt, tp) == text


def test_command_prompt_rejects_unknown_command() -> None:
    with pytest.raises(ValueError, match="command"):
        command_prompt(7, 4, (1.0, 0.0))


def test_build_query_command_navigation() -> None:
    q = build_query(5.0, F.get_conv_template, num_image_tokens=4, navigation="Command: follow the road.")
    assert "Current speed: 5.0 m/s. Command: follow the road. What should the ego do next?" in q
    assert "<TARGET_POINT>" not in q


def _cmd_adapter(tiny, max_new_tokens: int = 12) -> SimLingoAdapter:
    model, tok = tiny
    return SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                           num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=max_new_tokens, route_as="command")


def test_command_mode_prepare_generate_and_reinject(tiny) -> None:
    ad = _cmd_adapter(tiny, max_new_tokens=20)
    g = torch.Generator().manual_seed(0)
    tiles = torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=g)
    prep = ad.prepare_tiles("f", tiles, speed=5.0, target_point=TP, target_point_next=TPN, command=1, next_command=4)
    assert "Command: go left at the next intersection in" in prep.query and "<TARGET_POINT>" not in prep.query
    assert prep.placeholder_values == []  # as the agent: no target-point placeholders in command mode
    assert prep.navigation == (1, 4)
    with deterministic_mode(42):
        gen = ad.generate(prep)
        tf = ad.teacher_force(prep, token_ids=gen.token_ids)
    assert injection_check(gen.action, tf.action).max_abs_m == 0.0
    other = ad.prepare_tiles("f", tiles, speed=5.0, target_point=TP, target_point_next=TPN, command=2, next_command=4)
    assert not np.array_equal(ad.teacher_force(other, token_ids=gen.token_ids).action.q_p, tf.action.q_p)


def test_command_mode_needs_a_command_and_valid_mode(tiny) -> None:
    ad = _cmd_adapter(tiny)
    tiles = torch.zeros(F.N_TILES, 3, F.TILE_HW, F.TILE_HW)
    with pytest.raises(ValueError, match="command"):
        ad.prepare_tiles("f", tiles, speed=5.0, target_point=TP, target_point_next=TPN)
    with pytest.raises(ValueError, match="route_as"):
        SimLingoAdapter(*tiny, F.get_conv_template, device="cpu", route_as="map")


def test_target_point_mode_keeps_the_command_for_reference(tiny) -> None:
    ad = _adapter(tiny)
    tiles = torch.zeros(F.N_TILES, 3, F.TILE_HW, F.TILE_HW)
    prep = ad.prepare_tiles("f", tiles, speed=5.0, target_point=TP, target_point_next=TPN, command=3, next_command=3)
    assert "Command" not in prep.query and prep.navigation == (3, 3)


def test_ego_swaps_keep_the_command(tiny) -> None:
    from drivesplit.causal import ego

    ad = _cmd_adapter(tiny)
    tiles = torch.zeros(F.N_TILES, 3, F.TILE_HW, F.TILE_HW)
    prep = ad.prepare_tiles("f", tiles, speed=5.0, target_point=TP, target_point_next=TPN, command=1, next_command=4)
    fast = ego.swap_speed(ad, prep, 12.0)
    assert fast.navigation == (1, 4) and "Current speed: 12.0 m/s. Command: go left" in fast.query
    far = ego.swap_target_points(ad, prep, [(30.2, 0.0), (50.0, 0.0)], speed=5.0)
    assert "go left at the next intersection in 30 meter" in far.query  # distance follows the target point
