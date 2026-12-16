import torch
from torch import nn
from typing import List, Optional
from transformers import AutoModel

class LingoInternVLModel(nn.Module):
    def __init__(self, variant, *args, **kwargs):
        super().__init__()
        self.model = AutoModel.from_pretrained(variant, trust_remote_code=True)
        try:
            self.num_embeddings = self.model.language_model.model.embed_tokens.num_embeddings
        except:
            self.num_embeddings = self.model.language_model.vocab_size
        self.use_global_img = None
        self.processor = None
        # Phase 2/3: explicit vision tokenizer mode. Default preserves original Vanilla behavior.
        self.vision_tokenizer_mode = "vanilla"
        self._m2_dense_reference = None
        self._m2_patchifier = None
        # Phase 3 adaptive config (used only when vision_tokenizer_mode='adaptive_m2')
        self.m2_rho = 1.0
        self.m2_selection_mode = "legacy_budgeted_topk"
        self.m2_decision_head_arch = "legacy_global"
        self.m2_return_projected_tokens = True
        self._last_visual_token_counts = None

    def _get_vision_tokenizer_mode(self):
        mode = getattr(self, "vision_tokenizer_mode", "vanilla")
        if mode is None:
            mode = "vanilla"
        mode = str(mode).lower().strip()
        aliases = {
            "m2_dense14": "dense14_m2",
            "dense14": "dense14_m2",
            "adaptive": "adaptive_m2",
            "m2_adaptive": "adaptive_m2",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"vanilla", "dense14_m2", "adaptive_m2"}:
            raise ValueError(
                f"Unsupported vision_tokenizer_mode={mode!r}. Supported modes: 'vanilla', 'dense14_m2', 'adaptive_m2'."
            )
        return mode

    def _get_m2_dense_reference(self):
        # Kept for diagnostics/future use; avoid registering original modules as submodules.
        return None

    def _get_m2_patchifier(self):
        if self._m2_patchifier is not None:
            return self._m2_patchifier
        try:
            from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision
            from drivesplit.vision.multiscale_embeddings import build_multiscale_embedder_from_vision_model
        except Exception:
            import os
            import sys
            # Support both nested (third_party/simlingo/...) and vendored (simlingo/...) layouts.
            _here = os.path.abspath(os.path.dirname(__file__))
            for _root in [os.path.abspath(os.path.join(_here, "../../../../..")), os.path.abspath(os.path.join(_here, "../../../.."))]:
                if os.path.isdir(os.path.join(_root, "drivesplit")) and _root not in sys.path:
                    sys.path.insert(0, _root)
            from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision
            from drivesplit.vision.multiscale_embeddings import build_multiscale_embedder_from_vision_model

        if not hasattr(self.model, "vision_model") or not hasattr(self.model, "mlp1"):
            raise AttributeError("Adaptive M2 mode requires loaded InternVL2 model with `vision_model` and `mlp1`.")

        embedder = build_multiscale_embedder_from_vision_model(self.model.vision_model)
        cfg = {
            "vision": {
                "base_num_tokens": 256,
                "embed_dim": int(getattr(self.model.vision_model.config, "hidden_size", 1024)),
                "patchifier": {
                    "embedding_mode": "pretrained_internvit_multiscale",
                    "use_pretrained_sparse_encoder": True,
                    "return_projected_tokens": bool(getattr(self, "m2_return_projected_tokens", True)),
                    "use_sparse_projection_adapter": False,
                    "use_patch28_mlp1_adapter": False,
                    "use_patch28_mixed_scale_adapter": False,
                    "selection_mode": str(getattr(self, "m2_selection_mode", "legacy_budgeted_topk")),
                    "decision_head_arch": str(getattr(self, "m2_decision_head_arch", "legacy_global")),
                    "select_layer": int(getattr(self.model, "select_layer", -1)),
                    "pack_variable_length": False,
                },
            }
        }
        patchifier = MultiScaleSplitVision(
            cfg=cfg,
            embedder=embedder,
            pretrained_vision_model=self.model.vision_model,
            pretrained_mlp1=self.model.mlp1,
        )
        # Keep on same device/dtype as vision model where possible.
        try:
            dev = next(self.model.vision_model.parameters()).device
            dtype = next(self.model.vision_model.parameters()).dtype
            patchifier = patchifier.to(device=dev, dtype=dtype)
        except Exception:
            pass
        self._m2_patchifier = patchifier
        return self._m2_patchifier

    def _extract_visual_features_dense14_m2(self, pixel_values_flat):
        """Dense-14 M2 path using already-loaded InternVL2 modules only (no second checkpoint).

        This explicitly reuses:
        - self.model.vision_model.embeddings / vision_model encoder
        - original pixel shuffle + mlp1 projection
        """
        if not hasattr(self.model, "vision_model") or not hasattr(self.model, "mlp1"):
            raise AttributeError(
                "Dense-14 M2 mode requires loaded InternVL2 model with `vision_model` and `mlp1`."
            )

        # Patch embedding + CLS + positional embedding (original InternViT embeddings).
        embeddings = self.model.vision_model.embeddings(pixel_values_flat)

        # Original InternViT encoder path.
        select_layer = getattr(self.model, "select_layer", -1)
        if select_layer == -1:
            outputs = self.model.vision_model(
                pixel_values=None,
                pixel_embeds=embeddings,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden_states = outputs.last_hidden_state
        else:
            outputs = self.model.vision_model(
                pixel_values=None,
                pixel_embeds=embeddings,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states[select_layer]

        # Remove CLS token, then original pixel shuffle + MLP1 projection.
        spatial = hidden_states[:, 1:, :]
        h = w = int(spatial.shape[1] ** 0.5)
        if h * w != int(spatial.shape[1]):
            raise ValueError(
                f"Dense-14 M2 path expects square token grid; got n_tokens={spatial.shape[1]}."
            )
        spatial = spatial.reshape(spatial.shape[0], h, w, -1)

        if hasattr(self.model, "pixel_shuffle"):
            pixel_shuffled = self.model.pixel_shuffle(spatial, scale_factor=getattr(self.model, "downsample_ratio", 0.5))
        else:
            # Fallback: mirror InternVL2 v2 pixel shuffle contract (scale_factor 0.5).
            scale_factor = float(getattr(self.model, "downsample_ratio", 0.5))
            if abs(scale_factor - 0.5) > 1e-6:
                raise ValueError(f"Unsupported downsample_ratio for fallback pixel shuffle: {scale_factor}")
            n, height, width, c = spatial.shape
            pixel_shuffled = spatial.view(n, height, int(width * scale_factor), int(c / scale_factor))
            pixel_shuffled = pixel_shuffled.permute(0, 2, 1, 3).contiguous()
            pixel_shuffled = pixel_shuffled.view(
                n,
                int(height * scale_factor),
                int(width * scale_factor),
                int(c / (scale_factor * scale_factor)),
            )
            pixel_shuffled = pixel_shuffled.permute(0, 2, 1, 3).contiguous()

        pixel_shuffled_tokens = pixel_shuffled.reshape(pixel_shuffled.shape[0], -1, pixel_shuffled.shape[-1])
        projected = self.model.mlp1(pixel_shuffled_tokens)
        return projected

    def _extract_visual_features_adaptive_m2(self, pixel_values, *, batch_size, tiles_per_sample):
        """Adaptive M2 path (correctness-first): per-sample/per-tile patchifier execution.

        Returns list[Tensor[N_i, C_llm]] with one entry per sample.
        """
        patchifier = self._get_m2_patchifier()
        rho = float(getattr(self, "m2_rho", 1.0))
        if rho <= 0.0 or rho > 1.0:
            raise ValueError(f"Adaptive M2 rho must be in (0,1], got {rho}.")

        # Normalize to [BS,NP,C,H,W]
        if pixel_values.dim() == 6:
            bs, t, np_, c, h, w = pixel_values.shape
            assert t == 1
            pv = pixel_values.reshape(bs, np_, c, h, w)
        elif pixel_values.dim() == 5:
            bs, np_, c, h, w = pixel_values.shape
            pv = pixel_values
        else:
            raise ValueError(f"Adaptive M2 expects 5D/6D pixel_values, got {tuple(pixel_values.shape)}")
        if bs != batch_size:
            raise ValueError(f"Adaptive M2 batch mismatch: pixel_values bs={bs}, expected {batch_size}")

        per_sample = []
        for b in range(bs):
            sample_tokens = []
            for tix in range(int(tiles_per_sample[b])):
                tile = pv[b, tix:tix+1]  # [1,C,H,W]
                out = patchifier(images=tile, ego_state=None, target_points=None, rho=rho)
                tokens = out[0] if isinstance(out, (tuple, list)) else out.tokens
                if tokens.dim() == 3:
                    # [1,N,D] or [B,N,D]
                    if tokens.shape[0] != 1:
                        raise ValueError(f"Adaptive M2 expected per-tile batch=1, got {tokens.shape[0]}")
                    tokens = tokens[0]
                elif tokens.dim() == 2:
                    # [N,D]
                    pass
                else:
                    raise ValueError(f"Unexpected adaptive M2 token shape {tuple(tokens.shape)}")
                sample_tokens.append(tokens)
            per_sample.append(torch.cat(sample_tokens, dim=0) if len(sample_tokens) > 1 else sample_tokens[0])
        return per_sample

    def _extract_visual_features(self, pixel_values_flat):
        """Return projected visual features [B_tiles, N_tokens, C_embed] using selected mode."""
        mode = self._get_vision_tokenizer_mode()
        if mode == "vanilla":
            return self.model.extract_feature(pixel_values_flat)

        # Dense-14 M2 path (no second checkpoint, no duplicate module registration).
        return self._extract_visual_features_dense14_m2(pixel_values_flat)
        
    def replace_placeholder_tokens(
        self,
        adaptor_dict: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        placeholder_values: Optional[List[dict]] = None,
        wp_encoder: Optional[nn.Module] = None,
    ):
        
        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor

        IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id
        
        output_attentions = output_attentions if output_attentions is not None else self.model.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.model.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.model.config.use_return_dict

        if inputs_embeds is None:
            # 1. Extract the input embeddings
            # In case image_token_index is not in the embeddings (extra token but embedding don't have it)
            # for_inputs_embeds_ids = input_ids.clone()
            # for_inputs_embeds_ids[(input_ids >= self.num_embeddings)] = 0
            # inputs_embeds = language_model.model.get_input_embeddings()(for_inputs_embeds_ids)
            inputs_embeds = adaptor_dict['language_inputs']
            input_ids = adaptor_dict['language__ids']
            
            # 2a replace placeholder
            smallest_added_id = self.tokenizer.additional_special_tokens_ids[0]
            special_ids = torch.tensor(list(set(input_ids[(input_ids >= smallest_added_id)].tolist())), device=input_ids.device)
            # special_ids = torch.tensor(list(set(ids[(ids > 50294)].tolist())), device=ids.device)
            special_ids = special_ids.view(-1, 1, 1)
            batch_size, seq_len = input_ids.shape

            if special_ids.size(0) > 0 and len(placeholder_values) > 0:
                wp_encoder_dtype = wp_encoder.mlp[0].weight.dtype

                # Create a mask where the special_ids are located
                mask = input_ids == special_ids

                # Convert the mask to float and use torch.cumsum to get cumulative sum along the sequence length dimension
                cumsum_mask = torch.cumsum(mask.float(), dim=2)

                # Create a mask to get the first occurrence by checking where cumsum is 1
                first_occurrence_mask = (cumsum_mask == 1) & mask

                # Use torch.argmax to get the indices of the first occurrence
                first_occurrences = torch.argmax(first_occurrence_mask.float(), dim=2)
                # swap the dimensions to get the batch and sequence length
                first_occurrences = first_occurrences.transpose(0, 1)

                # get coords from label.placeholder_values with batch and special_id as key
                special_token_pos = first_occurrences.nonzero()

                coords = [torch.tensor(placeholder_values[b_id][special_ids[key_id].item()], device=input_ids.device, dtype=wp_encoder_dtype) for key_id, b_id in zip(special_token_pos[:, 1], special_token_pos[:, 0])]
                coords_length_org = [len(coord) for coord in coords]
                coords = torch.cat(coords)
                wp_embeds = wp_encoder(coords.unsqueeze(0)).squeeze(0)
                wp_embeds = torch.split(wp_embeds, coords_length_org)

                first_occurrences_filtered = [first_occurrences[i] for i in special_token_pos[:, 0]]

                for i, (pos, first_occurrence) in enumerate(zip(special_token_pos, first_occurrences_filtered)):
                    start = first_occurrence[pos[1]]
                    end = start + coords_length_org[i]
                    inputs_embeds[pos[0], start:end] = wp_embeds[i]

            # 2. Merge text and images
            if pixel_values is not None and input_ids.shape[1] != 1 and pixel_values.size(0) > 0:
                all_pixel_values = [pixel_values]

                BS, N_embed, C_embed = inputs_embeds.shape
                per_sample_visual_tokens = None

                for pixel_values_tmp in all_pixel_values:
                    if pixel_values_tmp.dim() == 6:
                        BS_pv, T, NP, C, H, W = pixel_values_tmp.shape
                        if BS_pv != BS:
                            raise ValueError(
                                f"pixel_values batch size {BS_pv} does not match input_ids batch size {BS}."
                            )
                        assert T == 1, "Only one frame is supported for now"
                        # Phase 2 (Dense-14 M2): validate/normalize SimLingo 6D layout via M2 adapter.
                        if self._get_vision_tokenizer_mode() == "dense14_m2":
                            try:
                                from drivesplit.vision.simlingo_input_adapter import adapt_simlingo_6d_to_tile_batch
                            except Exception:
                                import os
                                import sys
                                _here = os.path.abspath(os.path.dirname(__file__))
                                for _root in [os.path.abspath(os.path.join(_here, "../../../../..")), os.path.abspath(os.path.join(_here, "../../../.."))]:
                                    if os.path.isdir(os.path.join(_root, "drivesplit")) and _root not in sys.path:
                                        sys.path.insert(0, _root)
                                from drivesplit.vision.simlingo_input_adapter import adapt_simlingo_6d_to_tile_batch
                            pixel_values_flat, adapter_meta = adapt_simlingo_6d_to_tile_batch(
                                pixel_values_tmp, expected_t=1, allow_t_gt_1=False
                            )
                            if int(adapter_meta.batch_size) != BS or int(adapter_meta.num_tiles) != int(NP):
                                raise ValueError(
                                    "SimLingo 6D adapter metadata mismatch: "
                                    f"adapter_bs={adapter_meta.batch_size}, adapter_np={adapter_meta.num_tiles}, "
                                    f"expected_bs={BS}, expected_np={NP}."
                                )
                        else:
                            pixel_values_flat = pixel_values_tmp.reshape(BS * NP, C, H, W)
                        tiles_per_sample = [int(NP)] * BS
                    elif pixel_values_tmp.dim() == 5:
                        # Backward-compatible 5D path: [BS, NP, C, H, W]
                        BS_pv, NP, C, H, W = pixel_values_tmp.shape
                        if BS_pv != BS:
                            raise ValueError(
                                f"pixel_values batch size {BS_pv} does not match input_ids batch size {BS}."
                            )
                        pixel_values_flat = pixel_values_tmp.reshape(BS * NP, C, H, W)
                        tiles_per_sample = [int(NP)] * BS
                    elif pixel_values_tmp.dim() == 4:
                        # Ambiguous without explicit per-sample tile metadata; require equal split.
                        pixel_values_flat = pixel_values_tmp
                        total_tiles = int(pixel_values_flat.shape[0])
                        if BS <= 0 or total_tiles % BS != 0:
                            raise ValueError(
                                "Cannot infer per-sample tile count from 4D pixel_values: "
                                f"total_tiles={total_tiles}, batch_size={BS}."
                            )
                        NP = total_tiles // BS
                        tiles_per_sample = [int(NP)] * BS
                    else:
                        raise ValueError(
                            f"pixel_values of shape {pixel_values_tmp.shape}, expect to be of 4, 5, or 6 dimensions"
                        )

                    mode = self._get_vision_tokenizer_mode()
                    if mode == "adaptive_m2":
                        # Adaptive path returns variable-length per-sample token lists.
                        sample_features = self._extract_visual_features_adaptive_m2(
                            pixel_values_tmp, batch_size=BS, tiles_per_sample=tiles_per_sample
                        )
                        # Validate dims.
                        fixed = []
                        for b in range(BS):
                            feats_b = sample_features[b]
                            if feats_b.dim() != 2:
                                raise ValueError(
                                    f"Adaptive M2 visual features for sample {b} must be [N,C], got {tuple(feats_b.shape)}"
                                )
                            if int(feats_b.shape[-1]) != C_embed:
                                raise ValueError(
                                    "Adaptive M2 visual feature hidden dimension does not match language embedding dimension: "
                                    f"feature_dim={int(feats_b.shape[-1])}, expected={C_embed}, sample={b}."
                                )
                            fixed.append(feats_b)
                        sample_features = fixed
                    else:
                        image_features = self._extract_visual_features(pixel_values_flat)

                        # Normalize to [BS * NP, n_tokens_per_tile, C_embed]
                        if image_features.dim() == 3:
                            if image_features.shape[0] != BS * NP:
                                raise ValueError(
                                    "Extracted visual feature batch dimension does not match tile count: "
                                    f"feature_batch={image_features.shape[0]}, expected={BS * NP}."
                                )
                            if image_features.shape[-1] != C_embed:
                                raise ValueError(
                                    "Extracted visual feature hidden dimension does not match language embedding dimension: "
                                    f"feature_dim={image_features.shape[-1]}, expected={C_embed}."
                                )
                            image_features = image_features.reshape(BS, NP, -1, C_embed)
                        elif image_features.dim() == 2:
                            total_feature_tokens = int(image_features.shape[0])
                            if image_features.shape[-1] != C_embed:
                                raise ValueError(
                                    "Extracted visual feature hidden dimension does not match language embedding dimension: "
                                    f"feature_dim={image_features.shape[-1]}, expected={C_embed}."
                                )
                            expected_per_tile = total_feature_tokens // (BS * NP)
                            if BS * NP * expected_per_tile != total_feature_tokens:
                                raise ValueError(
                                    "Cannot infer per-tile visual token count from flattened features: "
                                    f"total_feature_tokens={total_feature_tokens}, batch_size={BS}, tiles_per_sample={NP}."
                                )
                            image_features = image_features.reshape(BS, NP, expected_per_tile, C_embed)
                        else:
                            raise ValueError(
                                f"Unexpected extracted visual feature shape {tuple(image_features.shape)}; expected 2D or 3D tensor."
                            )

                        sample_features = [image_features[b].reshape(-1, C_embed) for b in range(BS)]
                    if per_sample_visual_tokens is None:
                        per_sample_visual_tokens = sample_features
                    else:
                        if len(per_sample_visual_tokens) != len(sample_features):
                            raise ValueError("Per-sample visual feature collection has inconsistent batch size.")
                        per_sample_visual_tokens = [
                            torch.cat([per_sample_visual_tokens[b], sample_features[b]], dim=0)
                            for b in range(BS)
                        ]

                # Per-sample placeholder assignment (no cross-sample flattening, no truncation fallback).
                token_counts = []
                for b in range(BS):
                    selected = (input_ids[b] == self.img_context_token_id)
                    n_placeholders = int(selected.sum().item())
                    vit_embeds_b = per_sample_visual_tokens[b]
                    n_visual_tokens = int(vit_embeds_b.shape[0])
                    token_counts.append({"sample_index": b, "placeholders": n_placeholders, "visual_tokens": n_visual_tokens})
                    if n_placeholders != n_visual_tokens:
                        raise ValueError(
                            "IMG_CONTEXT placeholder count does not match visual feature count "
                            f"for sample {b}: placeholders={n_placeholders}, visual_tokens={n_visual_tokens}, "
                            f"tiles_per_sample={tiles_per_sample[b] if 'tiles_per_sample' in locals() else 'unknown'}, "
                            f"seq_len={int(input_ids.shape[1])}."
                        )
                    if n_placeholders > 0:
                        inputs_embeds[b, selected] = vit_embeds_b.to(
                            device=inputs_embeds.device,
                            dtype=inputs_embeds.dtype,
                        )
                self._last_visual_token_counts = token_counts
            # pixel_values is not None but is empty ---> text only cases
            elif pixel_values is not None and input_ids.shape[1] != 1 and pixel_values.size(0) == 0:
                # there are no images
                pass
            
            adaptor_dict['language_inputs'] = inputs_embeds
            start_id = adaptor_dict['perm'][:,0]
            
            for b, i in enumerate(start_id):
                adaptor_dict['inputs'][b][:len(adaptor_dict['language_inputs'][b])-i] = inputs_embeds[b][i:]
            
        return adaptor_dict
            