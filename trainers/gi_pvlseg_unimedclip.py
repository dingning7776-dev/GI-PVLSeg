"""Independent UniMedCLIP GI-PVL model path.

Importing this module performs no checkpoint lookup, filesystem creation, or
network access. Loading is restricted to the explicit build function.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from open_clip_lib import HFTokenizer, create_model_and_transforms, get_mean_std
from torch.nn import functional as F

from .gi_outputs import GIPVLAux, GIPVLModelOutput
from .gi_pvl_adapter import GIPVLAdapter
from .posterior_outputs import collect_stochastic_logits, validate_num_samples
from .semantic_outputs import SemanticFeatureAux
from .scale_block import ScaleBlock


def download_gi_checkpoint(filename: str) -> str:
    """Resolve a UniMedCLIP checkpoint only during an explicit build call."""

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    local_path = os.path.join(checkpoint_dir, filename)
    if os.path.isfile(local_path):
        return local_path
    hf_hub_download(
        repo_id="TahaKoleilat/MedCLIPSeg",
        repo_type="model",
        filename=f"checkpoints/{filename}",
        local_dir=".",
        local_dir_use_symlinks=False,
    )
    return local_path


def load_gi_unimedclip_to_device(cfg):
    if cfg.MODEL.BACKBONE == "ViT-B/16":
        model_name = "ViT-B-16-quickgelu"
        pretrained_weights = download_gi_checkpoint("unimed_clip_vit_b16.pt")
    elif cfg.MODEL.BACKBONE == "ViT-L/14":
        model_name = "ViT-L-14-336-quickgelu"
        pretrained_weights = download_gi_checkpoint(
            "unimed_clip_vit_l14_base_text_encoder.pt"
        )
    else:
        raise NotImplementedError(f"Backbone {cfg.MODEL.BACKBONE} not implemented")

    text_encoder_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
    mean, std = get_mean_std()
    model, _, _ = create_model_and_transforms(
        model_name,
        pretrained_weights,
        precision="amp",
        device=cfg.MODEL.DEVICE,
        force_quick_gelu=True,
        mean=mean,
        std=std,
        inmem=True,
        text_encoder_name=text_encoder_name,
    )
    return model.to(cfg.MODEL.DEVICE).eval()


class GICustomCLIP(nn.Module):
    """UniMedCLIP segmentation model with independent GI-PVL adapters."""

    def __init__(self, cfg, clip_model, output_hidden_states: bool = False):
        super().__init__()
        self.cfg = cfg
        self.vision_model = clip_model.visual
        self.text_model = clip_model.text_encoder
        self.logit_scale = clip_model.logit_scale
        self.temperature = cfg.MODEL.TEMPERATURE
        self.fusion_stages = cfg.MODEL.LAYERS

        if cfg.MODEL.BACKBONE == "ViT-B/16":
            self.embed_dim = 768
            self.patch_size = 16
            self.text_proj_dim = 512
        elif cfg.MODEL.BACKBONE == "ViT-L/14":
            self.embed_dim = 1024
            self.patch_size = 14
            self.text_proj_dim = 768
            raise NotImplementedError("ViT-L/14 not implemented yet")
        else:
            raise NotImplementedError(f"Backbone {cfg.MODEL.BACKBONE} not implemented")

        self.output_hidden_states = output_hidden_states
        self.dtype = self.text_model.transformer.dtype
        self.im_size = cfg.DATASET.SIZE
        self.device = cfg.MODEL.DEVICE
        self.tokenizer = HFTokenizer(
            "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
            context_length=256,
            **{},
        )

        adapter_channels = cfg.MODEL.ADAPTER_DIM
        self.num_upscale = cfg.MODEL.NUM_UPSCALE
        self.beta = cfg.MODEL.BETA
        self.gate_init = cfg.MODEL.GATE_INIT
        global_query_index = cfg.MODEL.GI_PVL.GLOBAL_TEXT_TOKEN_INDEX
        debug_full_aux = cfg.MODEL.GI_PVL.DEBUG_FULL_AUX
        semantic_aux_cfg = getattr(cfg.MODEL, "SEMANTIC_AUX", None)
        self.return_semantic_aux_during_train = bool(
            semantic_aux_cfg is not None
            and semantic_aux_cfg.ENABLED
            and semantic_aux_cfg.RETURN_DURING_TRAIN
        )

        self.mask_head = nn.Sequential(
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
        )
        self.upscale = nn.Sequential(
            *[ScaleBlock(self.text_proj_dim) for _ in range(self.num_upscale)]
        )
        self.pvl_adapters = nn.ModuleList(
            [
                GIPVLAdapter(
                    in_channels_vis=self.embed_dim,
                    in_channels_txt=self.embed_dim,
                    adapter_channels=adapter_channels,
                    beta=self.beta,
                    gate_init=self.gate_init,
                    layer_index=layer_index,
                    global_query_index=global_query_index,
                    debug_full_aux=debug_full_aux,
                )
                for layer_index in self.fusion_stages
            ]
        )

    def encode_text_image(
        self,
        tokenized_prompts,
        text_prompts,
        image,
        attention_mask: Optional[torch.LongTensor] = None,
        *,
        return_gi_aux: bool = False,
    ):
        if attention_mask is None:
            attention_mask = (
                tokenized_prompts != self.text_model.config.pad_token_id
            ).long()

        text_tokens = self.text_model.transformer.embeddings(inputs_embeds=text_prompts)
        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(
            self.dtype
        ).min

        image_tokens = self.vision_model.conv1(image)
        image_tokens = image_tokens.reshape(
            image_tokens.shape[0], image_tokens.shape[1], -1
        )
        image_tokens = image_tokens.permute(0, 2, 1)
        image_tokens = torch.cat(
            [
                self.vision_model.class_embedding.to(image_tokens.dtype)
                + torch.zeros(
                    image_tokens.shape[0],
                    1,
                    image_tokens.shape[-1],
                    dtype=image_tokens.dtype,
                    device=image_tokens.device,
                ),
                image_tokens,
            ],
            dim=1,
        )
        image_tokens = image_tokens + self.vision_model.positional_embedding.to(
            image_tokens.dtype
        )
        image_tokens = self.vision_model.ln_pre(image_tokens)
        image_tokens = image_tokens.permute(1, 0, 2)

        hidden_states = []
        spatial_layers = []
        for layer_index, (vision_block, text_layer) in enumerate(
            zip(
                self.vision_model.transformer.resblocks,
                self.text_model.transformer.encoder.layer,
            )
        ):
            if layer_index in self.fusion_stages:
                adapter_index = self.fusion_stages.index(layer_index)
                if return_gi_aux:
                    visual_delta, text_delta, spatial_aux = self.pvl_adapters[
                        adapter_index
                    ](image_tokens.transpose(1, 0), text_tokens, return_aux=True)
                    spatial_layers.append(spatial_aux)
                else:
                    visual_delta, text_delta = self.pvl_adapters[adapter_index](
                        image_tokens.transpose(1, 0), text_tokens
                    )
                text_tokens = text_tokens + text_delta
                image_tokens = image_tokens + visual_delta.transpose(1, 0)

            image_tokens = vision_block(image_tokens)
            text_tokens = text_layer(
                text_tokens, attention_mask=extended_attention_mask
            )
            hidden_states.append(image_tokens)
            text_tokens = text_tokens[0]

        image_tokens = image_tokens.permute(1, 0, 2)
        image_tokens = self.vision_model.ln_post(image_tokens)
        if self.vision_model.proj is not None:
            image_tokens = image_tokens @ self.vision_model.proj

        pooled_output = text_tokens[:, 0, :]
        projected_text = self.text_model.proj(pooled_output)
        # Retain the fixed baseline's full-token projection operation even
        # though only the pooled projection is returned.
        text_tokens = self.text_model.proj(text_tokens)

        base_outputs = (
            (image_tokens, hidden_states, projected_text)
            if self.output_hidden_states
            else (image_tokens, projected_text)
        )
        if return_gi_aux:
            return (*base_outputs, GIPVLAux.from_layers(spatial_layers))
        return base_outputs

    def compute_seg_logits(self, image_features, text_features, batch, height, width):
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        class_token = image_features[:, 0, :]
        class_token = class_token / class_token.norm(dim=-1, keepdim=True)
        segmentation_features = image_features[:, 1:, :]
        segmentation_features = segmentation_features / segmentation_features.norm(
            dim=-1, keepdim=True
        )
        patch_height = height // self.patch_size
        patch_width = width // self.patch_size
        segmentation_features = segmentation_features.reshape(
            batch, patch_height, patch_width, -1
        ).permute(0, 3, 1, 2)
        segmentation_logits = torch.einsum(
            "bqc,bchw->bqhw",
            self.mask_head(text_features).unsqueeze(1),
            self.upscale(segmentation_features),
        )
        segmentation_logits = F.interpolate(
            segmentation_logits,
            self.im_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return segmentation_logits, class_token

    @staticmethod
    def soft_cross_entropy(prediction_logits, soft_targets):
        log_probabilities = F.log_softmax(prediction_logits, dim=-1)
        return -(soft_targets * log_probabilities).sum(dim=-1).mean()

    def forward(self, image, text, num_samples=30):
        sample_count = validate_num_samples(num_samples)
        batch, _, height, width = image.shape
        _ = self.logit_scale.exp()
        tokenized_prompts = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            prompts = self.text_model.transformer.embeddings.word_embeddings(
                tokenized_prompts
            ).type(self.dtype)

        if self.training:
            image_features, text_features, gi_aux = self.encode_text_image(
                tokenized_prompts, prompts, image, return_gi_aux=True
            )
            first_segmentation_logits, _ = self.compute_seg_logits(
                image_features, text_features, batch, height, width
            )
            patch_features = image_features[:, 1:, :]
            patch_features = patch_features / patch_features.norm(
                dim=-1, keepdim=True
            )
            # Keep the original SoftCon algebra, but evaluate its normalization,
            # similarities and cross-entropies in FP32.  With B=2 the default
            # GradScaler scale (65536) can overflow the FP16 normalization
            # backward before unscale even though the unscaled gradient is
            # finite.  Moving this reduction boundary to FP32 preserves AMP for
            # the model while preventing a false first-step overflow.
            with torch.autocast(device_type=image.device.type, enabled=False):
                softcon_patch_features = F.normalize(
                    image_features[:, 1:, :].float(), dim=-1
                )
                softcon_text_features = text_features.float()
                patch_mean = softcon_patch_features.mean(dim=1)
                logits_per_image = (
                    patch_mean @ softcon_text_features.T
                ) / self.temperature
                logits_per_text = (
                    softcon_text_features @ patch_mean.T
                ) / self.temperature
                with torch.no_grad():
                    text_similarity = (
                        softcon_text_features @ softcon_text_features.T
                    ) / self.temperature
                    text_similarity = text_similarity / text_similarity.norm(
                        dim=-1, keepdim=True
                    )
                    soft_targets = F.softmax(text_similarity, dim=-1)
                loss_image_to_text = self.soft_cross_entropy(
                    logits_per_image, soft_targets
                )
                loss_text_to_image = self.soft_cross_entropy(
                    logits_per_text, soft_targets.T
                )
                softcon_loss = (loss_image_to_text + loss_text_to_image) / 2
            semantic_aux = None
            if self.return_semantic_aux_during_train:
                semantic_text_features = F.normalize(text_features, dim=-1)
                semantic_aux = SemanticFeatureAux(
                    patch_features=patch_features,
                    text_features=semantic_text_features,
                    patch_grid_hw=(height // self.patch_size, width // self.patch_size),
                    feature_dtype=patch_features.dtype,
                    feature_normalized=True,
                )
                semantic_aux.validate()

            def sample_segmentation_once():
                sampled_image_features, sampled_text_features = self.encode_text_image(
                    tokenized_prompts, prompts, image
                )
                sampled_logits, _ = self.compute_seg_logits(
                    sampled_image_features,
                    sampled_text_features,
                    batch,
                    height,
                    width,
                )
                return sampled_logits

            segmentation_samples = collect_stochastic_logits(
                sample_segmentation_once,
                sample_count,
                first_sample=first_segmentation_logits,
            )
            return GIPVLModelOutput(
                seg_logits=segmentation_samples[:, 0],
                softcon_loss=softcon_loss,
                gi_aux=gi_aux,
                seg_logit_samples=segmentation_samples,
                semantic_aux=semantic_aux,
            )

        # The fixed baseline performs and discards one regular stochastic pass
        # before collecting inference samples. Preserve that RNG consumption.
        image_features, text_features = self.encode_text_image(
            tokenized_prompts, prompts, image
        )
        self.compute_seg_logits(
            image_features, text_features, batch, height, width
        )

        def sample_segmentation_once():
            image_features, text_features = self.encode_text_image(
                tokenized_prompts, prompts, image
            )
            segmentation_logits, _ = self.compute_seg_logits(
                image_features, text_features, batch, height, width
            )
            return segmentation_logits

        return collect_stochastic_logits(sample_segmentation_once, sample_count)


def build_gi_pvlseg_unimedclip(cfg):
    """Explicitly load UniMedCLIP and build the independent GI model."""

    clip_model = load_gi_unimedclip_to_device(cfg)
    clip_model.float()
    model = GICustomCLIP(cfg, clip_model)
    for name, parameter in model.named_parameters():
        if any(component in name for component in ("pvl_adapters", "mask_head", "upscale")):
            parameter.requires_grad_(True)
        else:
            parameter.requires_grad_(False)
    return model
