"""Independent GI-PVL adapter preserving the fixed baseline two-way order."""

from __future__ import annotations

import torch.nn as nn

from .gi_prob_attention import GIProbCrossAttention


class GITwoWayTransformerLayer(nn.Module):
    def __init__(self, embed_dim: int, beta: float = 2.35, gate_init: float = 0.0):
        super().__init__()
        self.cross_attn_img_to_txt = GIProbCrossAttention(embed_dim, beta, gate_init)
        self.cross_attn_txt_to_img = GIProbCrossAttention(embed_dim, beta, gate_init)

    def forward(
        self,
        img_tokens,
        txt_tokens,
        *,
        return_aux: bool = False,
        global_query_index: int = 0,
        context_has_cls: bool = True,
        layer_index: int = -1,
        debug_full_aux: bool = False,
    ):
        # Fixed baseline direction 1: visual query -> text context.
        img_tokens = self.cross_attn_img_to_txt(img_tokens, txt_tokens)

        # Fixed baseline direction 2: text query -> updated visual context.
        if return_aux:
            txt_tokens, spatial_aux = self.cross_attn_txt_to_img(
                txt_tokens,
                img_tokens,
                return_aux=True,
                spatial_context=True,
                global_query_index=global_query_index,
                context_has_cls=context_has_cls,
                layer_index=layer_index,
                direction="text_to_visual",
                debug_full_aux=debug_full_aux,
            )
            return img_tokens, txt_tokens, spatial_aux

        txt_tokens = self.cross_attn_txt_to_img(txt_tokens, img_tokens)
        return img_tokens, txt_tokens


class GIPVLAdapter(nn.Module):
    """PVL adapter with an opt-in compressed auxiliary output."""

    def __init__(
        self,
        in_channels_vis: int,
        in_channels_txt: int,
        adapter_channels: int,
        beta: float,
        gate_init: float,
        layer_index: int = -1,
        global_query_index: int = 0,
        debug_full_aux: bool = False,
    ):
        super().__init__()
        self.proj_vis_down = nn.Sequential(
            nn.Linear(in_channels_vis, adapter_channels, bias=False)
        )
        self.proj_txt_down = nn.Linear(in_channels_txt, adapter_channels, bias=False)
        self.proj_vis_up = nn.Linear(adapter_channels, in_channels_vis, bias=False)
        self.proj_txt_up = nn.Linear(adapter_channels, in_channels_txt, bias=False)
        self.two_way = GITwoWayTransformerLayer(adapter_channels, beta, gate_init)
        self.layer_index = int(layer_index)
        self.global_query_index = int(global_query_index)
        self.debug_full_aux = bool(debug_full_aux)

    def forward(self, vis, text, *, return_aux: bool = False):
        visual_down = self.proj_vis_down(vis)
        text_down = self.proj_txt_down(text)

        if return_aux:
            visual_fused, text_fused, spatial_aux = self.two_way(
                visual_down,
                text_down,
                return_aux=True,
                global_query_index=self.global_query_index,
                context_has_cls=True,
                layer_index=self.layer_index,
                debug_full_aux=self.debug_full_aux,
            )
        else:
            visual_fused, text_fused = self.two_way(visual_down, text_down)

        visual_output = self.proj_vis_up(visual_fused)
        text_output = self.proj_txt_up(text_fused)

        if return_aux:
            return visual_output, text_output, spatial_aux
        return visual_output, text_output
