"""AnyPaint, Ostris Edit and Krea 2 Identity Edit inference using native Krea 2 blocks.

Reference geometry and isolated K/V attention adapted from krea2-anypaint and
ComfyUI-Krea2-Ostris-Edit. Identity Edit uses ComfyUI's native reference-latent
conditioning path (set reference_latents_method to "index") plus the same reference
geometry and optional reference-attention boost.

The inference implementation in krea2.py is adapted from:

- alexw5702-afk/krea2-anypaint, Copyright (c) 2026 yijunwang2
  https://github.com/alexw5702-afk/krea2-anypaint
- RealRebelAI/ComfyUI-Rebels-Krea2-Outpaint, Copyright (c) 2026 RealRebelAI
  https://github.com/RealRebelAI/ComfyUI-Rebels-Krea2-Outpaint
- ostris/ComfyUI-Krea2-Ostris-Edit, Copyright (c) 2026 Ostris, LLC
  https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit

MIT License

- lbouaraba/comfyui-krea2edit
  https://github.com/lbouaraba/comfyui-krea2edit

Apache 2.0 License

Changes made:
- extracted only essential inference code, no pre-processing
- minimal text encode node with optional VAE
- VAE encode and masking of sampling and reference latents can be done
  externally with base ComfyUI nodes
"""

import math

import comfy.utils
import torch
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.patcher_extension import WrappersMP, copy_nested_dicts
from comfy_api.latest import io
from comfy_extras.nodes_edit_model import ReferenceLatent


def _add_patch(options, name, patch):
    options = copy_nested_dicts(options)
    options.setdefault("patches", {}).setdefault(name, []).append(patch)
    return options


def _register_positions(positions, height, width, target_hw):
    """Center-sample a reference grid over the complete target canvas."""
    positions = positions.clone()
    positions[..., 1] = (positions[..., 1] + 0.5) * (target_hw[0] / height) - 0.5
    positions[..., 2] = (positions[..., 2] + 0.5) * (target_hw[1] / width) - 0.5
    return positions


class AnyPaintPatch:
    def __init__(self, kv_cache, mode="anypaint", ref_boost=1.0):
        self.kv_cache = kv_cache
        self.mode = mode
        self.ref_boost = float(ref_boost)
        self.clear_cache()

    def clear_cache(self):
        self.cache_key = None
        self.references = []
        self.reference_kv = None

    def sample(self, executor, *args, **kwargs):
        self.clear_cache()
        try:
            return executor(*args, **kwargs)
        finally:
            # Do not retain GPU tensors between sampling runs, including failed runs.
            self.clear_cache()

    def _precompute(self, dit, x, timesteps, references, target_hw, options):
        batch = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
        tokens, positions = [], []
        for index, ref in enumerate(references, 1):
            if ref.ndim == 5:
                if ref.shape[2] != 1:
                    raise ValueError("Krea 2 AnyPaint supports still-image references only")
                ref = ref.squeeze(2)
            ref = comfy.utils.repeat_to_batch_size(ref.to(x), batch)
            image, ids, height, width = dit.process_img(ref, index=index)
            tokens.append(image)
            if self.mode == "anypaint":
                ids = _register_positions(ids, height, width, target_hw)
            positions.append(ids)
        hidden = dit.first(torch.cat(tokens, dim=1))
        t0 = dit.tmlp(
            timestep_embedding(torch.zeros_like(timesteps), dit.tdim).unsqueeze(1).to(hidden)
        )
        vec = dit.tproj(t0)
        freqs = dit.pe_embedder(torch.cat(positions, dim=1))
        reference_kv = []

        def capture(q, k, v, pe=None, **kwargs):
            if pe is not None:
                _, k = apply_rope(q, k, pe)
            reference_kv.append((k, v))
            return {}  # The native attention still applies RoPE to its own Q/K.

        options = _add_patch(options, "attn1_patch", capture)
        options.update(block_type="single", total_blocks=len(dit.blocks))
        for index, block in enumerate(dit.blocks):
            options["block_index"] = index
            hidden = block(hidden, vec, freqs, None, transformer_options=options)
        return reference_kv

    def forward(
        self,
        executor,
        x,
        timesteps,
        context,
        attention_mask=None,
        ref_latents=None,
        transformer_options=None,
        **kwargs,
    ):
        options = transformer_options or {}
        if self.mode == "identity_edit":
            return self._identity_forward(
                executor, x, timesteps, context, attention_mask, ref_latents, options, kwargs
            )
        if not ref_latents:
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)

        dit = executor.class_obj
        target_hw = tuple((size + dit.patch - 1) // dit.patch for size in x.shape[-2:])
        if not self.kv_cache:
            # Match the reference implementation's uncached, joint-attention path.
            def register(inputs):
                ids = inputs["img_ids"].clone()
                lengths = inputs["transformer_options"]["reference_image_num_tokens"]
                offset = ids.shape[1] - sum(lengths)
                for ref, length in zip(ref_latents, lengths):
                    height, width = ((s + dit.patch - 1) // dit.patch for s in ref.shape[-2:])
                    ids[:, offset : offset + length] = _register_positions(
                        ids[:, offset : offset + length], height, width, target_hw
                    )
                    offset += length
                return {**inputs, "img_ids": ids}

            if self.mode == "anypaint":
                options = _add_patch(options, "post_input", register)
            kwargs["ref_latents_method"] = "index_timestep_zero"
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)

        batch = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
        key = (target_hw, batch, x.device, x.dtype)
        if (
            key != self.cache_key
            or len(ref_latents) != len(self.references)
            or any(not torch.equal(a, b) for a, b in zip(ref_latents, self.references))
        ):
            self.reference_kv = self._precompute(dit, x, timesteps, ref_latents, target_hw, options)
            self.references = [ref.clone() for ref in ref_latents]
            self.cache_key = key
        reference_kv = self.reference_kv

        def inject(q, k, v, pe=None, extra_options=None, **kwargs):
            if pe is not None:
                q, k = apply_rope(q, k, pe)
            ref_k, ref_v = reference_kv[extra_options["block_index"]]
            return {
                "q": q,
                "k": torch.cat((k, ref_k.to(k)), dim=2),
                "v": torch.cat((v, ref_v.to(v)), dim=2),
                "pe": None,  # Q/K above are already rotated.
            }

        options = _add_patch(options, "attn1_patch", inject)
        return executor(x, timesteps, context, attention_mask, None, options, **kwargs)

    def _identity_forward(
        self, executor, x, timesteps, context, attention_mask, ref_latents, options, kwargs
    ):
        """Use ComfyUI's native reference_latents path with the "index" method.

        Identity Edit conditions clean reference tokens at the real timestep (unlike
        Ostris/AnyPaint's t=0 path), distinguished only by RoPE frame index and placed
        with centered, stride-1 positions when smaller than the target grid.
        """
        kwargs["ref_latents_method"] = "index"
        if not ref_latents:
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)

        dit = executor.class_obj
        target_hw = tuple((size + dit.patch - 1) // dit.patch for size in x.shape[-2:])
        ref_hw = [
            tuple((size + dit.patch - 1) // dit.patch for size in ref.shape[-2:])
            for ref in ref_latents
        ]

        needs_center = any(h < target_hw[0] or w < target_hw[1] for h, w in ref_hw)
        had_process_img = "process_img" in dit.__dict__
        previous_process_img = dit.__dict__.get("process_img")
        original_process_img = dit.process_img if needs_center else None

        def process_img(ref, index=0):
            img, ids, height, width = original_process_img(ref, index=index)
            if index > 0:
                off_h = max(0.0, (target_hw[0] - height) / 2.0)
                off_w = max(0.0, (target_hw[1] - width) / 2.0)
                if off_h != 0.0 or off_w != 0.0:
                    pos = ids.reshape(ids.shape[0], height, width, 3).clone()
                    pos[..., 1] = (
                        torch.arange(height, device=ids.device, dtype=ids.dtype) + off_h
                    )[None, :, None]
                    pos[..., 2] = (torch.arange(width, device=ids.device, dtype=ids.dtype) + off_w)[
                        None, None, :
                    ]
                    ids = pos.reshape(ids.shape[0], height * width, 3)
            return img, ids, height, width

        # Center through process_img rather than a post_input patch: the native
        # post_input loop keeps its returned dict alive until late in _forward,
        # which can crash ComfyUI's malloc-graph allocator on the extra tensor.
        if needs_center:
            dit.__dict__["process_img"] = process_img

        if self.ref_boost != 1.0:
            log_boost = math.log(max(self.ref_boost, 1e-4))

            def boost(q, k, v, pe=None, attn_mask=None, extra_options=None, **kwargs):
                extra_options = extra_options or {}
                lengths = extra_options.get("reference_image_num_tokens") or []
                if not lengths:
                    return {}
                total = q.shape[-2]
                ref_start = total - sum(lengths)
                text_len = extra_options.get("img_slice", [0])[0]
                if ref_start <= text_len:
                    return {}
                last_ref_start = total - lengths[-1]
                bias = torch.zeros((1, 1, total, total), device=q.device, dtype=q.dtype)
                bias[:, :, text_len:ref_start, last_ref_start:total] = log_boost
                if attn_mask is not None:
                    bias = bias + attn_mask
                return {"attn_mask": bias}

            options = _add_patch(options, "attn1_patch", boost)

        try:
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)
        finally:
            if needs_center:
                if had_process_img:
                    dit.__dict__["process_img"] = previous_process_img
                else:
                    dit.__dict__.pop("process_img", None)


class Krea2InpaintModelPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="INPAINT_Krea2InpaintModelPatch",
            display_name="Krea 2 Inpaint Model Patch",
            category="inpaint",
            description=(
                "Apply after Load LoRA with a Krea 2 AnyPaint, Ostris Edit or Identity Edit adapter. "
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input(
                    "kv_cache",
                    default=True,
                    tooltip=("Cache isolated attention K/V. Use only for LoRAs trained with it. "),
                ),
                io.Combo.Input(
                    "mode",
                    ["anypaint", "ostris_edit", "identity_edit"],
                    default="anypaint",
                    tooltip=("Must match the type of LoRA"),
                ),
                io.Float.Input(
                    "ref_strength",
                    "reference strength",
                    default=1.0,
                    min=0.0,
                    max=1000.0,
                    step=0.01,
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, kv_cache=True, mode="anypaint", ref_strength=1.0):
        from comfy.ldm.krea2.model import SingleStreamDiT

        if mode not in ("anypaint", "ostris_edit", "identity_edit"):
            raise ValueError(f"Unknown Krea 2 patch mode: {mode}")
        if not isinstance(model.get_model_object("diffusion_model"), SingleStreamDiT):
            raise TypeError("Krea 2 Inpaint Model Patch requires a Krea 2 model")
        patched = model.clone()
        patch = AnyPaintPatch(kv_cache, mode, ref_strength)
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "inpaint_krea2", patch.forward)
        patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "inpaint_krea2", patch.sample)
        return io.NodeOutput(patched)


class TextEncodeKrea2Inpaint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="INPAINT_TextEncodeKrea2Inpaint",
            display_name="Text Encode Krea 2 Inpaint",
            category="inpaint",
            description=("Encode the prompt and a reference image with Qwen 4B VLM."),
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Image.Input("image"),
                io.Int.Input(
                    "target_size",
                    "encode size",
                    default=384,
                    tooltip=(
                        "Target size for VLM encode of the image. "
                        "Original code uses 384 for AnyPaint and OstrisEdit, 768 for IdentityEdit. "
                    ),
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, clip, prompt, image, target_size=384):
        from comfy.text_encoders.krea2 import KREA2_TEMPLATE

        height, width = image.shape[1:3]
        image = image[..., :3].movedim(-1, 1)
        scale = min(1.0, target_size / max(height, width))
        # Match AnyPaint's 16px reference alignment; never crop the canvas.
        width = max(16, round(width * scale) // 16 * 16)
        height = max(16, round(height * scale) // 16 * 16)
        reference = comfy.utils.common_upscale(image, width, height, "lanczos", "disabled")
        reference = reference.movedim(1, -1)
        tokens = clip.tokenize(
            "Picture 1: <|vision_start|><|image_pad|><|vision_end|>" + prompt,
            images=[reference],
            llama_template=KREA2_TEMPLATE,
        )
        positive = clip.encode_from_tokens_scheduled(tokens)
        return io.NodeOutput(positive)
