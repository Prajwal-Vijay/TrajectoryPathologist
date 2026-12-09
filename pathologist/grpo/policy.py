"""Batched, differentiable OpenVLA action-token policy for LIBERO Spatial.

Inputs are 224x224 processor-ready images from the LIBERO adapter, or upright
256x256 pre-action sensor frames (as stored by the rollout/replay backend).
The latter use the adapter's single shared JPEG/resize/center crop transform.
``sample`` returns CPU arrays; ``log_prob`` returns a differentiable [batch, 7]
tensor. Replay the original image, instruction, token IDs and temperature.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID = "openvla/openvla-7b-finetuned-libero-spatial"
MODEL_REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
CODE_ID = "openvla/openvla-7b"
CODE_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"


@dataclass
class SampledActions:
    tokens: np.ndarray   # [B, 7] absolute Llama vocabulary IDs, int64
    logps: np.ndarray    # [B, 7] log p(token | image, prompt, previous tokens)
    actions: np.ndarray  # [B, 7] natural OpenVLA actions, before simulator gripper conversion


class OpenVLAPolicy(nn.Module):
    @classmethod
    def from_pretrained(
        cls, checkpoint: str | Path | None = None, *, source_dir: str | Path | None = None,
        device: str | torch.device = "cuda:0", lora_rank: int = 16,
        lora_alpha: int | None = None, adapter_path: str | Path | None = None,
        batch_tile: int = 4,
    ) -> OpenVLAPolicy:
        """Load the BF16 base and either a new zero-delta LoRA or a saved adapter.

        ``source_dir`` may point at an upstream OpenVLA checkout or its
        prismatic/extern/hf directory. A checkout named ``openvla`` next to a
        local checkpoint is discovered automatically (no network required).
        Otherwise use the pinned, standalone Hugging Face model code.
        Keep ``batch_tile`` fixed across rollout, update and checkpoint reload
        when bitwise replay probabilities are needed; caller batch sizes may vary.
        """
        from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
        from transformers import AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        if batch_tile < 1:
            raise ValueError("batch_tile must be positive")
        checkpoint = str(checkpoint or os.environ.get("OPENVLA_CHECKPOINT") or MODEL_ID)
        source_dir = source_dir or os.environ.get("OPENVLA_SOURCE")
        if source_dir is None and Path(checkpoint).is_dir():
            sibling = Path(checkpoint).resolve().parent / "openvla"
            if (sibling / "prismatic/extern/hf/modeling_prismatic.py").is_file():
                source_dir = sibling
        if source_dir is not None:
            src = Path(source_dir)
            src = src / "prismatic/extern/hf" if (src / "prismatic/extern/hf").is_dir() else src
            if not (src / "modeling_prismatic.py").is_file():
                raise ValueError(f"No upstream HF model implementation in {src}")
            code_source, code_kwargs = str(src), {}
        else:
            code_source, code_kwargs = CODE_ID, {"revision": CODE_REVISION}

        def upstream(name):
            return get_class_from_dynamic_module(name, code_source, **code_kwargs)

        revision = {"revision": MODEL_REVISION} if checkpoint == MODEL_ID else {}
        config = upstream("configuration_prismatic.OpenVLAConfig").from_pretrained(checkpoint, **revision)
        model = upstream("modeling_prismatic.OpenVLAForActionPrediction").from_pretrained(
            checkpoint, config=config, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, device_map={"": str(device)}, **revision,
        )
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, **revision)
        image_processor = upstream("processing_prismatic.PrismaticImageProcessor").from_pretrained(
            checkpoint, **revision,
        )
        model.requires_grad_(False)
        if adapter_path is None:
            if lora_rank < 1:
                raise ValueError("lora_rank must be positive")
            lora = LoraConfig(
                r=lora_rank, lora_alpha=lora_alpha if lora_alpha is not None else 2 * lora_rank,
                target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
                task_type="CAUSAL_LM",
            )
        else:
            lora = LoraConfig.from_pretrained(str(adapter_path))
            lora.inference_mode = False
        model.language_model = get_peft_model(model.language_model, lora)
        # Upcast BEFORE restoring trained values. Loading an FP32 checkpoint
        # directly into PEFT's initial BF16 tensors silently rounds the update.
        for param in model.language_model.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        if adapter_path is not None:
            weights = load_peft_weights(str(adapter_path), device="cpu")
            status = set_peft_model_state_dict(model.language_model, weights)
            trainable = {k for k, v in model.language_model.named_parameters() if v.requires_grad}
            if trainable.intersection(status.missing_keys) or status.unexpected_keys:
                raise ValueError(f"Incomplete or incompatible language model adapter: {adapter_path}")
        return cls(model, tokenizer, image_processor, batch_tile=batch_tile)

    def __init__(self, model, tokenizer, image_processor, *, batch_tile=4):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.batch_tile = batch_tile
        self.action_dim = model.get_action_dim("libero_spatial")
        self.token_max = int(model.vocab_size)  # exclusive, excludes vocab padding
        self.token_min = self.token_max - int(model.config.n_action_bins)
        if self.token_max != tokenizer.vocab_size or self.action_dim != 7:
            raise ValueError("Expected the OpenVLA LIBERO Spatial vocabulary and action space")
        for key in ("mean", "std"):
            values = [v for norm in image_processor.tvf_normalize_params for v in norm[key]]
            self.register_buffer(f"_image_{key}", torch.tensor(values, device=self.device).view(1, -1, 1, 1),
                                 persistent=False)
        self.eval()

    def train(self, mode=True):
        # A GRPO update differentiates a deterministic forward pass; turning
        # on dropout or vision augmentation here would change the distribution.
        super().train(mode)
        self.model.eval()
        return self

    @property
    def device(self):
        return self.model.get_input_embeddings().weight.device

    @property
    def _llama(self):
        # PEFT injects LoRA directly into the LlamaDecoderLayers. Calling these
        # layers bypasses only the full-vocabulary head, not the LoRA update.
        return self.model.language_model.get_base_model()

    @staticmethod
    @lru_cache(maxsize=256)
    def _prompt(tokenizer, instruction: str):
        prompt = f"In: What action should the robot take to {instruction.strip().lower()}?\nOut:"
        ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        if ids[0] != tokenizer.bos_token_id:
            raise ValueError("OpenVLA multimodal packing requires a BOS token")
        # Upstream predict_action appends the empty SentencePiece token after ':'.
        return tuple(ids if ids[-1] == 29871 else [*ids, 29871])

    def _pixels(self, images):
        arrays = []
        for frame in images:
            array = np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame)
            if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
                raise ValueError("Expected an upright uint8 HWC RGB image")
            if array.shape[:2] == (256, 256):
                from .libero import policy_rgb

                # policy_rgb consumes *unrotated* sensor images; here the
                # caller already oriented the frame. The two views cancel.
                array = policy_rgb(array[::-1, ::-1])
            arrays.append(array)
        if (all(a.shape[:2] == (224, 224) for a in arrays) and
                self.image_processor.image_resize_strategy == "resize-naive" and
                all(tuple(s[-2:]) == (224, 224) for s in self.image_processor.input_sizes)):
            # At the checkpoint resolution both resize and center crop in the
            # upstream processor are identity. Normalize the batch on the GPU
            # instead of running the same CPU transforms per image/backbone.
            rgb = torch.from_numpy(np.stack(arrays)).to(self.device).permute(0, 3, 1, 2).float().div_(255)
            return torch.cat((rgb, rgb), dim=1).sub_(self._image_mean).div_(self._image_std).to(torch.bfloat16)
        return torch.stack([self.image_processor.apply_transform(Image.fromarray(a)) for a in arrays]).to(
            self.device, torch.bfloat16)

    def _tiles(self, images, instructions):
        """Use identical GEMM/attention shapes irrespective of replay minibatch composition.

        BF16 logits can shift enough to clip an unchanged PPO ratio when the
        prefill shape or single-token decode shape changes. Bucket by prompt
        length and repeat the final row only internally; padded outputs are
        discarded and never participate in a rollout, loss, or reward pool.
        """
        b = len(images)
        labels = [instructions] * b if isinstance(instructions, str) else list(instructions)
        if not b or len(labels) != b:
            raise ValueError("Supply one instruction per image or one shared instruction")
        prompts = [self._prompt(self.tokenizer, label) for label in labels]
        buckets = {}
        for i, row in enumerate(prompts):
            buckets.setdefault(len(row), []).append(i)
        for bucket in buckets.values():
            for start in range(0, len(bucket), self.batch_tile):
                real = bucket[start:start + self.batch_tile]
                tile = real + [real[-1]] * (self.batch_tile - len(real))
                yield real, tile, [images[i] for i in tile], [prompts[i] for i in tile]

    @torch.no_grad()
    def _prefix(self, images, rows):
        pixels = self._pixels(images)
        patches = self.model.projector(self.model.vision_backbone(pixels))
        embed = self.model.get_input_embeddings()(torch.tensor(rows, device=self.device))
        # Upstream Prismatic inserts projected visual patches immediately after BOS.
        return torch.cat((embed[:, :1], patches, embed[:, 1:]), dim=1)

    def _logps(self, hidden, temperature):
        # Apply the *same* constrained categorical distribution at collection
        # and update time. Only project the requested hidden states and 256
        # valid token rows instead of [batch, all image/text positions, 32064].
        weights = self._llama.lm_head.weight[self.token_min:self.token_max]
        logits = F.linear(hidden, weights).float()
        return F.log_softmax(logits / temperature, dim=-1)

    @staticmethod
    def _check_temperature(temperature):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive; use greedy=True for argmax")

    def _run(self, images, instructions, temperature, *, recorded=None, greedy=False, generator=None):
        self._check_temperature(temperature)
        token_parts, lp_parts, order = [], [], []
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            for real, tile, frames, prompts in self._tiles(images, instructions):
                ids = None if recorded is None else recorded[tile]
                out = self._llama.model(inputs_embeds=self._prefix(frames, prompts),
                                        use_cache=True, return_dict=True)
                tokens, chosen = [], []
                for i in range(self.action_dim):
                    lp = self._logps(out.last_hidden_state[:, -1], temperature)
                    if ids is None:
                        ix = (lp.argmax(-1, keepdim=True) if greedy else
                              torch.multinomial(lp.exp(), 1, generator=generator))
                        token = ix + self.token_min
                    else:
                        token = ids[:, i:i+1]
                        ix = token - self.token_min
                    tokens.append(token)
                    chosen.append(lp.gather(-1, ix))
                    if i + 1 < self.action_dim:
                        out = self._llama.model(input_ids=token, past_key_values=out.past_key_values,
                                                use_cache=True, return_dict=True)
                token_parts.append(torch.cat(tokens, dim=1)[:len(real)])
                lp_parts.append(torch.cat(chosen, dim=1)[:len(real)])
                order.extend(real)
        tokens, logps = torch.cat(token_parts), torch.cat(lp_parts)
        if order != list(range(len(order))):
            inverse = np.argsort(order).tolist()
            tokens, logps = tokens[inverse], logps[inverse]
        return tokens, logps

    @torch.no_grad()
    def sample(self, images: Sequence, instructions: str | Sequence[str], *,
               temperature: float = 1.0, greedy: bool = False,
               generator: torch.Generator | None = None) -> SampledActions:
        """Sample seven true autoregressive tokens per image using a batched KV cache.

        A supplied generator must live on the policy device. Greedy selection
        still reports logps under the temperature-scaled categorical policy.
        """
        ids, chosen = self._run(images, instructions, temperature, greedy=greedy, generator=generator)
        ids = ids.cpu().numpy()
        return SampledActions(ids, chosen.cpu().numpy(), self.decode(ids))

    def decode(self, tokens, *, for_libero: bool = False) -> np.ndarray:
        """Return natural OpenVLA actions (or opt into OSC gripper conversion)."""
        ids = tokens.detach().cpu().numpy() if torch.is_tensor(tokens) else np.asarray(tokens)
        if (ids.ndim < 1 or ids.shape[-1] != self.action_dim or ids.dtype.kind not in "iu"
                or not ((ids >= self.token_min) & (ids < self.token_max)).all()):
            raise ValueError("Invalid OpenVLA action-token sequence")
        centers = self.model.bin_centers
        norm = centers[np.clip(self.token_max - 1 - ids.astype(np.int64), 0, len(centers) - 1)]
        stats = self.model.get_action_stats("libero_spatial")
        lo, hi = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        actions = np.where(stats.get("mask", True), (norm + 1) * 0.5 * (hi - lo) + lo, norm)
        if for_libero:
            actions[..., -1] = -np.sign(2 * actions[..., -1] - 1)
        return actions.astype(np.float32)

    def log_prob(self, images: Sequence, instructions: str | Sequence[str], tokens, *,
                 temperature: float = 1.0) -> torch.Tensor:
        """Differentiable teacher forcing through the same cached path as collection."""
        ids = torch.as_tensor(tokens, device=self.device)
        if (ids.shape != (len(images), self.action_dim) or ids.is_floating_point()
                or ids.is_complex() or ids.dtype == torch.bool):
            raise ValueError("Invalid batch of recorded OpenVLA token IDs")
        ids = ids.long()
        if not ((ids >= self.token_min) & (ids < self.token_max)).all():
            raise ValueError("Recorded token IDs are outside OpenVLA's action vocabulary")
        return self._run(images, instructions, temperature, recorded=ids)[1]

    def save_adapter(self, path: str | Path) -> None:
        """Save just the trainable language-model adapter (PEFT format)."""
        self.model.language_model.save_pretrained(str(path), save_embedding_layers=False)
