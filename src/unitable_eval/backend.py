"""Load official UniTable-Large structure weights without clobbering our ``src`` package."""
from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from src.pubtables.structure import assign_words
from src.unitable_eval.parse import empty_structure, html_tokens_to_structure

DEFAULT_UNITABLE_ROOT = Path(os.environ.get("UNITABLE_ROOT", r"D:\sambasadashiv\unitable"))
STRUCTURE_WEIGHTS = "unitable_large_structure.pt"
IMAGE_MEAN = [0.86597056, 0.88463002, 0.87491087]
IMAGE_STD = [0.20686628, 0.18201602, 0.18485524]


def resolve_device(device: str) -> str:
    text = str(device).strip()
    if text in ("", "cpu"):
        return "cpu"
    if text.isdigit():
        return f"cuda:{text}"
    return text


def _import_unitable(root: Path):
    our_root = Path(__file__).resolve().parents[1]
    blocked = {our_root.resolve(), Path.cwd().resolve()}
    saved_modules = {
        key: sys.modules[key] for key in list(sys.modules) if key == "src" or key.startswith("src.")
    }
    for key in list(saved_modules):
        del sys.modules[key]
    saved_path = list(sys.path)
    sys.path = [str(root)] + [
        entry for entry in sys.path if Path(entry).resolve() not in blocked
    ]
    try:
        from src.model.components import Decoder, Encoder, ImgLinearBackbone
        from src.model.encoderdecoder import EncoderDecoder
        from src.utils.data import (
            greedy_sampling,
            html_str_to_token_list,
            pred_token_within_range,
            subsequent_mask,
        )
        from src.vocab.constant import HTML_TOKENS, TASK_TOKENS
    finally:
        sys.path[:] = saved_path
        unitable_loaded = {
            key: sys.modules[key]
            for key in list(sys.modules)
            if key == "src" or key.startswith("src.")
        }
        for key in list(unitable_loaded):
            del sys.modules[key]
        sys.modules.update(saved_modules)
    return {
        "EncoderDecoder": EncoderDecoder,
        "ImgLinearBackbone": ImgLinearBackbone,
        "Encoder": Encoder,
        "Decoder": Decoder,
        "greedy_sampling": greedy_sampling,
        "html_str_to_token_list": html_str_to_token_list,
        "pred_token_within_range": pred_token_within_range,
        "subsequent_mask": subsequent_mask,
        "HTML_TOKENS": HTML_TOKENS,
        "TASK_TOKENS": TASK_TOKENS,
    }


class UniTableStructureRecognizer:
    def __init__(
        self,
        root: Path = DEFAULT_UNITABLE_ROOT,
        device: str = "cuda:0",
        max_decode_len: int = 512,
    ):
        import tokenizers as tk

        self.root = Path(root)
        self.device = torch.device(resolve_device(device))
        self.max_decode_len = int(max_decode_len)
        self.api = _import_unitable(self.root)

        vocab_path = self.root / "vocab" / "vocab_html.json"
        weights = self.root / "experiments" / "unitable_weights" / STRUCTURE_WEIGHTS
        if not vocab_path.exists():
            raise SystemExit(f"missing UniTable vocab {vocab_path}")
        if not weights.exists():
            raise SystemExit(
                f"missing {weights}; download unitable_large_structure.pt from "
                "https://huggingface.co/poloclub/UniTable"
            )

        d_model = 768
        dropout = 0.2
        backbone = self.api["ImgLinearBackbone"](d_model=d_model, patch_size=16)
        encoder = self.api["Encoder"](
            d_model=d_model,
            nhead=12,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
            nlayer=12,
            ff_ratio=4,
        )
        decoder = self.api["Decoder"](
            d_model=d_model,
            nhead=12,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
            nlayer=4,
            ff_ratio=4,
        )
        self.vocab = tk.Tokenizer.from_file(str(vocab_path))
        self.model = self.api["EncoderDecoder"](
            backbone=backbone,
            encoder=encoder,
            decoder=decoder,
            vocab_size=self.vocab.get_vocab_size(),
            d_model=d_model,
            padding_idx=self.vocab.token_to_id("<pad>"),
            max_seq_len=784,
            dropout=dropout,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        state = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.eos_id = self.vocab.token_to_id("<eos>")
        self.prefix = [self.vocab.token_to_id("[html]")]
        self.html_whitelist = [
            self.vocab.token_to_id(token)
            for token in (["<eos>"] + list(self.api["HTML_TOKENS"]))
            if self.vocab.token_to_id(token) is not None
        ]
        self.transform = transforms.Compose(
            [
                transforms.Resize((448, 448)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
            ]
        )

    def _image_tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_html_tokens(self, image: Image.Image) -> List[str]:
        tensor = self._image_tensor(image)
        memory = self.model.encode(tensor)
        context = torch.tensor(self.prefix, dtype=torch.int32, device=self.device).unsqueeze(0)
        subsequent_mask = self.api["subsequent_mask"]
        pred_token_within_range = self.api["pred_token_within_range"]
        greedy_sampling = self.api["greedy_sampling"]
        for _ in range(self.max_decode_len):
            if int(self.eos_id) in context[0].tolist():
                break
            causal_mask = subsequent_mask(context.shape[1]).to(self.device)
            logits = self.model.decode(
                memory, context, tgt_mask=causal_mask, tgt_padding_mask=None
            )
            logits = self.model.generator(logits)[:, -1, :]
            logits = pred_token_within_range(logits.detach(), white_list=self.html_whitelist)
            _, next_tokens = greedy_sampling(logits)
            context = torch.cat([context, next_tokens], dim=1)
        decoded = self.vocab.decode(context[0].detach().cpu().numpy().tolist(), skip_special_tokens=False)
        return self.api["html_str_to_token_list"](decoded)

    def recognize(self, image: Image.Image, words: list) -> dict:
        tokens = self.predict_html_tokens(image)
        if not tokens:
            return empty_structure()
        pred = html_tokens_to_structure(tokens, image.size)
        if pred["cells"]:
            assign_words(pred["cells"], list(words))
        pred["html_tokens"] = tokens
        return pred
