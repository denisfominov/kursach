# общие функции для ноутбуков: clip и clipscore

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from transformers.utils import logging

logging.disable_progress_bar()

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_clip(path):
    model = CLIPModel.from_pretrained(path).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(path)
    return model, processor


@torch.no_grad()
def image_embeddings(model, processor, images, batch_size=64):
    # images - список путей или картинок PIL
    out = []
    for i in range(0, len(images), batch_size):
        batch = [Image.open(x).convert("RGB") if not isinstance(x, Image.Image) else x
                 for x in images[i:i + batch_size]]
        inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
        # в transformers 5 признаки лежат в pooler_output
        emb = model.get_image_features(**inputs).pooler_output
        out.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def text_embeddings(model, processor, texts, batch_size=256):
    out = []
    for i in range(0, len(texts), batch_size):
        inputs = processor(text=list(texts[i:i + batch_size]), return_tensors="pt",
                           padding=True, truncation=True).to(DEVICE)
        emb = model.get_text_features(**inputs).pooler_output
        out.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
    return torch.cat(out).numpy()


def clip_score(img_emb, txt_emb):
    # clipscore как в hessel et al. 2021, но без множителя 2.5: 100 * max(cos, 0)
    cos = (img_emb * txt_emb).sum(axis=1)
    return 100 * np.clip(cos, 0, None)
