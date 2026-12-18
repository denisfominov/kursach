# общие функции для ноутбуков: clip, dinov2 и метрики

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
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


def load_dino(path):
    model = AutoModel.from_pretrained(path).to(DEVICE).eval()
    processor = AutoImageProcessor.from_pretrained(path)
    return model, processor


@torch.no_grad()
def dino_embeddings(model, processor, images, batch_size=64):
    # вектор cls-токена dinov2, смотрит только на картинку, текст не нужен
    out = []
    for i in range(0, len(images), batch_size):
        batch = [Image.open(x).convert("RGB") for x in images[i:i + batch_size]]
        inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
        emb = model(**inputs).pooler_output
        out.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
    return torch.cat(out).numpy()


def clip_score(img_emb, txt_emb):
    # clipscore как в hessel et al. 2021, но без множителя 2.5: 100 * max(cos, 0)
    cos = (img_emb * txt_emb).sum(axis=1)
    return 100 * np.clip(cos, 0, None)


def bootstrap_ci(values, n_boot=10000, seed=0, level=0.95):
    # среднее и интервал (по умолчанию 95%). для парного сравнения передаем разницы по запросам
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    tail = 50 * (1 - level)
    return values.mean(), np.percentile(means, tail), np.percentile(means, 100 - tail)


def center_square(image, size=512):
    # фото coco 4:3, а генерация 1:1 - обрезаем фото до квадрата
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return image.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
