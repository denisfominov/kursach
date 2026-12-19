# скачивает веса моделей в папку models (только fp16 safetensors, без лишних файлов)

from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path("models")

DIFFUSION_FILES = ["model_index.json", "*/*.json", "*/*.txt", "*/*.fp16.safetensors", "LICENSE.md"]
CLIP_FILES = ["*.json", "*.txt", "model.safetensors"]
# у clip b/32 нет safetensors, только bin
CLIP_B32_FILES = ["*.json", "*.txt", "pytorch_model.bin"]

MODELS = {
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", DIFFUSION_FILES),
    "sd-turbo": ("stabilityai/sd-turbo", DIFFUSION_FILES),
    "clip-b32": ("openai/clip-vit-base-patch32", CLIP_B32_FILES),
    "clip-l14": ("openai/clip-vit-large-patch14", CLIP_FILES),
    "dinov2-small": ("facebook/dinov2-small", CLIP_FILES),
}


def main():
    for name, (repo, patterns) in MODELS.items():
        print(f"{name}: {repo}")
        # safety checker не качаем, он не нужен для эксперимента
        snapshot_download(repo, local_dir=MODELS_DIR / name, allow_patterns=patterns,
                          ignore_patterns=["safety_checker/*"])
    print("готово")


if __name__ == "__main__":
    main()
