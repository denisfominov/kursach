# генерирует картинки для всех запросов во всех настройках
# запуск: python generate.py            - все 150 запросов
#         python generate.py --n 10     - только первые 10 (проверка)
#         python generate.py --seed2 --configs sd15_s20 turbo_s1
#                                       - те же настройки с другим seed, для a/a проверки
# уже готовые картинки пропускаются, поэтому прерванный запуск можно продолжить

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler, StableDiffusionPipeline

OUT_DIR = Path("results/images")
LOG_FILE = Path("results/generation_log.csv")
# сдвиг seed для второго прогона: те же запросы и настройки, но другой начальный шум
SEED2_SHIFT = 1_000_000

# меняем одну настройку за раз, базовая: sd15, 20 шагов, guidance 7.5, длинная подпись
CONFIGS = [
    # name,         model,      steps, guidance, caption
    ("sd15_s20",    "sd15",     20,    7.5,      "long"),
    ("sd15_s5",     "sd15",     5,     7.5,      "long"),   # H1
    ("sd15_s10",    "sd15",     10,    7.5,      "long"),
    ("sd15_s40",    "sd15",     40,    7.5,      "long"),
    ("sd15_g1",     "sd15",     20,    1.0,      "long"),   # H2, 1 = без guidance
    ("sd15_g3",     "sd15",     20,    3.0,      "long"),
    ("sd15_g12",    "sd15",     20,    12.0,     "long"),
    ("sd15_short",  "sd15",     20,    7.5,      "short"),  # H4
    ("turbo_s1",    "sd-turbo", 1,     0.0,      "long"),   # H3
    ("turbo_s2",    "sd-turbo", 2,     0.0,      "long"),
    ("turbo_s4",    "sd-turbo", 4,     0.0,      "long"),
    ("turbo_short", "sd-turbo", 4,     0.0,      "short"),  # H4
]


def load_pipeline(name):
    if name == "sd15":
        pipe = StableDiffusionPipeline.from_pretrained(
            "models/sd15", dtype=torch.float16, variant="fp16",
            safety_checker=None, requires_safety_checker=False)
        # dpm++ лучше стандартного pndm на малом числе шагов
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained("models/sd-turbo", dtype=torch.float16, variant="fp16")
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("mps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--configs", nargs="+", default=None, help="только эти настройки")
    parser.add_argument("--seed2", action="store_true", help="другой seed, картинки в results/images_seed2")
    args = parser.parse_args()

    configs = [c for c in CONFIGS if args.configs is None or c[0] in args.configs]
    out_dir = Path("results/images_seed2") if args.seed2 else OUT_DIR
    log_file = Path("results/generation_log_seed2.csv") if args.seed2 else LOG_FILE
    shift = SEED2_SHIFT if args.seed2 else 0

    queries = pd.read_csv("splits/queries.csv")
    if args.n:
        queries = queries.head(args.n)

    new_log = not log_file.exists()
    log = open(log_file, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["config", "id", "seconds", "mean_pixel"])

    for model_name in ["sd15", "sd-turbo"]:
        if not any(c[1] == model_name for c in configs):
            continue
        pipe = load_pipeline(model_name)
        for config, model, steps, guidance, caption in configs:
            if model != model_name:
                continue
            (out_dir / config).mkdir(parents=True, exist_ok=True)
            done = 0
            for _, row in queries.iterrows():
                path = out_dir / config / f"{row['id']}.png"
                if path.exists():
                    continue
                # один и тот же шум для запроса во всех настройках
                generator = torch.Generator("cpu").manual_seed(int(row["id"]) + shift)
                start = time.perf_counter()
                image = pipe(row[f"{caption}_caption"], num_inference_steps=steps,
                             guidance_scale=guidance, generator=generator).images[0]
                torch.mps.synchronize()
                seconds = time.perf_counter() - start
                image.save(path)
                # средняя яркость нужна, чтобы найти черные картинки
                writer.writerow([config, row["id"], round(seconds, 3), round(float(np.asarray(image).mean()), 1)])
                log.flush()
                done += 1
            print(f"{config}: новых картинок {done}")
        del pipe
        torch.mps.empty_cache()
    log.close()


if __name__ == "__main__":
    main()
