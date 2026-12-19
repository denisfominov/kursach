# замер времени генерации для H1 и H3
# мак греется и сбрасывает частоту, поэтому настройки нельзя мерить по очереди:
# первая попадет на холодный мак и окажется быстрее. делаем так:
# обе модели загружены, прогрев, потом для каждого запроса все настройки в случайном порядке

import random
import time

import pandas as pd
import torch

from generate import CONFIGS, load_pipeline

N_PROMPTS = 10
WARMUP_SECONDS = 120

queries = pd.read_csv("splits/queries.csv").head(N_PROMPTS)
configs = [c for c in CONFIGS if c[4] != "short"]  # от длины подписи время почти не зависит
pipes = {"sd15": load_pipeline("sd15"), "sd-turbo": load_pipeline("sd-turbo")}


def run(config, prompt, seed):
    name, model, steps, guidance, caption = config
    generator = torch.Generator("cpu").manual_seed(seed)
    start = time.perf_counter()
    pipes[model](prompt, num_inference_steps=steps, guidance_scale=guidance, generator=generator)
    torch.mps.synchronize()  # ждем, пока видеокарта реально досчитает
    return time.perf_counter() - start


# прогрев: доводим мак до того состояния, в котором он будет весь замер
start = time.perf_counter()
while time.perf_counter() - start < WARMUP_SECONDS:
    for config in configs:
        run(config, "warm up", 0)

rng = random.Random(0)
rows = []
for _, row in queries.iterrows():
    order = configs[:]
    rng.shuffle(order)
    for config in order:
        rows.append({"config": config[0], "id": row["id"], "seconds": run(config, row["long_caption"], int(row["id"]))})

timing = pd.DataFrame(rows)
timing.to_csv("results/timing.csv", index=False)
print(timing.groupby("config")["seconds"].median().round(2))
