# скачивает coco 2017 val: фото, подписи и разметку объектов

import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

DATA_DIR = Path("data")

FILES = {
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
}

NEEDED_ANNOTATIONS = ["annotations/captions_val2017.json", "annotations/instances_val2017.json"]


def download(url, path):
    if path.exists():
        print(f"{path.name} уже есть, пропускаю")
        return
    tmp_path = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=path.name) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                bar.update(len(chunk))
    # чтобы недокачанный файл не считался готовым
    tmp_path.rename(path)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in FILES.items():
        download(url, DATA_DIR / name)

    ann_zip = zipfile.ZipFile(DATA_DIR / "annotations_trainval2017.zip")
    for name in NEEDED_ANNOTATIONS:
        if not (DATA_DIR / name).exists():
            ann_zip.extract(name, DATA_DIR)

    images_dir = DATA_DIR / "val2017"
    if not images_dir.exists():
        print("распаковываю фотографии")
        zipfile.ZipFile(DATA_DIR / "val2017.zip").extractall(DATA_DIR)

    n_images = len(list(images_dir.glob("*.jpg")))
    print(f"готово: {n_images} фотографий в {images_dir}")
    if n_images != 5000:
        print("должно быть 5000 фото")


if __name__ == "__main__":
    main()
