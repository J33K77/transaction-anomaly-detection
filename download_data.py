"""Загрузка исходных данных для локального набора и исследования."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

URL = "https://api.kaggle.com/v1/datasets/download/mlg-ulb/creditcardfraud"


def main():
    target = Path(__file__).resolve().parent / "data" / "creditcard.csv"
    if target.exists():
        print(f"Файл уже существует: {target}")
        return
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / "dataset.zip"
        subprocess.run(["curl", "-fsSL", "--retry", "2", URL, "-o", str(archive)], check=True)
        with ZipFile(archive) as book:
            file = Path(book.extract("creditcard.csv", temp))
        file.rename(target)
    print(f"Данные загружены: {target}")


if __name__ == "__main__":
    main()
