# Данные Дзена

Смирнов Евгений Максимович, Б05-326.

[Архив zen_dataset.tar.gz](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1)

SHA-256 архива — `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

Скачайте архив по ссылке. Выполнение проверено на Python 3.14. Из каталога `hw2` выполните команды ниже, подставив путь к скачанному архиву.

```bash
mkdir -p data
tar -xzf /путь/к/zen_dataset.tar.gz -C data --strip-components=1
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 jupyter execute --inplace --timeout=1200 experiments.ipynb
```

В `data/` должны находиться `user_ratings.gz` и `item_meta.gz`. Ноутбук читает сжатые CSV напрямую и кэширует воспроизводимую подвыборку в `data/`. Можно также открыть `experiments.ipynb` в Jupyter и выполнить все ячейки из каталога `hw2`.
