# Данные

Автор: Родион Лисин, Б05-306.

Датасет Дзена: https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0.

Распакуйте архив в папку `zen_dataset` рядом с ноутбуком. Если внутри остались файлы `.gz`, распакуйте их тоже. Ноутбук ожидает файлы без расширений по путям:

```text
zen_dataset/user_ratings/user_ratings
zen_dataset/item_meta/item_meta
```

Для запуска нужен Python 3.12. Из папки с ноутбуком выполните:

```shell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Откройте `experiments.ipynb`, выберите ядро с установленными зависимостями и выполните все ячейки по порядку.
