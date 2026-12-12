# Data Pizza Steak Sushi

## Learning objectives

- Mengunduh dataset 20% pizza, steak, dan sushi.
- Memahami mengapa kedua model harus memakai data yang sama.

## Mengapa data 20%?

Di bab sebelumnya, ViT dan EfficientNet-B2 pernah dibandingkan, tetapi perbandingannya tidak adil: satu dilatih pada **20%** data, yang lain pada **10%**.
Perbandingan yang adil harus "apel dengan apel". Karena itu kali ini keduanya dilatih pada dataset **20%** yang sama.

Dataset ini adalah potongan dari **Food101**, hanya tiga kelasnya: pizza, steak, dan sushi.

## Mengunduh data

```python
data_20_percent_path = download_data(source="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi_20_percent.zip",
                                     destination="pizza_steak_sushi_20_percent")
data_20_percent_path
```

`download_data` mengunduh file zip dari `source`, lalu mengekstraknya ke folder `destination` di dalam `data/`.

## Menyiapkan path

```python
train_dir = data_20_percent_path / "train"
test_dir = data_20_percent_path / "test"
```

Tanda `/` pada objek `Path` berarti "masuk ke folder di bawahnya". `train_dir` dipakai untuk melatih, `test_dir` untuk menguji.

## Ringkasan

- Dua model dibandingkan pada data yang sama.
- `train_dir` dan `test_dir` akan dipakai untuk membuat DataLoader.
