# Membagi Dataset

## Learning objectives

- Mengambil 20% data dengan `random_split`.

## Mengapa hanya 20%?

Agar eksperimen pertama selesai cepat. Kalau hasilnya bagus, barulah dilatih ulang pada seluruh data.

Targetnya: **mengalahkan hasil paper asli Food101**, yaitu akurasi test **56,4%** (dengan CNN; paper itu juga melaporkan rata-rata 50,76% dengan metode random forest), memakai **hanya 20% data**.
Kita punya keuntungan berupa teknik deep learning modern.

## Fungsi pembagi

```python
def split_dataset(dataset:torchvision.datasets, split_size:float=0.2, seed:int=42):
    """Randomly splits a given dataset into two proportions based on split_size and seed.

    Args:
        dataset (torchvision.datasets): A PyTorch Dataset.
        split_size (float, optional): How much of the dataset should be split?
        seed (int, optional): Seed for random generator. Defaults to 42.

    Returns:
        tuple: (random_split_1, random_split_2)
    """
    # Panjang tiap bagian
    length_1 = int(len(dataset) * split_size)
    length_2 = len(dataset) - length_1

    print(f"[INFO] Splitting dataset of length {len(dataset)} into splits of size: {length_1} ({int(split_size*100)}%), {length_2} ({int((1-split_size)*100)}%)")

    # Bagi secara acak dengan seed
    random_split_1, random_split_2 = torch.utils.data.random_split(dataset,
                                                                   lengths=[length_1, length_2],
                                                                   generator=torch.manual_seed(seed))
    return random_split_1, random_split_2
```

`random_split` membagi dataset menjadi bagian-bagian yang **tidak saling tumpang tindih**. Jumlah `lengths` harus **sama dengan panjang dataset**, karena itu `length_2` dihitung sebagai sisanya.

## Membagi

```python
train_data_food101_20_percent, _ = split_dataset(dataset=train_data,
                                                 split_size=0.2)

test_data_food101_20_percent, _ = split_dataset(dataset=test_data,
                                                split_size=0.2)

len(train_data_food101_20_percent), len(test_data_food101_20_percent)
```

```text title="Output"
[INFO] Splitting dataset of length 75750 into splits of size: 15150 (20%), 60600 (80%)
[INFO] Splitting dataset of length 25250 into splits of size: 5050 (20%), 20200 (80%)
(15150, 5050)
```

Garis bawah `_` menandakan bagian kedua (80%) tidak kita pakai.

## Ringkasan

- 15.150 gambar training dan 5.050 gambar test.
- Seed membuat pembagiannya bisa diulang.
