# ImageFolder

## Learning objectives

- Memuat data gambar berformat standar dengan `torchvision.datasets.ImageFolder`.
- Memahami parameter `transform` dan `target_transform`.
- Memakai atribut dataset: `classes`, `class_to_idx`, `samples`, dan `targets`.

Kita sudah punya cara mengubah gambar menjadi tensor (`data_transform`). Pada bagian ini kita mencobanya pada **semua** gambar. Ini **Opsi 1**: memuat data
gambar dengan fungsi bawaan `ImageFolder`. (Opsi 2, nanti, adalah membuat versi pemuat dataset buatan sendiri.)

Setiap pustaka domain `torchvision` punya modul `datasets` dengan fungsi bantu pemuat data. `ImageFolder` memuat data yang berformat **klasifikasi
gambar generik**, yaitu `root/kelas/gambar`. Dataset kita sudah dibuat dalam format itu, jadi bisa langsung memakainya.

## Membuat dataset

```python
from torchvision import datasets

train_data = datasets.ImageFolder(root=train_dir,              # folder data latih
                                  transform=data_transform,    # transformasi untuk data (gambar)
                                  target_transform=None)       # transformasi untuk label

test_data = datasets.ImageFolder(root=test_dir,
                                 transform=data_transform)

train_data, test_data
```

- `root`: folder target. Untuk data latih itu `train_dir`, untuk data uji `test_dir`.
- `transform`: transformasi pada **data**. Setiap gambar yang dimuat dari folder akan melewati `data_transform`: diubah ukurannya, dibalik secara acak,
  lalu diubah menjadi tensor. Itulah alasan kita memvisualisasikan transformasi sebelumnya: di balik layar, semua gambar melewati langkah-langkah itu.
- `target_transform`: transformasi pada **label** (target). Bersifat opsional (bawaan `None`). Kita tidak membutuhkannya, karena label diambil
  dari nama folder tempat gambar berada, sehingga gambar di folder `pizza` otomatis berlabel pizza.
- Data uji ditransformasi dengan cara yang sama seperti data latih.

Hasil yang tercetak menjelaskan dataset-nya: tipe `Dataset ImageFolder`, jumlah titik data (225 untuk data latih, atau sekitar 75 gambar per kelas, dan 75 untuk
data uji), lokasi `root`, dan transformasi yang dipakai (`Resize`, `RandomHorizontalFlip`, `ToTensor`).

Jika datamu tidak berformat standar klasifikasi gambar, gunakan pemuat lain. Banyak pemuat punya parameter `transform` seperti ini.

## Atribut dataset

Kelebihan memakai pemuat bawaan adalah banyaknya atribut yang ikut tersedia (lihat dengan menekan `Tab` setelah `train_data.`, atau cek dokumentasinya):

```python
# Nama kelas sebagai list
class_names = train_data.classes
class_names
```

```text title="Output"
['pizza', 'steak', 'sushi']
```

Daftar ini berguna nanti saat memplot gambar dari dataset atau membuat prediksi dan ingin memberi label.

```python
# Nama kelas sebagai dictionary (nama -> indeks integer)
class_dict = train_data.class_to_idx
class_dict
```

```text title="Output"
{'pizza': 0, 'steak': 1, 'sushi': 2}
```

Di sinilah `target_transform` berperan jika kamu ingin mengubah label-label ini.

```python
# Panjang dataset
len(train_data), len(test_data)
```

```text title="Output"
(225, 75)
```

Atribut lain:

- `train_data.samples`: daftar tuple `(path gambar, label)`. Sampel pertamanya adalah gambar pertama di folder `pizza` dengan label `0`.
- `train_data.targets`: semua label, berurutan (`0, 0, ..., 1, 1, ..., 2, 2, ...`).
- Atribut lain seperti `imgs` dan `loader`.

Karena data berformat standar klasifikasi gambar, kita bisa memakai fungsi bantu `torchvision.datasets` yang sudah jadi. Berikutnya, kita visualisasikan satu sampel
dan labelnya dari dataset latih.

## Ringkasan

- `ImageFolder(root, transform, target_transform)` memuat gambar berformat `root/kelas/gambar` menjadi `Dataset` berisi tensor.
- Label diambil dari nama folder, jadi `target_transform` tidak diperlukan di sini.
- Atribut berguna: `classes`, `class_to_idx`, `samples`, `targets`, dan `len(dataset)`.
