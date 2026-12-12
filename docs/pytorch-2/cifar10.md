# Dataset CIFAR10

## Learning objectives

- Mengunduh CIFAR10 dari torchvision.

## Tentang CIFAR10

**CIFAR10** berisi 60.000 gambar berwarna berukuran 32 x 32 dalam **10 kelas**, masing-masing 6.000 gambar:
*airplane, automobile, bird, cat, deer, dog, frog, horse, ship,* dan *truck*.

Gambarnya akan diperbesar menjadi 224 x 224 lewat transformasi tadi, supaya GPU terisi lebih banyak.

## Buat dataset train dan test

```python
# Dataset train dan test
train_dataset = torchvision.datasets.CIFAR10(root='.',
                                             train=True,
                                             download=True,
                                             transform=transforms)

test_dataset = torchvision.datasets.CIFAR10(root='.',
                                            train=False, # ambil bagian test
                                            download=True,
                                            transform=transforms)

train_len = len(train_dataset)
test_len = len(test_dataset)

print(f"[INFO] Train dataset length: {train_len}")
print(f"[INFO] Test dataset length: {test_len}")
```

```text title="Output"
[INFO] Train dataset length: 50000
[INFO] Test dataset length: 10000
```

| Parameter | Arti |
| --- | --- |
| `root='.'` | Simpan di folder saat ini (titik berarti "di sini"). |
| `train` | `True` untuk data training, `False` untuk data test. Pembagiannya sudah disediakan. |
| `download=True` | Unduh kalau belum ada. |
| `transform` | Transformasi yang diterapkan ke tiap gambar. |

Di Colab, file akan hilang saat sesi berakhir. Karena itu unduhannya dilakukan lewat kode, supaya mudah diulang.

## Melihat satu sampel

```python
image, label = train_dataset[0]
print(image.shape)
print(label)
```

```text title="Output"
torch.Size([3, 224, 224])
6
```

Bentuknya `[kanal warna, tinggi, lebar]`. Label `6` berarti **frog** (hitungan kelas mulai dari 0).

## Latihan

Tampilkan gambar sampel pertama, lalu pastikan memang katak.

## Ringkasan

- 50.000 gambar train dan 10.000 gambar test, 10 kelas.
