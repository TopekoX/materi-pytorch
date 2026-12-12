# Membuat DataLoader

## Learning objectives

- Menentukan ukuran gambar dan batch size berdasarkan paper.
- Membuat transformasi dan DataLoader.

## Mencari ukuran gambar di paper

Kalau ingin mereplikasi dengan benar, data harus disiapkan seperti di paper. Informasinya sering tersembunyi, jadi membaca paper terasa seperti **berburu harta karun**.

Di **Table 3** (hyperparameter training), resolusi training yang dipakai adalah **224**. Artinya tiap gambar diubah menjadi tinggi 224 dan lebar 224 piksel.

## Menentukan batch size

Paper memakai batch size **4096**, yaitu 128 kali lebih besar daripada 32 yang biasa kita pakai.

!!! info "Istilah: batch size"
    **Batch size** adalah jumlah gambar yang diproses sekaligus sebelum bobot model diperbarui. Semakin besar, semakin banyak memori GPU yang dibutuhkan.

Perusahaan besar punya perangkat keras yang sangat kuat. Di Colab, batch sebesar itu kemungkinan tidak muat di memori. Prinsipnya: **mulai kecil, naikkan bila perlu**. Jadi kita pakai 32.

## Transformasi

```python
IMG_SIZE = 224   # dari Table 3

manual_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])
print(f"Manually created transforms: {manual_transforms}")
```

- `transforms.Compose` merangkai beberapa transformasi menjadi satu urutan.
- `Resize` menyeragamkan ukuran gambar. Semua gambar dalam satu batch harus berukuran sama.
- `ToTensor` mengubah gambar menjadi tensor dengan nilai antara 0 dan 1.

Nama konstanta ditulis huruf besar (`IMG_SIZE`) sebagai tanda bahwa nilainya tetap, tetapi mudah diganti di satu tempat.

## DataLoader

```python
BATCH_SIZE = 32   # jauh lebih kecil daripada di paper

train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=manual_transforms,
    batch_size=BATCH_SIZE)

len(train_dataloader), len(test_dataloader), class_names
```

```text title="Output"
(8, 3, ['pizza', 'steak', 'sushi'])
```

`len` pada DataLoader menghitung **jumlah batch**, bukan jumlah gambar. Jadi ada 8 batch latih dan 3 batch uji, masing-masing berisi sampai 32 gambar.
`class_names` berurutan sesuai label: 0 = pizza, 1 = steak, 2 = sushi.

## Ringkasan

- Ukuran gambar 224 x 224 mengikuti paper.
- Batch size 32 menyesuaikan perangkat keras.
- Hasilnya 8 batch latih, 3 batch uji, dan 3 kelas.
