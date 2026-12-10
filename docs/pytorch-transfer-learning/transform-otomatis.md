# Transformasi Otomatis

## Learning objectives

- Membuat transformasi otomatis dari bobot model pre-trained.
- Memahami API multi-weight pada `torchvision` 0.13 ke atas.
- Membandingkan transformasi otomatis dengan manual.

Sejak `torchvision` 0.13 ada cara membuat transformasi **otomatis** berdasarkan bobot model pre-trained yang dipakai. Dengan cara manual, kelemahannya: jika datamu ditransformasi
berbeda dari data latih model, kinerja bisa menurun. Cara otomatis menghindari risiko itu.

## API multi-weight

Dokumentasi `torchvision` terbaru ("models and pre-trained weights") memakai API multi-weight yang jauh lebih baik daripada sebelumnya, karena satu arsitektur bisa dipakai dengan beberapa set bobot.
Contohnya, ResNet50 punya bobot versi lama (akurasi sekitar 76% pada ImageNet) dan bobot versi baru yang dilatih dengan resep baru (sekitar 81%): lompatan hampir 5%. Jika bobot yang lebih bagus
muncul, kita cukup memilihnya lewat satu variabel.

Kamu mungkin menemukan kode lama seperti `pretrained=True`. Itu sudah *deprecated* dan akan menimbulkan error di versi mendatang. Kita memakai cara baru.

Bahan belajar tambahan: baca dokumentasi *Models and pre-trained weights* selama 10 sampai 15 menit untuk gambaran umum. Selain klasifikasi, ada juga model untuk segmentasi semantik,
klasifikasi video, deteksi objek, dan lain-lain.

## Memilih bobot

Kita pakai EfficientNet_B0 (arsitektur dari makalah EfficientNet) sebagai contoh. Pilihan bobot tersedia di `EfficientNet_B0_Weights`. Nilai `DEFAULT` berarti bobot terbaik yang tersedia
(sama dengan `IMAGENET1K_V1`, yaitu dilatih pada ImageNet dengan seribu kelas).

```python
import torchvision

# Ambil set bobot pre-trained (pola yang dipelajari pada ImageNet)
weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
weights
```

```text title="Output"
EfficientNet_B0_Weights.IMAGENET1K_V1
```

(Model ini mencapai akurasi sekitar 77,7% pada ImageNet, dan lebih tinggi lagi jika kelas benar masuk lima prediksi teratas.)

## Transformasi dari bobot

```python
# Ambil transformasi yang dipakai untuk membuat bobot tersebut
auto_transforms = weights.transforms()
auto_transforms
```

Hasilnya mendefinisikan transformasi yang sama dengan yang kita tulis manual:

- resize ke 256 piksel, lalu *center crop* ke 224 × 224,
- nilai piksel diskalakan ke rentang 0 sampai 1,
- normalisasi dengan `mean` dan `std` ImageNet.

Perbedaannya: yang manual dibuat sendiri, sedangkan yang ini langsung diberikan oleh bobotnya. Ganti model dan bobotnya, maka transformasinya otomatis menyesuaikan.

## DataLoader dengan transformasi otomatis

```python
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=auto_transforms,
    batch_size=32
)
```

Hasilnya sama dengan sebelumnya. Poin penting saat menyiapkan data untuk model pre-trained: data kustom harus ditransformasi sama seperti data latih model tersebut. Untuk `torchvision`,
kita bisa membuatnya manual (fleksibel, tetapi rentan salah) atau otomatis dari bobot (disarankan untuk versi 0.13 ke atas).

## Ringkasan

- `weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT` memilih bobot terbaik; `weights.transforms()` memberi transformasi yang sesuai.
- Transformasi otomatis mengurangi risiko salah format data.
- Jangan pakai `pretrained=True` (sudah deprecated); pakai parameter `weights`.
