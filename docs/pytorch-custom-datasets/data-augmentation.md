# Data Augmentation

## Learning objectives

- Memahami apa itu data augmentation dan mengapa dipakai.
- Mengenal `TrivialAugmentWide` dari `torchvision.transforms`.
- Memvisualisasikan hasil augmentasi pada gambar sendiri.

## Apa itu data augmentation?

Pada sub-bab sebelumnya kita melihat bahwa modul `torchvision.transforms` menyediakan banyak cara mengubah data, termasuk lewat **augmentasi**. Halaman
*Illustration of transforms* di dokumentasinya memperlihatkan banyak contoh: `Resize`, `CenterCrop`, `FiveCrop`, `Grayscale`, `GaussianBlur`, `RandomRotation`, `RandomAffine`,
`RandomCrop`, `AutoAugment`, `RandAugment`, dan seterusnya. Gambar asli diubah dengan berbagai cara: diputar sedikit, digelapkan atau dicerahkan, digeser, atau
warnanya diubah.

**Data augmentation** adalah proses menambahkan keragaman pada data latih secara buatan. Pada data gambar, artinya menerapkan berbagai transformasi pada gambar latih
(rotasi, geser, zoom, pemotongan, *shearing*, dan lainnya). Slide-nya menunjukkan gambar asli dilihat dari sudut yang berbeda-beda.

Mengapa dilakukan? Kita ingin gambar latih menjadi **lebih sulit dipelajari**, atau model punya kesempatan melihat gambar yang sama dari sudut pandang berbeda. Saat model klasifikasi
dipakai di dunia nyata, ia akan menemui gambar sejenis dari berbagai sudut, sehingga harapannya model mempelajari pola yang bisa digeneralisasi. Praktik ini diharapkan menghasilkan
model yang lebih general pada data yang belum pernah dilihat.

## TrivialAugment

Tim PyTorch menerbitkan tulisan tentang cara melatih model *state of the art* (SOTA, yang terbaik di bidangnya) memakai primitif terbaru `torchvision`. Mereka membandingkan resep
yang menggabungkan banyak perbaikan: optimasi *learning rate*, pelatihan lebih lama, *random erasing*, *label smoothing* (parameter pada loss function seperti cross entropy),
*mixup* dan *cutmix*, penyetelan *weight decay*, *exponential moving average* (EMA), penyetelan ukuran gambar saat inferensi, dan lainnya. Dalam contoh mereka, akurasi baseline
sekitar 76% naik hingga hampir 81% (peningkatan hampir 5%). Resep seperti ini terus berubah, jadi anggap ini bacaan tambahan.

Dari semua itu, kita fokus pada satu jenis augmentasi: **TrivialAugment**. `TrivialAugment` memanfaatkan keacakan: ia memilih secara acak salah satu dari beberapa jenis
augmentasi lain, lalu menerapkannya dengan intensitas acak. Makalahnya bisa dibaca bila ingin detail.

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize(size=(224, 224)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),  # seberapa intens augmentasinya (0 sampai 31)
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize(size=(224, 224)),
    transforms.ToTensor()
])
```

- Ukuran 224 × 224 adalah ukuran umum untuk klasifikasi gambar.
- `num_magnitude_bins` adalah angka 0 sampai 31 (31 adalah maksimum) yang mengatur batas atas intensitas augmentasi. Misalnya jika rotasi punya rentang intensitas 0 sampai 31,
  nilai 5 membuat rotasi maksimum jauh lebih ringan daripada nilai 31 yang berarti intensitas penuh.
- Seperti sebelumnya, transformasi uji **tidak** memakai augmentasi.

Pertanyaan "transformasi mana yang harus dipakai?" sama seperti "model mana yang harus dipakai?". Jawaban terbaiknya: coba beberapa, lihat apa yang berhasil bagi orang lain
(seperti TrivialAugment yang bekerja baik bagi tim PyTorch), lalu uji pada masalahmu. Jika berhasil, bagus. Jika tidak, buat eksperimen lain.

## Memvisualisasikan

Kita pakai fungsi `plot_transformed_images` yang sudah dibuat sebelumnya:

```python
# Ambil semua path gambar
image_path_list = list(image_path.glob("*/*/*.jpg"))

# Plot gambar acak setelah melewati transformasi dengan TrivialAugment
plot_transformed_images(
    image_paths=image_path_list,
    transform=train_transform,
    n=3,
    seed=None
)
```

Setiap kali dijalankan, gambar yang dipilih dan perubahan yang diterapkan berbeda-beda. Kamu mungkin melihat sebuah gambar menjadi lebih gelap, warnanya berubah, bergeser
sehingga muncul ruang hitam di tepinya, sedikit berputar, atau nyaris tidak berubah. Tetap saja, gambar steak yang sudah banyak dimanipulasi harus tetap dikenali model sebagai
steak. Itulah yang ingin dicapai: menambah keragaman data latih secara buatan, sehingga model harus tetap belajar pola walau gambarnya dimanipulasi. Apakah itu membantu? Mungkin ya, mungkin tidak.
Begitulah sifat eksperimen.

Coba ganti `TrivialAugmentWide` dengan jenis augmentasi lain dari halaman *Illustration of transforms*. Contoh ini dipilih karena dipakai tim PyTorch untuk melatih model visi SOTA mereka.

## Ringkasan

- Data augmentation menambah keragaman data latih secara buatan dengan memanipulasi gambar.
- `TrivialAugmentWide` memilih augmentasi acak dengan intensitas acak (diatur lewat `num_magnitude_bins`).
- Terapkan augmentasi hanya pada data latih, bukan data uji.
- Pilihan transformasi yang tepat ditentukan lewat eksperimen.
