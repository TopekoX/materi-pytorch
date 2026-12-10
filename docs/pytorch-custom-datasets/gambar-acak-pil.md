# Gambar Acak dengan PIL

## Learning objectives

- Mengambil satu gambar acak dari seluruh dataset.
- Mendapatkan nama kelas dari path gambar.
- Membuka gambar dengan PIL dan membaca metadatanya.

Kita lanjut menyatu dengan data dengan memvisualisasikan gambar. Alih-alih mengklik berkas satu per satu, kita tulis kode untuk memilih gambar acak.

## Rencana

1. Ambil semua path gambar.
2. Pilih satu path gambar secara acak dengan `random.choice`.
3. Ambil nama kelas dari path itu.
4. Buka gambar dengan PIL (Python Imaging Library).
5. Tampilkan gambar dan cetak metadatanya.

Machine learning memanfaatkan keacakan, dan kita pakai keacakan juga untuk menjelajahi data.

## Kodenya

```python
import random
from PIL import Image

# Atur seed agar mendapat gambar yang sama
random.seed(42)

# 1. Ambil semua path gambar (pola: */*/*.jpg)
image_path_list = list(image_path.glob("*/*/*.jpg"))

# 2. Pilih path gambar acak
random_image_path = random.choice(image_path_list)

# 3. Nama kelas adalah nama folder tempat gambar berada
image_class = random_image_path.parent.stem

# 4. Buka gambar
img = Image.open(random_image_path)

# 5. Cetak metadata
print(f"Random image path: {random_image_path}")
print(f"Image class: {image_class}")
print(f"Image height: {img.height}")
print(f"Image width: {img.width}")
img
```

Penjelasan:

- `glob` mengumpulkan semua berkas yang cocok dengan sebuah pola. Pola `*/*/*.jpg` berarti: bintang pertama adalah `train` atau `test`,
  bintang kedua adalah `pizza`, `steak`, atau `sushi`, dan bintang ketiga adalah nama berkas apa pun sebelum `.jpg`. Hasilnya daftar path semua gambar.
- Dengan `random.seed(42)`, gambar yang terpilih sama di setiap eksekusi. Hapus seed jika ingin gambar yang berbeda tiap kali.
- Karena data berformat standar klasifikasi gambar, **nama kelas adalah nama direktori induk**. `random_image_path.parent` adalah folder, dan `.stem` adalah
  bagian akhir namanya (misalnya `pizza`).
- **PIL** (di PyPI bernama *Pillow*, kelanjutan dari PIL asli) adalah pustaka pemrosesan gambar Python. Fungsi `Image.open` membuka gambar.
  Jika gambar rusak, pemanggilan ini bisa error, jadi bisa dipakai untuk membersihkan dataset.
- Tinggi dan lebar gambar didapat dari properti `height` dan `width`. Di Jupyter/Colab, menulis `img` di akhir sel menampilkan gambarnya.

Jalankan sel ini berkali-kali (dengan seed dinonaktifkan) untuk melihat gambar pizza, sushi, atau steak yang berbeda. Perhatikan juga bahwa ada gambar yang
membingungkan (mungkin kamu mengira sebuah gambar steak padahal sushi). Memvisualisasikan gambar acak itu penting karena kamu tidak pernah tahu apa yang akan
ditemui. Ulangi sampai kamu merasa cukup mengenal data. Bekerja dengan data makanan memang bisa membuatmu lapar.

`torchvision.utils` juga menyediakan cara menggambar di atas gambar serta membaca dan menulis gambar dan video (misalnya `read_image`). Itu bacaan tambahan yang bagus.
Kita memakai PIL agar tetap generik.

Tantangan sebelum sub-bab berikutnya: lakukan hal yang sama, tetapi tampilkan gambar acak dengan **matplotlib**.

## Ringkasan

- `Path.glob("*/*/*.jpg")` mengumpulkan semua path gambar.
- Nama kelas = `path.parent.stem` untuk data berformat standar klasifikasi gambar.
- `PIL.Image.open` membuka gambar, dan `height` serta `width` memberi metadatanya.
- Visualisasikan banyak gambar acak untuk menyatu dengan data.
