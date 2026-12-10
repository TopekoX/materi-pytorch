# Mengunduh Gambar Kustom

## Learning objectives

- Memahami tujuan memprediksi gambar yang tidak ada di data latih maupun data uji.
- Mengunduh satu gambar dari GitHub lewat kode.
- Mengingat bahwa tautan GitHub harus berupa `raw`.

Salah satu bagian deep learning yang paling menarik: **membuat prediksi pada gambar kustom**. Walau modelnya dilatih pada dataset kustom, bagaimana memprediksi sampel atau gambar yang tidak ada
di data latih maupun data uji?

Bayangkan kamu membangun aplikasi pengenal makanan: ambil foto makanan lalu pelajari informasinya. Aplikasi seperti itu memakai visi komputer untuk "mengubah makanan menjadi kode QR".
Pengguna mengunggah foto (misalnya seseorang mengacungkan dua jempol di depan pizza), model memprediksi "pizza", lalu aplikasi menampilkan informasi gizinya. Kita bisa meniru alur serupa dengan
model PyTorch yang kita latih, walau hasilnya belum bagus karena modelnya masih bisa diperbaiki.

## Alurnya

1. Dapatkan gambar kustom.
2. Ubah menjadi tensor.
3. Lewatkan ke model.

Kita bisa mengunggah gambar lewat tombol upload di Google Colab, tetapi file itu akan hilang jika Colab terputus. Karena itu kita unduh secara terprogram, agar tidak perlu mengunggah ulang setiap saat.
Untuk memakai proses ini pada gambar milikmu sendiri, cukup ganti dengan gambar pizza, steak, atau sushi-mu. Jika kamu melatih model pada dataset kustom lain, alurnya serupa.

## Kodenya

```python
import requests

# Path ke gambar kustom
custom_image_path = data_path / "04-pizza-dad.jpeg"

# Unduh gambar jika belum ada
if not custom_image_path.is_file():
    with open(custom_image_path, "wb") as f:
        # Saat mengunduh dari GitHub, gunakan tautan "raw"
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg")
        print(f"Downloading {custom_image_path}...")
        f.write(request.content)
else:
    print(f"{custom_image_path} already exists, skipping download.")
```

- Gambar berupa foto "pizza dad", yaitu seseorang mengacungkan dua jempol di depan pizza. Kita ingin model memprediksi **pizza**.
- `custom_image_path.is_file()` memeriksa apakah file sudah ada, agar tidak diunduh ulang.
- `open(..., "wb")` membuka file untuk menulis biner, dan `request.content` adalah isi mentah dari respons.
- Ingat: saat mengunduh dari GitHub, gunakan tautan **raw** (host `raw.githubusercontent.com`), seperti pada pengunduhan dataset.

Setelah dijalankan, file gambar muncul di folder `data` pada Colab (bisa dilihat dengan me-refresh panel berkas).

Pada beberapa sub-bab berikutnya kita menjalankan proses yang sama seperti saat mengimpor dataset kustom, tetapi untuk satu gambar kustom: mengubahnya menjadi tensor, lalu melewatkannya melalui model.

## Ringkasan

- Memprediksi gambar kustom berarti memakai gambar di luar data latih dan data uji.
- Alur: dapatkan gambar, ubah menjadi tensor, lalu lewatkan ke model.
- Unduh dengan `requests` dari tautan `raw` GitHub dan simpan lewat kode agar bisa diulang.
