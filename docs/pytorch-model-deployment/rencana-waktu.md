# Rencana Ukur Waktu

## Learning objectives

- Merancang fungsi untuk memprediksi dan mengukur waktu per gambar.
- Mengumpulkan daftar path gambar test.

## Yang diukur

Kedua model sudah memenuhi target akurasi. Sekarang kita ukur **kecepatannya**: berapa lama satu prediksi pada satu gambar.
Caranya: ulangi (*loop*) semua gambar test, catat waktu tiap prediksi, lalu rata-ratakan.

## Daftar gambar test

```python
from pathlib import Path

print(f"[INFO] Finding all filepaths ending with '.jpg' in directory: {test_dir}")
test_data_paths = list(Path(test_dir).glob("*/*.jpg"))
test_data_paths[:5]
```

`glob("*/*.jpg")` artinya: di setiap subfolder (`pizza`, `steak`, `sushi`), ambil semua file berakhiran `.jpg`.

## Rancangan `pred_and_store`

Fungsi akan menerima daftar path, model, transform, nama kelas, dan device, lalu mengembalikan **daftar dictionary**, satu dictionary untuk satu gambar.

Langkahnya:

1. Buat fungsi yang menerima path, model, transform, `class_names`, dan device.
2. Buat daftar kosong untuk menampung hasil.
3. Loop semua path (langkah 4 sampai 14 ada di dalam loop).
4. Buat dictionary kosong untuk satu gambar.
5. Ambil path dan label asli (*ground truth*) dari nama foldernya.
6. Mulai timer.
7. Buka gambar.
8. Transformasi gambar, tambahkan dimensi batch, kirim ke device.
9. Kirim model ke device dan aktifkan mode evaluasi.
10. Dalam inference mode: forward pass, hitung probabilitas, label, dan nama kelas prediksi.
11. Masukkan probabilitas dan kelas prediksi ke dictionary.
12. Hentikan timer dan catat lamanya.
13. Cek apakah prediksinya benar.
14. Tambahkan dictionary ke daftar.
15. Kembalikan daftar.

Menulis rancangan seperti ini sebelum menulis kode membuat fungsi panjang terasa jauh lebih mudah.

## Ringkasan

- Ukur waktu per gambar pada seluruh data test.
- Hasilnya berupa daftar dictionary, struktur yang mudah dianalisis.
