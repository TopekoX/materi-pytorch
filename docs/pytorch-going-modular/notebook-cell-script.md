# Notebook Cell Mode dan Script Mode

## Learning objectives

- Mengenal dua notebook bab ini dan perbedaannya.
- Mengetahui isi notebook cell mode.
- Memahami format docstring gaya Google.

Inti bab ini: mengubah sel notebook yang berguna menjadi file Python yang bisa dipakai ulang. Banyak kode Python di dunia nyata tidak berada di notebook, melainkan di skrip Python, jadi
mempelajari peralihan ini penting.

## Dua notebook

- **Bagian 1, cell mode**: dijalankan seperti notebook biasa dari atas ke bawah. Isinya versi ringkas dari semua kode bab Custom Datasets.
- **Bagian 2, script mode**: membangun di atas bagian 1. Bedanya, sel-sel yang berguna diubah menjadi skrip Python. Dengan dua bagian, kamu bisa melihat perubahan antara keduanya.

Kita mulai dari bagian 1 (bagian 2 adalah tujuan akhirnya). Cara menyalin notebook ke Google Drive-mu: buka dari GitHub, klik **Open in Colab**, lalu **Copy to Drive** agar punya salinan
sendiri (yang dari GitHub tidak bisa disimpan). Pastikan runtime memakai GPU.

## Isi notebook cell mode

1. **Mengambil data**: mengunduh `pizza_steak_sushi.zip` dari GitHub, mengekstraknya, dan menyiapkan folder latih dan uji.
2. **Membuat dataset dan DataLoader**: data loader latih, data loader uji, dan nama kelas.
3. **Membuat model TinyVGG**, kode device-agnostic, dan satu instance TinyVGG, dengan satu forward pass sebagai uji.
4. Fungsi **`train_step`**, **`test_step`**, dan **`train`**.
5. Fungsi **`save_model`**, yang menyimpan model ke file.
6. Melatih, mengevaluasi, dan menyimpan model (`model_0`) ke direktori `models`.

Perhatikan bahwa fungsi-fungsinya kini punya **docstring**.

## Docstring gaya Google

Docstring menjelaskan apa yang dilakukan fungsi: bukan hanya untuk orang lain yang membaca kodemu, tetapi juga untuk dirimu di masa depan. Kita memakai
[panduan gaya Python dari Google](https://google.github.io/styleguide/pyguide.html) yang cukup luas dipakai. Untuk fungsi dan metode, strukturnya:

- satu baris ringkasan di awal,
- penjelasan yang lebih panjang (opsional),
- `Args:` untuk argumen,
- `Returns:` untuk apa yang dikembalikan,
- `Raises:` untuk error yang mungkin muncul.

Kamu tidak harus memakai gaya ini; ini hanya salah satu yang mudah dibaca dan sering ditemui. Membaca bagian *Comments and Docstrings* dari panduan itu adalah bahan belajar tambahan.

## Tujuan akhir

Dari notebook ini kita ingin membuat direktori `going_modular` yang berisi `data_setup.py`, `engine.py`, `model_builder.py`, `train.py`, dan `utils.py`.

## Ringkasan

- Cell mode: notebook biasa. Script mode: kode berguna dipindahkan ke skrip `.py`.
- Notebook cell mode merangkum data, dataset, model, fungsi training, penyimpanan, dan eksekusi.
- Docstring gaya Google (`Args`, `Returns`, `Raises`) menjelaskan fungsi untuk pembaca dan dirimu sendiri.
