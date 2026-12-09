# Latihan

Kamu sudah menyelesaikan dasar-dasar PyTorch. Konsep-konsep ini akan menjadi fondasi untuk materi berikutnya.
Sebelum lanjut, praktikkan apa yang sudah dipelajari lewat latihan berikut.

## Cara mengerjakan

Buat notebook baru di Colab (**File > New notebook**), beri nama misalnya `00_pytorch_exercises`, lalu mulai
dengan `import torch`. Susun layar dengan notebook di satu sisi dan daftar latihan di sisi lain.
Sifatnya *open book*: kamu boleh melihat catatan dan materi sebelumnya, tetapi coba kerjakan sendiri
terlebih dulu. Baru lihat contoh solusi jika buntu.

Setiap akhir bab biasanya ada dua bagian:

- **Latihan**: berbasis kode.
- **Bacaan tambahan**: biasanya berbasis membaca.

## Contoh latihan

1. **Baca dokumentasi.** Dokumentasi PyTorch dipakai hampir di setiap materi, jadi biasakan membacanya.
   Luangkan sekitar 10 menit membaca halaman `torch.Tensor`.
2. **Buat tensor acak berbentuk 7 x 7.**

    ```python
    import torch

    torch.rand(7, 7).shape
    ```

    ```text title="Output"
    torch.Size([7, 7])
    ```

3. **Lakukan perkalian matriks** antara tensor dari nomor 2 dan tensor acak lainnya.

Latihan lain menyusul seiring bertambahnya materi dan semakin mendalam. Semuanya berdasarkan konsep yang sudah
dibahas: tensor, operasi, perkalian matriks, indexing, NumPy, reproducibility, dan GPU.

## Bacaan tambahan

- Luangkan sekitar satu jam untuk tutorial *PyTorch Basics*. Bagian yang disarankan: *Quickstart* dan *Tensors*.
- Untuk memahami bagaimana tensor merepresentasikan data, tontonlah video berjudul *What's a tensor?*

## Rangkuman bab

Yang sudah dibahas di bab ini:

- Pengenalan tensor, membuat tensor (acak, nol, satu, range), tipe data, dan atribut.
- Operasi tensor, perkalian matriks, dan agregasi (min, max, mean, sum, argmin, argmax).
- Mengubah bentuk (reshape, view, stack, squeeze, unsqueeze, permute) dan indexing.
- Tensor dan NumPy, reproducibility, serta memakai GPU.
