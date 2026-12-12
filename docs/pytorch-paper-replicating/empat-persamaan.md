# Empat Persamaan

## Learning objectives

- Mengenal empat persamaan di Section 3.1 dan arti simbolnya.
- Mengenal trik mengubah rumus di paper menjadi teks.

## Jangan takut notasi

Notasi matematika itu seperti bahasa pemrograman: tampak asing di awal, lalu terbiasa dengan latihan. Tiap persamaan hanya menjelaskan apa yang terjadi di satu bagian Figure 1.

$$
\begin{aligned}
\mathbf{z}_0 &= [\mathbf{x}_\text{class};\, \mathbf{x}^1_p\mathbf{E};\, \mathbf{x}^2_p\mathbf{E};\, \cdots;\, \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos} && (1)\\
\mathbf{z}'_\ell &= \text{MSA}(\text{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1} && (2)\\
\mathbf{z}_\ell &= \text{MLP}(\text{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell && (3)\\
\mathbf{y} &= \text{LN}(\mathbf{z}^0_L) && (4)
\end{aligned}
$$

| Persamaan | Bagian model |
|---|---|
| 1 | Mengubah gambar menjadi urutan embedding |
| 2 | MSA block |
| 3 | MLP block |
| 4 | Menghasilkan output |

## Kamus simbol

| Simbol | Arti |
|---|---|
| \(\mathbf{x} \in \mathbb{R}^{H \times W \times C}\) | Gambar input berukuran tinggi x lebar x kanal warna, berisi bilangan real |
| \(P\) | Ukuran sisi patch (16) |
| \(N = HW/P^2\) | Jumlah patch, sekaligus panjang urutan input |
| \(\mathbf{x}_p\) | Patch yang sudah diratakan menjadi deretan angka |
| \(\mathbf{E}\) | Proyeksi linear yang membuat patch menjadi embedding |
| \(D\) | Panjang vektor embedding, tetap di semua layer |
| \(\ell = 1 \ldots L\) | Nomor layer encoder |
| \(\mathbf{z}\) | Data yang mengalir di dalam model |

Membaca \(\mathbf{z}_{\ell-1}\): "data keluaran layer sebelumnya".

## Trik membaca paper

Rumus yang disalin langsung dari PDF biasanya berantakan. Layanan seperti [Mathpix](https://mathpix.com) bisa mengubah **tangkapan layar** rumus menjadi teks **LaTeX**, yaitu format penulisan rumus.
Teks itu bisa ditempel ke sel Markdown di Colab, diapit tanda dolar.

Dengan begitu penjelasan paper berada tepat di samping kode kita, tidak perlu bolak-balik ke PDF. Perhatikan juga bahwa paper menyajikan informasi secara berurutan halaman,
padahal hubungannya tidak linear: satu gambar bisa dijelaskan oleh teks di halaman lain.

## Latihan

Baca Section 3.1 dari awal sampai akhir termasuk persamaannya. Tidak apa-apa kalau simbolnya belum semua dipahami.

## Ringkasan

- Persamaan 1: input. Persamaan 2: MSA. Persamaan 3: MLP. Persamaan 4: output.
- Simpan penjelasan paper di notebook agar mudah dirujuk.
