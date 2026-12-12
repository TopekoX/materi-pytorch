# Speedup Relatif

## Learning objectives

- Memahami arti speedup **relatif**.
- Mengetahui cara memakai GPU lebih maksimal.

## Kata kuncinya: relatif

Speedup terbesar biasanya muncul saat **bagian GPU yang terpakai besar**. Yang membesar adalah speedup *relatif*, bukan berarti waktunya jadi lebih singkat secara total.

Contoh dengan angka karangan, hanya untuk ilustrasi:

| Model | Jumlah parameter | Waktu training |
| --- | --- | --- |
| Kecil | 1 juta | 10 menit |
| Besar | 25 juta (25 kali lipat) | 20 menit (hanya 2 kali lipat) |

Model besar tetap lebih lama, tetapi tidak 25 kali lebih lama. Sebabnya **parallel computing**: GPU pandai mengerjakan sangat banyak perhitungan **secara bersamaan**.

![Speedup terbesar muncul saat GPU dipakai lebih banyak](../assets/images/pt2-gpu-usage.svg)

## Cara memakai GPU lebih banyak

| Cara | Contoh |
| --- | --- |
| **Perbesar batch size** | 128, 256, atau 512, bukan 32. Kelipatan 8 umumnya dianjurkan. |
| **Perbesar ukuran data** | Gambar 224 x 224, bukan 32 x 32. Untuk teks, misalnya ukuran embedding lebih besar. |
| **Perbesar model** | 10 juta parameter, bukan 1 juta. Misalnya ResNet101 menggantikan ResNet50. |
| **Kurangi perpindahan data** | Simpan tensor di memory GPU supaya tidak sering bolak-balik antara CPU dan GPU. |

Tiga cara pertama **menambah**, cara terakhir **mengurangi**. Waktu *training* total bisa bertambah, tetapi tidak secara linear:
*batch size* empat kali lipat tidak berarti waktunya empat kali lipat.

!!! note "Bukan hanya untuk PyTorch 2.0"
    Prinsip "pakai GPU semaksimal mungkin" berlaku di semua versi PyTorch dan hampir semua model yang dilatih di GPU.

!!! tip "Bacaan lanjutan"
    Tulisan Sebastian Raschka tentang mempercepat model PyTorch menunjukkan cara memangkas waktu *training* dari 21,3 menit menjadi 1,8 menit dengan PyTorch biasa.

## Latihan

Coba beberapa nilai *batch size*, ukuran model, dan ukuran data, lalu amati pengaruhnya pada waktu *training*.

## Ringkasan

- Speedup relatif membesar kalau GPU dipakai lebih banyak.
- Perbesar batch, data, dan model; kurangi perpindahan data.
