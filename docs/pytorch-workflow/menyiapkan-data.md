# Menyiapkan Data

## Learning objectives

- Memahami machine learning sebagai permainan dua bagian.
- Membuat data dari rumus regresi linear dengan parameter yang diketahui.
- Mengenal istilah *parameter*, *weight*, dan *bias*.

Langkah pertama alur kerja adalah menyiapkan data. Data bisa berupa apa saja: spreadsheet berisi baris dan kolom,
gambar, video, audio seperti lagu atau podcast, bahkan DNA, dan tentu saja teks.

## Permainan dua bagian

Machine learning (dan deep learning) pada dasarnya terdiri dari dua bagian:

1. Mengubah data menjadi **representasi numerik**, yaitu tensor.
2. Membangun atau memilih **model** yang mempelajari pola di dalam representasi itu.

Bentuk encoding numeriknya bergantung pada jenis data. Neural network lalu mempelajari representasi
(juga disebut pola, fitur, atau *weights*) dari encoding itu, dan hasilnya diubah menjadi sesuatu yang
bisa dipahami manusia, misalnya apakah gambar ini ramen atau spaghetti.

## Rumus regresi linear

Untuk mencontohkannya, kita buat data dengan rumus **regresi linear**:

\[
y = a + bx
\]

Di sini \(x\) adalah variabel penjelas dan \(y\) variabel yang dijelaskan. \(b\) adalah kemiringan garis
(*slope* atau gradien), sedangkan \(a\) adalah *intercept*, yaitu nilai \(y\) saat \(x = 0\).

Nilai-nilai yang menentukan garis ini disebut **parameter**. Dalam machine learning, parameter adalah sesuatu
yang dipelajari oleh model. Di contoh ini kita sengaja membuat data dari parameter yang **sudah diketahui**,
lalu nanti meminta model menebak parameter itu hanya dengan melihat data.

Kita pakai nama `weight` untuk \(b\) dan `bias` untuk \(a\). Kedua istilah ini sangat umum di neural network.

```python
# Parameter yang diketahui
weight = 0.7
bias = 0.3

# Buat data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = weight * X + bias

X[:10], y[:10]
```

```text title="Output"
(tensor([[0.0000],
         [0.0200],
         [0.0400],
         [0.0600],
         [0.0800],
         [0.1000],
         [0.1200],
         [0.1400],
         [0.1600],
         [0.1800]]),
 tensor([[0.3000],
         [0.3140],
         [0.3280],
         [0.3420],
         [0.3560],
         [0.3700],
         [0.3840],
         [0.3980],
         [0.4120],
         [0.4260]]))
```

```python
len(X), len(y)
```

```text title="Output"
(50, 50)
```

Beberapa catatan tentang kode di atas:

- `X` ditulis dengan huruf kapital karena di machine learning ia biasanya matriks atau tensor.
  Seperti di bab sebelumnya, huruf kapital untuk matriks atau tensor dan huruf kecil untuk vektor.
- `unsqueeze(dim=1)` menambahkan satu dimensi, sehingga bentuk `X` menjadi `[50, 1]`. Dimensi ekstra ini
  diperlukan nanti saat membangun model. Tanpa `unsqueeze`, tidak ada kurung siku tambahan.
- Ada 50 nilai `X` dan 50 nilai `y`, satu `X` berpasangan dengan satu `y`.

## Inti permainannya

`X` adalah input dan `y` adalah output ideal. Di dunia nyata kita jarang tahu hubungan di antara keduanya.
Itulah tujuan machine learning: mempelajari representasi input dan bagaimana ia terpetakan ke output.
Parameternya bisa saja kita atur menjadi 0.9 atau nilai lain, prinsipnya tetap sama.

Saat ini data baru berupa angka-angka di layar. Cara yang lebih baik untuk memahaminya adalah memvisualisasikannya,
yang dibahas dua sub-bab berikutnya.

## Ringkasan

- Machine learning: ubah data menjadi angka, lalu bangun model untuk mempelajari polanya.
- Data contoh dibuat dari `y = weight * X + bias` dengan `weight = 0.7` dan `bias = 0.3`.
- Parameter adalah nilai yang dipelajari model. Di sini nilainya sudah diketahui, supaya kita bisa memeriksa hasil belajarnya.
- `unsqueeze(dim=1)` menambah dimensi, sehingga `X` berbentuk `[50, 1]`.
