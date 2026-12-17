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

Bayangkan tarif ojek. Ada **biaya awal** Rp3.000, lalu setiap kilometer bertambah Rp7.000:

```text
ongkos = 7000 * jarak + 3000
```

| Jarak | Ongkos |
|---|---|
| 0 km | Rp3.000 |
| 1 km | Rp10.000 |
| 2 km | Rp17.000 |

Kalau digambar, titik-titik ini membentuk **garis lurus**. Rumus garis lurus seperti inilah yang disebut
**regresi linear**:

\[
y = a + bx
\]

| Huruf | Di contoh ojek | Nama di kode | Nilai di kode |
|---|---|---|---|
| \(x\) | jarak (yang kita masukkan) | `X` | 0 sampai 0.98 |
| \(y\) | ongkos (hasilnya) | `y` | dihitung dari `X` |
| \(b\) | tambahan per kilometer | `weight` | 0.7 |
| \(a\) | biaya awal | `bias` | 0.3 |

`weight` dan `bias` disebut **parameter**, yaitu angka yang menentukan bentuk garisnya.

### Untuk apa kodenya?

Untuk membuat **soal latihan** bagi model, lengkap dengan kunci jawabannya.

- Kita tahu rahasianya: `weight = 0.7` dan `bias = 0.3`.
- Model nanti hanya melihat daftar `X` dan `y`.
- Tugas model adalah **menebak** angka rahasia tadi.

Sama seperti orang yang melihat daftar jarak dan ongkos, lalu menebak berapa biaya awal dan tarif per kilometernya.

### Kodenya

Pastikan `torch` sudah diimpor (`import torch`) sebelum menjalankan kode berikut.

```python
# Angka rahasia yang nanti ditebak model
weight = 0.7
bias = 0.3

# Buat daftar input: dari 0 sampai sebelum 1, loncat 0.02
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)

# Hitung jawabannya
y = weight * X + bias

# Lihat 10 data pertama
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

### Membaca kodenya pelan-pelan

**1. Membuat input `X`**

`torch.arange(0, 1, 0.02)` artinya: mulai dari 0, tambah 0.02 terus, berhenti **sebelum** 1.
Hasilnya 50 angka: `0.00, 0.02, 0.04, ... 0.98`.

**2. Merapikan bentuknya dengan `unsqueeze`**

`unsqueeze(dim=1)` membungkus setiap angka dengan kurung sendiri. Angkanya tidak berubah, hanya susunannya:

```text
Sebelum: [0.00, 0.02, 0.04]          bentuk [3]
Sesudah: [[0.00], [0.02], [0.04]]    bentuk [3, 1]
```

Data asli kita berisi 50 angka, jadi bentuknya berubah dari `[50]` menjadi `[50, 1]`: 50 baris, 1 kolom.
Model yang kita buat nanti memerlukan susunan seperti ini.

**3. Menghitung jawaban `y`**

`y = weight * X + bias` berarti setiap angka di `X` dikali 0.7 lalu ditambah 0.3. PyTorch menghitung
semuanya sekaligus:

| `X` | Hitungan | `y` |
|---|---|---|
| 0.00 | 0.7 × 0.00 + 0.3 | 0.300 |
| 0.02 | 0.7 × 0.02 + 0.3 | 0.314 |
| 0.04 | 0.7 × 0.04 + 0.3 | 0.328 |

**4. Memeriksa hasil**

- `X[:10]` artinya ambil 10 data pertama. Begitu juga `y[:10]`.
- `len(X), len(y)` menghitung jumlah datanya:

```python
len(X), len(y)
```

```text title="Output"
(50, 50)
```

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
