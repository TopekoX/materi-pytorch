# Model Pertama

## Learning objectives

- Membuat model regresi linear sebagai class yang mewarisi `nn.Module`.
- Memahami `nn.Parameter`, `requires_grad`, dan method `forward`.
- Memahami garis besar cara model belajar: gradient descent dan backpropagation.

Sekarang saatnya membangun model PyTorch pertama. Model ini menjalankan perhitungan yang sama dengan
rumus yang kita pakai untuk membuat data, tetapi **parameternya dimulai dari nilai acak**.

!!! note "Colab di-reset setelah jeda"
    Jika Colab ditinggal beberapa saat lalu terputus, variabel di memorinya bisa hilang. Klik
    **Reconnect**, lalu **Restart and run all** (atau jalankan ulang sel-sel di atas sel yang bermasalah).
    Ini salah satu langkah pemecahan masalah Colab yang paling sering membantu.

## Kodenya

Model ditulis sebagai class Python. Jika kamu belum akrab dengan class dan pemrograman berorientasi objek
(OOP), tidak masalah. Class akan dipakai di sepanjang materi dan dijelaskan saat dipakai. Untuk mendalaminya, cari
tutorial OOP Python di Real Python.

```python
from torch import nn

class LinearRegressionModel(nn.Module):  # hampir semua model PyTorch mewarisi nn.Module
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1,
                                                requires_grad=True,
                                                dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(1,
                                             requires_grad=True,
                                             dtype=torch.float))

    # Method forward mendefinisikan komputasi di dalam model
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights * x + self.bias
```

## Penjelasan

### `nn.Module`

Hampir semua hal di PyTorch mewarisi `nn.Module`. Bayangkan ia sebagai balok Lego untuk membangun model.
Dokumentasinya menyebut `nn.Module` sebagai *base class* untuk semua modul neural network, dan model kita
sebaiknya menjadi subclass-nya. Modul bisa berisi modul lain, sehingga kita bisa menumpuknya menjadi neural network
yang makin kompleks.

### `__init__`

Di dalam constructor kita membuat variabel yang dipakai model. Baris `super().__init__()` cukup dianggap
sebagai sintaks Python yang wajib ada. Di sini ada dua parameter:

- `self.weights` dan `self.bias`, masing-masing berupa `nn.Parameter`. `nn.Parameter` adalah subclass tensor
  yang, jika dijadikan atribut modul, otomatis masuk ke daftar parameter modul tersebut (muncul di
  `parameters()`). Tensor biasa tidak punya efek ini.
- `torch.randn(1)` memberi nilai awal **acak**.
- `requires_grad=True` berarti PyTorch melacak gradien parameter ini untuk dipakai oleh gradient descent.
- `dtype=torch.float` adalah `float32`, tipe data yang disukai PyTorch.

`requires_grad=True` dan `dtype=torch.float` sebenarnya sudah bawaan, jadi tidak wajib ditulis. Di sini
ditulis eksplisit agar semuanya jelas.

### `forward`

Setiap subclass `nn.Module` **harus** menimpa (*override*) method `forward`. Method ini mendefinisikan komputasi
yang dilakukan model setiap kali dipanggil. Di sini `forward` menerima data `x` dan mengembalikan
`self.weights * x + self.bias`, yaitu rumus regresi linear yang sama dengan rumus pembuat data.

!!! warning "Perhatikan indentasi"
    `forward` harus sejajar dengan `__init__`, yaitu masih di dalam class. Jika tidak, memanggil model akan
    menimbulkan `NotImplementedError`. Kodenya tidak error saat class didefinisikan, baru gagal saat model
    dipanggil. Di Colab, aktifkan nomor baris dan *indentation guides* lewat **Tools > Settings > Editor**
    agar mudah dicek.

## Apa yang dilakukan model

Model mulai dari nilai `weights` dan `bias` yang acak, lalu melihat data latih dan menyesuaikan nilai-nilai itu
agar mendekati nilai ideal, yaitu `weight` dan `bias` yang dipakai untuk membuat data (0.7 dan 0.3).
Ia melakukannya dengan dua algoritma:

1. **Gradient descent**, yang bergantung pada `requires_grad=True`.
2. **Backpropagation**.

Di PyTorch, `torch.autograd` yang mengimplementasikan gradient descent. Kita tidak menulis rumus matematikanya.
Kita cukup menulis kode PyTorch tingkat tinggi yang memicu kedua algoritma itu.

Untuk intuisinya, tonton rangkaian video 3Blue1Brown tentang gradient descent dan backpropagation. Meski belum
paham semuanya, kamu akan punya gambaran tentang kode yang akan ditulis.

## Alur dalam satu gambar

1. Model mewarisi `nn.Module`.
2. Di constructor, kita membuat parameter (atau layer, atau fungsi) yang diperlukan model.
3. Parameter diberi `requires_grad=True` agar gradiennya dilacak.
4. `forward` mendefinisikan komputasi model.

Pada model yang lebih besar, kita tidak selalu membuat `weights` dan `bias` satu per satu. Kita bisa
memakai layer lengkap dari `torch.nn` yang membuat parameternya sendiri. Pada banyak modul PyTorch,
`requires_grad=True` sudah bawaan.

## Ringkasan

- Model ditulis sebagai class yang mewarisi `nn.Module`.
- Parameter dibuat dengan `nn.Parameter` dan nilai awal acak, dengan `requires_grad=True`.
- Semua subclass `nn.Module` wajib menimpa `forward`, tempat komputasi model didefinisikan.
- Model belajar lewat gradient descent dan backpropagation, yang ditangani PyTorch.
