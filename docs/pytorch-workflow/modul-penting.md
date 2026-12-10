# Modul Penting PyTorch

## Learning objectives

- Mengenal modul PyTorch yang paling sering dipakai untuk membangun model.
- Memahami peran `nn`, `nn.Parameter`, `nn.Module`, `optim`, dan `forward`.
- Mengetahui di mana `Dataset` dan `DataLoader` berada.

Sebelum melihat isi model, kenali dulu beberapa kelas utama yang akan sering kamu pakai. Sebagian sudah
kita temui. Sisanya dibahas saat dibutuhkan.

## Blok bangunan model

| Modul | Fungsi |
| --- | --- |
| `torch.nn` | Berisi semua blok bangunan untuk *computational graph*. Neural network adalah salah satu jenis computational graph |
| `torch.nn.Parameter` | Parameter yang harus dipelajari model. Sering kali layer dari `torch.nn` membuatnya untuk kita |
| `torch.nn.Module` | Base class untuk semua modul neural network. Jika kamu membuat subclass, **timpa `forward`** |
| `torch.optim` | Tempat optimizer berada. Optimizer membantu gradient descent |
| `forward()` | Mendefinisikan apa yang terjadi pada komputasi maju. Semua subclass `nn.Module` wajib menimpanya |

Peran `torch.optim`: model dimulai dari nilai acak, melihat data latih, lalu menyesuaikan nilai tersebut agar
lebih mendekati nilai ideal. Algoritma yang melakukan penyesuaian itu tinggal di `torch.optim`.

`forward` boleh sesederhana atau sekompleks yang dibutuhkan. Di model kita, `forward` menjalankan
rumus regresi linear. Pada model yang lebih besar, komputasinya jauh lebih panjang.

## Memuat data

Untuk dataset yang lebih rumit, ada dua kelas di `torch.utils.data`:

- `Dataset`
- `DataLoader`

Dataset kita hanya 50 angka pada satu garis lurus, jadi belum memerlukannya. Keduanya akan dipakai nanti.

## Modul lain sepanjang alur kerja

Beberapa modul lain muncul di langkah-langkah alur kerja:

| Langkah | Modul |
| --- | --- |
| Menyiapkan data | `torchvision.transforms`, `torch.utils.data.Dataset`, `torch.utils.data.DataLoader` |
| Membangun model | `torch.nn`, `torch.nn.Module`, dan model siap pakai di `torchvision.models` |
| Mengoptimalkan parameter | `torch.optim` |
| Mengevaluasi model | `torchmetrics` |
| Memperbaiki lewat eksperimen | `torch.utils.tensorboard` |

`torchvision` adalah pustaka PyTorch untuk computer vision. Semua ini akan dipraktikkan nanti, jadi tidak perlu
dihafalkan sekarang.

## PyTorch Cheat Sheet

Rujukan yang bagus adalah *PyTorch Cheat Sheet* di situs resmi PyTorch. Isinya ringkasan input, `Dataset`,
`DataLoader`, TorchScript, dan neural network API. PyTorch adalah pustaka yang besar, dan materi ini bukan pengganti
dokumentasi. Ia hanya satu cara untuk akrab dengannya.

Bacaan tambahan: luangkan 5 sampai 10 menit untuk membaca cheat sheet itu. Tidak perlu paham semuanya.

## Ringkasan

- `torch.nn` untuk blok bangunan, `nn.Parameter` untuk parameter yang dipelajari, dan `nn.Module` sebagai base class.
- `torch.optim` berisi optimizer yang membantu gradient descent.
- `forward` wajib ditimpa pada setiap subclass `nn.Module`.
- `Dataset` dan `DataLoader` di `torch.utils.data` dipakai untuk data yang lebih rumit.
