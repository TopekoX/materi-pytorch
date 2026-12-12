# Pengembangan Lanjut

## Learning objectives

- Mengetahui cara mendapat speedup lebih besar.

## Ide pengembangan

### 1. Isi GPU sepenuh mungkin

Perbesar *batch size*, dan pakai CPU yang cukup untuk memuat data. Makin banyak data sampai di GPU, makin cepat *training* secara relatif.

### 2. Mixed precision training

**Automatic mixed precision (AMP)** mencampur float32 dan float16: data bisa disimpan dalam float32, sementara sebagian perhitungan memakai float16
sehingga lebih ringan. Untuk menjaga gradien float16 tetap stabil dipakai **gradient scaling**, misalnya lewat `torch.cuda.amp.GradScaler`.

Berdasarkan pengalaman, ini kemungkinan **speedup terbesar** yang bisa didapat. Cara memakainya ada di dokumentasi PyTorch.

### 3. Model transformer

Model berbasis transformer mungkin mendapat speedup relatif lebih besar daripada **CNN** (*convolutional neural network*).
CNN sudah lama ada dan perangkat keras sudah banyak dioptimalkan untuknya.

PyTorch 2.0 mempercepat **scaled dot product attention**, operasi utama pada mekanisme *attention* yang dipakai Vision Transformer.
Di balik layar PyTorch memilih sendiri **kernel** (implementasi operasi) tercepat, misalnya *Flash Attention* atau *memory-efficient attention*.

### 4. Latih lebih lama

Eksperimen kita hanya 5 epoch. Pada 3 x 5 epoch saja sudah terlihat peningkatan, apalagi pada ratusan epoch.

## Latihan

1. Tambahkan mixed precision ke kode *training* di bab ini.
2. Ganti ResNet50 dengan model transformer, lalu bandingkan speedup-nya.

## Ringkasan

- Isi GPU, coba mixed precision, coba transformer, dan latih lebih lama.
