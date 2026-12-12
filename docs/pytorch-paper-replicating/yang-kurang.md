# Yang Kurang dari Training Kita

## Learning objectives

- Membandingkan setup training kita dengan paper.
- Mengenal warmup, decay, dan gradient clipping.

## Penyebab utama: skala

| | Paper ViT | Kita |
|---|---|---|
| Gambar latih | 1,3 juta (ImageNet-1k), 14 juta (ImageNet-21k), 303 juta (JFT) | 225 |
| Epoch | 7 sampai 300, tergantung dataset | 10 |
| Batch size | 4096 | 32 |

Data terbesar mereka lebih dari **satu juta kali** data kita. Di deep learning, lebih banyak data hampir selalu lebih baik, karena model punya lebih banyak kesempatan belajar.
Polanya: semakin besar dataset, semakin sedikit epoch yang dipakai.

## Teknik yang belum kita pakai

| Teknik | Arti | Analogi |
|---|---|---|
| Learning rate warmup | Mulai dari learning rate kecil, naik bertahap | Pemanasan sebelum berlari |
| Learning rate decay | Turunkan learning rate saat mendekati hasil terbaik (linear atau cosine) | Meraih koin di sela sofa: makin dekat, gerakan makin kecil |
| Gradient clipping | Batasi ukuran gradien | Mencegah satu langkah terlalu besar yang merusak kemajuan |

Gradien yang sangat besar bisa membuat bobot melompat ke daerah dengan loss jauh lebih tinggi, menghapus hasil kerja sebelumnya.

## Underfitting dulu atau overfitting dulu?

- **Underfitting**: loss masih bisa jauh lebih rendah; model belum belajar cukup.
- **Overfitting**: loss latih lebih rendah daripada loss uji; model terlalu menghafal data latih.

Model kita terutama **underfitting**. Jadi yang pertama dicoba sebaiknya **menambah data**, misalnya Food101 penuh (101.000 gambar, 101 kelas), walau training akan jauh lebih lama.

Strategi yang disarankan: **buat model mampu overfit dulu** (cukup data dan kapasitas), baru cegah overfitting dengan regularisasi seperti ketiga teknik di atas.

## Latihan

Pelajari cara memakai warmup, decay, dan gradient clipping di PyTorch (`torch.optim.lr_scheduler` dan `torch.nn.utils.clip_grad_norm_`).

## Ringkasan

- Kekurangan utama: data dan lama training.
- Warmup, decay, dan clipping membantu training lebih stabil.
