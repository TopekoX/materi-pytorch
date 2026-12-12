# Rencana Eksperimen

## Learning objectives

- Memilih tiga "tombol" yang akan diubah pada eksperimen.
- Memahami rancangan delapan eksperimen.

Anggap setiap hyperparameter sebagai **tombol putar**. Kita memutar tiga tombol:

| Tombol | Nilai yang dibandingkan |
| --- | --- |
| Ukuran model | EfficientNet_B0 vs EfficientNet_B2 |
| Ukuran dataset | 10% vs 20% data latih pizza, steak, sushi |
| Waktu training | 5 epoch vs 10 epoch |

Kita bebas mencoba yang lain, tetapi ketiganya biasanya termasuk faktor paling berpengaruh pada hasil model:

- Model yang lebih besar (lebih banyak parameter) dan data yang lebih banyak umumnya memberi hasil lebih baik.
- Training yang lebih lama umumnya memberi hasil lebih baik, **sampai titik tertentu**. Jika dilatih terlalu lama (misalnya 100 epoch), hasil bisa menurun.

Eksperimen tetap dibuat kecil agar berjalan cepat: kita ingin cepat tahu mana yang layak dilanjutkan.

## Kenapa EfficientNet_B0 dan B2?

Kita bisa membandingkan model apa pun di `torchvision`, tetapi tujuan Food Vision mini adalah model yang **tidak terlalu besar** sehingga bisa dipasang di situs web atau perangkat seluler (orang memotret
makanan dengan ponsel). Model sangat besar, dengan ratusan juta parameter, mungkin lebih akurat tetapi tidak muat di perangkat seperti itu.
B0 punya sekitar 5 juta parameter dan B2 sekitar 9 juta pada model penuh (bukan feature extractor), jadi B2 sekitar dua kali ukuran B0 dan masih masuk akal.

## Daftar eksperimen

![Rencana delapan eksperimen](../assets/images/experiment-plan.svg)

Semua eksperimen memakai **data uji yang sama**, agar perbandingannya adil (apple to apple). Jika data ujinya berbeda tiap eksperimen, sulit menilai mana yang terbaik.

| No. | Data latih | Model | Epoch |
| --- | --- | --- | --- |
| 1 | 10% | EfficientNet_B0 | 5 |
| 2 | 10% | EfficientNet_B2 | 5 |
| 3 | 10% | EfficientNet_B0 | 10 |
| 4 | 10% | EfficientNet_B2 | 10 |
| 5 | 20% | EfficientNet_B0 | 5 |
| 6 | 20% | EfficientNet_B2 | 5 |
| 7 | 20% | EfficientNet_B0 | 10 |
| 8 | 20% | EfficientNet_B2 | 10 |

Eksperimen 8 memakai dua kali lipat data, ukuran model, dan epoch dibanding eksperimen 1. Menurutmu mana yang terbaik: model kecil yang dilatih lebih lama, atau model dengan data, parameter, dan waktu terbanyak?
Kita lihat hasilnya nanti.

Langkah berikutnya: menyiapkan dataset 10% dan 20%.

## Ringkasan

- Tiga tombol: ukuran model (B0, B2), ukuran data (10%, 20%), dan epoch (5, 10), menghasilkan 8 eksperimen.
- Data uji sama untuk semua eksperimen agar perbandingan adil.
- Ukuran model dibatasi karena target akhirnya bisa dijalankan di perangkat kecil.
