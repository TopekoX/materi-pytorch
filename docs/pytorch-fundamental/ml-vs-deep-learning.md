# ML vs Deep Learning

## Learning objectives

- Membedakan data terstruktur dan tidak terstruktur.
- Mengenali algoritma umum untuk machine learning tradisional dan deep learning.
- Mengetahui apa yang akan dibangun dengan PyTorch.

!!! note "Bukan aturan mutlak"
    Istilah machine learning dan deep learning dipakai bergantian di materi ini. Memang ada hal-hal
    yang umumnya lebih cocok untuk ML tradisional dan untuk deep learning, tapi ini terus berubah
    dan hanya gambaran umum. Gunakan rasa ingin tahu untuk meneliti perbedaan spesifiknya sendiri.

![Machine learning untuk data terstruktur, deep learning untuk data tidak terstruktur](../assets/images/ml-vs-dl.svg)

## Data terstruktur: ML tradisional

Data terstruktur adalah tabel angka, yaitu data yang tersusun dalam baris dan kolom.
Untuk data seperti ini, algoritma ML tradisional biasanya jadi pilihan.

Salah satu algoritma terbaik untuk data terstruktur adalah *gradient boosted machine*, seperti
**XGBoost**. Algoritma ini sering muncul di kompetisi data science dan dipakai di *production*,
yaitu aplikasi yang kita pakai sehari-hari di internet. Jadi jika datanya terstruktur,
pertimbangkan XGBoost dulu sebelum membangun algoritma deep learning.

Ini tidak mutlak. Machine learning dan deep learning sebagian seni, sebagian sains, jadi
kadang ada pengecualian.

## Data tidak terstruktur: deep learning

Deep learning biasanya lebih baik untuk data yang "berantakan", tidak dalam baris dan kolom
yang rapi. Contohnya:

- **Bahasa alami**: teks seperti sebuah tweet atau definisi deep learning di Wikipedia.
- **Gambar**: misalnya aplikasi yang memotret makanan. Gambar tidak punya banyak struktur,
  tapi nanti kita lihat bahwa deep learning bisa memberi struktur pada data ini lewat *tensor*.
- **Audio**: misalnya saat berbicara dengan asisten suara.

Ringkasnya: data terstruktur memakai *gradient boosting machine*, *random forest*, atau algoritma
berbasis pohon seperti XGBoost; data tidak terstruktur memakai *neural network*.

## Algoritma umum

<div class="slide">
<h3>Machine Learning vs. Deep Learning <span class="note">(algoritma umum)</span></h3>
<div style="display:flex;gap:2.5rem;flex-wrap:wrap">
<ul style="flex:1;min-width:12rem;list-style:none;margin:0">
<li>Random forest</li><li>Gradient boosted models</li><li>Naive Bayes</li>
<li>Nearest neighbour</li><li>Support vector machine</li><li>…dan banyak lagi</li>
</ul>
<ul style="flex:1;min-width:12rem;list-style:none;margin:0">
<li><span class="hl">Neural network</span></li><li><span class="hl">Fully connected neural network</span></li>
<li><span class="hl">Convolutional neural network</span></li><li>Recurrent neural network</li>
<li>Transformer</li><li>…dan banyak lagi</li>
</ul>
</div>
<p class="note">Sejak deep learning muncul, algoritma di kolom kiri sering disebut <i>shallow algorithms</i>.
Yang berwarna hijau: fokus yang akan dibangun dengan PyTorch.</p>
</div>

### Kenapa disebut "deep"?

Karena deep learning bisa punya banyak **layer** algoritma. Misalnya satu layer input, sekitar
100 layer di tengah, dan satu layer output. Ini akan dipraktikkan nanti.

### Deep learning dan neural network

Algoritma deep learning umum: *fully connected neural network*, *convolutional neural network*,
*recurrent neural network*, dan *transformer* (yang beberapa tahun terakhir mengambil alih),
serta banyak lagi. Neural network bisa diterapkan ke banyak masalah, dan ada sebanyak itu pula
cara menyusunnya.

## Fokus bersama PyTorch

Yang akan dibangun dengan PyTorch adalah **fully connected neural network** dan
**convolutional neural network**, fondasi deep learning. Dengan menguasai blok bangunan ini,
kita bisa mempelajari jenis lainnya.

Tergantung cara kita merepresentasikan masalah, banyak algoritma di atas bisa dipakai untuk
keduanya (ML maupun deep learning). Itu bagian yang membingungkan, sekaligus bagian serunya.

## Latihan

Cari di Google: **apa itu neural network?** Akan ada ratusan definisi. Mulailah membentuk
definisimu sendiri sebelum lanjut ke materi berikutnya.

## Ringkasan

- Data terstruktur (tabel): ML tradisional, misalnya XGBoost.
- Data tidak terstruktur (teks, gambar, audio): neural network.
- Deep learning disebut "deep" karena memiliki banyak layer.
- Fokus pembelajaran: fully connected neural network dan convolutional neural network.
