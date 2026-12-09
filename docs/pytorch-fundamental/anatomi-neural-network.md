# Anatomi Neural Network

## Learning objectives

- Memahami alur data di dalam neural network, dari input sampai output.
- Mengenal input layer, hidden layer, dan output layer.
- Memahami arti "deep" pada deep learning.

!!! tip "Bentuk definisimu sendiri"
    Cari "what are neural networks?" di Google dan kamu akan menemukan ratusan definisi.
    Baca beberapa, lalu buat definisimu sendiri. Channel 3Blue1Brown dan StatQuest
    direkomendasikan untuk materi tambahan.

## Alur data

![Alur neural network](../assets/images/neural-network-flow.svg)

1. **Input**: data apa pun, misalnya gambar makanan, teks (tweet), atau suara.
   Ini contoh data tidak terstruktur, karena bukan baris dan kolom.
2. **Encoding angka (*numerical encoding* / representasi)**: manusia bisa melihat gambar ramen dan
   spaghetti lalu mengenalinya setelah melihat satu atau dua kali. Komputer tidak bisa begitu.
   Sebelum dipakai, data harus diubah menjadi angka. Angka ini berbentuk matriks atau *tensor*
   (tanda kurung siku), yang akan sering dipraktikkan di materi ini.
3. **Neural network**: angka masuk ke input layer, hidden layer melakukan operasi matematika
   pada angka itu, lalu keluar lewat output layer. Setiap titik disebut *node*
   (juga disebut *hidden unit* atau *neuron*).
4. **Representasi yang dipelajari**: neural network mempelajari sendiri pola di dalam data. Kita tidak
   menentukan apa yang dipelajarinya.
5. **Output representasi**: berupa angka yang kemudian diubah menjadi output yang bisa dipahami
   manusia.

### Pola, fitur, dan weights

Representasi yang dipelajari ini juga disebut **pola** (*patterns*), **fitur** (*features*),
atau **weights**. Istilah lain yang sering terdengar: *weight matrix*, *weight tensor*, *learned
representation*, *embedding*, dan *feature vector*. Semuanya merujuk ke hal yang mirip.

Sebuah fitur bisa berupa apa saja. Contohnya: kata "do" biasanya muncul setelah kata "how"
di banyak teks berbeda. Kita tidak menentukan fitur ini, neural network yang mempelajarinya.

### Dari angka ke hasil yang dipahami manusia

Representasi yang dipelajari bisa terdiri dari jutaan angka. Contoh di gambar hanya sembilan angka,
dan itu pun sudah sulit dipahami. Karena itu kita perlu mengubahnya menjadi sesuatu yang dipahami
manusia:

- Input berupa gambar makanan: apakah ini ramen atau spaghetti?
- Input berupa tweet: apakah ini tweet tentang bencana alam atau bukan bencana?
- Input berupa suara: ucapan ke asisten suara (misalnya menanyakan cuaca hari ini).

Setiap langkah di atas bisa kita tuliskan dalam kode.

## Neural network mana yang dipakai?

Kamu bisa memilih neural network yang sesuai dengan masalahmu. Caranya bisa dengan menulis
sendiri setiap langkahnya, atau mencari yang sudah terbukti berhasil untuk masalah serupa:

| Data | Contoh pilihan |
| --- | --- |
| Gambar | CNN (*convolutional neural network*) |
| Bahasa alami | Transformer |
| Suara | Transformer |

Meski berbeda-beda, prinsip dasarnya sama: **input, manipulasi, output**.

## Anatomi

![Anatomi neural network](../assets/images/neural-network-anatomy.svg)

- **Input layer**: tempat data masuk. Jumlah unit/neuron di contoh ini adalah 2.
- **Hidden layer(s)**: belajar pola di dalam data. Di contoh ini ada 3 unit/neuron.
  Bisa satu hidden layer, atau banyak. Kata "deep" pada deep learning berasal dari banyaknya layer.
- **Output layer**: menghasilkan representasi yang dipelajari atau probabilitas prediksi,
  tergantung cara kita menyusunnya. Di contoh ini ada 1 unit.

Jumlah unit, jumlah layer, apa yang masuk, dan apa yang keluar semuanya bisa disesuaikan.
Semuanya akan dilihat dalam kode PyTorch nanti.

**Arsitektur** (*architecture*) adalah sebutan untuk gabungan seluruh layer: input layer,
satu atau lebih hidden layer, dan output layer.

### Seberapa dalam?

Hidden layer bisa sebanyak yang diinginkan. Contohnya ResNet34 punya 34 layer, dan ResNet152 punya
152 layer. ResNet adalah algoritma computer vision yang populer. Istilah-istilah ini akan makin
familiar seiring waktu.

### Linear dan non-linear

Setiap layer biasanya kombinasi fungsi **linear** (garis lurus) dan fungsi **non-linear**
(bukan garis lurus).

Bayangkan kamu diminta menggambar pola apa pun dengan garis lurus dan garis tidak lurus sebanyak
yang kamu mau. Pola apa saja yang bisa kamu gambar? Pada tingkat paling dasar, itulah yang
dilakukan neural network: memakai kombinasi garis lurus dan tidak lurus untuk menggambar pola di dalam data.

## Ringkasan

- Data diubah menjadi angka, diproses neural network, lalu hasilnya diubah menjadi output yang dipahami manusia.
- Neural network mempelajari sendiri pola (fitur/weights) dari data.
- Struktur dasar: input layer, hidden layer(s), output layer. "Deep" berarti banyak layer.
- Setiap layer adalah kombinasi fungsi linear dan non-linear.
