# Training Loop

## Learning objectives

- Menulis training loop PyTorch lengkap dengan lima langkah intinya.
- Memahami cara kerja gradient descent lewat kurva loss dan learning rate.
- Memahami mengapa gradien perlu dinolkan di setiap epoch.

Sub-bab sebelumnya menjelaskan langkah-langkah training. Sekarang kita menuliskannya sebagai kode. Model yang dilatih
adalah `model_0`, dengan `loss_fn` dan `optimizer` yang sudah dibuat.

## Kodenya

Kita mulai dengan satu epoch dulu:

```python
torch.manual_seed(42)  # supaya hasilnya sebisa mungkin bisa diulang

epochs = 1

for epoch in range(epochs):
    # Mode training (bawaan)
    model_0.train()

    # 1. Forward pass pada data latih
    y_pred = model_0(X_train)

    # 2. Hitung loss (prediksi dulu, baru label)
    loss = loss_fn(y_pred, y_train)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation terhadap loss
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()
```

Urutan argumen loss function mengikuti dokumentasi: *input* (prediksi) dulu, baru *target* (label). Untuk MAE, urutan ini
tidak mengubah hasil, tetapi mengikuti dokumentasi adalah kebiasaan yang baik.

Perhatikan bahwa kita melatih dengan `X_train`. Data uji tidak disentuh, karena model belajar dari data latih
dan baru dievaluasi dengan data uji.

## Prosesnya, baris demi baris

Inti training loop adalah **menebak, mengukur kesalahan, lalu memperbaiki**. Satu putaran berjalan seperti ini:

![Alur satu putaran training loop](../assets/images/training-loop-proses.svg)

Gambar berikut merinci tiap langkahnya. Ini hanya sketsa untuk memahami alur, bukan hasil perhitungan asli.

![Rincian lima langkah training loop](../assets/images/training-loop-detail.svg)

Model kita menghitung `y = weights * x + bias`. Jadi yang "dipelajari" hanya dua angka, `weights` dan `bias`.
Awalnya keduanya acak. `X_train` dan `y_train` tidak pernah berubah selama training.

| Baris kode | Pertanyaan yang dijawab | Yang berubah |
| --- | --- | --- |
| `y_pred = model_0(X_train)` | Apa tebakan model sekarang? | `y_pred` dibuat |
| `loss = loss_fn(y_pred, y_train)` | Seberapa salah tebakan itu? | `loss` dibuat |
| `optimizer.zero_grad()` | Sudah bersihkah catatan lama? | Gradien lama dikosongkan |
| `loss.backward()` | Ke arah mana parameter membuat loss naik? | Gradien baru diisi |
| `optimizer.step()` | Digeser ke mana dan sejauh apa? | `weights` dan `bias` |

Perhatikan kolom terakhir: **parameter model baru berubah di baris paling akhir**. Empat baris sebelumnya hanya
menyiapkan informasi untuk perubahan itu.

### 1. Forward pass

`model_0(X_train)` menjalankan method `forward`. Setiap nilai di `X_train` dikalikan `weights` lalu ditambah
`bias`. Hasilnya 40 tebakan, satu untuk setiap data latih. Karena parameternya masih acak, tebakannya meleset.

### 2. Hitung loss

`loss_fn` adalah `nn.L1Loss`. Ia menghitung selisih absolut antara setiap tebakan dan label aslinya, lalu
merata-ratakannya. Hasilnya **satu angka**. Makin besar angkanya, makin salah modelnya.

### 3. Nolkan gradien

**Gradien** adalah catatan untuk setiap parameter: "kalau nilai ini dinaikkan sedikit, loss naik atau turun, dan
seberapa tajam?". PyTorch menyimpannya di atribut `.grad` milik parameter. `zero_grad()` mengosongkan catatan dari
putaran sebelumnya.

### 4. Backpropagation

`loss.backward()` menelusuri perhitungan dari `loss` mundur sampai ke `weights` dan `bias`, lalu mengisi `.grad`
masing-masing. Di tahap ini nilai `weights` dan `bias` **belum berubah**. Kita baru tahu arahnya.

### 5. Langkah optimizer

`optimizer.step()` memakai gradien tadi untuk menggeser parameter. Pada SGD, aturannya:

```text
nilai baru = nilai lama - (learning rate × gradien)
```

Tanda minus berarti parameter digeser ke arah yang berlawanan dengan gradien:

- Gradien **positif** (menaikkan parameter membuat loss naik): parameter **diturunkan**.
- Gradien **negatif** (menaikkan parameter membuat loss turun): parameter **dinaikkan**.

### Putaran berikutnya

Pada epoch berikutnya, forward pass memakai `weights` dan `bias` yang sudah digeser, sehingga tebakannya sedikit
lebih dekat ke `y_train`. Loss dihitung lagi, gradien dihitung lagi, parameter digeser lagi. Proses belajar adalah
pengulangan putaran ini. Di contoh di atas `epochs = 1`, jadi parameter baru digeser satu kali.

## Mengapa gradien dinolkan?

Secara bawaan, gradien yang dihitung `loss.backward()` **ditambahkan** (*accumulate*) ke gradien yang sudah
tersimpan, bukan menggantikannya. Jika tidak dinolkan, gradien epoch pertama ikut terbawa ke epoch kedua, ketiga,
dan seterusnya, sehingga `optimizer.step()` menggeser parameter berdasarkan catatan yang sudah basi. Karena itu
`optimizer.zero_grad()` dipanggil di setiap putaran.

Urutan yang lazim: forward pass dan loss lebih dulu (loss tidak bisa dihitung sebelum forward pass), lalu `zero_grad`,
`loss.backward()`, dan terakhir `optimizer.step()` setelah backpropagation.

## Mengapa gradien dilacak?

Ingat `requires_grad=True`. PyTorch membuat semacam kurva loss untuk setiap parameter, secara matematis di balik layar
lewat mekanisme `torch.autograd`. Pada model dengan dua parameter, kurva loss mudah digambar. Pada model dengan jutaan
parameter, mustahil dilihat, tetapi PyTorch tetap menanganinya.

Kurva loss berbentuk seperti lembah. Sumbu mendatar adalah nilai parameter (misalnya `weight`) dan sumbu tegak
adalah loss. Titik terendah lembah adalah loss minimum.

- **Gradien** adalah kemiringan kurva di posisi sekarang. Jika curam, kita berada jauh dari dasar.
- **Backpropagation** (`loss.backward()`) menghitung gradien loss terhadap setiap parameter dengan bergerak mundur
  melalui jaringan.
- **Gradient descent** (`optimizer.step()`) menggeser parameter ke arah yang **berlawanan** dengan gradien, menuju
  titik tempat gradiennya nol. Jika gradiennya nol, loss pun minimum.

### Learning rate

Learning rate menentukan besar langkah setiap kali parameter digeser. Analogi koin di belakang sofa: saat tanganmu
jauh dari koin, kamu bergerak dengan langkah besar. Makin dekat, langkahnya makin kecil.

- Langkah **terlalu besar**: kamu melewati dasar lembah dan tidak pernah berhenti di titik terendah.
- Langkah **terlalu kecil**: kamu butuh waktu sangat lama untuk sampai.

Titik terendah itu disebut **konvergensi** (*convergence*). Ada juga teknik *learning rate scheduling*, yaitu
mulai dengan langkah besar lalu memperkecilnya seiring mendekati dasar. Itu bahan untuk dipelajari sendiri.

#### Learning rate untuk pemula

Di kode, learning rate ditulis sebagai `lr`:

```python
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)
```

Bayangkan kamu berdiri di lereng bukit dalam kabut tebal dan ingin sampai ke lembah. Kamu hanya bisa merasakan
arah mana yang menurun, lalu melangkah ke arah itu, merasakan lagi, dan melangkah lagi.

- **Arah turun** berasal dari gradien, yang dihitung PyTorch sendiri.
- **Panjang langkah** adalah learning rate, yang kita tentukan lewat `lr=0.01`.

"Lembah" di sini adalah titik dengan loss paling kecil, dan "posisi" kita adalah nilai `weights` dan `bias`.
Dua argumen di kode tadi berperan berbeda: `params=model_0.parameters()` memberi tahu optimizer **apa yang boleh
diubah**, sedangkan `lr=0.01` memberi tahu **seberapa besar langkahnya**.

| Learning rate | Yang terjadi |
|---|---|
| **Terlalu kecil** | Pasti sampai ke lembah, tetapi sangat lama. Training butuh banyak epoch. |
| **Terlalu besar** | Melompati lembah, mendarat di lereng seberang, lalu melompat lagi. Bisa bolak-balik tanpa pernah sampai, bahkan makin jauh. |
| **Pas** | Loss turun stabil sampai di dasar. |

Sebagai gambaran, anggap kita mencari angka **10** dan mulai dari **0**. Di setiap langkah, kita bergerak sebesar
`learning rate × jarak ke target`. Angka ini hanya ilustrasi, bukan hasil dari kode di materi:

```text
lr = 0.1 (kecil):  0 → 1 → 1.9 → 2.71 → 3.439 ...   pelan, tetapi terus mendekati 10
lr = 2.5 (besar):  0 → 25 → -12.5 → 43.75 ...        melompat makin jauh, tidak pernah sampai
```

Dengan `lr` kecil kita pasti mendekat, hanya lambat. Dengan `lr` terlalu besar, kita justru menjauh.

!!! note "Parameter vs hyperparameter"
    `weights` dan `bias` adalah **parameter**: nilainya dicari model sendiri saat training. `lr` adalah
    **hyperparameter**: nilainya kita tentukan sendiri sebelum training dimulai. Nilai awal yang umum adalah
    `0.01` atau `0.001`. Jika loss turun terlalu pelan, naikkan `lr`. Jika loss naik-turun tak karuan atau
    membesar, turunkan `lr`.

Nilai `lr` yang cocok bergantung pada optimizer dan modelnya. Tabel berikut hanya kebiasaan umum, bukan aturan:

| Konteks | Nilai yang sering dipakai |
|---|---|
| SGD (contoh belajar, seperti di bab ini) | `0.01`, `0.1`, atau `0.001` |
| Adam / AdamW (nilai bawaan PyTorch untuk Adam adalah `0.001`) | `0.001` atau `0.0001` |
| Fine-tuning model yang sudah dilatih sebelumnya | jauh lebih kecil, misalnya `0.0001` sampai `0.00001`, agar bobot yang sudah bagus tidak rusak |

`0.01` adalah titik awal yang wajar. Di praktiknya, `lr` hampir selalu dicoba-coba: mulai dari nilai umum, lalu
dinaikkan atau diturunkan sambil mengamati kurva loss.

??? example "Belum paham? Baca cerita: Budi belajar memanah"

    Budi baru pertama kali memanah. Di sampingnya ada seorang pelatih.

    **Tembakan.** Budi menarik busur dan melepas panah. Panahnya menancap jauh di **kiri** sasaran.

    **Melihat kesalahan.** Pelatih mengukur: "Meleset 50 cm."

    **Melupakan koreksi lama.** Pelatih berkata, "Lupakan saran saya yang tadi. Kita lihat tembakan yang barusan saja."

    **Mencari arah.** "Panahmu terlalu ke kiri. Berarti bidikanmu perlu digeser ke kanan."

    **Memperbaiki.** Budi menggeser bidikannya **sedikit** ke kanan. Tidak langsung banyak, supaya tidak kebablasan ke
    sisi kanan.

    Lalu Budi memanah lagi. Sekarang melesetnya 40 cm, lalu 30 cm, lalu 20 cm. Setelah puluhan kali, panahnya mendekati
    tengah sasaran.

    Budi tidak menjadi jago dalam satu tembakan. Ia membaik karena **mengulang** dan setiap kali memperbaiki sedikit.

    **Hubungannya dengan training**

    Budi adalah **model**, yaitu program yang sedang belajar.

    | Di cerita | Di kode |
    | --- | --- |
    | Budi memanah | `y_pred = model_0(X_train)` |
    | Pelatih mengukur melesetnya | `loss = loss_fn(y_pred, y_train)` |
    | Lupakan saran lama | `optimizer.zero_grad()` |
    | "Harus geser ke kanan" | `loss.backward()` |
    | Budi menggeser bidikan | `optimizer.step()` |
    | Memanah berkali-kali | `for epoch in range(epochs)` |

    Kodenya tidak perlu dihafal dulu. Cukup ingat urutan ceritanya: **tembak, ukur, lupakan yang lama, cari arah,
    geser, ulangi.**

## Ringkasan

- Training loop: `model.train()`, forward pass, hitung loss, `zero_grad()`, `loss.backward()`, `optimizer.step()`.
- Gradien dinolkan setiap iterasi karena bawaannya menumpuk.
- Backpropagation menghitung gradien, gradient descent menggeser parameter ke arah yang menurunkan loss.
- Learning rate yang terlalu besar atau terlalu kecil sama-sama bermasalah. Konvergensi adalah titik terendah kurva loss.
