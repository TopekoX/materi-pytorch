# Menjalankan Training

## Learning objectives

- Menjalankan training loop epoch demi epoch dan mengamati loss serta parameter.
- Menilai kemajuan model dari arah perubahan loss.
- Memeriksa prediksi setelah training.

??? example "Sebelum mulai: kenapa training loop dijalankan?"

    Sub-bab [Training Loop](training-loop.md) baru **menulis caranya**. Di sini kita **mencobanya**, untuk melihat apakah
    model benar-benar belajar.

    Lanjutan cerita Budi: pelatih sudah menjelaskan cara berlatih (tembak, ukur, cari arah, geser). Sekarang Budi mulai
    memanah berkali-kali, dan kita mencatat apakah melesetnya makin kecil.

    **Kenapa dijalankan berulang?** Satu putaran hanya menggeser `weights` dan `bias` sedikit sekali. Kalau baru sekali,
    tebakannya masih jauh dari benar.

    **Kenapa ada `print`?** Tanpa itu, training berjalan diam-diam dan kita tidak tahu hasilnya.

    | Yang dicetak | Di cerita Budi | Yang diharapkan |
    | --- | --- | --- |
    | `loss` | Berapa cm melesetnya | Makin kecil |
    | `state_dict()` | Posisi bidikan Budi | `weights` mendekati 0.7, `bias` mendekati 0.3 |

    Angka 0.7 dan 0.3 adalah "tengah sasaran" pada contoh ini, karena data latihnya dibuat dari kedua angka itu. Model
    tidak diberi tahu, ia harus menemukannya sendiri.

    **Kenapa mulai dari model baru?** Supaya Budi kembali jadi pemula, sehingga kemajuannya terlihat dari awal.

    Intinya, cukup perhatikan satu hal: **apakah loss turun?** Kalau turun, modelnya sedang belajar.

Sekarang kita lihat training loop bekerja. Mulai dari model baru supaya parameternya acak lagi.

## Mulai dari model baru

```python
torch.manual_seed(42)
model_0 = LinearRegressionModel()

# Buat ulang loss function dan optimizer untuk model yang baru
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)

model_0.state_dict()
```

```text title="Output"
OrderedDict([('weights', tensor([0.3367])), ('bias', tensor([0.1288]))])
```

Parameternya acak (`weights` dan `bias`). Jalankan sel ini **sekali saja**. Learning rate 0.01 termasuk langkah yang
relatif besar. Makin besar learning rate, makin banyak parameter berubah di setiap langkah.

!!! warning "Optimizer harus dibuat ulang"
    Optimizer hanya menggeser parameter yang diberikan saat ia dibuat. Jika `model_0` dibuat baru tetapi `optimizer`
    masih yang lama, `optimizer.step()` menggeser model lama. Tidak ada pesan error, tetapi `weights` dan `bias` model
    baru tetap 0.3367 dan 0.1288 walaupun training dijalankan berulang kali.

## Satu epoch, berulang kali

Jalankan satu epoch (sel training loop dari sub-bab sebelumnya), dan tambahkan cetak loss dan `state_dict()`:

```python
epochs = 1

for epoch in range(epochs):
    model_0.train()
    y_pred = model_0(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Loss: {loss}")
    print(model_0.state_dict())
```

Hasil saat pertama kali dijalankan (loss dibulatkan):

```text title="Output"
Loss: 0.3129
OrderedDict([('weights', tensor([0.3406])), ('bias', tensor([0.1388]))])
```

Loss dihitung **sebelum** `optimizer.step()`, sedangkan `state_dict()` dicetak **sesudahnya**. Jadi 0.3129 adalah
kesalahan parameter lama (0.3367 dan 0.1288), dan yang tercetak adalah parameter baru.

Jalankan **sel training ini saja** berulang kali, dan perhatikan:

- **Loss turun** setiap kali.
- `weights` dan `bias` bergeser ke arah nilai ideal (0.7 dan 0.3), sedikit demi sedikit.

Jika sel dijalankan berulang dengan seed 42, hasilnya seperti ini:

| Dijalankan ke- | Loss | `weights` | `bias` |
| --- | --- | --- | --- |
| 1 | 0.3129 | 0.3406 | 0.1388 |
| 2 | 0.3014 | 0.3445 | 0.1488 |
| 3 | 0.2898 | 0.3484 | 0.1588 |
| 4 | 0.2783 | 0.3523 | 0.1688 |
| 5 | 0.2668 | 0.3562 | 0.1788 |
| 10 | 0.2092 | 0.3757 | 0.2288 |
| 20 | 0.0968 | 0.4146 | 0.3258 |

Setelah sekitar dua puluh kali, loss sudah di sekitar 0.1 dan `bias` mendekati nilai sebenarnya. Itulah gradient descent
yang bekerja: PyTorch menghitung gradien, dan optimizer melangkah menuju minimum.

!!! note "Angkanya bisa berbeda"
    Nilai persis di layarmu mungkin berbeda dengan yang di contoh karena unsur acak di machine learning.
    Yang lebih penting adalah **arahnya**: jika loss di tempatmu juga turun dan parameter mendekati 0.7 dan 0.3,
    artinya benar. Karena itu loss yang makin rendah adalah cara praktis mengukur kemajuan model.

Di dunia nyata kita tidak tahu nilai parameter yang ideal. Di sinilah evaluasi model berperan, dan dibahas di
sub-bab berikutnya.

## Periksa prediksi

Bandingkan prediksi sekarang dengan prediksi awal yang acak:

```python
with torch.inference_mode():
    y_preds_new = model_0(X_test)

plot_predictions(predictions=y_preds_new)
```

![Prediksi setelah sekitar dua puluh langkah](../assets/images/plot-prediksi-20.svg)

Titik merah bergerak mendekati titik hijau. Dengan hanya sekitar dua puluh langkah training, prediksinya sudah jauh
lebih baik. Selisih antara prediksi model dan hasil ideal berkurang berkat backpropagation dan gradient descent.

??? example "Kenapa prediksinya harus dibuat ulang?"

    Variabel prediksi menyimpan **hasil hitungan**, bukan rumusnya.

    ```python
    y_preds_new = model_0(X_test)
    ```

    Baris ini artinya "hitung **sekarang** dengan model yang ada, lalu simpan angkanya". Setelah itu angka tersebut tidak
    terhubung lagi dengan model. Contoh kecilnya:

    ```python
    a = 2
    hasil = a * 10   # hasil = 20
    a = 5
    hasil            # tetap 20, bukan 50
    ```

    Supaya `hasil` menjadi 50, baris `hasil = a * 10` harus dijalankan lagi. Begitu juga dengan prediksi model:

    - `y_preds` dibuat **sebelum** training, jadi isinya tetap tebakan acak walaupun model sudah dilatih.
    - `y_preds_new` dibuat **sesudah** training, jadi isinya tebakan model yang sekarang.

    Jika model dilatih lagi, `y_preds_new` juga tidak ikut berubah. Jadi, **setelah model dilatih ulang, buat lagi
    prediksinya sebelum menggambar**.

    **Dalam kondisi apa harus dibuat ulang?** Kalau ada yang berubah setelah prediksi itu dibuat, baik modelnya maupun
    datanya.

    | Kondisi | Buat ulang? |
    | --- | --- |
    | Model dilatih lagi (tambah epoch) | **Ya**, `weights` dan `bias` berubah |
    | Model dibuat baru (`model_0 = LinearRegressionModel()`) | **Ya**, parameternya kembali acak |
    | Model lain dimuat dari file | **Ya**, kalau ingin melihat hasil model itu |
    | Data uji (`X_test`) diganti | **Ya**, datanya sudah lain |
    | Hanya menggambar ulang plot | Tidak |
    | Hanya melihat `state_dict()` | Tidak |
    | Hanya menyimpan model (`torch.save`) | Tidak |

    Cara mengingatnya, tanyakan: **"Sejak prediksi ini dibuat, apakah model atau datanya berubah?"** Kalau ragu,
    jalankan ulang saja. Membuat prediksi tidak mengubah model, jadi aman.

## Tantangan

Ubah `epochs` menjadi 100, jalankan lagi, lalu lihat seberapa rendah loss bisa turun. Buat prediksi dan plot hasilnya.
Setelah itu, kita tulis testing loop untuk mengevaluasi model secara sistematis.

## Ringkasan

- Setiap epoch menurunkan loss dan menggeser parameter ke arah nilai ideal.
- Ukuran kemajuan praktis adalah loss yang makin rendah (lower is better).
- Angka persisnya bisa berbeda antar lingkungan, yang penting arahnya sama.
- Prediksi model membaik: titik merah mendekati titik hijau.
