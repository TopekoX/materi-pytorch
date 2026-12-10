# Loss, Optimizer, dan Akurasi

## Learning objectives

- Memilih loss function untuk klasifikasi: `nn.BCEWithLogitsLoss`.
- Memahami apa itu *logit* secara garis besar.
- Membuat optimizer dan fungsi akurasi sendiri.

Model sudah dibangun, sekarang kita memilih loss function dan optimizer. Ingat: loss function mengukur seberapa
salah prediksi model.

## Memilih loss function

`nn.L1Loss` (mean absolute error) yang kita pakai untuk regresi **tidak cocok** untuk klasifikasi. Pilihan bergantung
pada masalahnya:

| Jenis masalah | Loss function (PyTorch) | Optimizer umum |
| --- | --- | --- |
| Regresi | `nn.L1Loss` (MAE), `nn.MSELoss` (MSE) | `torch.optim.SGD`, `torch.optim.Adam` |
| Klasifikasi biner | `nn.BCELoss`, `nn.BCEWithLogitsLoss` | SGD, Adam |
| Klasifikasi multiclass | `nn.CrossEntropyLoss` | SGD, Adam |

Regresi memprediksi angka. Memang pada contoh ini outputnya juga angka, tetapi angka itu berhubungan dengan sebuah kelas,
jadi ini klasifikasi. *Binary cross entropy* (BCE) dan *categorical cross entropy* (disebut juga cross entropy) adalah
loss untuk klasifikasi. Penjelasan matematisnya ada di artikel tentang *binary cross entropy / log loss*, yang bisa
dibaca sebagai bacaan tambahan. PyTorch sudah mengimplementasikan hitungannya.

Untuk optimizer, SGD dan Adam adalah dua yang paling umum dan berguna. Keduanya tidak selalu terbaik untuk setiap
masalah, tetapi cukup untuk membawa kita jauh. Paket `torch.optim` punya sekitar belasan pilihan lain.

### BCEWithLogitsLoss dan logit

Masalah kita klasifikasi biner, jadi kita pakai `nn.BCEWithLogitsLoss` (BCE adalah *binary cross entropy*).

**Logit**: dalam deep learning, istilah ini kurang lebih berarti keluaran mentah dari layer terakhir sebelum diberi fungsi
aktivasi (seperti sigmoid atau softmax). Konsepnya lebih jelas saat kita melihatnya di kode. Untuk sekarang, cukup
tahu bahwa output model kita saat ini adalah *logits*.

Ada dua pilihan loss biner:

- `nn.BCELoss`: meminta input sudah melewati fungsi aktivasi **sigmoid** sebelum masuk ke loss.
- `nn.BCEWithLogitsLoss`: **menggabungkan sigmoid dengan BCE dalam satu kelas**. Ini setara dengan `nn.Sequential`
  berisi `nn.Sigmoid()` lalu `nn.BCELoss()`.

Kita pakai `BCEWithLogitsLoss` karena menurut dokumentasi lebih **stabil secara numerik** daripada sigmoid biasa diikuti
BCE. Dengan menggabungkan operasi dalam satu layer, trik *log-sum-exp* dimanfaatkan untuk kestabilan numerik.

Fungsi aktivasi sigmoid dan softmax dibahas kemudian. Sebagai gambaran, pada tabel arsitektur sebelumnya: sigmoid untuk
output klasifikasi biner dan softmax untuk multiclass.

## Kode

```python
# Loss function
loss_fn = nn.BCEWithLogitsLoss()  # sudah ada sigmoid di dalamnya

# Optimizer
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)
```

`SGD` dengan `params=model_0.parameters()` berarti: optimizer, tolong perbarui parameter model terhadap loss, karena kita
ingin loss turun. Loss function dan optimizer bekerja berpasangan di training loop. Learning rate-nya 0.1.
Prinsipnya sama walau layernya 100 dan parameternya jutaan.

## Fungsi akurasi

Pada klasifikasi, akurasi adalah metrik evaluasi yang sangat membantu. Akurasi menjawab: dari 100 contoh, berapa persen yang
benar? Misalnya dari 100 lemparan koin, model menebak benar 99 kali, maka akurasinya 99%.

Setiap fungsi evaluasi (atau loss) membandingkan prediksi dengan label sebenarnya (*ground truth*):

```python
def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc
```

- `torch.eq(y_true, y_pred)` memeriksa elemen mana yang sama.
- `.sum().item()` menjumlahkan yang benar dan mengubahnya menjadi satu angka Python.
- Hasilnya dibagi jumlah sampel, lalu dikali 100.

Ketiganya (loss function, optimizer, dan akurasi) akan dipakai bersama di training loop.

## Ringkasan

- Klasifikasi biner: `nn.BCEWithLogitsLoss` (sigmoid sudah menyatu, lebih stabil secara numerik). Multiclass: `nn.CrossEntropyLoss`.
- Optimizer SGD dan Adam adalah dua yang paling umum.
- *Logit* adalah keluaran mentah model sebelum fungsi aktivasi.
- Akurasi dihitung sebagai persentase prediksi yang benar.
