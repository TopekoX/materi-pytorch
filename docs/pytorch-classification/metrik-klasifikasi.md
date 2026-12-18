# Metrik Klasifikasi

## Learning objectives

- Mengenal metrik evaluasi klasifikasi selain akurasi.
- Mengetahui kapan akurasi kurang cocok dipakai.
- Membaca confusion matrix dan classification report dari model multiclass kita.
- Memakai `torchmetrics` dan memahami syarat device-nya.

Mengevaluasi model sama pentingnya dengan melatihnya. Sejauh ini kita memakai **akurasi**, yaitu dari 100 sampel
berapa yang ditebak benar. Akurasi uji model multiclass kita hampir 100%, hanya beberapa titik sulit yang meleset.
Berikut metrik lain yang umum dipakai.

## Ikhtisar metrik

| Metrik | Keterangan | Kode |
| --- | --- | --- |
| **Akurasi** | Metrik bawaan untuk masalah klasifikasi. Kurang cocok untuk kelas yang tidak seimbang | `torchmetrics.Accuracy()` atau `sklearn.metrics.accuracy_score()` |
| **Precision** | Makin tinggi, makin sedikit *false positive* | `torchmetrics.Precision()` atau `sklearn.metrics.precision_score()` |
| **Recall** | Makin tinggi, makin sedikit *false negative* | `torchmetrics.Recall()` atau `sklearn.metrics.recall_score()` |
| **F1-score** | Menggabungkan precision dan recall, jalan tengah antara keduanya | `torchmetrics.F1Score()` atau `sklearn.metrics.f1_score()` |
| **Confusion matrix** | Tabel prediksi benar dan salah per kelas | `torchmetrics.ConfusionMatrix` atau `sklearn.metrics.confusion_matrix()` |
| **Classification report** | Mengumpulkan beberapa metrik sekaligus | `sklearn.metrics.classification_report()` |

Istilah di rumusnya:

- **TP** (*true positive*): prediksi positif yang benar.
- **TN** (*true negative*): prediksi negatif yang benar.
- **FP** (*false positive*): prediksi positif yang salah.
- **FN** (*false negative*): prediksi negatif yang salah.

Rumusnya: `akurasi = (TP + TN) / (TP + TN + FP + FN)`, `precision = TP / (TP + FP)`, dan
`recall = TP / (TP + FN)`.

## Kapan memakai yang mana

- **Akurasi** cocok untuk kelas yang **seimbang**. Contoh yang kurang cocok: 1000 sampel kelas 1 tetapi hanya 10 sampel
  kelas 0 (tidak seimbang). Untuk kasus begini, pertimbangkan precision dan recall.
- Jika *false positive* tidak diinginkan, naikkan **precision**. Jika *false negative* tidak diinginkan, naikkan **recall**.
- Ada **precision-recall trade-off**: umumnya menaikkan precision menurunkan recall, dan sebaliknya. Kamu akan merasakannya
  lewat eksperimen mengevaluasi model.
- **F1-score** menggabungkan keduanya jika kamu ingin sesuatu di antaranya.

Untuk bacaan tambahan tentang kapan memakai precision dan recall, cari artikel *Beyond Accuracy: Precision and Recall*.

## Confusion matrix

Akurasi hanya memberi satu angka. Ia tidak memberi tahu **di mana** model salah. **Confusion matrix** adalah tabel yang
menjawabnya: untuk setiap kelas sebenarnya, model menebak kelas apa saja.

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Pindahkan ke CPU karena Scikit-Learn tidak bekerja dengan tensor di GPU
cm = confusion_matrix(y_blob_test.cpu(), y_preds.cpu())
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2, 3])
disp.plot(cmap="Blues")
plt.title("Confusion matrix model_4 (data uji)")
plt.show()
```

```text title="Output"
[[49  0  0  0]
 [ 0 41  0  0]
 [ 0  0 53  0]
 [ 1  0  0 56]]
```

![Confusion matrix model_4 pada data uji: hampir seluruh angka berada di diagonal, hanya satu sampel kelas 3 yang ditebak sebagai kelas 0](../assets/images/output-metrik-klasifikasi-1.png)

Cara membacanya:

- **Baris** adalah kelas yang **sebenarnya** (*True label*), **kolom** adalah kelas yang **ditebak** model (*Predicted label*).
- **Diagonal** (kiri atas ke kanan bawah) adalah tebakan yang **benar**. Di sini 49 + 41 + 53 + 56 = 199 dari 200
  sampel uji, sesuai akurasi 99,5%.
- **Di luar diagonal** adalah kesalahan. Hanya ada satu: satu sampel yang sebenarnya kelas 3 ditebak sebagai kelas 0
  (baris 3, kolom 0).

Pada model yang lebih lemah, kamu akan melihat pola kesalahannya, misalnya kelas tertentu yang sering tertukar dengan
kelas lain. Karena modelnya sudah sangat baik, matriks ini hampir diagonal sempurna.

`.cpu()` diperlukan karena `y_blob_test` dan `y_preds` ada di GPU, sedangkan Scikit-Learn bekerja dengan data di CPU.

## Classification report

`classification_report` mengumpulkan precision, recall, dan F1-score **per kelas** sekaligus:

```python
from sklearn.metrics import classification_report

print(classification_report(y_blob_test.cpu(), y_preds.cpu()))
```

```text title="Output"
              precision    recall  f1-score   support

           0       0.98      1.00      0.99        49
           1       1.00      1.00      1.00        41
           2       1.00      1.00      1.00        53
           3       1.00      0.98      0.99        57

    accuracy                           0.99       200
   macro avg       0.99      1.00      1.00       200
weighted avg       1.00      0.99      1.00       200
```

`support` adalah jumlah sampel sebenarnya pada tiap kelas. Hubungkan dengan confusion matrix tadi, yaitu satu sampel kelas 3
yang ditebak sebagai kelas 0:

- **Kelas 0, precision 0,98.** Dari 50 tebakan "kelas 0", satu salah (*false positive*), sehingga 49 / 50 = 0,98.
- **Kelas 3, recall 0,98.** Dari 57 sampel kelas 3 yang sebenarnya, satu terlewat (*false negative*), sehingga 56 / 57 ≈ 0,98.
- Kelas lain sempurna (1,00) karena tidak ada kesalahan.

Inilah arti precision dan recall dalam praktik: satu kesalahan yang sama muncul sebagai *false positive* untuk kelas yang
ditebak (kelas 0) dan *false negative* untuk kelas yang sebenarnya (kelas 3).

## Memakai `torchmetrics`

Scikit-Learn punya banyak implementasi metrik klasifikasi. `torchmetrics` adalah pustaka bergaya PyTorch. Kita sudah
menulis fungsi akurasi sendiri, tetapi `torchmetrics` menyediakan metrik siap pakai yang bekerja dengan tensor. Jika belum
terpasang di notebook, pasang dulu:

```python
!pip install torchmetrics
```

Lalu:

```python
from torchmetrics import Accuracy

# Siapkan metrik (versi terbaru meminta task dan jumlah kelas)
torchmetric_accuracy = Accuracy(task="multiclass", num_classes=4).to(device)

# Hitung akurasi model multiclass kita
torchmetric_accuracy(y_preds, y_blob_test)
```

Hasilnya sekitar 99,5% pada percobaan di sini, sejalan dengan fungsi akurasi buatan kita. Nilai di lingkunganmu bisa berbeda
sedikit.

!!! warning "Metrik harus satu device dengan data"
    Karena `torchmetrics` bergaya PyTorch, objek metriknya juga punya device. Awalnya ia berada di CPU. Jika data di GPU,
    muncul error `Expected all tensors to be on the same device`. Pindahkan dengan `.to(device)`, seperti pada kode di atas.

Jelajahi modul `torchmetrics` untuk melihat ragam metrik klasifikasinya. Jika ingin membuat metrik sendiri, kamu bisa
membuat subclass dari class `Metric`.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Hyperparameter pembuatan data
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Buat data multiclass
X_blob, y_blob = make_blobs(n_samples=1000,
                            n_features=NUM_FEATURES,
                            centers=NUM_CLASSES,
                            cluster_std=1.5,  # sebaran gugus
                            random_state=RANDOM_SEED)

# 2. Ubah menjadi tensor
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

# 3. Bagi menjadi data latih dan uji
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=RANDOM_SEED)

# 4. Visualisasi
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu);
plt.show()

device = "cuda" if torch.cuda.is_available() else "cpu"
device

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        """Menginisialisasi model klasifikasi multiclass.

        Args:
            input_features (int): Jumlah fitur input model.
            output_features (int): Jumlah fitur output (jumlah kelas).
            hidden_units (int): Jumlah hidden unit antar layer, bawaan 8.
        """
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            # nn.ReLU(),  # bisa disisipkan di antara layer (apakah data ini perlu?)
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            # nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)

model_4 = BlobModel(input_features=2,
                    output_features=4,
                    hidden_units=8).to(device)
model_4

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer untuk klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_4.parameters(),
                            lr=0.1)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

for epoch in range(epochs):
    ### Training
    model_4.train()

    # 1. Forward pass
    y_logits = model_4(X_blob_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)

    # 2. Loss dan akurasi
    loss = loss_fn(y_logits, y_blob_train)   # CrossEntropyLoss meminta logit
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_4.eval()
    with torch.inference_mode():
        test_logits = model_4(X_blob_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Acc: {acc:.2f}% | Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")

model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test)

# Logit -> probabilitas prediksi
y_pred_probs = torch.softmax(y_logits, dim=1)

# Probabilitas -> label prediksi
y_preds = torch.argmax(y_pred_probs, dim=1)

y_preds[:10], y_blob_test[:10]

# Pasang dulu jika belum ada: pip install torchmetrics

from torchmetrics import Accuracy

# Siapkan metrik (versi terbaru meminta task dan jumlah kelas)
torchmetric_accuracy = Accuracy(task="multiclass", num_classes=4).to(device)

# Hitung akurasi model multiclass kita
torchmetric_accuracy(y_preds, y_blob_test)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# Confusion matrix
cm = confusion_matrix(y_blob_test.cpu(), y_preds.cpu())
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2, 3])
disp.plot(cmap="Blues")
plt.title("Confusion matrix model_4 (data uji)")
plt.show()

# Classification report
print(classification_report(y_blob_test.cpu(), y_preds.cpu()))
```

## Ringkasan

- Akurasi baik untuk kelas seimbang. Untuk kelas tidak seimbang, lihat precision, recall, dan F1-score.
- Precision menekan *false positive*, recall menekan *false negative*, dan keduanya saling tarik-menarik.
- Confusion matrix menunjukkan kelas mana yang tertukar; diagonalnya adalah tebakan benar. `classification_report` memberi precision, recall, dan F1 per kelas.
- `torchmetrics` dan Scikit-Learn menyediakan banyak metrik klasifikasi siap pakai.
- Objek metrik `torchmetrics` harus berada di device yang sama dengan datanya.
