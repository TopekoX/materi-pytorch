# Melatih Model 1

## Learning objectives

- Membuat `model_1` dengan kelas `TinyVGG` yang sudah ada.
- Melatihnya pada data yang diaugmentasi dengan fungsi `train`.
- Membandingkan hasilnya dengan `model_0`.

Arsitektur modelnya sama, tetapi data latihnya diaugmentasi. Kita ingin tahu bagaimana kinerjanya dibanding model tanpa augmentasi (baseline). Begitulah biasanya eksperimen berjalan: mulai
dari yang sesederhana mungkin, dan tambahkan kompleksitas bila perlu.

## Membuat model

Karena TinyVGG sudah dibangun sekali dari nol dan terbukti berfungsi, kita cukup memanggil kelasnya lagi dengan parameter yang sesuai.

```python
torch.manual_seed(42)
model_1 = TinyVGG(input_shape=3,
                  hidden_units=10,
                  output_shape=len(train_data_augmented.classes)).to(device)
model_1
```

## Loss, optimizer, dan training

```python
# Atur seed acak
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# Jumlah epoch (sama seperti sebelumnya)
NUM_EPOCHS = 5

# Loss function dan optimizer
loss_fn = nn.CrossEntropyLoss()   # di PyTorch kadang disebut juga "criterion"
optimizer = torch.optim.Adam(params=model_1.parameters(),
                             lr=0.001)

# Mulai timer
from timeit import default_timer as timer
start_time = timer()

# Latih model_1
model_1_results = train(model=model_1,
                        train_dataloader=train_dataloader_augmented,   # data latih yang diaugmentasi
                        test_dataloader=test_dataloader_simple,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        epochs=NUM_EPOCHS)

# Akhiri timer
end_time = timer()
print(f"Total training time for model_1: {end_time - start_time:.3f} seconds")
```

- Kita mempertahankan sebagian besar parameter sama (lima epoch, optimizer Adam dengan learning rate 0,001 yang merupakan nilai bawaan Adam di PyTorch). SGD dan Adam adalah dua optimizer
  paling populer.
- `train_dataloader_augmented` untuk data latih, `test_dataloader_simple` untuk data uji.
- Perhatikan betapa cepatnya kita membangun pipeline training berkat fungsi-fungsi yang sudah dibuat.

## Hasil

Tidak ada error, dan training selesai dalam sekitar tujuh detik pada percobaan ini. Waktunya tergantung GPU yang kamu pakai (percobaan ini memakai GPU Colab Pro).

Hasilnya: model dengan data augmentation **tidak sebaik** model tanpa augmentasi. Waktu training keduanya kira-kira sama, tetapi `model_0` memberi akurasi latih dan uji yang lebih baik.
Mungkin augmentasi tidak membantu pada kasus ini. Kita sudah menduganya, karena loss pada `model_0` masih menurun (belum overfitting), sedangkan augmentasi umumnya membantu mengatasi
overfitting. Jadi mungkin itu langkah yang kurang tepat untuk memperbaiki model, tetapi kita tetap lanjut mengevaluasi.

Berikutnya, kita plot kurva loss `model_1` dengan fungsi `plot_loss_curves` yang sudah ada.

## Ringkasan

- `model_1` = TinyVGG yang sama dengan `model_0`, tetapi dilatih pada data yang diaugmentasi.
- Parameter lain dipertahankan sama agar perbandingannya adil.
- Pada percobaan ini augmentasi tidak memperbaiki hasil, karena `model_0` lebih condong underfitting daripada overfitting.
