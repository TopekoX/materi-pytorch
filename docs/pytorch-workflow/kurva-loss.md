# Kurva Loss

## Learning objectives

- Melatih model lebih lama untuk memperbaiki hasil.
- Mencatat nilai loss di setiap epoch.
- Memplot kurva loss dan membacanya.

Kita sudah punya training dan testing loop. Pertanyaan berikutnya: bagaimana membuat titik merah benar-benar
menimpa titik hijau? Salah satu cara sederhana adalah **melatih lebih lama**.

## Melatih lebih lama

Jika sel training dijalankan lagi, model mulai dari parameter yang sudah dipelajari sebelumnya, bukan dari acak. Jadi
100 epoch lagi menyempurnakan hasil sebelumnya. Loss data latih dan data uji turun jauh lebih rendah, dan
`weights` serta `bias` makin dekat ke 0.7 dan 0.3. Ini contoh memperbaiki model lewat eksperimen.

Langkah melatih dan mengevaluasi model ini adalah langkah fundamental deep learning dengan PyTorch. Pola yang sama
akan dipakai untuk model-model berikutnya.

## Mencatat nilai loss

Agar kemajuan model bisa dipantau, dan dibandingkan dengan eksperimen lain nanti, kita catat nilainya. Membandingkan
hasil percobaan dengan percobaan sebelumnya adalah cara kerja ilmuwan. Untuk itu dipakai tiga list kosong.

Kode training dan testing loop **tidak berubah**. Yang ditambahkan hanya baris pencatatan:

```python
# Tambahan sebelum loop
epoch_count = []
loss_values = []
test_loss_values = []

epochs = 200  # sebelumnya 100

for epoch in range(epochs):
    # ... training dan testing seperti sebelumnya ...

    if epoch % 10 == 0:
        epoch_count.append(epoch)            # tambahan
        loss_values.append(loss)             # tambahan
        test_loss_values.append(test_loss)   # tambahan
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")
        # Cetak isi model
        print(model_0.state_dict())                  # tambahan
```

### Kode lengkap

Di dalam loop, setiap kali mencetak status, nilainya ditambahkan ke ketiga list tersebut. Berikut kode lengkapnya,
yaitu training dan testing loop dari sub-bab [Testing Loop](testing-loop.md) ditambah pencatatan. Model, loss function,
dan optimizer dibuat baru agar mulai dari parameter acak, lalu dijalankan 200 epoch:

```python
torch.manual_seed(42)
model_0 = LinearRegressionModel()
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)

# List untuk mencatat nilai
epoch_count = []
loss_values = []
test_loss_values = []

epochs = 200

for epoch in range(epochs):
    ### Training
    model_0.train()
    y_pred = model_0(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        test_pred = model_0(X_test)
        test_loss = loss_fn(test_pred, y_test)

    # Cetak dan catat setiap 10 epoch
    if epoch % 10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")
        # Cetak isi model
        print(model_0.state_dict())
```

Tiga baris `append` berada **di dalam** `if`, sehingga yang dicatat hanya epoch 0, 10, 20, dan seterusnya sampai 190.

Hasil berikut memakai seed 42, dengan optimizer yang dibuat ulang untuk model baru. Setelah setiap baris loss, tercetak
isi model saat itu, sehingga terlihat `weights` dan `bias` bergerak ke arah 0.7 dan 0.3:

```text title="Output"
Epoch: 0 | Loss: 0.31288138031959534 | Test loss: 0.48106518387794495
OrderedDict([('weights', tensor([0.3406])), ('bias', tensor([0.1388]))])
Epoch: 10 | Loss: 0.1976713240146637 | Test loss: 0.3463551998138428
OrderedDict([('weights', tensor([0.3796])), ('bias', tensor([0.2388]))])
Epoch: 20 | Loss: 0.08908725529909134 | Test loss: 0.21729660034179688
OrderedDict([('weights', tensor([0.4184])), ('bias', tensor([0.3333]))])
Epoch: 30 | Loss: 0.053148526698350906 | Test loss: 0.14464017748832703
OrderedDict([('weights', tensor([0.4512])), ('bias', tensor([0.3768]))])
Epoch: 40 | Loss: 0.04543796554207802 | Test loss: 0.11360953003168106
OrderedDict([('weights', tensor([0.4748])), ('bias', tensor([0.3868]))])
Epoch: 50 | Loss: 0.04167863354086876 | Test loss: 0.09919948130846024
OrderedDict([('weights', tensor([0.4938])), ('bias', tensor([0.3843]))])
Epoch: 60 | Loss: 0.03818932920694351 | Test loss: 0.08886633068323135
OrderedDict([('weights', tensor([0.5116])), ('bias', tensor([0.3788]))])
Epoch: 70 | Loss: 0.03476089984178543 | Test loss: 0.0805937647819519
OrderedDict([('weights', tensor([0.5288])), ('bias', tensor([0.3718]))])
Epoch: 80 | Loss: 0.03132382780313492 | Test loss: 0.07232122868299484
OrderedDict([('weights', tensor([0.5459])), ('bias', tensor([0.3648]))])
Epoch: 90 | Loss: 0.02788739837706089 | Test loss: 0.06473556160926819
OrderedDict([('weights', tensor([0.5629])), ('bias', tensor([0.3573]))])
Epoch: 100 | Loss: 0.024458957836031914 | Test loss: 0.05646304413676262
OrderedDict([('weights', tensor([0.5800])), ('bias', tensor([0.3503]))])
Epoch: 110 | Loss: 0.021020207554101944 | Test loss: 0.04819049686193466
OrderedDict([('weights', tensor([0.5972])), ('bias', tensor([0.3433]))])
Epoch: 120 | Loss: 0.01758546568453312 | Test loss: 0.04060482233762741
OrderedDict([('weights', tensor([0.6141])), ('bias', tensor([0.3358]))])
Epoch: 130 | Loss: 0.014155393466353416 | Test loss: 0.03233227878808975
OrderedDict([('weights', tensor([0.6313])), ('bias', tensor([0.3288]))])
Epoch: 140 | Loss: 0.010716589167714119 | Test loss: 0.024059748277068138
OrderedDict([('weights', tensor([0.6485])), ('bias', tensor([0.3218]))])
Epoch: 150 | Loss: 0.0072835334576666355 | Test loss: 0.016474086791276932
OrderedDict([('weights', tensor([0.6654])), ('bias', tensor([0.3143]))])
Epoch: 160 | Loss: 0.0038517764769494534 | Test loss: 0.008201557211577892
OrderedDict([('weights', tensor([0.6826])), ('bias', tensor([0.3073]))])
Epoch: 170 | Loss: 0.008932482451200485 | Test loss: 0.005023092031478882
OrderedDict([('weights', tensor([0.6951])), ('bias', tensor([0.2993]))])
Epoch: 180 | Loss: 0.008932482451200485 | Test loss: 0.005023092031478882
OrderedDict([('weights', tensor([0.6951])), ('bias', tensor([0.2993]))])
Epoch: 190 | Loss: 0.008932482451200485 | Test loss: 0.005023092031478882
OrderedDict([('weights', tensor([0.6951])), ('bias', tensor([0.2993]))])
```

## Plot kurva loss

```python
import numpy as np

plt.plot(epoch_count, np.array(torch.tensor(loss_values).numpy()), label="Train loss")
plt.plot(epoch_count, np.array(torch.tensor(test_loss_values).numpy()), label="Test loss")
plt.title("Training and test loss curves")
plt.ylabel("Loss")
plt.xlabel("Epochs")
plt.legend();
```

![Kurva loss data latih dan data uji](../assets/images/plot-kurva-loss.svg)

Mengapa `np.array(torch.tensor(...).numpy())`? Nilai di `loss_values` dan `test_loss_values` berupa tensor PyTorch,
sedangkan `matplotlib` bekerja dengan NumPy. Kedua list dikonversi dengan cara yang sama agar kodenya seragam
dan aman, baik untuk tensor yang melacak gradien (`loss`) maupun yang tidak (`test_loss`, yang dihitung di dalam
`inference_mode`).

Tensor di GPU juga harus dipindah ke CPU dulu (`.cpu()`) sebelum dijadikan NumPy, misalnya
`torch.tensor(loss_values).cpu().numpy()`. Di sini kita masih di CPU, jadi `.cpu()` belum diperlukan, tetapi nanti
akan dibutuhkan.

### Membaca kurvanya

**Kurva loss** (*loss curve*) menunjukkan loss terhadap epoch. Kurva yang ideal turun dari kiri ke kanan:

- Loss data latih mulai dari nilai tinggi dan turun mendekati nol.
- Loss data uji ikut turun, dan kedua kurva saling berdekatan.

Kurva yang menurun adalah salah satu pemandangan paling indah di machine learning. Jika jarak antara kurva latih dan
uji terlalu lebar, ada masalah. Jika keduanya berdekatan, model sedang **konvergen**. Jika dilatih lebih lama,
loss bisa mendekati nol. Silakan coba sendiri.

Mencatat nilai ke list seperti ini adalah cara sederhana untuk melacak eksperimen. Nanti kita akan mengotomatiskannya.

## Rangkuman loop

Testing loop yang sudah kita tulis:

1. Buat list kosong untuk menyimpan nilai-nilai berguna.
2. `model.eval()` untuk mematikan fungsi yang hanya dipakai saat training (dropout, batch normalization).
3. `torch.inference_mode()` untuk mematikan pelacakan gradien. Tidak wajib, tetapi baik untuk kecepatan.
4. Forward pass pada **data uji**, sama seperti training loop tetapi dengan data uji.
5. Hitung test loss, yaitu seberapa salah prediksi model pada data uji (lebih rendah lebih baik).
6. Cetak status dan simpan nilainya.

Lagu singkat untuk mengingat satu epoch: *train, forward pass, hitung loss, zero grad, loss backward, step.* Lalu
*eval, inference mode, forward pass, hitung loss, cetak status.* Setelah itu kembali ke epoch berikutnya.

Semua ini nanti dibungkus menjadi fungsi, tetapi memahami langkahnya penting karena dipakai untuk semua model.

## Ringkasan

- Melatih lebih lama (lebih banyak epoch) bisa memperbaiki model.
- Catat epoch, train loss, dan test loss di list untuk memantau kemajuan.
- Plot kurva loss dengan `matplotlib` setelah mengubah tensor menjadi NumPy.
- Kurva yang turun dan saling berdekatan menandakan model konvergen.
