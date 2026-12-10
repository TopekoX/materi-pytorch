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
hasil percobaan dengan percobaan sebelumnya adalah cara kerja ilmuwan. Buat tiga list kosong:

```python
epoch_count = []
loss_values = []
test_loss_values = []
```

Di dalam loop, setiap kali mencetak status, tambahkan nilainya:

```python
    if epoch % 10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")
```

Buat instance model baru (agar mulai dari parameter acak), lalu jalankan 200 epoch.

## Plot kurva loss

```python
import numpy as np

plt.plot(epoch_count, np.array(torch.tensor(loss_values).numpy()), label="Train loss")
plt.plot(epoch_count, test_loss_values, label="Test loss")
plt.title("Training and test loss curves")
plt.ylabel("Loss")
plt.xlabel("Epochs")
plt.legend();
```

Mengapa `np.array(torch.tensor(...).numpy())`? Nilai di `loss_values` berupa tensor PyTorch, sedangkan `matplotlib`
bekerja dengan NumPy. Tensor di GPU juga harus dipindah ke CPU dulu (`.cpu()`) sebelum dijadikan NumPy.
Di sini kita masih di CPU, jadi `.cpu()` belum diperlukan, tetapi nanti akan dibutuhkan.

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
