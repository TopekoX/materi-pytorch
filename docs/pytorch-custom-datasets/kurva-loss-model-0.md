# Kurva Loss Model 0

## Learning objectives

- Memahami apa itu kurva loss.
- Menulis fungsi `plot_loss_curves` dari dictionary hasil.
- Mengetahui tren yang ideal pada kurva loss dan akurasi.

Kita sudah melatih CNN pertama pada data kustom, tetapi hasilnya belum sebaik yang kita mau. Sekarang kita plot hasilnya dengan **kurva loss**.

**Kurva loss** adalah cara melacak kemajuan model dari waktu ke waktu. Sumbu vertikal adalah nilai loss, sumbu horizontal adalah langkah (epoch atau batch). Yang kita inginkan:
**loss menurun** dari waktu ke waktu.

## Kunci dictionary hasil

```python
model_0_results.keys()
```

```text title="Output"
dict_keys(['train_loss', 'train_acc', 'test_loss', 'test_acc'])
```

Ada satu nilai untuk tiap epoch di setiap list. Jika epoch lebih banyak, list-nya lebih panjang.

## Fungsi plot

```python
def plot_loss_curves(results: Dict[str, List[float]]):
    """Memplot kurva training dari dictionary hasil."""
    # Ambil nilai loss
    loss = results["train_loss"]
    test_loss = results["test_loss"]

    # Ambil nilai akurasi
    accuracy = results["train_acc"]
    test_accuracy = results["test_acc"]

    # Hitung jumlah epoch
    epochs = range(len(results["train_loss"]))

    # Siapkan plot
    plt.figure(figsize=(15, 7))

    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label="train_loss")
    plt.plot(epochs, test_loss, label="test_loss")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.legend()

    # Plot akurasi
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label="train_accuracy")
    plt.plot(epochs, test_accuracy, label="test_accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.legend()

plot_loss_curves(model_0_results)
```

- Type hint `Dict[str, List[float]]` berarti parameter `results` adalah dictionary dengan kunci string dan nilai list bilangan desimal.
- Kita mengambil loss dan akurasi latih serta uji, menghitung jumlah epoch dari panjang list, lalu membuat dua subplot: satu untuk loss, satu untuk akurasi.
- Panduan umum menyebut sumbu horizontal sebagai *steps*. Kita memakai epoch. Keduanya hampir sama maknanya, bergantung pada skala yang ingin dilihat.
- Langkah ini termasuk evaluasi model, mirip apa yang dilakukan alat seperti TensorBoard (akan dibahas nanti).

## Membaca plot

Yang kita cari terutama adalah **tren**. Model belum dilatih lama, dan secara kuantitatif hasilnya belum sebaik yang kita inginkan: akurasi pada data latih dan uji ingin lebih tinggi. Tren ideal:

- **Loss** turun dari kiri atas ke kanan bawah (menurun dari waktu ke waktu).
- **Akurasi** naik dari waktu ke waktu.

Pada plot ini kedua tren bergerak ke arah yang benar. Jika dilatih lebih banyak epoch (silakan dicoba), loss mungkin makin rendah dan akurasi makin tinggi. Tetapi itu tidak pasti; kita
bisa menebak, namun baru tahu setelah mencobanya.

Ada banyak cara membaca kurva loss. Sebagai persiapan, baca panduan *Interpreting Loss Curves* (misalnya dari Google). Jangan khawatir bila belum sepenuhnya paham; kita bahas
beberapa bentuk kurva loss pada sub-bab berikutnya: kurva ideal, *underfitting*, dan *overfitting*.

## Ringkasan

- Kurva loss melacak kemajuan model: loss idealnya turun dan akurasi idealnya naik dari waktu ke waktu.
- `plot_loss_curves(results)` memplot loss dan akurasi latih dan uji dari dictionary hasil.
- Perhatikan tren, bukan hanya angka akhirnya.
