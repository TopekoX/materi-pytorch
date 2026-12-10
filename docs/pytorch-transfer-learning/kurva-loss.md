# Kurva Loss Transfer Learning

## Learning objectives

- Memakai `plot_loss_curves` dari `helper_functions.py`.
- Mengunduh skrip bantu secara terprogram.
- Membaca kurva loss model transfer learning.

Kita evaluasi model dengan kurva loss. Fungsi `plot_loss_curves` sudah kita tulis sebelumnya. Alih-alih menyalinnya lagi, kita unduh berkas `helper_functions.py` dari repositori materi.

## Mengunduh skrip bantu

```python
# Coba impor plot_loss_curves; jika gagal, unduh helper_functions.py
try:
    from helper_functions import plot_loss_curves
except:
    print("[INFO] Couldn't find helper_functions.py, downloading...")
    with open("helper_functions.py", "wb") as f:
        import requests
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
        f.write(request.content)
    from helper_functions import plot_loss_curves

# Plot kurva loss
plot_loss_curves(results)
```

Kodenya mencoba mengimpor dari `helper_functions`, dan jika berkas belum ada, mengunduhnya (tautan *raw*) lalu menulisnya ke berkas. Setelah itu semua fungsi di dalamnya bisa diimpor.

## Membaca kurvanya

Kurva loss tampak bagus: loss latih dan loss uji **turun** dan akurasi latih dan uji **naik**. Jika dilatih lebih lama, hasil mungkin masih membaik (arah kurva benar). Silakan coba
melatih lebih banyak epoch dan lihat seberapa rendah loss dan seberapa tinggi akurasinya.

Kita bandingkan dengan bentuk kurva ideal yang sudah dibahas:

- Kurva "pas" (Goldilocks): loss latih dan uji turun dengan laju serupa.
- Overfitting: loss latih lebih rendah daripada loss uji.
- Underfitting: keduanya masih bisa lebih rendah.

Kurva model ini tampak mendekati ideal: loss latih dan uji tidak jauh berbeda dan keduanya turun cepat. Salah satu cara mengatasi overfitting adalah transfer learning, dan di sini kita
melihatnya dalam praktik: bobot pre-trained dipakai untuk masalah kita sendiri. Transfer learning adalah salah satu teknik paling kuat, bukan hanya untuk mencegah overfitting tetapi juga underfitting.

Berikutnya kita evaluasi secara kualitatif: membuat prediksi pada gambar dari data uji.

## Ringkasan

- Unduh `helper_functions.py` lewat kode lalu impor `plot_loss_curves`.
- Kurva model transfer learning mendekati bentuk ideal: loss turun dan akurasi naik.
- Melatih lebih lama kemungkinan masih meningkatkan hasil.
