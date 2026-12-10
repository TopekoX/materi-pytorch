# PyTorch Computer Vision

Bab ini membahas computer vision dengan PyTorch: dari mengenal pustaka `torchvision` dan dataset FashionMNIST, membangun model baseline,
mencoba model dengan non-linearitas, sampai membangun convolutional neural network (CNN), mengevaluasinya, dan menyimpannya.

## Isi bab

### Pengenalan

1. [Apa itu Computer Vision](computer-vision.md)
2. [Input dan Output](input-output.md)
3. [Apa itu CNN](cnn.md)
4. [Pustaka Computer Vision](pustaka-cv.md)

### Data

5. [Dataset FashionMNIST](dataset-fashion-mnist.md)
6. [Visualisasi Gambar](visualisasi-gambar.md)
7. [Mini-Batch](mini-batch.md)
8. [DataLoader](dataloader.md)

### Model baseline

9. [Model Baseline dan Flatten](layer-flatten.md)
10. [Model V0](model-v0.md)
11. [Loss, Optimizer, dan Metrik](loss-optimizer-metrik.md)
12. [Mengukur Waktu](waktu-eksperimen.md)
13. [Training Loop per Batch](training-loop-batch.md)
14. [Hasil Baseline](hasil-baseline.md)
15. [Fungsi Evaluasi](fungsi-evaluasi.md)

### Model dengan non-linearitas di GPU

16. [Device Agnostic](device-agnostic.md)
17. [Model V1](model-v1.md)
18. [Loss dan Optimizer V1](loss-optimizer-v1.md)
19. [Fungsi Train Step](train-step.md)
20. [Fungsi Test Step](test-step.md)
21. [Melatih Model V1](melatih-model-v1.md)
22. [Evaluasi dengan Device](eval-device.md)

### Convolutional neural network

23. [Model CNN](cnn-explainer.md)
24. [Model V2 (TinyVGG)](model-v2.md)
25. [Memahami nn.Conv2d](conv2d.md)
26. [Memahami nn.MaxPool2d](maxpool2d.md)
27. [Forward Pass dengan Data Dummy](forward-dummy.md)
28. [Loss dan Optimizer V2](loss-optimizer-v2.md)
29. [Melatih CNN](melatih-cnn.md)

### Evaluasi

30. [Membandingkan Model](bandingkan-model.md)
31. [Prediksi Acak](prediksi-acak.md)
32. [Plot Prediksi](plot-prediksi.md)
33. [Prediksi pada Seluruh Data Uji](prediksi-seluruh-data-uji.md)
34. [Confusion Matrix](confusion-matrix.md)
35. [Simpan dan Muat Model](simpan-muat-model.md)

### Penutup

36. [Rangkuman dan Latihan](latihan.md)

!!! tip "Cara membaca"
    Ikuti urutannya dan ketik kodenya sendiri di Google Colab. Angka akurasi dan waktu training bergantung pada perangkat keras dan
    keacakan, jadi hasilmu boleh berbeda selama masih di kisaran yang sama.
