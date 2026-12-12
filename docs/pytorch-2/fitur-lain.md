# Fitur Lain

## Learning objectives

- Mengetahui peningkatan PyTorch 2.0 selain `torch.compile()`.

## Selain torch.compile

`torch.compile()` adalah peningkatan utama, tetapi bukan satu-satunya.

| Fitur | Penjelasan |
| --- | --- |
| **Accelerated Transformers** | Sudah stabil. Model bergaya transformer, atau yang memakai *scaled dot product attention*, menjadi lebih cepat. |
| **Universal device setup** | *Device* bisa diatur lewat *context manager* atau secara global. Dibahas di [Default Device](default-device.md). |
| **MPS** (*Metal Performance Shaders*) | Cakupan operasi PyTorch untuk komputer Mac bertambah. |
| **Library domain** | Banyak pembaruan di torchvision, torchtext, TorchRec, torchaudio, dan lainnya. |

Daftar lengkapnya ada di catatan rilis PyTorch 2.0.

## Ringkasan

- PyTorch 2.0 juga membawa transformer yang lebih cepat, pengaturan device yang lebih mudah, dan dukungan Mac yang lebih baik.
