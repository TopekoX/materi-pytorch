# Kode torch.compile

## Learning objectives

- Membandingkan kode sebelum dan sesudah PyTorch 2.0.
- Mengetahui keterbatasan awal `torch.compile()`.

## Sebelum PyTorch 2.0

```python
import torch
import torchvision

model = torchvision.models.resnet50() # bisa model apa saja

### Kode training ###

### Kode testing ###
```

## Dengan PyTorch 2.0

```python
import torch
import torchvision

model = torchvision.models.resnet50() # bisa model apa saja
compiled_model = torch.compile(model) # <- di sini perbedaannya

### Kode training ###  <- lebih cepat

### Kode testing ###   <- lebih cepat
```

Hanya **satu baris** yang bertambah. `torch.compile()` menerima model, melakukan persiapan optimasi di balik layar, lalu mengembalikan compiled model.
Setelah itu, kode *training* dan *testing* ditulis seperti biasa, hanya saja yang dipakai adalah `compiled_model`.

Salah satu tujuan PyTorch 2.0 adalah `torch.compile()` bisa dipakai untuk **model apa saja**.

## Keterbatasan

Saat PyTorch 2.0 baru dirilis, ada beberapa hal yang belum sempurna, terutama saat **mengekspor model**. Misalnya, model yang di-compile dengan pengaturan bawaan
belum tentu bisa diekspor ke perangkat mobile.

!!! warning "Perhatikan saat deployment"
    Sebagian fitur PyTorch 2.0 bisa menghambat deployment model. Keterbatasan ini terus diperbaiki, jadi periksa dokumentasi versi yang kamu pakai.

## Ringkasan

- Cukup tambahkan `compiled_model = torch.compile(model)`.
- Berhati-hati saat mengekspor compiled model.
