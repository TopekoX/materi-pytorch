# Class Token

## Learning objectives

- Membuat class token yang bisa dipelajari.
- Menaruhnya di depan urutan patch.

## Apa gunanya?

Paper memakai pendekatan standar: menambahkan satu **classification token** yang bisa dipelajari ke urutan patch, meniru BERT. Token ini bukan berasal dari gambar. Ia seperti "wadah kosong"
yang selama melewati encoder mengumpulkan informasi dari semua patch, lalu dipakai untuk menentukan kelas (persamaan 4).

Token ini di-**prepend** (ditaruh di depan), bukan **append** (ditaruh di belakang).

## Membuat parameter

Cara membuat angka yang bisa dipelajari sudah kita kenal sejak bab PyTorch Workflow: `nn.Parameter`, yang gradiennya dilacak sehingga diperbarui saat training.

```python
batch_size = patch_embedded_image.shape[0]
embedding_dimension = patch_embedded_image.shape[-1]

# torch.ones hanya agar mudah dilihat; model sebenarnya memakai torch.randn
class_token = nn.Parameter(torch.ones(batch_size, 1, embedding_dimension),
                           requires_grad=True)
print(class_token.shape)
```

```text title="Output"
torch.Size([1, 1, 768])
```

Arti bentuk `[batch_size, 1, embedding_dimension]`:

- satu token **per gambar** di batch;
- hanya **1** token;
- panjangnya **768**, harus sama dengan patch embedding agar bisa digabung.

`batch_size` dan `embedding_dimension` diambil dari tensor, bukan ditulis mati, supaya kode tetap jalan untuk ukuran lain.
`requires_grad=True` sebenarnya sudah bawaan `nn.Parameter`; ditulis agar maksudnya jelas.

## Menggabungkan

```python
patch_embedded_image_with_class_embedding = torch.cat((class_token, patch_embedded_image),
                                                      dim=1)
print(patch_embedded_image_with_class_embedding.shape)
```

```text title="Output"
torch.Size([1, 197, 768])
```

- `torch.cat` (*concatenate*) menyambung tensor.
- Urutan dalam kurung menentukan posisi: `class_token` disebut pertama, jadi ia di depan.
- `dim=1` adalah dimensi jumlah patch. Dimensi lain harus sama ukurannya.

Panjang urutan bertambah dari \(N = 196\) menjadi \(N + 1 = 197\). Kalau token dicetak, baris pertama urutan berisi angka 1 semua, mudah dikenali.

## Ringkasan

- Class token berukuran `[batch, 1, D]`, dipasang di depan urutan.
- Urutan bertambah dari 196 menjadi 197.
