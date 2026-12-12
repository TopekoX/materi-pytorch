# ViT Pre-trained

## Learning objectives

- Memahami kenapa memakai model pre-trained.
- Menyiapkan ViT-B/16 pre-trained sebagai feature extractor.

## Apa itu model pre-trained?

Model **pre-trained** sudah dilatih pada dataset besar, sehingga bobotnya sudah mengenali banyak pola gambar. Di deep learning, kalau ada model pre-trained untuk masalah yang mirip,
itu biasanya titik awal yang baik.

Alasan kita memakainya: data terbatas, sumber daya training terbatas, dan sering hasilnya lebih baik dalam waktu lebih singkat.

## Seberapa mahal melatih sendiri?

Paper menyebut ViT-L/16 bisa di-pre-train pada ImageNet-21k dengan satu Cloud TPU v3 (8 core) dalam sekitar **30 hari**. TPU adalah perangkat keras khusus buatan Google untuk machine learning.
Dengan tarif sekitar 8 dolar per jam (saat materi ini disusun):

```python
cost = 30 * 24 * 8   # hari x jam x dolar per jam
print(cost)
```

```text title="Output"
5760
```

Sekitar **5.760 dolar**, terlalu mahal untuk kebanyakan pemula. Model besar lain bahkan dilatih berbulan-bulan.

## Menyiapkan model

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Ambil weights terbaik yang tersedia (torchvision 0.13+)
pretrained_vit_weights = torchvision.models.ViT_B_16_Weights.DEFAULT

# 2. Buat ViT-B/16 dengan weights itu
pretrained_vit = torchvision.models.vit_b_16(weights=pretrained_vit_weights).to(device)

# 3. Bekukan semua parameter
for parameter in pretrained_vit.parameters():
    parameter.requires_grad = False

# 4. Ganti head untuk 3 kelas
set_seeds()
pretrained_vit.heads = nn.Linear(in_features=768, out_features=len(class_names)).to(device)
```

Penjelasan:

- `DEFAULT` berarti weights terbaik yang tersedia; dilatih pada ImageNet.
- **Membekukan** (`requires_grad = False`) membuat bobot tidak berubah saat training.
- Head asli mengeluarkan 1000 kelas. Kita ganti dengan layer linear 768 → 3. Layer baru otomatis bisa dilatih.

## Periksa ringkasannya

```python
summary(model=pretrained_vit,
        input_size=(32, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

| | Jumlah parameter |
|---|---|
| Total | 85.800.963 |
| Bisa dilatih | 2.307 (768 x 3 bobot + 3 bias) |

Totalnya **sama persis** dengan ViT buatan kita. Artinya replikasi kita setara dengan arsitektur milik tim PyTorch.

Cara kerjanya: tubuh model yang beku **mengekstrak ciri** dari gambar, lalu head kecil belajar memetakan ciri itu ke pizza, steak, atau sushi.

## Ringkasan

- Bekukan semua layer, ganti `heads` dengan `nn.Linear(768, 3)`.
- Hanya 2.307 parameter yang dilatih.
