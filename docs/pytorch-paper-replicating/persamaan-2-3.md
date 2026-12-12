# Membedah Persamaan 2 dan 3

## Learning objectives

- Memahami MSA block, MLP block, dan residual connection.
- Membaca persamaan 2 dan 3.

## Rumusnya

$$
\begin{aligned}
\mathbf{z}'_\ell &= \text{MSA}(\text{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1} && (2)\\
\mathbf{z}_\ell &= \text{MLP}(\text{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell && (3)
\end{aligned}
$$

Rumus dibaca **dari dalam kurung ke luar**. Untuk persamaan 2:

1. Ambil keluaran layer sebelumnya, \(\mathbf{z}_{\ell-1}\).
2. Normalisasi dengan **LN** (LayerNorm).
3. Proses dengan **MSA** (multi-head self-attention).
4. Tambahkan lagi \(\mathbf{z}_{\ell-1}\) yang asli. Inilah residual connection.

Persamaan 3 polanya sama persis, hanya MSA diganti **MLP**, dan inputnya adalah hasil persamaan 2 (\(\mathbf{z}'_\ell\)).

Sesuai paper: LayerNorm dipasang **sebelum** setiap block, dan residual connection **sesudahnya**.

## Kenapa ada residual connection?

Bayangkan data melewati puluhan layer. Di tiap layer nilainya diubah, dan informasi awal bisa makin kabur, nilainya pun bisa menjadi sangat kecil sehingga sulit dilatih.
Dengan menambahkan input ke output, informasi asli tetap terbawa. Layer cukup mempelajari **perubahan** yang perlu ditambahkan, dan itu lebih mudah dioptimasi.

## Pseudocode

```python
# pseudocode
# Persamaan 2
x_output_msa_block = MSA_layer(LN_layer(x_input)) + x_input

# Persamaan 3
x_output_mlp_block = MLP_layer(LN_layer(x_output_msa_block)) + x_output_msa_block
```

Definisi rinci MSA ada di Appendix A paper, yang merujuk pada *Attention is All You Need*.

## Ringkasan

- Pola keduanya: LN, layer utama, lalu ditambah input.
- Output persamaan 2 menjadi input persamaan 3.
