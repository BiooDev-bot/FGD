# Materi Presentasi FGD: Deteksi Barang Terlarang pada Citra X-Ray Bagasi

Folder ini berisi semua bahan presentasi Forum Group Discussion (FGD) proyek deteksi barang terlarang dengan YOLO26,
dari **Data Understanding** sampai **Deployment**.

**Aplikasi online:** https://deteksi-xray-fgd.streamlit.app

## Isi folder

| File / folder | Isi | Dipakai untuk |
| --- | --- | --- |
| [`FGD_Deteksi_Barang_Terlarang_XRay.ipynb`](FGD_Deteksi_Barang_Terlarang_XRay.ipynb) | **Notebook utama**: Data Understanding → Data Preparation → Modeling → Evaluation, lengkap dengan kode, tabel, grafik, dan penjelasan | Materi utama presentasi |
| [`deployment/`](deployment/README.md) | Cara kerja dan cara deployment, plus aplikasi Streamlit yang siap di-deploy (`deployment/aplikasi_streamlit/`) | Bagian Deployment dan demo |
| [`gambar/`](gambar/) | Grafik dan gambar dari notebook (PNG/JPG resolusi tinggi) | Slide, laporan, poster |
| [`tabel_hasil/`](tabel_hasil/) | Tabel hasil setiap tahap dalam format CSV (bisa dibuka di Excel) | Laporan Bab 3–4, slide |
| [`materi_pendukung/`](materi_pendukung/) | Ringkasan satu halaman, naskah presentasi, antisipasi pertanyaan, dan glosarium | Persiapan pembicara |

## Urutan presentasi yang disarankan (±25 menit + tanya jawab)

| No | Bagian | Bahan | Waktu |
| --- | --- | --- | --- |
| 1 | Pengantar: masalah, RQ, alur kerja | Notebook bagian 0 | 3 menit |
| 2 | Data Understanding | Notebook bagian 1 | 5 menit |
| 3 | Data Preparation | Notebook bagian 2 | 4 menit |
| 4 | Modeling | Notebook bagian 3 | 4 menit |
| 5 | Evaluation | Notebook bagian 4 | 6 menit |
| 6 | Deployment dan demo aplikasi | `deployment/README.md` + aplikasi online | 2 menit |
| 7 | Kesimpulan dan keterbatasan | Notebook bagian 5 | 1 menit |

Pembagian peran, poin yang wajib disampaikan, dan kalimat transisi ada di
[`materi_pendukung/naskah_presentasi.md`](materi_pendukung/naskah_presentasi.md).

## Cara membuka notebook

1. **Cukup melihat (paling mudah).** Buka file `.ipynb` di VS Code, Jupyter, atau langsung di GitHub. Semua hasil sudah
   tersimpan di dalam file, jadi tidak perlu menjalankan apa pun.
2. **Menjalankan ulang (opsional).** Butuh folder proyek lengkap (`workflow/`, `OPIXray/`, `SIXray/`,
   `SIXray_negatif_asli/`) dan Python yang berisi Ultralytics 8.4.67. Buka notebook dari folder `presentasi`, pilih
   kernel Python tersebut, lalu **Run All** (±1–5 menit, tergantung kecepatan disk). Training tidak diulang; notebook
   membaca hasil yang tersimpan di `workflow/hasil/`.

> Repo GitHub publik hanya berisi folder `presentasi/`. Dataset, data olahan, dan hasil training lain tidak diunggah
> (ukurannya puluhan GB, dan dataset SIXray hanya untuk keperluan akademik), sehingga notebook di GitHub hanya untuk
> **dibaca**.

## Angka utama (training resmi seed 0)

| | OPIXray: model A (E2) | SIXray: model akhir di aplikasi |
| --- | --- | --- |
| Data test | 1.776 gambar, 1.780 barang | 827 tas berisi barang (1.555 barang) + 827 tas bersih |
| mAP@50 / mAP@50:95 | 0,905 / 0,402 | 0,884 / 0,629 |
| Barang yang lolos (conf 0,25; IoU 0,5) | 173 dari 1.780 (YOLO11n di jurnal: 201) | 257 dari 1.555 |
| Tas berbahaya tanpa satu kotak pun | 61 dari 1.776 (3,4%) | 33 dari 827 (4,0%) |
| Tas bersih yang membunyikan alarm | — (test tanpa tas bersih) | 0 dari 827 (sebelum tas bersih dipakai latihan: 12,6%) |
| Kecepatan (RTX 5060 Laptop) | 134 FPS (model saja) | 134 FPS (model saja); ±16 ms per gambar di aplikasi |

## Hal yang perlu disampaikan dengan jujur

- Semua hasil berasal dari **satu seed** (seed 0). Seed 1–2 dan RT-DETR dijadwalkan di Kaggle.
- **Atensi prior material (E3, model usulan) belum terbukti membantu** pada seed 0. Hasil negatif ini sah dan tetap
  dilaporkan.
- Data SIXray berstatus **sementara**: audit 100 kotak oleh penilai AI menghasilkan 83% kotak tepat (syarat 90%).
- Angka **0% alarm palsu** pada tas bersih kemungkinan optimistis, karena tas bersih latih dan uji berasal dari bagian
  arsip yang sama.

## Sebelum presentasi

- Buka aplikasi online **5 menit sebelum mulai**. Aplikasi gratis di Streamlit Cloud "tidur" bila lama tidak dibuka,
  dan butuh ±1 menit untuk bangun.
- Siapkan **versi lokal** sebagai cadangan bila internet tidak stabil (lihat `deployment/README.md`, bagian 4).
- Laptop dalam keadaan tercolok listrik, notebook sudah terbuka, dan ukuran huruf diperbesar agar terbaca dari belakang.
