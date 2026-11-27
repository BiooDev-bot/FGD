# Tahap 5: Deployment

> **Tujuan (Flow FGD halaman 6):** dari model yang sudah terukur menjadi **aplikasi demo** yang bisa dipakai orang lain.
> Deployment adalah syarat kelulusan dan termasuk bagian yang "tidak boleh dikorbankan" (Flow halaman 7).
>
> **Analogi:** menu final disajikan ke juri. Hanya **satu** menu (model A) yang disajikan, dengan bumbu yang ditakar
> **persis** seperti saat latihan (aturan *preprocessing* yang dibekukan).

**Aplikasi online:** https://deteksi-xray-fgd.streamlit.app

---

## 1. Apa yang di-deploy

| Komponen | Isi |
| --- | --- |
| Model | **Model A**: YOLO26n resep E2 (imgsz 960 + oklusi sintetis), dilatih di SIXray dengan tas bersih, seed 0. Ukuran bobot 5,4 MB |
| Kelas | Pistol (*Gun*), pisau (*Knife*), tang (*Pliers*), gunting (*Scissors*), kunci pas (*Wrench*) |
| *Preprocessing* | Aturan beku Data Preparation B5: gambar tetap RGB, di-*stretch* ke 640×640, lalu margin putih dipotong (sidik jari `2835b76a…`) |
| Ambang | *Confidence* 0,25 (bisa digeser dengan slider 0,05–0,95) |
| Hasil di test SIXray | mAP@50 0,884; mAP@50:95 0,629; 83,5% barang ditandai; 33 dari 827 tas berbahaya tanpa kotak; 0 dari 827 tas bersih beralarm |

## 2. Alur di dalam aplikasi

```text
gambar unggahan ──► baca & cek rusak ──► aturan BEKU (stretch 640×640 → potong margin putih)
                                                │
                     koordinat dikembalikan ◄── model A, imgsz 960 (conf ≥ slider, default 0,25)
                     ke gambar asli
                                │
          ┌─────────────────────┼──────────────────────────────┐
   gambar + kotak         tabel deteksi              status "ADA BARANG TERLARANG"
   (bisa diunduh)    (barang, confidence, posisi)    bila ≥ 1 deteksi di atas ambang
                       + waktu inferensi
```

Mengapa aplikasi melakukan *stretch* 640×640? Gambar latih SIXray berasal dari ekspor Roboflow yang sudah di-*stretch*.
Agar gambar di aplikasi diolah **persis** seperti saat latihan, *stretch* yang sama diterapkan (Flow halaman 7:
"terapkan stretch yang sama di demo dan catat sebagai keterbatasan").

## 3. Langkah D1–D6 dan buktinya

| Langkah | Isi (Flow) | Implementasi | Bukti |
| --- | --- | --- | --- |
| **D1** Siapkan bobot | Model A hasil latihan di SIXray (satu model saja) | `aplikasi_streamlit/weights/model_A_sixray.pt` + `info_model.json` | Ke-708 tensor bobotnya identik dengan `best.pt` run `sixray_A-E2_s0`; hanya lokasi folder laptop di metadata training yang dihapus |
| **D2** *Preprocessing* sama | Aturan yang dibekukan saat Data Preparation | `preprocessing_beku.json` + `xray_common/preprocess.py` (salinan persis) | Uji konsistensi 50 dari 50 gambar identik dengan data latih |
| **D3** Inferensi | Kotak, kelas, *confidence*; slider (default 0,25) | `inference.py` → fungsi `deteksi()` | Uji 10 gambar dan AppTest |
| **D4** Tampilan | Unggah gambar, gambar berkotak, tabel, waktu inferensi, status | `app.py` | Lihat aplikasi online |
| **D5** Stabilitas | *Cache* model, batas ukuran unggahan, gambar rusak | `@st.cache_resource`, batas 10 MB, pesan error yang jelas | AppTest tanpa error |
| **D6** Hosting dan uji | Streamlit Community Cloud; cadangan lokal/Docker; uji ±10 gambar | Bagian 5–6 di bawah; `uji_10_gambar.py` | **10 dari 10** status benar (6 tas berisi barang, 4 tas bersih) |

## 4. Menjalankan di laptop (cadangan saat presentasi)

**Pilihan A: Python proyek yang sudah ada** (sudah berisi Ultralytics dan PyTorch, otomatis memakai GPU bila ada):

```bash
cd presentasi/deployment/aplikasi_streamlit
pip install streamlit==1.67.0          # sekali saja, bila belum ada
streamlit run app.py                    # buka http://localhost:8501
```

**Pilihan B: laptop lain tanpa GPU** (Python 3.12):

```bash
cd presentasi/deployment/aplikasi_streamlit
python -m venv .venv
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt         # PyTorch versi CPU, ±700 MB
streamlit run app.py
```

**Uji tanpa browser** (D6), dijalankan dari folder `aplikasi_streamlit`:

```bash
python uji_10_gambar.py                 # hasil: tabel + gambar berkotak di hasil_uji/
```

Waktu per gambar: ±16–20 ms di GPU laptop (RTX 5060) dan ±84 ms di CPU laptop (8 *thread*).

## 5. Deploy ke Streamlit Community Cloud

Streamlit Community Cloud adalah *hosting* gratis dari Streamlit: aplikasi dibaca langsung dari repo GitHub dan
diperbarui otomatis setiap kali repo berubah. Batasannya: hanya CPU, memori ±2,7 GB, dan aplikasi "tidur" bila lama
tidak dibuka.

**Yang sudah dikerjakan:**

1. Folder `presentasi/` diunggah ke repo GitHub publik [`BiooDev-bot/FGD`](https://github.com/BiooDev-bot/FGD),
   branch `main`. Dataset dan data olahan **tidak** ikut diunggah.
2. Di [share.streamlit.io](https://share.streamlit.io), masuk dengan akun GitHub → **Create app** →
   **Deploy a public app from GitHub**, lalu isi:

   | Isian | Nilai |
   | --- | --- |
   | Repository | `BiooDev-bot/FGD` |
   | Branch | `main` |
   | Main file path | `presentasi/deployment/aplikasi_streamlit/app.py` |
   | App URL | `deteksi-xray-fgd` (alamat: https://deteksi-xray-fgd.streamlit.app) |
   | Advanced settings → Python version | **3.12** (sama dengan lingkungan training) |

3. Klik **Deploy**. Pemasangan pertama butuh ±3–5 menit (mengunduh PyTorch CPU dan Ultralytics).

**Hasil uji setelah online (27-11-2026):** aplikasi dibuka dengan browser, contoh `POS_P04623.jpg` dipilih, lalu
muncul status **ADA BARANG TERLARANG** dengan kunci pas 0,94 dan tang 0,88. Waktu inferensi di CPU server ±0,4 detik.

![Aplikasi online di Streamlit Community Cloud](tangkapan_layar_aplikasi.png)

**Mengapa file pendukungnya seperti ini:**

| File | Alasan |
| --- | --- |
| `aplikasi_streamlit/requirements.txt` | Streamlit Cloud mencari file ini di folder yang sama dengan `app.py`. Versi dipin sesuai lingkungan training |
| `torch==2.11.0+cpu` dari indeks PyTorch | Versi CPU jauh lebih kecil daripada versi CUDA (server tidak punya GPU) |
| `ultralytics-opencv-headless==8.4.67` | Kode Ultralytics yang sama persis, tetapi memakai OpenCV *headless*. OpenCV biasa butuh `libGL`, penyebab error paling umum di Streamlit Cloud. Karena itu `packages.txt` tidak diperlukan |
| `.streamlit/config.toml` (di root repo) | Streamlit Cloud membaca setelan dari root repo: batas unggahan 10 MB |

**Memperbarui aplikasi:** ubah file di `aplikasi_streamlit/`, lalu *push* ke branch `main`. Streamlit Cloud memasang
ulang aplikasi secara otomatis dalam beberapa menit. Bila model A diganti (misalnya seed terbaik berubah setelah
Kaggle), salin `best.pt` baru ke `weights/model_A_sixray.pt` dan perbarui `weights/info_model.json`.

## 6. Docker (cadangan bila hosting bermasalah)

```bash
cd presentasi/deployment/aplikasi_streamlit
docker build -t xray-demo .
docker run -p 8501:8501 xray-demo       # buka http://localhost:8501
```

## 7. Pemecahan masalah

| Gejala | Penyebab | Solusi |
| --- | --- | --- |
| Muncul "This app has gone to sleep" | Aplikasi gratis tidur bila lama tidak dibuka | Klik **Yes, get this app back up!** lalu tunggu ±1 menit. Buka aplikasi 5 menit sebelum presentasi |
| Gambar pertama lambat (beberapa detik) | Model baru dimuat ke memori | Normal; gambar berikutnya jauh lebih cepat |
| Waktu inferensi ±0,3–1 detik | Server gratis hanya memakai CPU | Normal. Untuk demo cepat, pakai versi lokal (GPU: ±16 ms) |
| `ImportError: libGL.so.1` | Terpasang OpenCV versi biasa (bukan *headless*) | Pastikan `requirements.txt` memakai `ultralytics-opencv-headless`, bukan `ultralytics` |
| "This app has gone over its resource limits" | Memori melebihi batas server | Klik **Reboot app** di menu aplikasi. Aplikasi hanya memuat satu model (5,4 MB), jadi jarang terjadi |
| Unggahan ditolak | Ukuran file di atas 10 MB | Perkecil atau kompres gambar |
| Status "Tidak terdeteksi" pada tas yang jelas berisi barang | Barang tertutup atau mirip latar (±4% tas berbahaya di test) | Turunkan ambang ke 0,15–0,20. Model adalah alat bantu, bukan pengganti petugas |

## 8. Keterbatasan dan etika

- Aplikasi adalah **alat bantu keputusan**, bukan pengganti petugas. Di test SIXray, 4% tas berbahaya tidak mendapat
  satu kotak pun.
- Model dilatih pada citra pemindai SIXray (*pseudo-color*). Citra dari mesin X-Ray lain bisa memberi hasil berbeda,
  dan gambar hitam-putih diberi peringatan.
- Angka 0 alarm palsu pada tas bersih kemungkinan optimistis (tas bersih latih dan uji berasal dari bagian arsip yang
  sama).
- Gambar yang diunggah hanya diproses di memori dan **tidak disimpan** oleh aplikasi.
- Data: SIXray (Miao dkk., CVPR 2019; hanya untuk keperluan akademik) dengan anotasi kotak Roboflow Universe
  `laurettaio/sixraytraining` (CC BY 4.0). Contoh gambar di aplikasi berasal dari test set SIXray.
