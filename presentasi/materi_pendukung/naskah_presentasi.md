# Naskah Presentasi FGD (±25 menit + tanya jawab)

Naskah ini membagi presentasi menjadi 7 bagian untuk 7 pembicara. Setiap bagian berisi bahan yang ditampilkan, poin
yang wajib disampaikan, angka yang perlu disebut, dan kalimat penghubung ke bagian berikutnya. Silakan sesuaikan
pembagian pembicara dengan tim.

Bahan utama: notebook `FGD_Deteksi_Barang_Terlarang_XRay.ipynb`. Saat presentasi, cukup gulir notebook; tidak perlu
menjalankan sel.

> **Tips tampilan:** perbesar huruf (Ctrl + `+`), dan sembunyikan kode yang panjang bila waktu sempit. Di VS Code,
> klik kanan sel → *Collapse Cell Input*; di Jupyter, klik bilah biru di kiri sel. Fokuskan penonton pada tabel,
> grafik, dan kotak "Arti temuan".

---

## 1. Pengantar (Pembicara 1, 3 menit)

**Tampilkan:** notebook bagian 0 (judul, masalah, RQ, diagram alur kerja, enam keputusan).

**Poin wajib:**

- Petugas X-Ray bisa kelelahan; barang berbahaya bisa tertutup barang lain (**oklusi**). Model kita adalah **alat
  bantu**, bukan pengganti petugas.
- Empat pertanyaan penelitian (RQ1–RQ4).
- **Dua jalur data, dua tujuan:** OPIXray untuk eksperimen dan memilih model A; SIXray untuk model akhir di aplikasi.
  Yang dibawa dari OPIXray adalah **resepnya, bukan bobotnya**.
- Analogi yang dipakai sepanjang presentasi: model = **petugas pemeriksa tas** yang tidak boleh kecolongan.

**Transisi:** "Sebelum melatih model, kami memeriksa bahan bakunya dulu: datanya."

## 2. Data Understanding (Pembicara 2 untuk OPIXray, Pembicara 3 untuk SIXray; 5 menit)

**Tampilkan:** notebook bagian 1.1 (tabel A1, A2, grafik A4, contoh per OL) lalu 1.2 (tabel B1, audit, tabel B4,
penyaringan tas bersih).

**Poin wajib OPIXray:**

- Semua jumlah dihitung ulang sendiri dan **cocok**: 7.109 + 1.776 = 8.885 gambar; OL1/OL2/OL3 = 922/548/306.
- Bendanya **kecil** (±0,9% luas gambar). Di resolusi 640, **28%** kotak bersisi < 32 piksel; di 960 hanya **4%**.
  Ini alasan berbasis data untuk mencoba resolusi 960.
- **22 gambar test (1,2%)** memakai tas latar yang sama dengan gambar train: dicatat sebagai keterbatasan.

**Poin wajib SIXray:**

- SIXray asli tidak punya kotak untuk data latih, jadi dipakai anotasi **Roboflow** (CC BY 4.0): 8.295 gambar,
  15.668 kotak, **semua berisi barang** (tidak ada tas bersih).
- **Split bawaan Roboflow bocor**: 1.621 pasangan gambar mirip terpisah di split berbeda.
- **Audit 100 kotak**: 83% benar dan ketat (syarat 90%). Masalahnya kotak longgar, terutama pistol; **tidak ada kelas
  salah**. Keputusan resmi diserahkan ke tim dan dosen, sehingga hasil SIXray berlabel **sementara**.
- Tas bersih diambil dari arsip asli SIXray lalu **disaring**: dari 11.401 gambar, 8.744 dipakai.

**Transisi:** "Setelah tahu kondisi datanya, data perlu dibersihkan dan ditakar sama untuk semua model."

## 3. Data Preparation (Pembicara 4, 4 menit)

**Tampilkan:** notebook bagian 2 (konversi YOLO, val split, tabel augmentasi, gambar oklusi sintetis, potong margin,
split per kelompok, tas bersih 1:1, *preprocessing* beku).

**Poin wajib:**

- Format diubah ke YOLO (`kelas cx cy w h`); split **dibekukan** agar semua model diuji dengan soal yang sama.
- Augmentasi **warna dimatikan**, karena warna X-Ray menunjukkan jenis bahan (biru = logam, oranye = organik).
- **Oklusi sintetis (E2)**: patch dari gambar lain ditempel menutup 20–70% barang dengan **blending perkalian**,
  meniru dua benda bertumpuk yang sama-sama menyerap sinar-X. Diterapkan pada 50% gambar train.
- SIXray di-split ulang **per kelompok gambar mirip**: 0 pasangan mirip menyeberang split.
- Tas bersih ditambahkan dengan **rasio 1:1**, dan aturan *preprocessing* **dibekukan** untuk dipakai persis di
  aplikasi (uji konsistensi 50 dari 50 cocok).

**Transisi:** "Dengan data yang sama untuk semua, kami menguji resep model satu bumbu demi satu bumbu."

## 4. Modeling (Pembicara 5, 4 menit)

**Tampilkan:** notebook bagian 3 (tabel desain percobaan, parameter training, peta *prior material*, kurva VAL,
keputusan resolusi, kurva SIXray, lama training).

**Poin wajib:**

- Urutan percobaan **E0 → E1 → E2 → E3**; setiap langkah hanya menambah satu perubahan. E3 dibandingkan dengan **E2**,
  bukan E0.
- Semua model memakai setelan yang sama: bobot COCO, 100 epoch maksimum dengan *early stopping*, seed 0.
- **E3 (model usulan)**: warna diubah menjadi 4 peta bahan (organik, campuran, logam, padat) untuk mengarahkan atensi
  di neck P3 dan P4; `gamma` mulai dari 0 sehingga awalnya identik dengan model pra-latih.
- Resolusi dipilih **dari VAL**: E1 (960) unggul 0,0102 mAP@50:95 atas E0 (640), di atas toleransi 0,005.
- Model A dilatih ulang di SIXray **dari bobot COCO** (11 jam, 100 epoch). Total training ±23 jam di laptop RTX 5060.

**Transisi:** "Bagaimana hasilnya di ujian akhir? Test set baru dibuka setelah kriteria pemilihan dikunci."

## 5. Evaluation (Pembicara 6, 6 menit)

**Tampilkan:** notebook bagian 4.1–4.8 (bukti kunci kriteria, tabel test, grafik FN/FP, heatmap per jenis, grafik per
OL, pemilihan model A, galeri kegagalan, analisis alarm), lalu 4.10 (SIXray dan sebelum/sesudah tas bersih).

**Poin wajib:**

- Kriteria pemilihan model A **dikunci pukul 10.06** sebelum test dibuka (Recall OL3 → mAP@50:95 → FPS).
- Baca grafik FN langkah demi langkah: resolusi 960 **−54** barang lolos; oklusi sintetis **−22** lagi; atensi justru
  **+37**.
- **Model A = E2**: Recall OL3 0,844 (259 dari 307), sedikit di atas E1 (255) dan E3 (252). Selisihnya hanya 4 kotak:
  sampaikan dengan jujur.
- **Pisau lurus** paling sulit: 80 dari 173 barang yang lolos.
- **Atensi belum terbukti membantu** pada seed 0. Hasil negatif ini sah dan sejalan dengan jurnal (CBAM-lite, CGOA,
  YOLO11-ORS juga tidak konsisten).
- Model akhir di SIXray: mAP@50 **0,884**; setelah tas bersih dipakai latihan, alarm palsu pada tas bersih turun dari
  **12,6% menjadi 0%** (dengan catatan: kemungkinan optimistis).

**Transisi:** "Model terbaik ini sekarang bisa dicoba siapa saja lewat aplikasi."

## 6. Deployment dan demo (Pembicara 7, 2 menit)

**Tampilkan:** `deployment/README.md` (bagian 1–3), lalu buka aplikasi online.

**Urutan demo:**

1. Pilih contoh `POS_P04623.jpg` → status **ADA BARANG TERLARANG**, kunci pas 0,94 dan tang 0,88.
2. Pilih contoh `NEG_N0000369.jpg` (tas bersih) → **Tidak terdeteksi**.
3. Geser slider ke 0,95 pada contoh pertama → kotak hilang. Pesan: menaikkan ambang mengurangi alarm palsu, tetapi
   menambah barang yang lolos; karena itu ambang dipertahankan 0,25.

**Poin wajib:** satu model, *preprocessing* sama persis dengan latihan, aplikasi adalah alat bantu. Bila internet
bermasalah, langsung pindah ke versi lokal (`streamlit run app.py`).

## 7. Kesimpulan (Pembicara 7, 1 menit)

**Tampilkan:** notebook bagian 5.1–5.3.

**Poin wajib:** jawaban RQ1–RQ4, tiga temuan positif (resolusi 960, oklusi sintetis, tas bersih), keterbatasan utama
(satu seed, audit SIXray, 0% optimistis), dan langkah berikutnya (Kaggle: RT-DETR dan seed 1–2).

---

## Daftar periksa sebelum presentasi

**H-1:**

- [ ] Notebook terbuka tanpa error di laptop presentasi (cukup dibuka, tidak perlu dijalankan ulang).
- [ ] Aplikasi online bisa dibuka dan contoh gambar memberi hasil yang benar.
- [ ] Versi lokal sudah dicoba: `streamlit run app.py` di `deployment/aplikasi_streamlit`.
- [ ] Setiap pembicara membaca `antisipasi_pertanyaan.md`.

**30 menit sebelum mulai:**

- [ ] Buka aplikasi online agar "bangun" (aplikasi gratis tidur bila lama tidak dibuka).
- [ ] Laptop tercolok listrik; notifikasi dimatikan; huruf diperbesar.
- [ ] Siapkan tab: notebook, `deployment/README.md`, aplikasi online, dan terminal versi lokal.
