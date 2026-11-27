# Antisipasi Pertanyaan FGD

Daftar pertanyaan yang kemungkinan muncul saat diskusi, beserta jawaban singkat yang didukung angka dari notebook.
Semua angka berasal dari training resmi **seed 0**.

---

## A. Data

**1. Mengapa OPIXray dan SIXray tidak digabung saja agar datanya lebih banyak?**
Kelas kedua dataset berbeda: OPIXray membedakan lima jenis pisau/gunting, sedangkan SIXray memakai kelas pistol,
pisau, tang, gunting, dan kunci pas. Benda di luar kelas suatu dataset tidak dilabeli (misalnya tang di gambar OPIXray).
Bila digabung, model akan "dihukum" saat menemukan benda yang memang ada tetapi tidak diberi label.

**2. Mengapa memakai anotasi Roboflow, bukan anotasi resmi SIXray?**
SIXray resmi hanya memberi label tingkat gambar ("ada pistol / tidak") untuk data latih; kotak resmi hanya ada di test
set. Detektor butuh kotak di setiap gambar latih. Kami memeriksa bahwa kotak Roboflow hampir sama dengan anotasi resmi:
IoU median 0,94 pada 92 kotak, dan kelasnya sama semua.

**3. Audit SIXray tidak lolos (83%, syarat 90%). Apakah hasil SIXray tidak sah?**
Masalahnya hanya kotak yang terlalu longgar (terutama pistol, 7 dari 20), bukan kelas salah atau kotak meleset (0%).
Kotak longgar itu juga ada di anotasi resmi SIXray, jadi jalur cadangan "pakai kotak resmi" tidak memperbaikinya. Usulan
kami: data tetap dipakai, kegagalan audit ditulis sebagai keterbatasan, dan **mAP@50** dijadikan metrik utama SIXray.
Penilaian dilakukan penilai AI, sehingga 23 kotak yang ditandai masih perlu diverifikasi anggota tim.

**4. Apakah ada kebocoran data antara train dan test?**
Di SIXray, kebocoran dicegah dengan split per kelompok gambar mirip (pHash ≤ 6): hasilnya 0 pasangan mirip yang
menyeberang split. Split bawaan Roboflow justru bocor (1.621 pasangan). Di OPIXray, 22 gambar test (1,2%) memakai tas
latar yang sama dengan gambar train karena cara dataset itu dibuat; test resmi sengaja tidak diubah agar hasil tetap
sebanding dengan jurnal, dan hal ini dicatat sebagai keterbatasan.

**5. Dari mana gambar tas bersih (negatif), dan mengapa harus disaring?**
Dari arsip asli SIXray (`JPEGImage.tar.gz00`, bagian pertama arsip). Folder "negatif" ternyata memuat gambar berisi
barang terlarang. Dari 11.401 gambar: 173 jelas berisi barang dan 292 meragukan dikeluarkan, rentang nomor yang padat
barang (1.097) dikeluarkan utuh, dan duplikat serta gambar grayscale dibuang. Sisanya 8.744 tas bersih; 8.292 di
antaranya dipakai dengan rasio 1:1.

## B. Data Preparation

**6. Mengapa augmentasi warna dimatikan?**
Warna citra X-Ray adalah informasi bahan (biru = logam, oranye = organik, hijau = campuran). Mengubah warna sama dengan
mengubah "jenis bahan" benda, sehingga model bisa belajar hal yang salah.

**7. Apa itu oklusi sintetis dan mengapa memakai perkalian?**
Patch dari gambar lain ditempel menutup 20–70% barang. Pada citra X-Ray, dua benda bertumpuk sama-sama menyerap
sinar-X, sehingga hasilnya lebih gelap, bukan tertutup seperti foto biasa. Blending perkalian (`a/255 × b/255 × 255`)
meniru sifat itu. Hasilnya: barang yang lolos turun dari 195 menjadi 173, dan alarm palsu dari 335 menjadi 282.

**8. Mengapa aplikasi melakukan *stretch* 640×640? Bukankah bentuk benda jadi terdistorsi?**
Benar, dan itu dicatat sebagai keterbatasan. Gambar latih SIXray dari Roboflow sudah di-*stretch* ke 640×640, jadi
aplikasi harus mengolah gambar dengan cara yang sama persis. Bila tidak, gambar di aplikasi berbeda dari gambar yang
dipelajari model dan kinerjanya turun.

## C. Modeling

**9. Mengapa memakai YOLO26n (nano), bukan versi yang lebih besar?**
GPU laptop hanya 8 GB, waktu proyek terbatas, dan aplikasi akhirnya berjalan di server tanpa GPU. Model nano tetap cepat
di CPU. Selain itu, pertanyaan penelitian kami adalah pengaruh resolusi, augmentasi, dan atensi, yang bisa diuji adil
pada ukuran model yang sama.

**10. Mengapa model A dilatih ulang di SIXray dari bobot COCO, bukan melanjutkan bobot OPIXray?**
Yang dibawa dari OPIXray adalah **resepnya** (arsitektur, resolusi, augmentasi), bukan bobotnya. Kelasnya berbeda, dan
model yang dipindah antar-dataset tanpa dilatih ulang terbukti anjlok (Kisozi, 2026: mAP@50 0,74 → 0,10).

**11. Mengapa resolusi 960?**
Bendanya kecil: di 640, 28% kotak bersisi kurang dari 32 piksel; di 960 hanya 4%. Keputusan diambil dari VAL: E1 (960)
unggul 0,0102 mAP@50:95 atas E0 (640), di atas toleransi 0,005 yang ditetapkan sebelumnya. Di test, barang yang lolos
turun dari 249 menjadi 195.

**12. Mengapa optimizer berbeda di OPIXray (AdamW) dan SIXray (MuSGD)?**
Kami memakai pilihan bawaan Ultralytics (`optimizer: auto`) tanpa tuning. Ultralytics memilih berdasarkan jumlah
iterasi training, sehingga hasilnya berbeda untuk kedua dataset. Hal ini dicatat sebagai keterbatasan.

## D. Evaluation

**13. Atensi prior material (E3) tidak membantu. Apakah penelitian ini gagal?**
Tidak. Hasil negatif tetap sah dan dilaporkan apa adanya, sesuai rencana sejak awal. Pada seed 0, recall tetap E3 lebih
rendah 1,7–2,6 poin dari E2 di semua tingkat oklusi dan FPS-nya turun ±15%. Pola ini sejalan dengan jurnal: CBAM-lite,
CGOA, dan YOLO11-ORS juga tidak konsisten membantu. Kesimpulan akhir menunggu 3 seed.

**14. Mengapa model A dipilih dengan Recall OL3, bukan mAP?**
Di bidang keamanan, barang yang lolos (kecolongan) jauh lebih mahal daripada alarm palsu, dan OL3 (tertutup berat) adalah
kondisi tersulit. Kriteria ini **dikunci sebelum test dibuka** (25-11-2026 pukul 10.06), sehingga tidak bisa diatur agar
model tertentu menang.

**15. E2 hanya unggul 4 kotak dari E1 di OL3. Apakah itu berarti?**
Belum bisa disimpulkan dari satu seed, dan kami menyampaikannya dengan jujur. Keputusan model A tetap berlaku karena
aturannya diterapkan persis seperti yang dikunci. Kestabilannya akan dilaporkan setelah seed 1–2 selesai di Kaggle.

**16. Mengapa mAP@50:95 SIXray (0,63) jauh lebih tinggi daripada OPIXray (0,40)? Apakah modelnya lebih pintar?**
Tidak bisa dibandingkan langsung. Benda di SIXray lebih besar, dan jenis barangnya lebih mudah dibedakan satu sama lain
dibanding lima jenis pisau di OPIXray. Perbandingan yang sah hanya antar-model pada dataset yang sama.

**17. Apa bedanya Recall dan Recall tetap?**
*Recall* dari validator Ultralytics dihitung pada titik kurva yang paling menguntungkan (F1 maksimum). *Recall tetap*
dihitung pada ambang yang dipakai aplikasi (conf 0,25 dan IoU 0,5), jadi lebih mencerminkan kerja aplikasi yang
sebenarnya. Jumlah barang yang lolos (FN) dihitung dari recall tetap.

**18. Alarm palsu 0% pada tas bersih: apakah terlalu bagus untuk dipercaya?**
Kemungkinan memang optimistis. Tas bersih untuk latihan dan untuk uji berasal dari bagian awal arsip yang sama (sesi
pemindaian dan koper yang mirip). Interval kepercayaan 95%-nya 0–0,46%. Langkah berikutnya adalah menguji tas bersih dari
bagian arsip SIXray yang belum dipakai. Yang pasti: pada test set yang sama, model tanpa tas bersih membunyikan alarm pada
12,6% tas bersih.

**19. Bagaimana hasil kalian dibanding jurnal?**
Di resolusi 640, YOLO26n kita sedikit di bawah YOLO11n di jurnal (mAP@50 87,3 vs 88,5). Dengan resolusi 960 dan oklusi
sintetis, model A melewati angka jurnal: mAP@50 90,5 dan barang yang lolos 173 (jurnal: 201). Perbandingan antar-paper
tidak sepenuhnya adil karena split, jumlah epoch, dan cara hitungnya berbeda.

**20. Mengapa RT-DETR belum ada hasilnya?**
RT-DETR-L butuh ±22 menit per epoch di laptop (hingga ±37 jam). Training-nya dijadwalkan di Kaggle (GPU T4 ×2) bersama
seed 1–2; paket data dan kodenya sudah siap. Sesuai flow, bila waktu habis, yang dikorbankan lebih dulu adalah seed
tambahan, bukan RT-DETR.

## E. Deployment dan pemakaian

**21. Seberapa aman aplikasi ini dipakai di lapangan?**
Aplikasi adalah **alat bantu keputusan**, bukan pengganti petugas. Di test SIXray, model menandai 83,5% barang, dan 33 dari
827 tas berbahaya (4,0%) tidak mendapat satu kotak pun. Selain itu model belum diuji pada citra dari mesin X-Ray lain.

**22. Mengapa ambang confidence 0,25?**
Itu ambang standar evaluasi yang juga dipakai jurnal acuan (XraySafe-YOLO), sehingga jumlah barang yang lolos bisa
dibandingkan. Menaikkan ambang mengurangi alarm palsu tetapi menambah barang yang lolos; kurva Precision–Recall di notebook
bagian 4.10 memperlihatkan pertukaran ini. Contoh pada model sebelum tas bersih dipakai latihan: tas bersih yang beralarm
turun dari 12,6% (ambang 0,25) menjadi 6,2% (ambang 0,50), tetapi barang yang lolos ikut bertambah.

**23. Seberapa cepat aplikasinya?**
±16–20 ms per gambar di GPU laptop dan ±84 ms di CPU laptop. Di Streamlit Cloud (CPU gratis) sekitar 0,3–1 detik. Gambar
pertama lebih lama karena model baru dimuat.

**24. Apakah gambar yang diunggah disimpan?**
Tidak. Gambar hanya diproses di memori selama sesi berjalan.

**25. Mengapa memakai Streamlit Community Cloud?**
Gratis, langsung terhubung ke GitHub, dan cocok untuk demo satu model. Keterbatasannya: hanya CPU dan aplikasi tidur bila
lama tidak dibuka. Cadangannya adalah versi lokal dan Docker (lihat `deployment/README.md`).
