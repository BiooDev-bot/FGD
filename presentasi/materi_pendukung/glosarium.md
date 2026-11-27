# Glosarium

Istilah yang muncul di notebook dan presentasi, dengan arti sederhana dan analoginya. Analogi utama: model adalah
**petugas pemeriksa tas** di bandara.

## Proses dan data

| Istilah | Arti sederhana | Analogi |
| --- | --- | --- |
| **CRISP-DM** | Alur kerja standar proyek data: Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment | Resep memasak dari belanja bahan sampai menyajikan |
| **Bounding box (kotak)** | Persegi yang menandai letak benda pada gambar | Petugas menunjuk letak barang di layar |
| **Format YOLO** | Satu baris per benda: `kelas cx cy w h`, semua dalam skala 0–1 terhadap ukuran gambar | Alamat benda yang ditulis dalam satuan yang sama untuk semua gambar |
| **Train / Val / Test** | Bahan belajar / ujian latihan untuk mengambil keputusan / ujian akhir yang hanya dibuka sekali | Buku pelajaran / *try-out* / ujian nasional |
| **Split beku** | Daftar file train, val, dan test yang disimpan dan tidak boleh diubah | Fotokopi daftar peserta ujian |
| **Kebocoran data (*leakage*)** | Gambar yang sama atau sangat mirip ada di train dan test, sehingga nilai terlihat bagus palsu | Soal ujian bocor sebelum ujian |
| **pHash (*perceptual hash*)** | "Sidik jari" gambar untuk menemukan gambar kembar atau mirip | Mencocokkan sidik jari dua orang |
| **Split per kelompok** | Gambar yang mirip digabung menjadi satu kelompok, dan satu kelompok hanya boleh ada di satu split | Saudara kembar duduk di ruang ujian yang sama |
| **Oklusi (OL1–OL3)** | Benda tertutup benda lain. OL1 = hampir tidak tertutup, OL2 = tertutup sebagian, OL3 = tertutup berat | Pisau diletakkan terbuka vs disembunyikan di bawah laptop dan kabel |
| **Pseudo-color** | Warna buatan pada citra X-Ray yang menunjukkan jenis bahan: biru = logam, oranye = organik, hijau = campuran | Peta yang diwarnai menurut jenis tanah |
| **Gambar negatif / tas bersih** | Gambar tas tanpa barang terlarang | Tas penumpang biasa |
| ***Stretch*** | Gambar diubah ukurannya ke 640×640 tanpa menjaga rasio aspek, sehingga bentuk benda bisa memanjang atau memipih | Foto yang ditarik paksa agar pas di bingkai persegi |
| **Margin putih** | Area kosong putih di tepi citra X-Ray | Bingkai kosong di sekeliling foto |
| ***Preprocessing* beku** | Aturan pengolahan gambar yang dibekukan saat Data Preparation dan dipakai ulang persis di aplikasi | Takaran bumbu yang ditulis agar rasanya selalu sama |
| **Augmentasi** | Variasi buatan pada gambar latih (flip, mosaic, dan sebagainya) agar model lebih tangguh | Latihan dengan soal yang divariasikan |
| **Oklusi sintetis** | Augmentasi khusus E2: patch dari gambar lain ditempel menutup 20–70% barang dengan blending perkalian | Latihan mencari pisau yang sengaja ditutupi barang lain |
| **Hardlink** | Dua nama file untuk satu isi file yang sama di disk, sehingga tidak memakan ruang tambahan | Satu rumah dengan dua alamat surat |

## Model dan training

| Istilah | Arti sederhana | Analogi |
| --- | --- | --- |
| **YOLO26n** | Detektor objek satu tahap (*one-stage*) dari Ultralytics, versi *nano* (2,5 juta parameter) | Petugas yang cepat dan ringan |
| **RT-DETR** | Detektor berbasis *transformer* yang dirancang untuk berjalan *real-time*; dipakai sebagai pembanding | Petugas dari "sekolah" lain |
| **Bobot pra-latih COCO** | Bobot model yang sudah belajar mengenali 80 jenis benda sehari-hari dari dataset COCO | Petugas baru yang sudah punya pengalaman umum |
| **Atensi channel** | Mekanisme yang memilih **jenis ciri** mana yang penting | Memilih "kacamata" yang tepat |
| **Atensi spasial** | Mekanisme yang memilih **lokasi** mana di gambar yang penting | Menyorot bagian tas yang mencurigakan |
| ***Prior material*** | Petunjuk awal tentang jenis bahan yang dihitung langsung dari warna citra (tanpa dilatih) | "Kacamata berwarna" yang menyoroti logam |
| **Epoch** | Satu putaran model mempelajari seluruh data latih | Membaca seluruh buku pelajaran satu kali |
| ***Early stopping*** | Training dihentikan bila nilai VAL tidak membaik selama 20 epoch; bobot terbaik tetap disimpan | Berhenti les bila 20 pertemuan berturut-turut nilainya tidak naik |
| **Seed** | Angka acak awal training. Seed berbeda memberi hasil yang sedikit berbeda | Mengulang ujian dengan urutan soal berbeda |
| **imgsz** | Ukuran sisi gambar saat masuk model (640 atau 960 piksel) | Seberapa besar kaca pembesar yang dipakai |
| **Overfitting** | Model terlalu menghafal data latih sehingga kurang bagus pada data baru | Murid yang hafal kunci jawaban, bukan paham materi |
| **Model A** | Resep terbaik hasil seleksi di OPIXray (E2), yang dilatih ulang di SIXray untuk aplikasi | Menu juara yang disajikan ke juri |

## Evaluasi

| Istilah | Arti sederhana | Analogi petugas |
| --- | --- | --- |
| **Precision** | Dari semua kotak yang ditunjuk model, berapa persen yang benar | Jarang salah tuduh |
| **Recall** | Dari semua barang berbahaya yang ada, berapa persen yang ditemukan | Jarang kecolongan |
| **Recall tetap** | Recall pada ambang aplikasi (conf 0,25; IoU 0,5) | Kerja petugas di pos, bukan di ruang ujian |
| **IoU** | Seberapa besar kotak tebakan tumpang tindih dengan kotak sebenarnya (0–1) | Seberapa tepat telunjuk petugas mengenai barang |
| ***Confidence*** | Tingkat keyakinan model (0–1). Kotak di bawah ambang disembunyikan | Seberapa yakin petugas sebelum menunjuk |
| **mAP@50** | Rata-rata ketepatan semua kelas, dengan kotak dianggap benar bila IoU ≥ 0,5 | Nilai rapor dengan syarat lulus longgar |
| **mAP@50:95** | Seperti mAP@50, tetapi syarat IoU dinaikkan bertahap dari 0,5 ke 0,95 | Nilai rapor yang juga menilai kerapian |
| **FN (*false negative*)** | Barang berbahaya yang tidak ditemukan | Tas berisi pisau yang lolos: kesalahan paling mahal |
| **FP (*false positive*)** | Kotak yang menunjuk sesuatu yang bukan barang berbahaya | Alarm palsu: tas diperiksa ulang manual |
| **Tas dinyatakan aman** | Tas berbahaya yang tidak mendapat satu kotak pun, sehingga aplikasi menampilkan "Tidak terdeteksi" | Petugas melambaikan tas berbahaya untuk lewat |
| **Selisih OL1 − OL3** | Seberapa besar kinerja turun saat barang tertutup berat | Tetap teliti walau tasnya berantakan |
| ***Confusion matrix*** | Tabel yang menunjukkan kelas sebenarnya vs kelas tebakan model | Rekap salah sebut jenis barang |
| **IK 95% (interval kepercayaan)** | Rentang tempat nilai sebenarnya kemungkinan besar berada | Perkiraan "paling sedikit sekian, paling banyak sekian" |
| **Params** | Jumlah angka yang dipelajari model (ukuran model) | "Berat badan" petugas |
| **FLOPs / GFLOPs** | Banyaknya hitungan untuk memproses satu gambar (G = miliar) | Banyaknya hal yang harus dipikirkan petugas |
| **FPS** | Jumlah gambar yang bisa diproses per detik | Kecepatan memeriksa antrean tas |

## Deployment

| Istilah | Arti sederhana |
| --- | --- |
| **Deployment** | Menjadikan model sebagai aplikasi yang bisa dipakai orang lain |
| **Streamlit** | Library Python untuk membuat aplikasi web dari script Python |
| **Streamlit Community Cloud** | Layanan *hosting* gratis untuk aplikasi Streamlit yang dibaca langsung dari repo GitHub |
| **Inferensi** | Proses model memberi tebakan pada gambar baru |
| ***Cache* model** | Model dimuat sekali lalu disimpan di memori, sehingga gambar berikutnya diproses lebih cepat |
| **Docker** | Cara membungkus aplikasi beserta semua kebutuhannya agar bisa dijalankan di komputer mana pun |
