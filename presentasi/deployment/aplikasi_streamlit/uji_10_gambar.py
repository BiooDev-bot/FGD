"""D6 - Uji 10 contoh gambar (positif dan tas bersih) sebelum presentasi, tanpa membuka browser.

Flow FGD halaman 6 (D6): "Uji sekitar 10 gambar positif dan negatif sebelum presentasi."
Script ini memakai jalur hitung yang sama persis dengan aplikasi (inference.py).

Jalankan dari folder ini:
    python uji_10_gambar.py              (ambang 0,25 seperti aplikasi)
    python uji_10_gambar.py --conf 0.4   (coba ambang lain)
Hasil bergambar disimpan di folder hasil_uji/ (tidak ikut di-deploy).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))  # hanya memakai isi folder aplikasi (sama dengan yang di-hosting)

import cv2  # noqa: E402

from inference import ATURAN_DEFAULT, BOBOT_DEFAULT, deteksi, gambar_hasil, muat_aturan, muat_info_model, muat_model  # noqa: E402


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    model = muat_model(BOBOT_DEFAULT)
    aturan = muat_aturan(ATURAN_DEFAULT)
    imgsz = int(muat_info_model(BOBOT_DEFAULT).get("imgsz", 640))
    out = FOLDER / "hasil_uji"
    out.mkdir(exist_ok=True)
    baris = ["| File | Jenis | Status | Deteksi | Waktu (ms) |", "| --- | --- | --- | --- | --- |"]
    benar, waktu = 0, []
    files = sorted(p for p in (FOLDER / "contoh_gambar").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for p in files:
        img = cv2.imread(str(p))
        h = deteksi(model, img, aturan, conf=args.conf, imgsz=imgsz)
        cv2.imwrite(str(out / p.name), gambar_hasil(img, h))
        jenis = "tas bersih" if p.name.startswith("NEG_") else "berisi barang"
        status = "ADA barang terlarang" if h["ada_barang_terlarang"] else "tidak terdeteksi"
        benar += (jenis == "berisi barang") == h["ada_barang_terlarang"]
        waktu.append(h["waktu_inferensi_ms"])
        ringkas = ", ".join(f"{d['kelas']} {d['confidence']:.2f}" for d in h["deteksi"][:4]) or "-"
        baris.append(f"| {p.name} | {jenis} | {status} | {ringkas} | {h['waktu_inferensi_ms']:.0f} |")
    median = statistics.median(waktu[1:] or waktu)
    baris.append(f"\nStatus sesuai jenis gambar: **{benar}/{len(files)}** (ambang {args.conf}). "
                 f"Median waktu per gambar (tanpa gambar pertama): {median:.0f} ms.")
    teks = "# D6 - Uji contoh gambar sebelum presentasi\n\n" + "\n".join(baris) + "\n"
    (out / "hasil_uji.md").write_text(teks, encoding="utf-8")
    print(teks)
    sys.exit(0 if benar == len(files) else 1)


if __name__ == "__main__":
    main()
