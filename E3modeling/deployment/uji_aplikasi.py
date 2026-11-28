"""Uji aplikasi E3 sebelum presentasi (Flow FGD D6: uji ±10 gambar positif dan negatif).

1. Uji inferensi: setiap tas contoh di contoh_gambar/ diperiksa lewat jalur yang SAMA dengan aplikasi
   (preprocessing beku -> E3 -> putusan TAHAN/LOLOS). Tas POS_ harus TAHAN dengan jenis barang yang benar,
   tas NEG_ harus LOLOS. Gambar berkotak disimpan di hasil_uji/.
2. Uji aplikasi tanpa browser (Streamlit AppTest): aplikasi dibuka, contoh dipilih, slider digeser, semua tab
   dirender, dan tidak boleh ada error.

    python uji_aplikasi.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))

import e3_inferensi as ei  # noqa: E402

LABEL_ASLI = {  # isi sebenarnya (dari label test SIXray) untuk tas contoh berisi barang
    "POS_P00434": ["Knife", "Gun", "Gun"], "POS_P00845": ["Knife"], "POS_P02918": ["Gun"], "POS_P03699": ["Gun"],
    "POS_P04623": ["Wrench"], "POS_P05425": ["Wrench"], "POS_P05694": ["Pliers"], "POS_P08648": ["Scissors"],
}


def uji_inferensi(conf: float = 0.25) -> list[dict]:
    model, aturan = ei.muat_model(), ei.muat_aturan()
    imgsz = int(ei.muat_info().get("imgsz", 960))
    out = FOLDER / "hasil_uji"
    out.mkdir(exist_ok=True)
    baris = []
    for p in sorted((FOLDER / "contoh_gambar").glob("*.jpg")):
        img = ei.baca_gambar(p.read_bytes())
        h = ei.deteksi(model, img, aturan, imgsz=imgsz)
        t = ei.saring(h, conf)
        harap_tahan = p.stem.startswith("POS_")
        kelas_benar = sorted(set(LABEL_ASLI.get(p.stem, []))) == sorted({d["kelas"] for d in t}) if harap_tahan else not t
        baris.append({"citra": p.name, "harapan": "TAHAN" if harap_tahan else "LOLOS", "putusan": "TAHAN" if t else "LOLOS",
                      "temuan": ", ".join(f"{d['nama']} {d['confidence']:.2f}" for d in t) or "-",
                      "status_benar": ("TAHAN" if t else "LOLOS") == ("TAHAN" if harap_tahan else "LOLOS"),
                      "jenis_tepat": kelas_benar, "waktu_ms": round(h["waktu_ms"], 1)})
        cv2.imwrite(str(out / p.name), ei.gambar_hasil(img, t), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return baris


def uji_apptest() -> list[str]:
    from streamlit.testing.v1 import AppTest

    catatan = []
    at = AppTest.from_file(str(FOLDER / "app.py"), default_timeout=300)
    at.run()
    catatan.append(f"buka aplikasi: {len(at.exception)} error")
    if at.exception:
        return catatan + [str(e.value) for e in at.exception]
    tombol = [b for b in at.button if b.key and b.key.startswith("pilih_")]
    for b in tombol[:3]:
        b.click().run()
        catatan.append(f"pilih {b.key}: {len(at.exception)} error; putusan: "
                       f"{'TAHAN' if any('e3-verdict tahan' in m.value for m in at.markdown) else 'LOLOS'}")
    at.slider(key="conf").set_value(0.5).run()
    catatan.append(f"slider 0,50: {len(at.exception)} error")
    for pilihan in ("🧪 Peta material", "🔥 Atensi E3", "🖼️ Asli", "🎯 Deteksi"):
        at.segmented_control(key="tampilan").set_value(pilihan).run()
        catatan.append(f"tampilan {pilihan}: {len(at.exception)} error")
    jalan = [b for b in at.button if "Jalankan antrean" in str(b.label)]
    if jalan:
        jalan[0].click().run()
        catatan.append(f"antrean semua contoh: {len(at.exception)} error")
    at.toggle[-1].set_value(True).run()
    catatan.append(f"tab cara kerja (peta langsung): {len(at.exception)} error")
    if at.exception:
        catatan += [str(e.value)[:500] for e in at.exception]
    return catatan


if __name__ == "__main__":
    t0 = time.time()
    hasil = uji_inferensi()
    for r in hasil:
        print(f"{r['citra']:<18} harapan {r['harapan']:<6} putusan {r['putusan']:<6} "
              f"{'OK ' if r['status_benar'] else 'SALAH'} jenis {'tepat' if r['jenis_tepat'] else 'BEDA '}  "
              f"{r['waktu_ms']:7.1f} ms  {r['temuan']}")
    benar = sum(r["status_benar"] for r in hasil)
    print(f"\nStatus benar: {benar}/{len(hasil)} | jenis barang tepat: {sum(r['jenis_tepat'] for r in hasil)}/{len(hasil)} | "
          f"median waktu {np.median([r['waktu_ms'] for r in hasil]):.0f} ms ({ei.perangkat()})")
    (FOLDER / "hasil_uji" / "hasil_uji.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nAppTest:")
    for c in uji_apptest():
        print(" -", c)
    print(f"\nSelesai dalam {time.time() - t0:.0f} s")
