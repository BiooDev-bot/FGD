"""Logika inti aplikasi demo (bisa diuji tanpa Streamlit).

Flow FGD halaman 6 (Tahap 5):
- D1 Siapkan bobot: model A hasil latihan di SIXray (satu model saja).
- D2 Preprocessing yang sama: aturan yang dibekukan saat Data Preparation.
- D3 Inferensi: kotak, kelas, confidence; slider confidence (default 0,25).
- D4 Status gambar: 'ada barang terlarang' bila minimal satu deteksi di atas ambang.

Isi file ini sama dengan workflow/5_deployment/inference.py, ditambah pengaturan jumlah thread CPU
agar inferensi tetap cepat di server tanpa GPU (misalnya Streamlit Community Cloud).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))  # agar xray_common (salinan) bisa diimpor, termasuk modul atensi E3

from xray_common.preprocess import apakah_grayscale, kembalikan_koordinat, terapkan  # noqa: E402

BOBOT_DEFAULT = FOLDER / "weights" / "model_A_sixray.pt"
ATURAN_DEFAULT = FOLDER / "preprocessing_beku.json"
# Perangkat inferensi: kosong = otomatis (GPU bila ada). Contoh paksa CPU: set XRAY_DEVICE=cpu
PERANGKAT = os.environ.get("XRAY_DEVICE") or None
WARNA_KELAS = [(0, 0, 255), (0, 140, 255), (255, 0, 180), (0, 200, 0), (255, 120, 0), (200, 200, 0)]
NAMA_INDONESIA = {"Gun": "Pistol", "Knife": "Pisau", "Pliers": "Tang", "Scissors": "Gunting", "Wrench": "Kunci pas"}

__all__ = ["ATURAN_DEFAULT", "BOBOT_DEFAULT", "NAMA_INDONESIA", "apakah_grayscale", "baca_gambar", "deteksi",
           "gambar_hasil", "muat_aturan", "muat_info_model", "muat_model"]


def muat_aturan(path: Path = ATURAN_DEFAULT) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["aturan"]


def muat_info_model(bobot: Path = BOBOT_DEFAULT) -> dict:
    f = Path(bobot).with_name("info_model.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def cpu_efektif() -> int:
    """Jumlah inti CPU yang benar-benar boleh dipakai.

    Di server berbasis kontainer (mis. Streamlit Community Cloud), os.cpu_count() bisa melaporkan semua inti
    mesin induk, padahal kontainer hanya mendapat jatah 1-2 inti. Terlalu banyak thread justru memperlambat.
    """
    try:  # cgroup v2
        kuota, periode = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if kuota != "max":
            return max(1, int(int(kuota) / int(periode)))
    except Exception:
        pass
    try:  # cgroup v1
        kuota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        periode = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if kuota > 0:
            return max(1, kuota // periode)
    except Exception:
        pass
    return os.cpu_count() or 1


def muat_model(bobot: Path = BOBOT_DEFAULT):
    """Muat YOLO/RT-DETR. Bila model A adalah E3, kelas atensi diambil dari xray_common/material_prior.py."""
    import torch
    from ultralytics import RTDETR, YOLO

    if not Path(bobot).exists():
        raise FileNotFoundError(f"Bobot model A belum ada: {bobot}.")
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(cpu_efektif(), 8)))
    ck = torch.load(str(bobot), map_location="cpu", weights_only=False)
    jenis = type(ck.get("ema") or ck.get("model")).__name__
    return RTDETR(str(bobot)) if "RTDETR" in jenis else YOLO(str(bobot))


def baca_gambar(data: bytes) -> np.ndarray:
    """Decode bytes unggahan menjadi gambar BGR; error yang jelas bila rusak."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("File tidak bisa dibaca sebagai gambar (rusak atau format tidak didukung).")
    if img.dtype != np.uint8:  # mis. PNG 16-bit
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, int(img.max())))
    return img


def deteksi(model, img_bgr: np.ndarray, aturan: dict, conf: float = 0.25, imgsz: int = 640) -> dict:
    """Preprocessing beku -> prediksi -> koordinat dikembalikan ke gambar asli."""
    masuk, info = terapkan(img_bgr, aturan)
    t0 = time.perf_counter()
    r = model.predict(masuk, imgsz=imgsz, conf=conf, verbose=False, device=PERANGKAT)[0]
    waktu_ms = (time.perf_counter() - t0) * 1000
    b = r.boxes
    xyxy = kembalikan_koordinat(b.xyxy.cpu().numpy(), info) if len(b) else np.zeros((0, 4))
    kelas = b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)
    skor = b.conf.cpu().numpy() if len(b) else np.zeros(0)
    names = r.names
    daftar = [{"kelas": names[int(k)], "confidence": round(float(c), 3), "x1": int(x[0]), "y1": int(x[1]), "x2": int(x[2]),
               "y2": int(x[3]), "_id": int(k)} for x, k, c in zip(xyxy, kelas, skor)]
    daftar.sort(key=lambda d: -d["confidence"])
    ids = [d.pop("_id") for d in daftar]  # urutan kelas mengikuti urutan deteksi yang sudah diurutkan
    return {"deteksi": daftar, "ada_barang_terlarang": len(daftar) > 0, "waktu_inferensi_ms": waktu_ms,
            "speed_ultralytics_ms": r.speed, "info_preprocessing": info, "kelas_ids": ids}


def gambar_hasil(img_bgr: np.ndarray, hasil: dict) -> np.ndarray:
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    if out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    tebal = max(2, int(round(max(out.shape[:2]) / 400)))
    skala = max(0.5, max(out.shape[:2]) / 1200)
    for d, k in zip(hasil["deteksi"], hasil["kelas_ids"]):
        w = WARNA_KELAS[k % len(WARNA_KELAS)]
        cv2.rectangle(out, (d["x1"], d["y1"]), (d["x2"], d["y2"]), w, tebal)
        teks = f"{d['kelas']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, 1)
        y0 = max(d["y1"], th + 6)
        cv2.rectangle(out, (d["x1"], y0 - th - 6), (d["x1"] + tw + 6, y0), w, -1)
        cv2.putText(out, teks, (d["x1"] + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, skala, (255, 255, 255), 1, cv2.LINE_AA)
    return out
