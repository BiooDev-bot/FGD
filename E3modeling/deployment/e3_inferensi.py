"""Inferensi E3 untuk aplikasi Streamlit (Flow FGD Tahap 5: D2 preprocessing sama, D3 inferensi).

Alur: gambar unggahan -> aturan preprocessing BEKU (stretch 640x640 -> potong margin putih) -> model E3 (imgsz 960)
-> koordinat kotak dikembalikan ke gambar asli. Selain kotak, modul ini bisa menampilkan dua hal khas E3:
peta prior material (apa yang "dilihat" kacamata berwarna) dan peta atensi spasial di P3/P4.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from e3lib.material_prior import NAMA_PRIOR, modul_atensi, prior_material, rekam_peta_atensi
from e3lib.preprocess import apakah_grayscale, kembalikan_koordinat, terapkan

FOLDER = Path(__file__).resolve().parent
BOBOT = FOLDER / "weights" / "model_E3_sixray.pt"
INFO_MODEL = FOLDER / "weights" / "info_model.json"
ATURAN = FOLDER / "preprocessing_beku.json"
CONF_MIN = 0.05  # deteksi dihitung sekali pada ambang terendah slider, lalu disaring di aplikasi

NAMA_ID = {"Gun": "Pistol", "Knife": "Pisau", "Pliers": "Tang", "Scissors": "Gunting", "Wrench": "Kunci pas"}
IKON = {"Gun": "🔫", "Knife": "🔪", "Pliers": "🗜️", "Scissors": "✂️", "Wrench": "🔧"}
WARNA_HEX = {"Gun": "#EF4444", "Knife": "#F59E0B", "Pliers": "#3B82F6", "Scissors": "#D946EF", "Wrench": "#22C55E"}
WARNA_BGR = {k: tuple(int(v.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0)) for k, v in WARNA_HEX.items()}
_KUNCI = threading.Lock()  # model dipakai bersama semua sesi; forward atensi mengubah atribut modul sementara


def perangkat() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def cpu_efektif() -> int:
    """Jumlah CPU yang benar-benar boleh dipakai (container Streamlit Cloud membatasi lewat cgroup)."""
    try:
        isi = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if isi[0] != "max":
            return max(1, int(int(isi[0]) / int(isi[1])))
    except Exception:
        pass
    return max(1, min(os.cpu_count() or 1, 8))


def muat_aturan(path: Path = ATURAN) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["aturan"]


def muat_info(path: Path = INFO_MODEL) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def muat_model(bobot: Path = BOBOT):
    """Muat E3 (butuh paket e3lib di folder ini) + pemanasan sekali agar gambar pertama tidak lambat."""
    from ultralytics import YOLO

    if perangkat() == "cpu":
        torch.set_num_threads(cpu_efektif())
    model = YOLO(str(bobot))
    model.predict(np.full((640, 640, 3), 255, np.uint8), imgsz=int(muat_info().get("imgsz", 960)), conf=0.5,
                  verbose=False, device=perangkat())
    return model


def baca_gambar(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("file tidak bisa dibaca sebagai gambar (rusak atau bukan JPG/PNG/BMP)")
    if min(img.shape[:2]) < 32:
        raise ValueError(f"gambar terlalu kecil ({img.shape[1]}x{img.shape[0]} piksel)")
    return img


def deteksi(model, img_bgr: np.ndarray, aturan: dict, imgsz: int = 960, conf: float = CONF_MIN) -> dict:
    """Preprocessing beku -> prediksi -> kotak di koordinat gambar asli (diurutkan dari confidence tertinggi)."""
    masuk, info = terapkan(img_bgr, aturan)
    with _KUNCI:
        t0 = time.perf_counter()
        r = model.predict(masuk, imgsz=imgsz, conf=conf, verbose=False, device=perangkat())[0]
        ms = (time.perf_counter() - t0) * 1000
    b = r.boxes
    xyxy = kembalikan_koordinat(b.xyxy.cpu().numpy(), info) if len(b) else np.zeros((0, 4))
    daftar = []
    for (x1, y1, x2, y2), k, c in zip(xyxy, b.cls.cpu().numpy().astype(int) if len(b) else [], b.conf.cpu().numpy() if len(b) else []):
        kelas = r.names[int(k)]
        daftar.append({"kelas": kelas, "nama": NAMA_ID.get(kelas, kelas), "confidence": round(float(c), 3),
                       "x1": int(round(x1)), "y1": int(round(y1)), "x2": int(round(x2)), "y2": int(round(y2))})
    daftar.sort(key=lambda d: -d["confidence"])
    return {"deteksi": daftar, "waktu_ms": ms, "info": info, "grayscale": bool(apakah_grayscale(img_bgr)),
            "ukuran": [int(img_bgr.shape[1]), int(img_bgr.shape[0])]}


def saring(hasil: dict, conf: float) -> list[dict]:
    return [d for d in hasil["deteksi"] if d["confidence"] >= conf]


def gambar_hasil(img_bgr: np.ndarray, deteksi_list: list[dict]) -> np.ndarray:
    """Kotak berwarna per kelas + label (nama Indonesia + confidence). Tebal garis menyesuaikan ukuran gambar."""
    out = img_bgr.copy()
    s = max(1.0, max(out.shape[:2]) / 700)
    tebal, skala = int(round(2 * s)), 0.55 * s
    for d in sorted(deteksi_list, key=lambda d: d["confidence"]):
        w = WARNA_BGR.get(d["kelas"], (0, 0, 255))
        cv2.rectangle(out, (d["x1"], d["y1"]), (d["x2"], d["y2"]), w, tebal)
        teks = f"{d['nama']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, max(1, tebal // 2))
        y0 = max(d["y1"], th + 8)
        cv2.rectangle(out, (d["x1"], y0 - th - 8), (d["x1"] + tw + 8, y0), w, -1)
        cv2.putText(out, teks, (d["x1"] + 4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, skala, (255, 255, 255), max(1, tebal // 2), cv2.LINE_AA)
    return out


def _tensor_rgb(img_bgr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255.0


def peta_material(masuk_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Empat peta prior material (organik, campuran, logam, padat) sebagai grid 2x2 + porsi area tiap material."""
    p = prior_material(_tensor_rgb(masuk_bgr))[0].numpy()
    isi = (_tensor_rgb(masuk_bgr)[0].min(0).values < 0.92).numpy()
    h, w = masuk_bgr.shape[:2]
    peta_warna = [cv2.COLORMAP_AUTUMN, cv2.COLORMAP_SUMMER, cv2.COLORMAP_OCEAN, cv2.COLORMAP_BONE]
    panel = []
    for c in range(4):
        v = np.clip(p[c] / max(0.35, float(p[c].max())), 0, 1)
        cm = cv2.applyColorMap((v * 255).astype(np.uint8), peta_warna[c])
        if c in (2, 3):  # logam/padat: buat nilai tinggi = terang agar mudah dilihat
            cm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cm[~isi] = (cm[~isi] * 0.15).astype(np.uint8)
        cv2.rectangle(cm, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.putText(cm, NAMA_PRIOR[c], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        panel.append(cm)
    grid = np.vstack([np.hstack(panel[:2]), np.hstack(panel[2:])])
    n_isi = max(int(isi.sum()), 1)
    porsi = {NAMA_PRIOR[c]: float(((p[c] > 0.15) & isi).sum() / n_isi) for c in range(4)}
    return grid, porsi


def peta_atensi(model, masuk_bgr: np.ndarray, imgsz: int = 960, tepi: int = 3) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """Peta atensi spasial E3 di P3 dan P4 pada skala MUTLAK 0-1 (merah = 1, biru = 0), ditumpuk di atas gambar.

    Skala mutlak dipakai agar selisih yang sangat kecil tidak tampak seperti sorotan. Selain peta, dikembalikan
    ringkasan per lokasi: γ, persentil 5/95 peta spasial di bagian dalam peta (tanpa ``tepi`` sel terluar yang
    terpengaruh padding konvolusi), dan faktor skala channel efektif 1 + γ·A_channel·rata2(A_spasial)
    (1 = fitur tidak berubah, < 1 = diredam, > 1 = diperkuat). Sama dengan ukuran di notebook bagian 3.7.
    """
    from ultralytics.data.augment import LetterBox

    net = model.model
    dev = next(net.parameters()).device
    h0, w0 = masuk_bgr.shape[:2]
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)(image=masuk_bgr)
    r = min(imgsz / h0, imgsz / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
    x = _tensor_rgb(lb).to(dev)
    with _KUNCI, torch.no_grad():
        rekam_peta_atensi(net, True)
        try:
            net.eval()
            net(x.half() if next(net.parameters()).dtype == torch.float16 else x)
            peta = [(n, m.peta_terakhir["spasial"][0, 0].numpy(), m.peta_terakhir["channel"], m.peta_terakhir["gamma"])
                    for n, m in modul_atensi(net)]
        finally:
            rekam_peta_atensi(net, False)
    hasil, info = [], {}
    for n, pm, ch, g in peta:
        nama = "P3 (stride 8)" if n.endswith("16") else "P4 (stride 16)"
        besar = cv2.resize(pm, (imgsz, imgsz), interpolation=cv2.INTER_CUBIC)[py:py + nh, px:px + nw]
        besar = np.clip(cv2.resize(besar, (w0, h0)), 0.0, 1.0)
        heat = cv2.applyColorMap((besar * 255).astype(np.uint8), cv2.COLORMAP_JET)
        hasil.append((nama, cv2.addWeighted(masuk_bgr, 0.55, heat, 0.45, 0)))
        dalam = pm[tepi:-tepi, tepi:-tepi] if min(pm.shape) > 2 * tepi else pm
        faktor = 1 + g * (ch[0].numpy() if ch is not None else np.ones(1)) * float(pm.mean())
        info[nama] = {"gamma": float(g), "spasial_p5": float(np.percentile(dalam, 5)),
                      "spasial_p95": float(np.percentile(dalam, 95)), "faktor_min": float(faktor.min()),
                      "faktor_median": float(np.median(faktor)), "faktor_maks": float(faktor.max())}
    return hasil, info
