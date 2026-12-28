#!/usr/bin/env python3
"""Анализ учебных записей .bcrx для ЛР1 и ЛР2 (2026).

Формат .bcrx: ZIP-контейнер с header.xml и N_0.rec на каждый канал;
каждый .rec — поток DEFLATE (zlib, wbits = -15) из float32 little-endian.
Каналы: fr1, fr2, bk1, bk2 (ЭЭГ), ECG (1000 Гц), HR, PPG, SpO2 (250 Гц).

Запуск из корня репозитория:
    python3 Скрипты/анализ_ЛР1_ЛР2.py

Вход:
    ЛР1/Данные/*.bcrx, ЛР2/Данные/*.bcrx
Выход:
    ЛР1/Результаты/результаты_ЛР1.json, результаты_ЛР1.csv, рисунки/*.png
    ЛР2/Результаты/результаты_ЛР2.json, результаты_ЛР2.csv, рисунки/*.png

Данные ЛР1/ЛР2 — учебные записи, а не
клинические измерения пациентов.
"""
from __future__ import annotations

import csv
import itertools
import json
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy import signal
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
LAB1_DATA = ROOT / "ЛР1" / "Данные"
LAB1_RES = ROOT / "ЛР1" / "Результаты"
LAB1_FIG = LAB1_RES / "рисунки"
LAB2_DATA = ROOT / "ЛР2" / "Данные"
LAB2_RES = ROOT / "ЛР2" / "Результаты"
LAB2_FIG = LAB2_RES / "рисунки"

NAMES = ["fr1", "fr2", "bk1", "bk2", "ECG", "HR", "PPG", "SpO2"]
EEG_CH = ["fr1", "fr2", "bk1", "bk2"]
DATA_TYPE = "учебные записи"
STAGES = ["фон", "раннее_0_2", "позднее"]
STAGE_LABELS = ["До нагрузки", "0–2 мин", "Позднее"]

FIGW = 6.55  # ширина рисунка, дюймы (около 16,6 см при вставке в DOCX)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.4,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "lines.linewidth": 0.9,
})

# Цвета, близкие к оформлению примера 2026 года
C_BLUE = "#1f5fa8"
C_GREEN = "#1b7f4d"
C_RED = "#a93226"
C_PURPLE = "#6a4c93"
C_ECG = "#b03a2e"
C_PPG = "#5b4bb7"
C_ALPHA = "#d5e8d4"
C_BETA = "#dbe9f6"


# ---------------------------------------------------------------------------
# Загрузка и базовая обработка сигналов (алгоритмы ЛР1/ЛР2)
# ---------------------------------------------------------------------------

def load(path: Path):
    """Распаковать .bcrx: метаданные header.xml и восемь временных рядов."""
    z = zipfile.ZipFile(path)
    import xml.etree.ElementTree as ET
    root = ET.fromstring(z.read("header.xml"))
    meta = {
        "start": root.findtext("RecordingStartTime"),
        "missing_packets": int(root.findtext("MissingPacketCount") or 0),
        "total_packets": int(root.findtext("TotalPackets") or 0),
    }
    out = {}
    for i, n in enumerate(NAMES):
        out[n] = np.frombuffer(
            zlib.decompress(z.read(f"{i}_0.rec"), -15), dtype="<f4"
        ).astype(np.float64)
    return out, meta


def bp(x, fs, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def ecg_peaks(x, fs, t0, t1):
    a, b = int(t0 * fs), int(t1 * fs)
    f = bp(x[a:b], fs, 5, 20)
    thr = np.percentile(np.abs(f), 99) * 0.35
    peaks, _ = signal.find_peaks(
        f, height=thr, distance=int(0.35 * fs), prominence=thr * 0.5
    )
    return (peaks + a) / fs


def ppg_peaks(x, fs, t0, t1):
    a, b = int(t0 * fs), int(t1 * fs)
    f = bp(x[a:b], fs, 0.5, 8)
    peaks, _ = signal.find_peaks(
        f, distance=int(0.30 * fs), prominence=np.std(f)
    )
    return (peaks + a) / fs


def clean_rr(rr):
    rr = np.asarray(rr, float)
    m = (rr >= 0.35) & (rr <= 1.6)
    out, excl = rr[m], int((~m).sum())
    for _ in range(2):
        if len(out) < 10:
            break
        med = np.array([np.median(out[max(0, i - 5):i + 6]) for i in range(len(out))])
        keep = np.abs(out - med) < 0.25 * med
        excl += int((~keep).sum())
        out = out[keep]
    return out, excl


def hrv(rr_sec, detrend=False):
    """RR в секундах -> показатели в мс и мс^2 (ULF на коротких отрезках не оценивается)."""
    v = np.asarray(rr_sec) * 1000.0
    if detrend and len(v) > 10:
        t = np.arange(len(v))
        c = np.polyfit(t, v, 1)
        vd = v - np.polyval(c, t) + np.mean(v)
    else:
        vd = v.copy()
    o = {
        "n_rr": int(len(v)),
        "hr_bpm": float(60000 / np.mean(v)),
        "sdnn_ms": float(np.std(vd, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(vd) ** 2))),
        "pnn50_pct": float(np.mean(np.abs(np.diff(vd)) > 50) * 100),
    }
    # тахограмма, интерполированная к 4 Гц
    tt_rr = np.concatenate([[0], np.cumsum(vd) / 1000.0])
    yy_rr = np.concatenate([[vd[0]], vd])
    tt = np.arange(0, tt_rr[-1], 0.25)
    y = np.interp(tt, tt_rr, yy_rr)
    y = y - y.mean()
    win = np.hanning(len(y))
    U = np.sum(win ** 2)
    spec = np.fft.rfft(y * win)
    fr = np.fft.rfftfreq(len(y), 0.25)
    psd = (np.abs(spec) ** 2) / (4.0 * U)

    def band(lo, hi):
        m = (fr >= lo) & (fr < hi)
        return float(np.trapezoid(psd[m], fr[m])) if m.sum() > 1 else 0.0

    o["ulf_ms2"] = band(0, 0.003)
    o["vlf_ms2"] = band(0.003, 0.04)
    o["lf_ms2"] = band(0.04, 0.15)
    o["hf_ms2"] = band(0.15, 0.40)
    o["tp_star_ms2"] = o["vlf_ms2"] + o["lf_ms2"] + o["hf_ms2"]
    o["lf_hf"] = float(o["lf_ms2"] / o["hf_ms2"]) if o["hf_ms2"] > 0 else None
    for k in ("vlf", "lf", "hf"):
        o[k + "_pct"] = (
            float(o[k + "_ms2"] / o["tp_star_ms2"] * 100)
            if o["tp_star_ms2"] > 0 else None
        )
    # Индекс напряжения: гистограмма 50 мс, Mo и MxDMn в секундах, AMo в %
    hist, edges = np.histogram(
        vd / 1000.0,
        bins=np.arange(np.floor(vd.min() / 50) * 0.05, vd.max() / 1000 + 0.05, 0.05),
    )
    i = int(np.argmax(hist))
    amo = hist.max() / len(vd) * 100
    mo = (edges[i] + edges[i + 1]) / 2
    mx = (vd.max() - vd.min()) / 1000
    o["baevsky_si"] = float(amo / (2 * mo * mx)) if mx > 0 else None
    o["amo_pct"] = float(amo)
    o["mo_ms"] = float(mo * 1000)
    o["mxdmn_ms"] = float(mx * 1000)
    return o


def eeg_band_powers(data, t0, t1):
    fs = 1000
    per, spectra = {}, {}
    for ch in EEG_CH:
        seg = bp(data[ch][int(t0 * fs):int(t1 * fs)] * 1e6, fs, 0.5, 40)
        win = int(4 * fs)
        rms = [np.sqrt(np.mean(seg[s:s + win] ** 2))
               for s in range(0, len(seg) - win + 1, win)]
        med = np.median(rms)
        powers, psds, frs = [], [], None
        for s in range(0, len(seg) - win + 1, win):
            w = seg[s:s + win]
            if np.sqrt(np.mean(w ** 2)) > max(2.5 * med, med + 30):
                continue
            frs, px = signal.welch(w - w.mean(), fs, nperseg=int(2 * fs))
            psds.append(px)

            def band(lo, hi):
                m = (frs >= lo) & (frs < hi)
                return float(np.trapezoid(px[m], frs[m]))

            powers.append([band(0.5, 4), band(4, 8), band(8, 13),
                           band(14, 30), band(30, 40)])
        if powers:
            p = np.median(powers, axis=0)
            mspec = np.median(psds, axis=0)
            m = (frs >= 8) & (frs <= 13)
            per[ch] = {
                "delta": float(p[0]), "theta": float(p[1]),
                "alpha": float(p[2]), "beta": float(p[3]),
                "gamma": float(p[4]), "ratio": float(p[2] / p[3]),
                "n_windows_clean": len(powers),
                "n_windows_total": len(rms),
                "rms_median_uv": float(med),
                "alpha_peak_hz": float(frs[m][np.argmax(mspec[m])]),
            }
            spectra[ch] = (frs, mspec)
    ratios = [v["ratio"] for v in per.values()]
    return {
        "channels": per,
        "mean_ratio": float(np.mean(ratios)) if ratios else None,
        "sum_ratio": float(
            sum(v["alpha"] for v in per.values()) /
            sum(v["beta"] for v in per.values())
        ) if per else None,
    }, spectra


def spo2_stats(x, t0, t1, fs=250):
    s = x[int(t0 * fs):int(t1 * fs)]
    s = s[(s >= 70) & (s <= 100)]
    return {
        "mean": float(np.mean(s)), "sd": float(np.std(s)),
        "min": float(np.min(s)), "max": float(np.max(s)), "n": int(len(s)),
    }


def cardio(data, src, t0, t1, detrend=False):
    fs = 1000 if src == "ECG" else 250
    peaks = (
        ecg_peaks(data[src], fs, t0, t1) if src == "ECG"
        else ppg_peaks(data[src], fs, t0, t1)
    )
    rr, excl = clean_rr(np.diff(peaks))
    h = hrv(rr, detrend)
    h.update({"n_peaks": int(len(peaks)), "n_rr_excluded": int(excl)})
    return h, peaks


def friedman_exact(rows):
    """rows: список по испытуемым из значений по k этапам; p точно перестановками."""
    X = np.array(rows, float)
    n, k = X.shape
    ranks = np.array([stats.rankdata(r) for r in X])

    def chi2(R):
        R = np.asarray(R, float)
        return 12 / (n * k * (k + 1)) * np.sum(R.sum(axis=0) ** 2) - 3 * n * (k + 1)

    obs = chi2(ranks)
    cnt = 0
    tot = 0
    perms = list(itertools.permutations(range(k)))
    for perm in itertools.product(range(6), repeat=n):
        Rp = ranks.copy()
        for i, p in enumerate(perm):
            Rp[i] = ranks[i][list(perms[p])]
        tot += 1
        if chi2(Rp) >= obs - 1e-12:
            cnt += 1
    return float(obs), cnt / tot


def squat_bounds(data):
    """Начало/конец приседаний: RMS 1 с канала bk1 > 50 мкВ после 100 с."""
    n = len(data["bk1"]) // 1000
    rms = np.array([
        np.sqrt(np.mean((data["bk1"][s * 1000:(s + 1) * 1000] * 1e6) ** 2))
        for s in range(n)
    ])
    idx = np.where(rms[100:] > 50)[0] + 100
    return int(idx.min()), int(idx.max()) + 1


def participants(folder: Path):
    return [(p.stem, p) for p in sorted(folder.glob("*.bcrx"))]


def ru(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{float(x):.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Расчёт показателей ЛР1 и ЛР2 (численно совпадает с исходным анализом 2026)
# ---------------------------------------------------------------------------

def analyze():
    lab1, lab1_stats, lab2, lab2_stats = {}, {}, {}, {}
    ctx = {"lab1_spectra": {}, "lab1_rr": {}, "lab1_peaks": {},
           "lab1_data": {}, "lab2_data": {}, "lab2_rr": {}}

    for name, path in participants(LAB1_DATA):
        d, meta = load(path)
        dur = len(d["ECG"]) / 1000
        eeg, spectra = eeg_band_powers(d, 3, dur - 3)
        ecg_h, ecg_pk = cardio(d, "ECG", 3, dur - 3)
        ppg_h, ppg_pk = cardio(d, "PPG", 3, dur - 3)
        rr_ecg, _ = clean_rr(np.diff(ecg_pk))
        lab1[name] = {
            "file": path.name, "meta": meta, "duration_s": dur,
            "window_s": [3, dur - 3], "eeg": eeg,
            "hr_ecg": ecg_h, "hr_ppg": ppg_h,
            "spo2": spo2_stats(d["SpO2"], 3, dur - 3),
            "hr_pulse_median": float(np.median(d["HR"][750:-750])),
        }
        ctx["lab1_spectra"][name] = spectra
        ctx["lab1_rr"][name] = rr_ecg
        ctx["lab1_peaks"][name] = (ecg_pk, ppg_pk)
        ctx["lab1_data"][name] = d

    names = list(lab1)
    diffs = [lab1[n]["hr_ecg"]["hr_bpm"] - lab1[n]["hr_ppg"]["hr_bpm"] for n in names]
    lab1_stats.update({
        "hr_diff_ecg_minus_ppg": [float(x) for x in diffs],
        "hr_diff_mean": float(np.mean(diffs)),
        "hr_diff_max_abs": float(np.max(np.abs(diffs))),
        "hr_corr_r": float(np.corrcoef(
            [lab1[n]["hr_ecg"]["hr_bpm"] for n in names],
            [lab1[n]["hr_ppg"]["hr_bpm"] for n in names])[0, 1]),
        "sdnn_corr_r": float(np.corrcoef(
            [lab1[n]["hr_ecg"]["sdnn_ms"] for n in names],
            [lab1[n]["hr_ppg"]["sdnn_ms"] for n in names])[0, 1]),
    })

    for name, path in participants(LAB2_DATA):
        d, meta = load(path)
        dur = len(d["ECG"]) / 1000
        s0, s1 = squat_bounds(d)
        stages = {
            "фон": (3, 120),
            "раннее_0_2": (s1, s1 + 120),
            "позднее": (s1 + 120, dur - 3),
        }
        entry = {
            "file": path.name, "meta": meta, "duration_s": dur,
            "squat_s": [s0, s1],
            "stages_window_s": {k: list(v) for k, v in stages.items()},
            "data": {},
        }
        ctx["lab2_rr"][name] = {}
        for stg, (t0, t1) in stages.items():
            eeg, _ = eeg_band_powers(d, t0, t1)
            ecg_h, ecg_pk = cardio(d, "ECG", t0, t1, detrend=True)
            ppg_h, _ = cardio(d, "PPG", t0, t1, detrend=True)
            # Все этапы ЛР2 короче 300 с, поэтому VLF и TP* не оцениваются,
            # а доли VLF/LF/HF в TP* не приводятся.
            for h in (ecg_h, ppg_h):
                for key in ("vlf_ms2", "tp_star_ms2", "vlf_pct", "lf_pct", "hf_pct"):
                    h[key] = None
            rr, _ = clean_rr(np.diff(ecg_pk))
            ctx["lab2_rr"][name][stg] = rr
            entry["data"][stg] = {
                "eeg": eeg, "hr_ecg": ecg_h, "hr_ppg": ppg_h,
                "spo2": spo2_stats(d["SpO2"], t0, t1),
                "hr_pulse_median": float(np.median(d["HR"][int(t0 * 250):int(t1 * 250)])),
            }
        # Проба Руфье (ФПГ; окна как в примере): P1 105–120, P2 s1..s1+15, P3 s1+45..s1+60
        cnt = lambda a, b: int(len(ppg_peaks(d["PPG"], 250, a, b)))
        cnt_e = lambda a, b: int(len(ecg_peaks(d["ECG"], 1000, a, b)))
        p1, p2, p3 = cnt(105, 120), cnt(s1, s1 + 15), cnt(s1 + 45, s1 + 60)
        p1e, p2e, p3e = cnt_e(105, 120), cnt_e(s1, s1 + 15), cnt_e(s1 + 45, s1 + 60)
        hr1min, _ = cardio(d, "ECG", s1, s1 + 60)
        entry["ruffier"] = {
            "p1": p1, "p2": p2, "p3": p3,
            "ri": (4 * (p1 + p2 + p3) - 200) / 10,
            "p1_ecg": p1e, "p2_ecg": p2e, "p3_ecg": p3e,
            "hr_first_min_ecg": hr1min["hr_bpm"],
            "delta_hr_pct": (hr1min["hr_bpm"] / entry["data"]["фон"]["hr_ecg"]["hr_bpm"] - 1) * 100,
        }
        lab2[name] = entry
        ctx["lab2_data"][name] = d

    names2 = list(lab2)
    for key, getter in [
        ("alpha_beta", lambda e, s: e["data"][s]["eeg"]["mean_ratio"]),
        ("hr_ecg", lambda e, s: e["data"][s]["hr_ecg"]["hr_bpm"]),
        ("sdnn_ecg", lambda e, s: e["data"][s]["hr_ecg"]["sdnn_ms"]),
        ("rmssd_ecg", lambda e, s: e["data"][s]["hr_ecg"]["rmssd_ms"]),
        ("si_ecg", lambda e, s: e["data"][s]["hr_ecg"]["baevsky_si"]),
        ("spo2_mean", lambda e, s: e["data"][s]["spo2"]["mean"]),
    ]:
        rows = [[getter(lab2[n], s) for s in STAGES] for n in names2]
        chi2v, p = friedman_exact(rows)
        lab2_stats[key] = {"chi2": chi2v, "p_exact": p, "rows": rows}

    return lab1, lab1_stats, lab2, lab2_stats, ctx


def _num(x, nd):
    return "" if x is None else round(float(x), nd)


def save_results(lab1, lab1_stats, lab2, lab2_stats):
    LAB1_RES.mkdir(parents=True, exist_ok=True)
    LAB2_RES.mkdir(parents=True, exist_ok=True)
    LAB1_FIG.mkdir(parents=True, exist_ok=True)
    LAB2_FIG.mkdir(parents=True, exist_ok=True)

    out1 = {
        "meta": {
            "лабораторная_работа": "ЛР1",
            "тип_данных": DATA_TYPE,
            "дата_записей": "2026-10-07",
            "участников": len(lab1),
            "единицы": "ЧСС — уд/мин; SDNN, RMSSD — мс; спектральные мощности — мс²; SpO₂ — %.",
        },
        "participants": lab1,
        "stats": lab1_stats,
    }
    out2 = {
        "meta": {
            "лабораторная_работа": "ЛР2",
            "тип_данных": DATA_TYPE,
            "дата_записей": "2026-10-28",
            "участников": len(lab2),
            "единицы": "ЧСС — уд/мин; SDNN, RMSSD — мс; спектральные мощности — мс²; SpO₂ — %.",
            "примечание_ВСР": "VLF и TP* не оцениваются: длительность всех этапов меньше 300 с; "
                              "RR на всех трёх этапах освобождены от линейного тренда.",
        },
        "participants": lab2,
        "stats": lab2_stats,
    }
    (LAB1_RES / "результаты_ЛР1.json").write_text(
        json.dumps(out1, ensure_ascii=False, indent=1), encoding="utf-8")
    (LAB2_RES / "результаты_ЛР2.json").write_text(
        json.dumps(out2, ensure_ascii=False, indent=1), encoding="utf-8")

    with (LAB1_RES / "результаты_ЛР1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["испытуемый", "тип_данных", "длительность_с", "начало_записи",
                    "alpha_beta_среднее", "alpha_beta_сумма",
                    "ЧСС_ЭКГ", "SDNN_ЭКГ", "RMSSD_ЭКГ", "pNN50_ЭКГ", "HF_ЭКГ", "LF_ЭКГ",
                    "VLF_ЭКГ", "LFHF_ЭКГ", "TP_ЭКГ", "ИН_ЭКГ",
                    "ЧСС_ФПГ", "SDNN_ФПГ", "RMSSD_ФПГ", "pNN50_ФПГ", "HF_ФПГ", "LF_ФПГ",
                    "VLF_ФПГ", "LFHF_ФПГ", "TP_ФПГ", "ИН_ФПГ",
                    "SpO2_среднее", "SpO2_SD", "SpO2_мин", "SpO2_макс"])
        for nm, e in lab1.items():
            ecg, ppg, sp = e["hr_ecg"], e["hr_ppg"], e["spo2"]
            w.writerow([nm, DATA_TYPE, e["duration_s"], e["meta"]["start"],
                        _num(e["eeg"]["mean_ratio"], 3), _num(e["eeg"]["sum_ratio"], 3),
                        _num(ecg["hr_bpm"], 1), _num(ecg["sdnn_ms"], 1), _num(ecg["rmssd_ms"], 1),
                        _num(ecg["pnn50_pct"], 1), int(round(ecg["hf_ms2"])), int(round(ecg["lf_ms2"])),
                        int(round(ecg["vlf_ms2"])), _num(ecg["lf_hf"], 2), int(round(ecg["tp_star_ms2"])),
                        _num(ecg["baevsky_si"], 1),
                        _num(ppg["hr_bpm"], 1), _num(ppg["sdnn_ms"], 1), _num(ppg["rmssd_ms"], 1),
                        _num(ppg["pnn50_pct"], 1), int(round(ppg["hf_ms2"])), int(round(ppg["lf_ms2"])),
                        int(round(ppg["vlf_ms2"])), _num(ppg["lf_hf"], 2), int(round(ppg["tp_star_ms2"])),
                        _num(ppg["baevsky_si"], 1),
                        _num(sp["mean"], 2), _num(sp["sd"], 2), _num(sp["min"], 0), _num(sp["max"], 0)])

    with (LAB2_RES / "результаты_ЛР2.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["испытуемый", "тип_данных", "этап", "окно_с", "alpha_beta",
                    "ЧСС_ЭКГ", "SDNN_ЭКГ", "RMSSD_ЭКГ", "pNN50_ЭКГ", "HF_ЭКГ", "LF_ЭКГ",
                    "LFHF_ЭКГ", "ИН_ЭКГ", "ЧСС_ФПГ", "SDNN_ФПГ", "ИН_ФПГ",
                    "SpO2_среднее", "SpO2_SD"])
        for nm, e in lab2.items():
            for stg in STAGES:
                d = e["data"][stg]
                ecg, ppg, sp = d["hr_ecg"], d["hr_ppg"], d["spo2"]
                t0, t1 = e["stages_window_s"][stg]
                w.writerow([nm, DATA_TYPE, stg, f"{t0}-{t1}", _num(d["eeg"]["mean_ratio"], 3),
                            _num(ecg["hr_bpm"], 1), _num(ecg["sdnn_ms"], 1), _num(ecg["rmssd_ms"], 1),
                            _num(ecg["pnn50_pct"], 1), int(round(ecg["hf_ms2"])), int(round(ecg["lf_ms2"])),
                            _num(ecg["lf_hf"], 2), _num(ecg["baevsky_si"], 1),
                            _num(ppg["hr_bpm"], 1), _num(ppg["sdnn_ms"], 1), _num(ppg["baevsky_si"], 1),
                            _num(sp["mean"], 2), _num(sp["sd"], 2)])


# ---------------------------------------------------------------------------
# Общие помощники построения рисунков
# ---------------------------------------------------------------------------

def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _suptitle(fig, text, top=0.925):
    if fig.get_layout_engine() is not None:
        fig.get_layout_engine().set(rect=(0, 0, 1, top))
    fig.suptitle(text, fontsize=9.3, fontweight="bold", y=0.995, va="top")


def _r_peaks_and_wave(x, fs, w0, w1):
    """R-пики в окне [w0, w1] и отфильтрованная ЭКГ (5–20 Гц) по всей записи."""
    f = bp(x, fs, 5, 20)
    a, b = int(w0 * fs), int(w1 * fs)
    thr = np.percentile(np.abs(f[a:b]), 99) * 0.35
    pk, _ = signal.find_peaks(
        f[a:b], height=thr, distance=int(0.35 * fs), prominence=thr * 0.5)
    return (pk + a) / fs, f


def _ppg_after_r(ppg, r_times, fs=250, lo=0.08, hi=0.45):
    """Максимум ФПГ после каждого R-зубца (в пределах 80–450 мс)."""
    f = bp(ppg, fs, 0.5, 8)
    pulses, ptts = [], []
    for r in r_times:
        i0, i1 = int((r + lo) * fs), int((r + hi) * fs)
        if i1 >= len(f):
            continue
        j = i0 + int(np.argmax(f[i0:i1]))
        pulses.append(j / fs)
        ptts.append((j / fs - r) * 1000.0)
    return np.array(pulses), np.array(ptts), f


def _sync_record_figure(data_path, out_path, w0, w1, ylim_eeg, title_text):
    """Шестипанельная синхронная запись: 4 канала ЭЭГ, ЭКГ с R-зубцами, ФПГ."""
    d, _ = load(data_path)
    fig, axes = plt.subplots(
        6, 1, figsize=(FIGW, 5.55), sharex=True, layout="constrained",
        gridspec_kw={"hspace": 0.12})
    t = np.arange(int(w0 * 1000), int(w1 * 1000)) / 1000.0
    x = t - w0
    a, b = int(w0 * 1000), int(w1 * 1000)
    labels = {
        "fr1": "ЭЭГ fr1\n(лоб), мкВ", "fr2": "ЭЭГ fr2\n(лоб), мкВ",
        "bk1": "ЭЭГ bk1\n(зат.), мкВ", "bk2": "ЭЭГ bk2\n(зат.), мкВ",
    }
    for ax, ch in zip(axes[:4], EEG_CH):
        seg = bp(d[ch][a - 1000:b + 1000] * 1e6, 1000, 0.5, 40)[1000:-1000]
        col = C_BLUE if ch.startswith("fr") else C_GREEN
        ax.plot(x, seg, lw=0.65, color=col)
        ax.set_ylabel(labels[ch], fontsize=7.3)
        ax.set_ylim(-ylim_eeg, ylim_eeg)
        ax.set_yticks([-ylim_eeg, 0, ylim_eeg])
        ax.grid(True, axis="x", alpha=0.18)

    # ЭКГ и R-зубцы
    r_times, ecg_f = _r_peaks_and_wave(d["ECG"], 1000, w0, w1)
    axes[4].plot(x, ecg_f[a:b] * 1000, lw=0.75, color=C_ECG,
                 label="ЭКГ (фильтр 5–20 Гц)")
    axes[4].plot(r_times - w0, ecg_f[(r_times * 1000).astype(int)] * 1000, "o",
                 ms=3.5, color=C_ECG, label="R-зубцы", zorder=5)
    axes[4].set_ylabel("ЭКГ, мВ", fontsize=7.6)
    axes[4].legend(loc="upper right", frameon=True, framealpha=0.95,
                   fontsize=6.2, borderpad=0.3, handlelength=1.6)
    axes[4].grid(True, axis="x", alpha=0.18)

    # ФПГ и пульсовые пики после R-зубцов (частота 250 Гц)
    pulses, ptts, ppg_f = _ppg_after_r(d["PPG"], r_times)
    pa, pb = int(w0 * 250), int(w1 * 250)
    x_ppg = np.arange(pa, pb) / 250.0 - w0
    axes[5].plot(x_ppg, ppg_f[pa:pb], lw=0.8, color=C_PPG,
                 label="ФПГ (фильтр 0,5–8 Гц)")
    axes[5].plot(pulses - w0, ppg_f[(pulses * 250).astype(int)], "o", ms=3.7,
                 color=C_PPG, label="Пульсовые пики", zorder=5)
    for rt in r_times:
        axes[4].axvline(rt - w0, color=C_ECG, ls=":", lw=0.55, alpha=0.35)
        axes[5].axvline(rt - w0, color=C_ECG, ls=":", lw=0.55, alpha=0.35)
    axes[5].set_ylabel("ФПГ, усл. ед.", fontsize=7.6)
    axes[5].set_xlabel(f"Время, с (фрагмент записи {w0:g}–{w1:g} с)")
    axes[5].legend(loc="upper right", frameon=True, framealpha=0.95,
                   fontsize=6.2, borderpad=0.3, handlelength=1.6)
    axes[5].grid(True, axis="x", alpha=0.18)
    axes[5].set_xlim(0, w1 - w0)
    axes[5].set_xticks(np.arange(0, w1 - w0 + 0.01, 2.0))

    if len(ptts):
        med = float(np.median(ptts))
        # выбираем пульсовой пик около 2,4 с от начала фрагмента для выноски
        rel = pulses - w0
        cand = int(np.argmin(np.abs(rel - 2.4)))
        x_p, y_p = rel[cand], ppg_f[int(pulses[cand] * 250)]
        axes[5].annotate(
            f"Задержка пульсовой волны\n(PTT, {med:.0f} мс)",
            xy=(x_p, y_p), xytext=(max(1.2, x_p - 1.0), y_p + 4.2),
            fontsize=6.4, fontweight="bold", color="#1f3f7a",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
            arrowprops=dict(arrowstyle="->", lw=0.7, color="#1f3f7a"))
    _suptitle(fig, title_text, top=0.94)
    _save(fig, Path(out_path))


def lab1_fig1(ctx):
    name = "Овчинников"
    out = LAB1_FIG / "ЛР1_рисунок_1_синхронная_запись.png"
    _sync_record_figure(
        LAB1_DATA / f"{name}.bcrx", out, 20, 30, 100,
        f"Пример синхронной регистрации сигналов BioRadio ({name}, фон ЛР 1)")


def lab1_fig2(lab1, ctx):
    fig = plt.figure(figsize=(FIGW, 3.15), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.46, 1.0], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    colors = ["#1f77b4", "#e07b39", "#2ca02c", "#9467bd", "#e377c2"]
    handles = []
    for (nm, e), col in zip(lab1.items(), colors):
        chs = e["eeg"]["channels"]
        ch = max(("bk1", "bk2"), key=lambda c: chs[c]["ratio"])
        fr, px = ctx["lab1_spectra"][nm][ch]
        m = (fr >= 1) & (fr <= 30)
        norm = np.trapezoid(px[m], fr[m])
        hy, = ax.plot(fr[m], px[m] / norm, lw=0.9, color=col,
                      label=f"{nm} ({ch})")
        handles.append(hy)
    ax.axvspan(8, 13, color=C_ALPHA, alpha=0.85, zorder=0)
    ax.axvspan(14, 30, color=C_BETA, alpha=0.75, zorder=0)
    ax.set_xlim(1, 30)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Относительная СПМ, 1/Гц")
    ax.set_title("Нормированные спектры ЭЭГ (задние отведения)",
                 loc="center", fontsize=8.2, pad=3)
    extra = [Patch(facecolor="#b7d7b0", label="α-ритм (8–13 Гц)"),
             Patch(facecolor="#b9d7f0", label="β-ритм (14–30 Гц)")]
    ax.legend(handles=handles + extra, loc="upper right", ncol=2,
              frameon=True, framealpha=0.92, fontsize=5.8,
              borderpad=0.25, handlelength=1.5, columnspacing=0.8)

    ax2 = fig.add_subplot(gs[0, 1])
    names = list(lab1)
    x = np.arange(len(names))
    w = 0.36
    mean_ratio = [lab1[n]["eeg"]["mean_ratio"] for n in names]
    sum_ratio = [lab1[n]["eeg"]["sum_ratio"] for n in names]
    b1 = ax2.bar(x - w / 2, mean_ratio, w, color="#2c7fb8",
                 label="Среднее α/β по каналам", zorder=2)
    b2 = ax2.bar(x + w / 2, sum_ratio, w, color="#e9a04a",
                 label="Суммарное ΣPα / ΣPβ", zorder=2)
    jit = [-0.12, -0.04, 0.04, 0.12]
    dots = []
    for i, nm in enumerate(names):
        ratios = [v["ratio"] for v in lab1[nm]["eeg"]["channels"].values()]
        ax2.scatter(i + np.array(jit[:len(ratios)]), ratios, s=8, color="#6b7280",
                    alpha=0.85, zorder=4, linewidths=0)
    ax2.axhline(1, color="#a93226", ls="--", lw=0.9,
                label="Порог α/β = 1", zorder=1)
    for rect, val, dx in [(r, v, -0.09) for r, v in zip(b1, mean_ratio)] + \
                         [(r, v, 0.09) for r, v in zip(b2, sum_ratio)]:
        ax2.text(rect.get_x() + rect.get_width() / 2 + dx, val + 0.035,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=5.0,
                 color="#143d5c" if dx < 0 else "#7a4b10")
    ax2.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax2.set_ylabel("Отношение мощностей α/β")
    ax2.set_ylim(0, max(max(mean_ratio), max(sum_ratio),
                        max(r for n in names for r in
                            [v["ratio"] for v in lab1[n]["eeg"]["channels"].values()])) * 1.18)
    ax2.set_title("Соотношение α/β: среднее vs ΣPα/ΣPβ",
                  loc="center", fontsize=8.2, pad=3)
    dot_handle = Line2D([0], [0], marker="o", linestyle="", color="#6b7280",
                        markersize=3.5, label="Отдельные каналы")
    ax2.legend(handles=[dot_handle, Line2D([0], [0], color="#a93226", ls="--",
                                           lw=0.9, label="Порог α/β = 1"),
                        Patch(facecolor="#2c7fb8", label="Среднее α/β по каналам"),
                        Patch(facecolor="#e9a04a", label="Суммарное ΣPα / ΣPβ")],
               loc="upper right", fontsize=5.8, framealpha=0.92,
               borderpad=0.25, handlelength=1.5)
    _suptitle(fig, "Спектральный анализ ЭЭГ в состоянии покоя (ЛР 1)", top=0.90)
    _save(fig, LAB1_FIG / "ЛР1_рисунок_2_спектры_ЭЭГ.png")


def lab1_fig3(lab1, ctx):
    names = list(lab1)
    fig, axes = plt.subplots(2, 2, figsize=(FIGW, 5.55), layout="constrained",
                             gridspec_kw={"hspace": 0.12, "wspace": 0.12})
    x = np.arange(len(names))
    w = 0.36

    # (а) ЧСС ЭКГ/ФПГ
    ax = axes[0, 0]
    v1 = [lab1[n]["hr_ecg"]["hr_bpm"] for n in names]
    v2 = [lab1[n]["hr_ppg"]["hr_bpm"] for n in names]
    b1 = ax.bar(x - w / 2, v1, w, color="#c0392b", label="ЭКГ (1000 Гц)")
    b2 = ax.bar(x + w / 2, v2, w, color="#8064c2", label="ФПГ (250 Гц)")
    for rect, val, lift in [(r, v, 1.2) for r, v in zip(b1, v1)] + \
                           [(r, v, 8.0) for r, v in zip(b2, v2)]:
        ax.text(rect.get_x() + rect.get_width() / 2, val + lift, f"{val:.1f}",
                ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("ЧСС, уд/мин")
    ax.set_ylim(0, max(v1 + v2) * 1.80)
    ax.set_title("Средняя ЧСС по ЭКГ и ФПГ (Δ ≤ 0,1 уд/мин)",
                 loc="center", fontsize=8.2, pad=3)
    ax.legend(loc="upper center", ncol=2, fontsize=6.0, framealpha=0.92,
              borderpad=0.25, columnspacing=1.0)

    # (б) SDNN
    ax = axes[0, 1]
    v1 = [lab1[n]["hr_ecg"]["sdnn_ms"] for n in names]
    v2 = [lab1[n]["hr_ppg"]["sdnn_ms"] for n in names]
    b1 = ax.bar(x - w / 2, v1, w, color="#2e86c1", label="ЭКГ (SDNN, мс)")
    b2 = ax.bar(x + w / 2, v2, w, color="#7fb3e8", label="ФПГ (SDNN, мс)")
    for rect, val, lift in [(r, v, 1.0) for r, v in zip(b1, v1)] + \
                           [(r, v, 9.0) for r, v in zip(b2, v2)]:
        ax.text(rect.get_x() + rect.get_width() / 2, val + lift, f"{val:.0f}",
                ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("SDNN, мс")
    ax.set_ylim(0, max(v1 + v2) * 1.45)
    ax.set_title("SDNN (мс): ЭКГ vs ФПГ",
                 loc="center", fontsize=8.2, pad=3)
    ax.legend(loc="upper right", fontsize=6.0, framealpha=0.92, borderpad=0.25)

    # (в) индекс напряжения
    ax = axes[1, 0]
    v1 = [lab1[n]["hr_ecg"]["baevsky_si"] for n in names]
    v2 = [lab1[n]["hr_ppg"]["baevsky_si"] for n in names]
    ax.axhspan(50, 150, color="#d5ead7", alpha=0.85, zorder=0)
    b1 = ax.bar(x - w / 2, v1, w, color="#d98b36", label="ИН (ЭКГ)", zorder=2)
    b2 = ax.bar(x + w / 2, v2, w, color="#f0b45a", label="ИН (ФПГ)", zorder=2)
    for rect, val, lift in [(r, v, 1.5) for r, v in zip(b1, v1)] + \
                           [(r, v, 18.0) for r, v in zip(b2, v2)]:
        ax.text(rect.get_x() + rect.get_width() / 2, val + lift, f"{val:.1f}".replace(".", ","),
                ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("ИН, усл. ед.")
    ax.set_ylim(0, max(v1 + v2) * 1.95)
    ax.set_title("ИН: ЭКГ и ФПГ",
                 loc="center", fontsize=8.2, pad=3)
    ax.legend(handles=[Patch(facecolor="#d5ead7", label="Норма покоя (50–150 у.е.)"),
                       Patch(facecolor="#d98b36", label="ИН (ЭКГ)"),
                       Patch(facecolor="#f0b45a", label="ИН (ФПГ)")],
              loc="upper left", fontsize=6.0, framealpha=0.92, borderpad=0.25)

    # (г) гистограммы RR
    ax = axes[1, 1]
    chosen = []
    for nm in names:
        si = lab1[nm]["hr_ecg"]["baevsky_si"]
        chosen.append((si, nm))
    chosen.sort()
    pick = [chosen[0], chosen[len(chosen) // 2], chosen[-1]]
    rr_all = [ctx["lab1_rr"][nm] * 1000 for _, nm in pick]
    lo = np.floor(min(r.min() for r in rr_all) / 50) * 50
    hi = np.ceil(max(r.max() for r in rr_all) / 50) * 50 + 50
    bins = np.arange(lo, hi + 1, 50)
    cols = ["#2e8b57", "#5b84b1", "#d98880"]
    for (si, nm), rr, col in zip(pick, rr_all, cols):
        ax.hist(rr, bins=bins, weights=np.ones(len(rr)) / len(rr) * 100,
                histtype="stepfilled", alpha=0.42, color=col, edgecolor=col,
                linewidth=0.9, label=f"{nm} (ИН={si:.1f}".replace(".", ",") + ")")
    ax.set_xlabel("Длительность RR-интервала, мс (шаг 50 мс)")
    ax.set_ylabel("Доля интервалов (AMo), %")
    ax.set_title("Гистограммы RR-интервалов\n(контрастные типы)",
                 loc="center", fontsize=8.0, pad=3)
    ax.set_xlim(lo, hi)
    ax.legend(loc="upper right", fontsize=5.9, framealpha=0.92, borderpad=0.25)
    for a in axes.flat:
        a.grid(True, alpha=0.22)
    _suptitle(fig, "Сравнение ЧСС, ВСР и гистограмм RR-интервалов по ЭКГ и ФПГ (ЛР 1)",
              top=0.925)
    _save(fig, LAB1_FIG / "ЛР1_рисунок_3_ЧСС_ВСР_гистограммы.png")


def lab1_fig4(lab1):
    names = list(lab1)
    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.15), layout="constrained",
                             gridspec_kw={"wspace": 0.08})
    x = np.arange(len(names))
    w = 0.26
    ax = axes[0]
    vals = {
        "HF": [lab1[n]["hr_ecg"]["hf_ms2"] for n in names],
        "LF": [lab1[n]["hr_ecg"]["lf_ms2"] for n in names],
        "VLF": [lab1[n]["hr_ecg"]["vlf_ms2"] for n in names],
    }
    ax.bar(x - w, vals["HF"], w, color="#2e8b57",
           label="HF (0,15–0,40 Гц, парасимпат.)")
    ax.bar(x, vals["LF"], w, color="#2874b5",
           label="LF (0,04–0,15 Гц, барорефл.)")
    ax.bar(x + w, vals["VLF"], w, color="#d9772b",
           label="VLF (0,003–0,04 Гц, ориентир.)")
    allv = [v for vv in vals.values() for v in vv if v > 0]
    ax.set_yscale("log")
    ax.set_ylim(min(allv) * 0.55, max(allv) * 2.3)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("Спектральная мощность, мс² (лог. шкала)")
    ax.set_title("Спектральные компоненты ВСР по ЭКГ (мс²)",
                 loc="center", fontsize=8.3, pad=3)
    ax.legend(loc="upper right", fontsize=5.6, framealpha=0.92,
              borderpad=0.25, handlelength=1.4)

    ax = axes[1]
    means = [lab1[n]["spo2"]["mean"] for n in names]
    sds = [lab1[n]["spo2"]["sd"] for n in names]
    mins = [lab1[n]["spo2"]["min"] for n in names]
    maxs = [lab1[n]["spo2"]["max"] for n in names]
    ax.bar(x, means, 0.54, color="#4ba3a5", alpha=0.85,
           label="Среднее ± SD", zorder=2)
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#333333",
                elinewidth=0.8, capsize=2.4, capthick=0.8, zorder=4)
    ax.scatter(x, mins, marker="v", s=17, color="#c0392b", zorder=6,
               label="Min", linewidths=0)
    ax.scatter(x, maxs, marker="^", s=17, color="#1e7a46", zorder=6,
               label="Max", linewidths=0)
    ax.axhline(95, color="#a93226", ls="--", lw=0.9,
               label="Нижняя граница нормы (95%)", zorder=1)
    for i, (m, sd) in enumerate(zip(means, sds)):
        ax.text(i, min(m + sd + 0.25, 99.75), f"{m:.1f}%".replace(".", ","),
                ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylim(93.0, 100.0)
    ax.set_ylabel("SpO₂, %")
    ax.set_title("Уровень оксигенации крови SpO₂ в покое",
                 loc="center", fontsize=8.3, pad=3)
    ax.legend(loc="lower right", fontsize=5.6, framealpha=0.92,
              borderpad=0.25, ncol=1, handlelength=1.4)
    _suptitle(fig, "Частотные показатели ВСР и уровень оксигенации (ЛР 1)",
              top=0.905)
    _save(fig, LAB1_FIG / "ЛР1_рисунок_4_спектр_ВСР_SpO2.png")


# ---------------------------------------------------------------------------
# Рисунки ЛР2
# ---------------------------------------------------------------------------

STAGE_COLORS = ["#4c78a8", "#e07b39", "#2e8b57"]
STAGE_LEGEND = ["Фон (до нагрузки)", "0–2 мин восстановления", "Позднее восстановление"]


def _stage_grouped_bars(ax, names, getter, ylabel, title, fmt=".1f",
                        ylim_factor=1.36, legend=True, ref_line=None):
    x = np.arange(len(names))
    w = 0.25
    allv = []
    for j, stg in enumerate(STAGES):
        vals = [getter(nm, stg) for nm in names]
        allv.extend(vals)
        bars = ax.bar(x + (j - 1) * w, vals, w, color=STAGE_COLORS[j],
                      label=STAGE_LEGEND[j], zorder=2)
        if fmt:
            off = max(allv + [1e-9]) * 0.022
            for rect, val in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2,
                        val + off,
                        format(val, fmt).replace(".", ","),
                        ha="center", va="bottom", fontsize=4.9,
                        rotation=90, rotation_mode="anchor")
    if ref_line is not None:
        ax.axhline(ref_line, color="#555555", ls="--", lw=0.7, zorder=1)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.6)
    ax.set_ylabel(ylabel, fontsize=7.6)
    ax.set_ylim(0, max(allv) * ylim_factor)
    ax.set_title(title, loc="center", fontsize=8.1, pad=3)
    ax.grid(True, alpha=0.22)
    if legend:
        ax.legend(loc="upper left", fontsize=5.4, framealpha=0.92,
                  borderpad=0.25, handlelength=1.4, labelspacing=0.3)


def lab2_fig1():
    name = "Рахман"
    out = LAB2_FIG / "ЛР2_рисунок_1_синхронная_запись.png"
    _sync_record_figure(
        LAB2_DATA / f"{name}.bcrx", out, 130, 140, 1000,
        f"Пример синхронной регистрации сигналов BioRadio при приседаниях ({name}, ЛР 2)")


def lab2_fig2(lab2):
    names = list(lab2)
    fig, axes = plt.subplots(2, 2, figsize=(FIGW, 5.45), layout="constrained",
                             gridspec_kw={"hspace": 0.13, "wspace": 0.12})
    specs = [
        (axes[0, 0], lambda e, s: e["data"][s]["hr_ecg"]["hr_bpm"],
         "ЧСС, уд/мин", "ЧСС (ЭКГ) по этапам", ".1f", 1.36),
        (axes[0, 1], lambda e, s: e["data"][s]["hr_ecg"]["sdnn_ms"],
         "SDNN, мс", "SDNN (ЭКГ) по этапам", ".1f", 1.36),
        (axes[1, 0], lambda e, s: e["data"][s]["hr_ecg"]["rmssd_ms"],
         "RMSSD, мс", "RMSSD (ЭКГ) по этапам", ".1f", 1.36),
        (axes[1, 1], lambda e, s: e["data"][s]["hr_ecg"]["baevsky_si"],
         "ИН, у.е.", "ИН (ЭКГ) по этапам", ".1f", 1.36),
    ]
    for ax, getter, ylab, title, fmt, yf in specs:
        _stage_grouped_bars(ax, names, lambda nm, s, g=getter: g(lab2[nm], s),
                            ylab, title, fmt=fmt, ylim_factor=yf, legend=(ax is axes[0, 0]))
    _suptitle(fig, "ЧСС и временные показатели ВСР (ЭКГ) по этапам (ЛР 2)", top=0.925)
    _save(fig, LAB2_FIG / "ЛР2_рисунок_2_ЧСС_ВСР_этапы.png")


def _ruffier_category(ri):
    # Полуоткрытые интервалы по шкале преподавателя: <5, 5–<10, 10–<15, >=15.
    if ri < 5:
        return "отличное", "#2e8b57"
    if ri < 10:
        return "удовлетворительное", "#8bc34a"
    if ri < 15:
        return "слабое", "#e67e22"
    return "очень слабое", "#c0392b"


def lab2_fig3(lab2):
    names = list(lab2)
    fig, axes = plt.subplots(2, 2, figsize=(FIGW, 5.45), layout="constrained",
                             gridspec_kw={"hspace": 0.14, "wspace": 0.14})
    # (а) α/β по этапам
    _stage_grouped_bars(
        axes[0, 0], names,
        lambda nm, s: lab2[nm]["data"][s]["eeg"]["mean_ratio"],
        "Отношение α/β", "Отношение α/β ЭЭГ по этапам", fmt=".2f",
        ylim_factor=1.34, legend=True, ref_line=1.0)

    # (б) средний относительный вклад LF и HF в сумму LF + HF по этапам
    # (VLF и TP* не оцениваются: длительность этапов меньше 300 с)
    ax = axes[0, 1]
    x = np.arange(len(STAGES))

    def _share(h, band_key):
        lf, hf = h["lf_ms2"], h["hf_ms2"]
        tot = lf + hf
        return lf / tot * 100.0 if band_key == "lf_ms2" and tot > 0 else (
            hf / tot * 100.0 if tot > 0 else 0.0)

    comp = {
        "LF, %": [np.mean([_share(lab2[nm]["data"][s]["hr_ecg"], "lf_ms2")
                           for nm in names]) for s in STAGES],
        "HF, %": [np.mean([_share(lab2[nm]["data"][s]["hr_ecg"], "hf_ms2")
                           for nm in names]) for s in STAGES],
    }
    cols = {"LF, %": "#2874b5", "HF, %": "#2e8b57"}
    bottom = np.zeros(len(STAGES))
    for k in ["LF, %", "HF, %"]:
        v = np.array(comp[k])
        ax.bar(x, v, 0.55, bottom=bottom, color=cols[k], label=k, zorder=2)
        for xi, vi, bi in zip(x, v, bottom):
            ax.text(xi, bi + vi / 2, f"{vi:.1f}".replace(".", ","),
                    ha="center", va="center", fontsize=5.6, color="white",
                    fontweight="bold")
        bottom += v
    ax.set_xticks(x, STAGE_LABELS, fontsize=6.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Доля LF + HF, %", fontsize=7.6)
    ax.set_title("Средний вклад LF и HF в сумму LF + HF (ЭКГ)",
                 loc="center", fontsize=8.1, pad=3)
    ax.legend(loc="upper center", ncol=2, fontsize=5.5, framealpha=0.92,
              borderpad=0.25, handlelength=1.2, columnspacing=0.8,
              bbox_to_anchor=(0.5, 1.01))
    ax.grid(True, alpha=0.22)

    # (в) SpO₂ по этапам: среднее ± SD
    ax = axes[1, 0]
    x = np.arange(len(names))
    w = 0.25
    for j, stg in enumerate(STAGES):
        means = np.array([lab2[nm]["data"][stg]["spo2"]["mean"] for nm in names])
        sds = np.array([lab2[nm]["data"][stg]["spo2"]["sd"] for nm in names])
        ax.errorbar(x + (j - 1) * w, means, yerr=sds, fmt="o", ms=3.4,
                    color=STAGE_COLORS[j], ecolor=STAGE_COLORS[j], elinewidth=0.8,
                    capsize=2.0, capthick=0.8, label=STAGE_LEGEND[j], zorder=4)
        for xi, m, sd in zip(x + (j - 1) * w, means, sds):
            if j == 0:
                ax.text(xi, m + sd + 0.08, f"{m:.1f}".replace(".", ","),
                        ha="center", va="bottom", fontsize=4.6, color=STAGE_COLORS[j])
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.6)
    ax.set_ylim(95.6, 98.8)
    ax.set_ylabel("SpO₂, %", fontsize=7.6)
    ax.set_title("SpO₂ по этапам (среднее ± SD)", loc="center", fontsize=8.1, pad=3)
    ax.legend(loc="lower left", fontsize=5.3, framealpha=0.92, borderpad=0.25,
              handlelength=1.4, labelspacing=0.3)
    ax.grid(True, alpha=0.22)

    # (г) индекс Руфье и границы категорий
    ax = axes[1, 1]
    ris = [lab2[nm]["ruffier"]["ri"] for nm in names]
    bars = ax.bar(x, ris, 0.58, color=[_ruffier_category(r)[1] for r in ris], zorder=2)
    for rect, val in zip(bars, ris):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.25,
                f"{val:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=5.5, fontweight="bold")
    for y in [5, 10, 15]:
        ax.axhline(y, color="#555555", ls="--", lw=0.65, zorder=1)
    zones = [(2.5, "отличное"), (7.5, "удовлетворительное"),
             (12.5, "слабое"), (16.2, "очень слабое")]
    for y, lab in zones:
        ax.text(4.6, y, lab, va="center", ha="left", fontsize=5.2, color="#555555")
    ax.set_xlim(-0.55, 6.6)
    ax.set_ylim(0, 17.5)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.6)
    ax.set_ylabel("Индекс Руфье, у.е.", fontsize=7.6)
    ax.set_title("Индекс Руфье и границы оценок", loc="center", fontsize=8.1, pad=3)
    ax.grid(True, alpha=0.22)
    _suptitle(fig, "α/β, спектральные доли, SpO₂ и проба Руфье по этапам (ЛР 2)",
              top=0.925)
    _save(fig, LAB2_FIG / "ЛР2_рисунок_3_ЭЭГ_спектр_SpO2_Руфье.png")


def lab2_fig4(lab2):
    names = list(lab2)
    fig, axes = plt.subplots(2, 2, figsize=(FIGW, 5.45), layout="constrained",
                             gridspec_kw={"hspace": 0.13, "wspace": 0.12})
    # (а) P1–P3
    ax = axes[0, 0]
    x = np.arange(len(names)); w = 0.25
    keys = ["p1", "p2", "p3"]
    labels = ["P1 (105–120 с фона)", "P2 (0–15 с восст.)", "P3 (45–60 с восст.)"]
    allv = []
    for j, (k, lab) in enumerate(zip(keys, labels)):
        vals = [lab2[nm]["ruffier"][k] for nm in names]
        allv.extend(vals)
        bars = ax.bar(x + (j - 1) * w, vals, w, color=STAGE_COLORS[j], label=lab)
        for rect, val in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.35, str(val),
                    ha="center", va="bottom", fontsize=4.8)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.6)
    ax.set_ylim(0, max(allv) * 1.40)
    ax.set_ylabel("Число пульсовых пиков", fontsize=7.6)
    ax.set_title("Число пульсовых пиков ФПГ в окнах Руфье",
                 loc="center", fontsize=8.1, pad=3)
    ax.legend(loc="upper left", fontsize=5.2, framealpha=0.92,
              borderpad=0.25, handlelength=1.4, labelspacing=0.25)
    ax.grid(True, alpha=0.22)

    # (б) ΔЧСС за первую минуту
    ax = axes[0, 1]
    vals = [lab2[nm]["ruffier"]["delta_hr_pct"] for nm in names]
    bars = ax.bar(x, vals, 0.55, color="#7a5195")
    for rect, val in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.8,
                f"{val:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=5.5, fontweight="bold")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6.6)
    ax.set_ylim(0, max(vals) * 1.32)
    ax.set_ylabel("Прирост ЧСС, %", fontsize=7.6)
    ax.set_title("ΔЧСС за первую минуту восстановления (ЭКГ)",
                 loc="center", fontsize=8.1, pad=3)
    ax.grid(True, alpha=0.22)

    # (в) pNN50 по этапам
    _stage_grouped_bars(
        axes[1, 0], names,
        lambda nm, s: lab2[nm]["data"][s]["hr_ecg"]["pnn50_pct"],
        "pNN50, %", "pNN50 (ЭКГ) по этапам", fmt=".0f",
        ylim_factor=1.36, legend=False)
    # (г) LF/HF по этапам
    _stage_grouped_bars(
        axes[1, 1], names,
        lambda nm, s: lab2[nm]["data"][s]["hr_ecg"]["lf_hf"],
        "LF/HF", "LF/HF (ЭКГ) по этапам", fmt=".2f",
        ylim_factor=1.36, legend=False)
    _suptitle(fig, "Проба Руфье, pNN50 и LF/HF по этапам (ЛР 2)", top=0.925)
    _save(fig, LAB2_FIG / "ЛР2_рисунок_4_проба_Руфье.png")


def lab2_appendix(lab2, ctx):
    for nm, e in lab2.items():
        d = ctx["lab2_data"][nm]
        s0, s1 = e["squat_s"]
        dur = e["duration_s"]
        fig, axes = plt.subplots(2, 1, figsize=(FIGW, 3.25), sharex=True,
                                 layout="constrained", gridspec_kw={"hspace": 0.10})
        t_hr = np.arange(len(d["HR"])) / 250.0
        med = signal.medfilt(d["HR"], 1251)
        axes[0].plot(t_hr, med, lw=0.8, color=C_BLUE)
        axes[0].set_ylabel("ЧСС (пульсоксим.),\nуд/мин", fontsize=7.2)
        rms = np.array([
            np.sqrt(np.mean((d["bk1"][s * 1000:(s + 1) * 1000] * 1e6) ** 2))
            for s in range(int(dur))
        ])
        tt = np.arange(len(rms))
        axes[1].plot(tt, rms, lw=0.7, color=C_GREEN)
        axes[1].axhline(50, color="#333333", ls="--", lw=0.7, label="Порог 50 мкВ")
        axes[1].set_ylabel("RMS ЭЭГ bk1,\nмкВ", fontsize=7.2)
        axes[1].set_xlabel("Время, с", fontsize=7.8)
        axes[1].set_ylim(0, max(500, rms.max() * 1.08))
        axes[1].set_xlim(0, dur)
        for ax in axes:
            ax.axvspan(3, 120, color="#2e8b57", alpha=0.11)
            ax.axvspan(s0, s1, color="#e07b39", alpha=0.28)
            ax.axvspan(s1, min(s1 + 120, dur), color="#4c78a8", alpha=0.12)
            ax.axvline(s0, color="#b85c1e", ls=":", lw=0.6)
            ax.axvline(s1, color="#b85c1e", ls=":", lw=0.6)
            ax.grid(True, alpha=0.22)
        handles = [Patch(facecolor="#2e8b57", alpha=0.25, label="Фон (2 мин)"),
                   Patch(facecolor="#e07b39", alpha=0.40, label=f"Приседания ({s0}–{s1} с)"),
                   Patch(facecolor="#4c78a8", alpha=0.25, label="Раннее восстановление (2 мин)")]
        axes[0].legend(handles=handles, loc="upper right", fontsize=5.2,
                       framealpha=0.92, borderpad=0.25, handlelength=1.3,
                       labelspacing=0.25)
        _suptitle(fig, f"Участник {nm}: динамика ЧСС (пульсоксиметр) и RMS ЭЭГ bk1 (ЛР 2)",
                  top=0.93)
        _save(fig, LAB2_FIG / f"ЛР2_динамика_ЧСС_RMS_{nm}.png")


def main():
    print("Расчёт показателей ЛР1 и ЛР2 …")
    lab1, lab1_stats, lab2, lab2_stats, ctx = analyze()
    print("Сохранение результатов …")
    save_results(lab1, lab1_stats, lab2, lab2_stats)
    print("Построение рисунков ЛР1 …")
    lab1_fig1(ctx)
    lab1_fig2(lab1, ctx)
    lab1_fig3(lab1, ctx)
    lab1_fig4(lab1)
    print("Построение рисунков ЛР2 …")
    lab2_fig1()
    lab2_fig2(lab2)
    lab2_fig3(lab2)
    lab2_fig4(lab2)
    lab2_appendix(lab2, ctx)
    print("Готово:")
    print(" ", LAB1_RES / "результаты_ЛР1.json")
    print(" ", LAB2_RES / "результаты_ЛР2.json")
    print("  Рисунки ЛР1:", len(list(LAB1_FIG.glob('*.png'))),
          "| ЛР2:", len(list(LAB2_FIG.glob('*.png'))))


if __name__ == "__main__":
    main()
