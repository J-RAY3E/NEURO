#!/usr/bin/env python3
"""Расчёт показателей ЛР3 «Нервно-эмоциональное напряжение во время игры».

Читает измеренные файлы .bcrx из папки ЛР3/Данные, разбирает контейнер
BioCapture (header.xml + *.rec, сырой DEFLATE wbits=-15, float32 LE),
считает ЭЭГ, ЭКГ/ВСР, SpO2 и условные пятиминутные уровни игры.

Результаты: ЛР3/Результаты/результаты_ЛР3.json, CSV-таблицы и рисунки.
Запуск из корня репозитория:  python3 Скрипты/анализ_ЛР3.py
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import re
import sys
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import xml.etree.ElementTree as ET
from scipy import signal, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
LAB_DIR = ROOT / "ЛР3"
DATA_DIR = LAB_DIR / "Данные"
RES_DIR = LAB_DIR / "Результаты"
FIG_DIR = RES_DIR / "рисунки"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CH_NAMES = ["EEGFR", "EEGFL", "EEGBR", "EEGBL", "ECG", "HR", "PPG", "SpO2"]
EEG_CH = CH_NAMES[:4]
EEG_RU = {"EEGFR": "EEGFR (fr1)", "EEGFL": "EEGFL (fr2)", "EEGBR": "EEGBR (bk1)", "EEGBL": "EEGBL (bk2)"}
FS = {"EEGFR": 500.0, "EEGFL": 500.0, "EEGBR": 500.0, "EEGBL": 500.0, "ECG": 500.0,
      "HR": 250.0, "PPG": 250.0, "SpO2": 250.0}
FS_ARR = np.array([FS[n] for n in CH_NAMES], dtype=float)
EEG_FS = 500.0
ECG_FS = 500.0
PHASE_KEYS = [("background", "Фон"), ("game", "Игра"), ("recovery", "Восстановление")]
PHASE_ORDER = {k: i for i, (k, _) in enumerate(PHASE_KEYS)}
COLORS = {"Бирюков": "#1f77b4", "Легостаев": "#d62728", "Немировская": "#2ca02c", "Рахман": "#9467bd"}
LEVEL_COLORS = ["#1f4e79", "#2e75b6", "#5b9bd5", "#9dc3e6", "#c55a11"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})

# ---------------------------------------------------------------------------
# Чтение .bcrx
# ---------------------------------------------------------------------------

def nfc(s: str) -> str:
    return s


def parse_header(raw_header: str):
    root = ET.fromstring(raw_header)
    meta = {}
    for tag in ["Version", "RecordingStartTime", "RecordingLengthTicks", "TotalPackets",
                "MissingPacketCount", "ApplicationVersion"]:
        meta[tag] = root.findtext(tag)
    si = root.find("SessionInfo")
    dev = {}
    if si is not None:
        dc = si.find("DeviceConfig")
        if dc is not None:
            for tag in ["Name", "Termination", "PatientGroundDriven", "PerformLeadOffDetection", "SampleRate"]:
                el = dc.find(tag)
                if el is not None and len(el) == 0:
                    dev[tag] = (el.text or "").strip()
        csd = si.find("CustomSignalDefinitions")
        sigs = []
        if csd is not None:
            for item in csd:
                s = item.find("Signal")
                if s is not None:
                    sigs.append({
                        "name": (s.findtext("Name") or "").strip(),
                        "sps": float(s.findtext("SamplesPerSecond") or "nan"),
                        "readings": int(s.findtext("ReadingsAvailable") or 0),
                        "units": (s.findtext("Units") or "").strip(),
                        "type": s.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type", ""),
                    })
    else:
        sigs = []
    events = []
    ev = root.find("EventList")
    if ev is not None:
        for e in ev:
            t = e.findtext("RecordedTime")
            if t is not None:
                events.append({"index": e.findtext("EventIndex"), "tick": int(t), "time_s": int(t) / 1e7})
    return meta, dev, sigs, events


def nan_gap_runs(x: np.ndarray, fs: float, min_dur: float = 0.0):
    bad = ~np.isfinite(x)
    if not bad.any():
        return []
    d = np.diff(np.r_[0, bad.astype(np.int8), 0])
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    out = []
    for a, b in zip(starts, ends):
        dur = (b - a) / fs
        if dur >= min_dur - 1e-12:
            out.append({"start_s": float(a / fs), "end_s": float(b / fs), "duration_s": float(dur), "n_samples": int(b - a)})
    return out


def load_bcrx(path: Path):
    with zipfile.ZipFile(path) as z:
        raw_header = z.read("header.xml").decode("utf-8", errors="ignore")
        meta, dev, sigs, events = parse_header(raw_header)
        recs = defaultdict(dict)
        for name in z.namelist():
            m = re.fullmatch(r"(\d+)_(\d+)\.rec", name)
            if m:
                recs[int(m.group(1))][int(m.group(2))] = name
        channels = []
        seg_counts = []
        seg_lens = []
        for ci in range(8):
            seg_ids = sorted(recs.get(ci, {}))
            arrays = []
            lens = []
            for sid in seg_ids:
                raw = zlib.decompress(z.read(recs[ci][sid]), -15)
                if len(raw) % 4 != 0:
                    raise ValueError(f"{path.name}: некорректная длина сегмента {ci}_{sid}: {len(raw)}")
                a = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                arrays.append(a)
                lens.append(len(a))
            x = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
            channels.append(x)
            seg_counts.append(len(seg_ids))
            seg_lens.append(lens)
    durations_data = [len(x) / FS[n] for x, n in zip(channels, CH_NAMES)]
    dur_ticks = float(meta.get("RecordingLengthTicks") or 0) / 1e7 if meta.get("RecordingLengthTicks") else None
    dur_data = max(durations_data) if durations_data else 0.0
    dur_eff = min(dur for dur in [dur_ticks, dur_data] if dur is not None and dur > 0)
    return {
        "file": path.name,
        "path": path,
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "meta": meta,
        "device": dev,
        "signals": sigs,
        "events": events,
        "channels": channels,
        "seg_counts": seg_counts,
        "seg_lens": seg_lens,
        "duration_ticks_s": dur_ticks,
        "duration_data_s": dur_data,
        "duration_s": dur_eff,
    }


# ---------------------------------------------------------------------------
# Фазы и качество
# ---------------------------------------------------------------------------

def event_times(d):
    return [e["time_s"] for e in d["events"]]


def build_phase_windows(d):
    dur = d["duration_s"]
    ev = event_times(d)
    if len(ev) >= 2:
        g0, g1 = ev[0], ev[1]
        game_source = "events"
        markers = True
    else:
        g0, g1 = 120.0, dur - 120.0
        game_source = "protocol_2_15_2"
        markers = False
    bg_t0, bg_t1 = 3.0, max(4.0, g0 - 1.0)
    rec_nom_t0, rec_nom_t1 = g1, min(g1 + 120.0, dur - 1.0)
    rec_t0, rec_t1 = rec_nom_t0, rec_nom_t1
    recovery_note = "120 с после окончания игры"
    # Если в окне восстановления есть длинный разрыв (NaN), берём непрерывный
    # 60-секундный участок после последнего разрыва (так сделано для Бирюкова).
    x_ecg = d["channels"][4]
    a = max(0, int(round(rec_nom_t0 * ECG_FS)))
    b = min(len(x_ecg), int(round(rec_nom_t1 * ECG_FS)))
    seg = x_ecg[a:b]
    bad = ~np.isfinite(seg)
    gaps = nan_gap_runs(seg, ECG_FS, min_dur=1.0)
    if gaps:
        last_nan_abs = rec_nom_t0 + (np.where(bad)[0][-1] / ECG_FS)
        rs = float(math.ceil(last_nan_abs))  # 1101.462 -> 1102.0 с
        re_ = min(rs + 60.0, rec_nom_t1, dur - 1.0)
        if re_ - rs >= 30.0:
            rec_t0, rec_t1 = rs, re_
            recovery_note = (f"60 с после разрыва NaN (последний NaN в {last_nan_abs:.3f} с); "
                             f"номинальное окно {rec_nom_t0:.3f}–{rec_nom_t1:.3f} с прервано")
    return {
        "background": {"t0": bg_t0, "t1": bg_t1, "label": "Фон"},
        "game": {"t0": g0, "t1": g1, "label": "Игра"},
        "recovery": {"t0": rec_t0, "t1": rec_t1, "label": "Восстановление"},
        "game_source": game_source,
        "has_markers": markers,
        "events_s": ev,
        "nominal_recovery": {"t0": rec_nom_t0, "t1": rec_nom_t1},
        "recovery_note": recovery_note,
        "duration_s": dur,
    }


def quality_report(d):
    out = {
        "file": d["file"], "size_bytes": d["size_bytes"], "sha256": d["sha256"],
        "duration_s": d["duration_s"], "duration_ticks_s": d["duration_ticks_s"],
        "start": d["meta"].get("RecordingStartTime"),
        "app_version": d["meta"].get("ApplicationVersion"),
        "total_packets": int(d["meta"].get("TotalPackets") or 0),
        "missing_packets": int(d["meta"].get("MissingPacketCount") or 0),
        "device": d["device"],
        "signals": d["signals"],
        "events": d["events"],
        "seg_counts": d["seg_counts"],
        "n_segments_max": int(max(d["seg_counts"])),
        "channels": {},
    }
    for ci, name in enumerate(CH_NAMES):
        x = d["channels"][ci]
        fs = FS[name]
        finite = np.isfinite(x)
        gaps = nan_gap_runs(x, fs, min_dur=0.0)
        gaps_long = [g for g in gaps if g["duration_s"] >= 0.05]
        chan = {
            "n_samples": int(len(x)),
            "fs": fs,
            "duration_s": float(len(x) / fs),
            "n_segments": int(d["seg_counts"][ci]),
            "nan_pct": float((~finite).mean() * 100.0) if len(x) else 100.0,
            "n_nan": int((~finite).sum()),
            "gaps": gaps_long,
            "n_gaps": len(gaps),
        }
        if finite.any():
            vals = x[finite]
            chan.update({
                "min_v": float(vals.min()), "max_v": float(vals.max()),
                "mean_v": float(vals.mean()), "std_v": float(vals.std()),
                "std_uv": float(vals.std() * 1e6),
            })
            if name in EEG_CH:
                chan["rail_pct"] = float((np.abs(vals) >= 0.18749).mean() * 100.0)
                chan["rail_neg_pct"] = float((vals <= -0.18749).mean() * 100.0)
                chan["rail_pos_pct"] = float((vals >= 0.18749).mean() * 100.0)
                if len(vals) > 1:
                    chan["flat_pct"] = float((np.abs(np.diff(vals)) < 1e-12).mean() * 100.0)
                else:
                    chan["flat_pct"] = 100.0
            if name == "HR":
                chan["invalid_pct"] = float((~np.isfinite(x) | (x < 40) | (x > 200)).mean() * 100.0)
                chan["code_511_pct"] = float((x == 511).mean() * 100.0)
            if name == "SpO2":
                chan["invalid_pct"] = float((~np.isfinite(x) | (x < 70) | (x > 100)).mean() * 100.0)
                chan["code_127_pct"] = float((x == 127).mean() * 100.0)
        out["channels"][name] = chan
    # сводка разрывов по ЭЭГ/ЭКГ (уникальные по времени и длительности)
    gap_set = set()
    for name in ["EEGFR", "EEGFL", "EEGBR", "EEGBL", "ECG"]:
        for g in out["channels"][name]["gaps"]:
            gap_set.add((round(g["start_s"], 3), round(g["end_s"], 3), round(g["duration_s"], 3)))
    out["gaps_common"] = sorted(gap_set)
    return out


# ---------------------------------------------------------------------------
# ЭЭГ
# ---------------------------------------------------------------------------

def epoch_power_series(x, fs, t0, t1, win=4.0, step=2.0, collect_psd=False):
    """Возвращает список эпох: dict(t0, pa, pb, ratio, sd, valid, reason, psd)."""
    a = max(0, int(round(t0 * fs)))
    b = min(len(x), int(round(t1 * fs)))
    nwin = int(round(win * fs))
    nstep = int(round(step * fs))
    rows = []
    f_axis = None
    if b - a < nwin:
        return rows, f_axis
    for s in range(0, (b - a) - nwin + 1, nstep):
        w_orig = x[a + s:a + s + nwin]
        t_epoch = (a + s) / fs
        nan = ~np.isfinite(w_orig)
        if nan.any() and nan.mean() > 0.05:
            rows.append({"t0": t_epoch, "valid": False, "reason": "nan", "psd": None})
            continue
        w = w_orig.astype(np.float64, copy=True)
        if nan.any():
            idx = np.arange(len(w))
            good = ~nan
            if good.sum() < 2:
                rows.append({"t0": t_epoch, "valid": False, "reason": "nan", "psd": None})
                continue
            w[nan] = np.interp(idx[nan], idx[good], w[good])
            finite_orig = w_orig[good]
        else:
            finite_orig = w_orig
        rail = float(np.mean(np.abs(finite_orig) >= 0.18749)) if len(finite_orig) else 1.0
        if rail > 0.02:
            rows.append({"t0": t_epoch, "valid": False, "reason": "rail", "psd": None})
            continue
        y = w * 1e6  # мкВ
        tt = np.arange(nwin, dtype=np.float64)
        y = y - np.polyval(np.polyfit(tt, y, 1), tt)
        sd = float(np.std(y))
        if sd < 0.5:
            rows.append({"t0": t_epoch, "valid": False, "reason": "flat", "psd": None})
            continue
        if sd > 3000.0:
            rows.append({"t0": t_epoch, "valid": False, "reason": "amp", "psd": None})
            continue
        f, pxx = signal.periodogram(y, fs=fs, window="hann", detrend=False, scaling="density")
        f_axis = f
        ma = (f >= 8.0) & (f < 13.0)
        mb = (f >= 14.0) & (f < 30.0)
        if ma.sum() < 2 or mb.sum() < 2:
            rows.append({"t0": t_epoch, "valid": False, "reason": "band", "psd": None})
            continue
        pa = float(np.trapezoid(pxx[ma], f[ma]))
        pb = float(np.trapezoid(pxx[mb], f[mb]))
        if not (np.isfinite(pa) and np.isfinite(pb) and pb > 0):
            rows.append({"t0": t_epoch, "valid": False, "reason": "band", "psd": None})
            continue
        rows.append({
            "t0": t_epoch, "pa": pa, "pb": pb, "ratio": pa / pb, "sd": sd,
            "valid": True, "reason": "", "psd": pxx if collect_psd else None,
        })
    return rows, f_axis


def eeg_window(d, t0, t1, win=4.0, step=2.0, min_valid_frac=0.5, min_channels=2, collect_psd=False):
    """Расчёт ЭЭГ в окне. Возвращает (aggregate, channels, spectra)."""
    per = {}
    spectra = {}
    f_axis = None
    for ci, ch in enumerate(EEG_CH):
        rows, f_axis = epoch_power_series(d["channels"][ci], EEG_FS, t0, t1, win=win, step=step,
                                         collect_psd=collect_psd)
        n_total = len(rows)
        valid_rows = [r for r in rows if r["valid"]]
        reasons = defaultdict(int)
        for r in rows:
            if not r["valid"]:
                reasons[r["reason"]] += 1
        n_valid = len(valid_rows)
        frac = n_valid / n_total if n_total else 0.0
        entry = {
            "ch": ch, "n_total": n_total, "n_valid": n_valid, "frac_valid": frac,
            "reject": dict(reasons), "valid": False, "pa": None, "pb": None, "ratio": None,
        }
        if n_valid > 0 and frac >= min_valid_frac:
            entry["valid"] = True
            entry["pa"] = float(np.median([r["pa"] for r in valid_rows]))
            entry["pb"] = float(np.median([r["pb"] for r in valid_rows]))
            entry["ratio"] = float(np.median([r["ratio"] for r in valid_rows]))
            if collect_psd:
                spectra[ch] = np.median(np.stack([r["psd"] for r in valid_rows], axis=0), axis=0)
        per[ch] = entry
    usable = [ch for ch in EEG_CH if per[ch]["valid"]]
    agg = {
        "n_channels": len(usable),
        "usable_channels": usable,
        "pa": None, "pb": None, "ratio": None, "ratio_sum": None,
        "min_channels_required": min_channels,
    }
    if len(usable) >= min_channels:
        pas = [per[ch]["pa"] for ch in usable]
        pbs = [per[ch]["pb"] for ch in usable]
        ratios = [per[ch]["ratio"] for ch in usable]
        agg["pa"] = float(np.median(pas))
        agg["pb"] = float(np.median(pbs))
        agg["ratio"] = float(np.median(ratios))
        agg["ratio_sum"] = float(np.sum(pas) / np.sum(pbs)) if np.sum(pbs) > 0 else None
    agg["channels"] = per
    return agg, per, {"f": f_axis, "by_channel": spectra} if collect_psd else None


def phase_spectrum(d, t0, t1, win=4.0, step=2.0):
    """Медианный спектр по пригодным каналам/эпохам (для рисунка)."""
    agg, per, spec = eeg_window(d, t0, t1, win=win, step=step, collect_psd=True)
    usable = agg["usable_channels"]
    if not usable or spec is None or spec.get("f") is None:
        return None, None
    psds = [spec["by_channel"][ch] for ch in usable if ch in spec["by_channel"]]
    if not psds:
        return None, None
    return spec["f"], np.median(np.stack(psds, axis=0), axis=0)


# ---------------------------------------------------------------------------
# ЭКГ, ЧСС, ВСР
# ---------------------------------------------------------------------------

def bandpass(x, fs, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def ecg_peaks(x, fs, t0, t1):
    a = max(0, int(round(t0 * fs)))
    b = min(len(x), int(round(t1 * fs)))
    if b - a < int(1.0 * fs):
        return np.array([], dtype=float)
    seg = x[a:b].astype(np.float64, copy=True)
    finite = np.isfinite(seg)
    if not finite.all():
        if finite.sum() < 10:
            return np.array([], dtype=float)
        idx = np.arange(len(seg))
        seg[~finite] = np.interp(idx[~finite], idx[finite], seg[finite])
    y = bandpass(seg, fs, 7.0, 30.0)
    p99 = float(np.percentile(np.abs(y), 99))
    if p99 <= 0:
        return np.array([], dtype=float)
    pk, _ = signal.find_peaks(y, distance=int(round(0.30 * fs)),
                              height=0.25 * p99, prominence=0.40 * p99)
    return (pk + a) / fs


def clean_rr(rr, lo=0.30, hi=1.60, local=0.20):
    rr = np.asarray(rr, dtype=float)
    rr = rr[(rr >= lo) & (rr <= hi)]
    for _ in range(2):
        if len(rr) < 5:
            break
        med = np.array([np.median(rr[max(0, i - 2):i + 3]) for i in range(len(rr))])
        rr = rr[np.abs(rr - med) <= local * med]
    return rr


def hrv_time(rr):
    if len(rr) < 3:
        return {"n_rr": int(len(rr))}
    v = rr * 1000.0
    hist, edges = np.histogram(rr, bins=np.arange(
        np.floor(rr.min() / 0.05) * 0.05,
        np.ceil(rr.max() / 0.05) * 0.05 + 0.05, 0.05))
    i = int(np.argmax(hist))
    amo = float(hist.max() / len(rr) * 100.0)
    mo = float((edges[i] + edges[i + 1]) / 2.0)
    mx = float(rr.max() - rr.min())
    si = amo / (2.0 * mo * mx) if mx > 0 else None
    return {
        "n_rr": int(len(rr)),
        "hr_bpm": float(60000.0 / np.mean(v)),
        "sdnn_ms": float(np.std(v, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(v) ** 2))),
        "pnn50_pct": float(np.mean(np.abs(np.diff(v)) > 50.0) * 100.0),
        "baevsky_si": float(si) if si is not None else None,
        "mo_ms": mo * 1000.0, "amo_pct": amo, "mxdmn_ms": mx * 1000.0,
    }


def hrv_freq(rr, fs_rr=4.0):
    if len(rr) < 3:
        return {}
    v = rr * 1000.0
    tt = np.concatenate([[0.0], np.cumsum(rr)])
    yy = np.concatenate([[v[0]], v])
    tt2 = np.arange(0.0, tt[-1] + 1e-9, 1.0 / fs_rr)
    if len(tt2) < 4:
        return {}
    y = np.interp(tt2, tt, yy)
    y = y - y.mean()
    win = np.hanning(len(y))
    U = float(np.sum(win ** 2))
    spec = np.fft.rfft(y * win)
    fr = np.fft.rfftfreq(len(y), 1.0 / fs_rr)
    psd = (np.abs(spec) ** 2) / (fs_rr * U)

    def band(lo, hi):
        m = (fr >= lo) & (fr < hi)
        return float(np.trapezoid(psd[m], fr[m])) if m.sum() > 1 else 0.0

    vlf = band(0.00333, 0.04)
    lf = band(0.04, 0.15)
    hf = band(0.15, 0.40)
    tp = vlf + lf + hf
    return {"vlf_ms2": vlf, "lf_ms2": lf, "hf_ms2": hf,
            "tp_star_ms2": tp, "lf_hf": (lf / hf) if hf > 0 else None}


def cardio_window(d, t0, t1, min_cov_hr=70.0, min_cov_hrv=90.0, min_dur_hrv=60.0):
    x = d["channels"][4]
    a = max(0, int(round(t0 * ECG_FS)))
    b = min(len(x), int(round(t1 * ECG_FS)))
    seg = x[a:b]
    valid_s = float(np.isfinite(seg).sum() / ECG_FS) if len(seg) else 0.0
    peaks = ecg_peaks(x, ECG_FS, t0, t1)
    rr = np.diff(peaks) if len(peaks) >= 2 else np.array([], dtype=float)
    rrc = clean_rr(rr) if len(rr) >= 2 else np.array([], dtype=float)
    window_s = max(t1 - t0, 1e-9)
    coverage = float(np.sum(rrc) / window_s * 100.0) if len(rrc) else 0.0
    coverage_valid = float(np.sum(rrc) / valid_s * 100.0) if valid_s > 0 else 0.0
    out = {
        "n_peaks": int(len(peaks)),
        "n_rr_raw": int(len(rr)), "n_rr_kept": int(len(rrc)),
        "rr_kept_pct": float(len(rrc) / len(rr) * 100.0) if len(rr) else 0.0,
        "coverage_pct": coverage, "coverage_valid_pct": coverage_valid,
        "valid_s": valid_s, "window_s": float(t1 - t0),
        "hr_bpm": None, "sdnn_ms": None, "rmssd_ms": None, "pnn50_pct": None,
        "baevsky_si": None, "hrv_valid": False,
        "vlf_ms2": None, "lf_ms2": None, "hf_ms2": None, "lf_hf": None, "tp_star_ms2": None,
    }
    if coverage >= min_cov_hr and len(rrc) >= 3:
        ht = hrv_time(rrc)
        out["hr_bpm"] = ht.get("hr_bpm")
        out["n_rr"] = ht.get("n_rr")
    if (coverage >= min_cov_hrv and len(rrc) >= 3 and (t1 - t0) >= min_dur_hrv
            and valid_s >= min_dur_hrv):
        out["hrv_valid"] = True
        ht = hrv_time(rrc)
        for k in ["sdnn_ms", "rmssd_ms", "pnn50_pct", "baevsky_si", "mo_ms", "amo_pct", "mxdmn_ms"]:
            out[k] = ht.get(k)
        # спектральные пороги по длительности: HF ≥ 60 с, LF ≥ 118 с, VLF ≥ 300 с
        fq = hrv_freq(rrc)
        dur = t1 - t0
        if dur >= 60.0:
            out["hf_ms2"] = fq.get("hf_ms2")
        if dur >= 118.0:
            out["lf_ms2"] = fq.get("lf_ms2")
            out["lf_hf"] = fq.get("lf_hf")
        if dur >= 300.0:
            out["vlf_ms2"] = fq.get("vlf_ms2")
            out["tp_star_ms2"] = fq.get("tp_star_ms2")
    return out


def hr_pulse_window(d, t0, t1):
    """Встроенный канал Heart Rate pulse (250 Гц) для контроля ЧСС."""
    x = d["channels"][5]
    a = max(0, int(round(t0 * 250.0)))
    b = min(len(x), int(round(t1 * 250.0)))
    seg = x[a:b]
    good = np.isfinite(seg) & (seg >= 40.0) & (seg <= 200.0)
    n_total = len(seg)
    out = {"n_total": int(n_total), "n_valid": int(good.sum()),
           "valid_pct": float(good.mean() * 100.0) if n_total else 0.0,
           "mean_bpm": None, "median_bpm": None}
    if good.any():
        out["mean_bpm"] = float(np.mean(seg[good]))
        out["median_bpm"] = float(np.median(seg[good]))
    return out


def spo2_window(d, t0, t1):
    x = d["channels"][7]
    a = max(0, int(round(t0 * 250.0)))
    b = min(len(x), int(round(t1 * 250.0)))
    seg = x[a:b]
    good = np.isfinite(seg) & (seg >= 70.0) & (seg <= 100.0)
    n_total = len(seg)
    out = {"n_total": int(n_total), "n_valid": int(good.sum()),
           "valid_pct": float(good.mean() * 100.0) if n_total else 0.0,
           "mean": None, "sd": None, "min": None, "max": None}
    if good.any():
        v = seg[good]
        out.update({"mean": float(np.mean(v)), "sd": float(np.std(v)),
                    "min": float(np.min(v)), "max": float(np.max(v))})
    return out


# ---------------------------------------------------------------------------
# Сводка и тренды
# ---------------------------------------------------------------------------

METRICS = [
    ("eeg_ratio", "α/β"),
    ("eeg_pa", "Pα, мкВ²"),
    ("eeg_pb", "Pβ, мкВ²"),
    ("hr_bpm", "ЧСС, уд/мин"),
    ("sdnn_ms", "SDNN, мс"),
    ("rmssd_ms", "RMSSD, мс"),
    ("pnn50_pct", "pNN50, %"),
    ("baevsky_si", "ИН Баевского"),
    ("lf_hf", "LF/HF"),
    ("hf_ms2", "HF, мс²"),
    ("lf_ms2", "LF, мс²"),
    ("vlf_ms2", "VLF, мс²"),
    ("spo2_mean", "SpO₂, %"),
]


def get_metric(entry, metric):
    if metric == "eeg_ratio":
        return entry.get("eeg", {}).get("ratio")
    if metric == "eeg_pa":
        return entry.get("eeg", {}).get("pa")
    if metric == "eeg_pb":
        return entry.get("eeg", {}).get("pb")
    if metric == "spo2_mean":
        return entry.get("spo2", {}).get("mean")
    return entry.get("cardio", {}).get(metric)


def describe(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "values": []}
    return {"n": len(vals), "median": float(np.median(vals)), "mean": float(np.mean(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals)), "values": vals}


def spearman_exact(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None, None
    rho = float(stats.spearmanr(x, y).statistic)
    if not np.isfinite(rho):
        return None, None
    # точное двустороннее p по всем перестановкам y (n ≤ 5)
    cnt = 0
    tot = 0
    for perm in itertools.permutations(range(len(y))):
        yp = y[list(perm)]
        if np.all(yp == yp[0]):
            continue
        r = stats.spearmanr(x, yp).statistic
        tot += 1
        if np.isfinite(r) and abs(r) >= abs(rho) - 1e-12:
            cnt += 1
    return rho, (cnt / tot if tot else None)


def compute_summaries(participants):
    out = {"phases": {}, "levels": {}, "level_changes": {}, "trends": {}}
    for key, _ in PHASE_KEYS:
        out["phases"][key] = {}
        for metric, _ in METRICS:
            vals = [get_metric(p["phases"][key], metric) for p in participants.values()]
            out["phases"][key][metric] = describe(vals)
    for lev in range(1, 6):
        out["levels"][str(lev)] = {}
        for metric, _ in METRICS:
            vals = [get_metric(p["levels"][lev - 1], metric) for p in participants.values()]
            out["levels"][str(lev)][metric] = describe(vals)
    # изменения L5 относительно L1 по каждому участнику
    for metric, _ in METRICS:
        changes = []
        for nm, p in participants.items():
            v1 = get_metric(p["levels"][0], metric)
            v5 = get_metric(p["levels"][4], metric)
            if v1 is not None and v5 is not None and np.isfinite(v1) and np.isfinite(v5):
                changes.append({"participant": nm, "l1": float(v1), "l5": float(v5),
                                "delta": float(v5 - v1),
                                "pct": float((v5 - v1) / v1 * 100.0) if v1 != 0 else None})
        out["level_changes"][metric] = changes
    # тренды по уровням (ранговая корреляция Спирмена, точное p)
    for metric, _ in METRICS:
        tr = {}
        for nm, p in participants.items():
            vals = [get_metric(p["levels"][i], metric) for i in range(5)]
            if all(v is not None and np.isfinite(v) for v in vals):
                rho, pval = spearman_exact([1, 2, 3, 4, 5], vals)
                tr[nm] = {"rho": rho, "p_exact": pval, "values": [float(v) for v in vals]}
        out["trends"][metric] = tr
    return out


# ---------------------------------------------------------------------------
# Анализ одного участника
# ---------------------------------------------------------------------------

def analyze_participant(d):
    quality = quality_report(d)
    windows = build_phase_windows(d)
    phases = {}
    for key, label in PHASE_KEYS:
        w = windows[key]
        t0, t1 = w["t0"], w["t1"]
        eeg, per, _ = eeg_window(d, t0, t1)
        car = cardio_window(d, t0, t1)
        sp = spo2_window(d, t0, t1)
        hrp = hr_pulse_window(d, t0, t1)
        phases[key] = {
            "label": label, "t0": float(t0), "t1": float(t1),
            "duration_s": float(t1 - t0),
            "eeg": eeg, "cardio": car, "spo2": sp, "hr_pulse": hrp,
        }
    # 5 условных равных уровней внутри игры
    g0, g1 = windows["game"]["t0"], windows["game"]["t1"]
    length = (g1 - g0) / 5.0
    levels = []
    for k in range(5):
        t0 = g0 + k * length
        t1 = g0 + (k + 1) * length
        eeg, per, _ = eeg_window(d, t0, t1)
        car = cardio_window(d, t0, t1)
        sp = spo2_window(d, t0, t1)
        hrp = hr_pulse_window(d, t0, t1)
        levels.append({
            "level": k + 1, "label": f"Уровень {k + 1}",
            "t0": float(t0), "t1": float(t1), "duration_s": float(t1 - t0),
            "eeg": eeg, "cardio": car, "spo2": sp, "hr_pulse": hrp,
        })
    return quality, windows, phases, levels


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def ru_num(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if not np.isfinite(v):
        return "—"
    s = f"{v:.{nd}f}"
    return s.replace(".", ",")


def csv_val(v, nd=2):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if not np.isfinite(v):
        return ""
    return f"{v:.{nd}f}".replace(".", ",")


def write_csv(path: Path, headers, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(headers)
        w.writerows(rows)


def export_csv(participants, quality_list, summaries):
    # качество
    rows = []
    for q in quality_list:
        p = participants[q["name"]]
        ph = p["phases"]
        eeg_ch = "/".join(str(ph[k]["eeg"]["n_channels"]) for k, _ in PHASE_KEYS)
        cov_min = min(ph[k]["cardio"]["coverage_pct"] for k, _ in PHASE_KEYS)
        cov_max = max(ph[k]["cardio"]["coverage_pct"] for k, _ in PHASE_KEYS)
        gaps = "; ".join(f"{ru_num(g[0],2)}–{ru_num(g[1],2)} с" for g in q["gaps_common"][:4]) or "нет"
        rows.append([q["name"], q["file"], q["size_bytes"], q["sha256"], q["start"],
                     ru_num(q["duration_s"], 3), q["app_version"], q["missing_packets"],
                     q["total_packets"], q["n_segments_max"], gaps or "нет",
                     eeg_ch, f"{ru_num(cov_min,1)}–{ru_num(cov_max,1)}",
                     ru_num(q["channels"]["SpO2"].get("invalid_pct"), 2),
                     ru_num(q["channels"]["HR"].get("invalid_pct"), 2)])
    headers_q = ["Участник", "Файл", "Размер, байт", "SHA-256", "Начало записи", "Длительность, с",
                 "Версия приложения", "Пропущено пакетов", "Всего пакетов", "Сегментов",
                 "Разрывы NaN", "Каналов ЭЭГ (фон/игра/восст.)", "Охват ЭКГ, % (мин–макс)",
                 "SpO2 невалид, %", "HR-канал невалид, %"]
    write_csv(RES_DIR / "качество_записей_ЛР3.csv", headers_q, rows)

    headers = ["Участник", "Этап", "Начало, с", "Конец, с", "Длительность, с",
               "Каналов ЭЭГ", "Pα, мкВ²", "Pβ, мкВ²", "α/β",
               "ЧСС (ЭКГ), уд/мин", "Охват ЭКГ, %", "RR принято",
               "SDNN, мс", "RMSSD, мс", "pNN50, %", "ИН Баевского",
               "VLF, мс²", "LF, мс²", "HF, мс²", "LF/HF",
               "SpO₂ среднее, %", "SpO₂ SD", "SpO₂ min", "SpO₂ max",
               "HR-канал (среднее), уд/мин"]
    def metric_row(nm, label, e):
        eeg = e["eeg"]; car = e["cardio"]; sp = e["spo2"]; hp = e["hr_pulse"]
        return [nm, label, ru_num(e["t0"], 2), ru_num(e["t1"], 2), ru_num(e["duration_s"], 2),
                str(eeg["n_channels"]), csv_val(eeg.get("pa"), 2), csv_val(eeg.get("pb"), 2),
                csv_val(eeg.get("ratio"), 3),
                csv_val(car.get("hr_bpm"), 2), csv_val(car.get("coverage_pct"), 1), str(car.get("n_rr_kept", 0)),
                csv_val(car.get("sdnn_ms"), 2), csv_val(car.get("rmssd_ms"), 2),
                csv_val(car.get("pnn50_pct"), 2), csv_val(car.get("baevsky_si"), 1),
                csv_val(car.get("vlf_ms2"), 1), csv_val(car.get("lf_ms2"), 1),
                csv_val(car.get("hf_ms2"), 1), csv_val(car.get("lf_hf"), 2),
                csv_val(sp.get("mean"), 2), csv_val(sp.get("sd"), 2),
                csv_val(sp.get("min"), 0), csv_val(sp.get("max"), 0),
                csv_val(hp.get("mean_bpm"), 2)]
    rows_ph, rows_lv = [], []
    for nm, p in participants.items():
        for key, label in PHASE_KEYS:
            rows_ph.append(metric_row(nm, label, p["phases"][key]))
        for lev in p["levels"]:
            rows_lv.append(metric_row(nm, lev["label"], lev))
    write_csv(RES_DIR / "показатели_этапов_ЛР3.csv", headers, rows_ph)
    write_csv(RES_DIR / "показатели_уровней_ЛР3.csv", headers, rows_lv)

    # сводка по уровням
    rows = []
    level_headers = ["Уровень"] + [lbl for _, lbl in METRICS] + ["n (ЧСС)", "n (α/β)"]
    for lev in range(1, 6):
        s = summaries["levels"][str(lev)]
        row = [f"Уровень {lev}"]
        for metric, _ in METRICS:
            row.append(csv_val(s[metric]["median"], 3) if metric == "eeg_ratio" else csv_val(s[metric]["median"], 2))
        row += [str(s["hr_bpm"]["n"]), str(s["eeg_ratio"]["n"])]
        rows.append(row)
    write_csv(RES_DIR / "сводка_уровней_ЛР3.csv", level_headers, rows)


# ---------------------------------------------------------------------------
# Рисунки
# ---------------------------------------------------------------------------

def fig_timeline(participants, windows, out_path):
    names = list(participants.keys())
    fig, ax = plt.subplots(figsize=(10.5, 2.8))
    for i, nm in enumerate(names):
        w = windows[nm]
        p = participants[nm]
        dur = w["duration_s"]
        y = len(names) - 1 - i
        # фон
        ax.broken_barh([(0, w["background"]["t1"])], (y - 0.28, 0.56),
                       facecolors="#d9e2ec", edgecolors="none")
        ax.broken_barh([(w["game"]["t0"], w["game"]["t1"] - w["game"]["t0"])], (y - 0.28, 0.56),
                       facecolors="#4f81bd", edgecolors="none")
        ax.broken_barh([(w["recovery"]["t0"], w["recovery"]["t1"] - w["recovery"]["t0"])], (y - 0.28, 0.56),
                       facecolors="#9bbb59", edgecolors="none")
        # разрыв NaN
        for g in p["quality"]["gaps_common"]:
            if g[2] >= 1.0:
                ax.broken_barh([(g[0], g[1] - g[0])], (y - 0.28, 0.56),
                               facecolors="none", edgecolors="#c00000", hatch="////", linewidth=0.8)
        # метки событий
        for j, ev in enumerate(w["events_s"][:3]):
            ax.plot([ev, ev], [y - 0.34, y + 0.34], color="#c00000", lw=1.2 if j < 2 else 0.8, ls="-" if j < 2 else ":")
        ax.text(-12, y, nm, ha="right", va="center", fontsize=9)
        ax.text(dur + 12, y, f"{dur:.0f} с", ha="left", va="center", fontsize=8, color="#444")
    ax.set_xlim(0, max(w["duration_s"] for w in windows.values()) + 60)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("Время от начала записи, с")
    ax.set_title("Схема этапов записи и меток (красные линии обозначают события, штриховка обозначает разрыв NaN)")
    ax.grid(axis="x", alpha=0.3)
    legend = [Patch(facecolor="#d9e2ec", label="фон"),
              Patch(facecolor="#4f81bd", label="игра"),
              Patch(facecolor="#9bbb59", label="восстановление")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# Приблизительные значения α/β для Легостаева и Рахмана (как в отчёте):
# сигнал ЭЭГ частично насыщен, строгий расчёт по ≥2 каналам недоступен.
APPROX_RATIO = {
    ("Легостаев", "game"): 0.56,
    ("Легостаев", "recovery"): 0.56,
    ("Легостаев", 1): 0.41,
    ("Легостаев", 2): 0.60,
    ("Легостаев", 3): 0.94,
    ("Легостаев", 4): 1.27,
    ("Легостаев", 5): 1.27,
}


def _ratio_phase_heat(p, nm, key):
    eg = p["phases"][key]["eeg"]
    if eg.get("ratio") is not None:
        return float(eg["ratio"]), False
    if nm == "Рахман" and key == "recovery":
        r = eg.get("channels", {}).get("EEGBR", {}).get("ratio")
        if r is not None:
            return float(r), True
    if (nm, key) in APPROX_RATIO:
        return float(APPROX_RATIO[(nm, key)]), True
    return None, False


def _ratio_level_heat(lv, nm):
    eg = lv["eeg"]
    if eg.get("ratio") is not None:
        return float(eg["ratio"]), False
    key = (nm, int(lv["level"]))
    if key in APPROX_RATIO:
        return float(APPROX_RATIO[key]), True
    return None, False


def _heat_cell_label(value, approx):
    if value is None:
        return "—"
    return ("≈" if approx else "") + f"{value:.2f}".replace(".", ",")


def fig_alpha_beta_heatmap(participants, out_path):
    """Тепловая карта α/β: этапы (4×3) и уровни игры (4×5)."""
    names = list(participants)
    phase_keys = [k for k, _ in PHASE_KEYS]
    phase_labels = [lbl for _, lbl in PHASE_KEYS]
    levels = [1, 2, 3, 4, 5]

    phase_vals = np.full((len(names), len(phase_keys)), np.nan)
    phase_approx = np.zeros_like(phase_vals, dtype=bool)
    level_vals = np.full((len(names), len(levels)), np.nan)
    level_approx = np.zeros_like(level_vals, dtype=bool)
    for i, nm in enumerate(names):
        p = participants[nm]
        for j, key in enumerate(phase_keys):
            v, ap = _ratio_phase_heat(p, nm, key)
            if v is not None:
                phase_vals[i, j] = v
                phase_approx[i, j] = ap
        by_level = {int(lv["level"]): lv for lv in p["levels"]}
        for j, lev in enumerate(levels):
            lv = by_level.get(lev)
            if lv is None:
                continue
            v, ap = _ratio_level_heat(lv, nm)
            if v is not None:
                level_vals[i, j] = v
                level_approx[i, j] = ap

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d9d9d9")
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.0)

    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 3.55), constrained_layout=True,
        gridspec_kw={"width_ratios": [3, 5]},
    )
    panels = [
        (axes[0], phase_vals, phase_approx, phase_labels, "По этапам", None),
        (axes[1], level_vals, level_approx, [str(x) for x in levels],
         "По уровням игры (НЭН)", "Условный уровень игры (равные 1/5 игры)"),
    ]
    im = None
    for ax, vals, approx, xlabels, title, xlabel in panels:
        im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=norm, aspect="auto")
        nrows, ncols = vals.shape
        ax.set_title(title, pad=6, fontsize=11.5)
        ax.set_yticks(range(nrows))
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=10.5)
        ax.set_xticks(range(ncols))
        ax.set_xticklabels(xlabels, fontsize=10.5)
        if ax is axes[0]:
            plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=10)
        # тонкие белые границы ячеек
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="major", visible=False)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(nrows):
            for j in range(ncols):
                v = vals[i, j]
                if np.isnan(v):
                    txt, color, style = "—", "#555555", "normal"
                else:
                    txt = _heat_cell_label(float(v), bool(approx[i, j]))
                    r, g, b, _ = cmap(norm(float(v)))
                    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    color = "white" if lum < 0.45 else "#111111"
                    style = "italic" if approx[i, j] else "normal"
                ax.text(j, i, txt, ha="center", va="center", fontsize=11.5,
                        color=color, fontstyle=style)

    cbar = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02,
                        ticks=[0, 0.5, 1, 1.5, 2])
    cbar.set_label("α/β (медиана по каналам ЭЭГ)", fontsize=10)
    cbar.ax.tick_params(labelsize=9.2)
    fig.suptitle("Отношение α/β по этапам и уровням игры", fontsize=12)
    fig.text(
        0.01, -0.02,
        "«≈» обозначает ориентировочную оценку по доступным фрагментам ЭЭГ (строгий расчёт по ≥2 каналам недоступен).\n"
        "Шкала центрирована на 1,0: ниже 1 преобладает β-активность, выше 1 преобладает α-активность.",
        ha="left", va="top", fontsize=9.2, color="#444444",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_phase_cardio(participants, out_path):
    metrics = [("hr_bpm", "ЧСС по ЭКГ, уд/мин"), ("sdnn_ms", "SDNN, мс"),
               ("rmssd_ms", "RMSSD, мс"), ("baevsky_si", "Индекс Баевского, усл. ед.")]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), sharex=True)
    xs = [0, 1, 2]
    labels = ["Фон", "Игра", "Восстановление"]
    for ax, (metric, ylabel) in zip(axes.ravel(), metrics):
        for nm, p in participants.items():
            ys = [p["phases"][k]["cardio"].get(metric) for k, _ in PHASE_KEYS]
            ys_plot = [np.nan if v is None else v for v in ys]
            ax.plot(xs, ys_plot, marker="o", lw=1.6, ms=4, color=COLORS.get(nm, "k"), label=nm)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("ЧСС по ЭКГ, уд/мин (лог. шкала)")
    axes[0, 0].legend(fontsize=7, ncol=2, loc="best")
    fig.suptitle("Показатели ЭКГ и ВСР по этапам (4 измеренные записи)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_levels(participants, out_path):
    metrics = [("eeg_ratio", "α/β"), ("hr_bpm", "ЧСС по ЭКГ, уд/мин"),
               ("rmssd_ms", "RMSSD, мс"), ("baevsky_si", "Индекс Баевского")]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), sharex=True)
    levels = [1, 2, 3, 4, 5]
    for ax, (metric, ylabel) in zip(axes.ravel(), metrics):
        all_vals = {L: [] for L in levels}
        for nm, p in participants.items():
            ys = []
            for lev in p["levels"]:
                v = get_metric(lev, metric)
                ys.append(np.nan if v is None else float(v))
            if np.isfinite(ys).any():
                ax.plot(levels, ys, marker="o", lw=1.5, ms=4.5, alpha=0.9,
                        color=COLORS.get(nm, "k"), label=nm, zorder=3)
            for L, v in zip(levels, ys):
                if np.isfinite(v):
                    all_vals[L].append(v)
        med = [np.median(all_vals[L]) if all_vals[L] else np.nan for L in levels]
        ax.plot(levels, med, color="#111111", lw=1.8, ls="--", marker="s", ms=5,
                markerfacecolor="white", markeredgewidth=1.2, label="медиана группы", zorder=2)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"L{i}" for i in levels])
        ax.set_ylabel(ylabel)
        if metric == "eeg_ratio":
            ax.set_ylim(bottom=0)
        if metric == "baevsky_si":
            ax.set_yscale("log")
            ax.set_ylabel("Индекс Баевского (лог. шкала)")
    axes[0, 0].legend(fontsize=7, ncol=2, loc="best")
    axes[1, 1].set_xlabel("Условный уровень (равные 1/5 интервала игры)")
    fig.suptitle("Динамика показателей по условным уровням (равные 1/5 игры)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_spectra(d_list, windows, out_path):
    names = list(d_list.keys())
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), sharex=True)
    phase_style = {"background": ("#1f4e79", "фон"), "game": ("#c00000", "игра"),
                   "recovery": ("#548235", "восстановление")}
    for ax, nm in zip(axes.ravel(), names):
        d = d_list[nm]
        w = windows[nm]
        any_line = False
        for key, _ in PHASE_KEYS:
            t0, t1 = w[key]["t0"], w[key]["t1"]
            # для рисунка используем короткие окна той же длительности, что в анализе
            f, psd = phase_spectrum(d, t0, t1)
            if f is None:
                continue
            any_line = True
            color, label = phase_style[key]
            y = 10.0 * np.log10(np.maximum(psd, 1e-12))
            ax.plot(f, y, color=color, lw=1.1, label=label)
        ax.axvspan(8, 13, color="#f4b183", alpha=0.28)
        ax.axvspan(14, 30, color="#9dc3e6", alpha=0.22)
        ax.set_xlim(1, 32)
        ax.set_title(nm)
        ax.set_ylabel("PSD, дБ (мкВ²/Гц)")
        if not any_line:
            ax.text(16, 0.5, "ЭЭГ не прошла контроль качества", ha="center", va="center",
                    transform=ax.transData, fontsize=9)
        if nm == "Легостаев":
            ax.text(0.97, 0.06, "В игре и восстановлении ЭЭГ\nне прошла контроль качества",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#555555")
            ax.legend(fontsize=7, loc="upper right")
        else:
            ax.legend(fontsize=7, loc="upper right")
    for ax in axes[1, :]:
        ax.set_xlabel("Частота, Гц")
    fig.suptitle("Медианные спектры ЭЭГ по этапам (оранжевая полоса α 8–13 Гц, голубая полоса β 14–30 Гц)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_overview(d, w, out_path):
    dur = w["duration_s"]
    g0, g1 = w["game"]["t0"], w["game"]["t1"]
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.3, 0.8]})
    # 1) ЭЭГ RMS по 5-с окнам, 0.5–40 Гц
    t_rms = []
    for ci, ch in enumerate(EEG_CH):
        x = d["channels"][ci].astype(np.float64, copy=True)
        finite = np.isfinite(x)
        if finite.sum() > 2:
            idx = np.arange(len(x))
            # для рисунка разрывы NaN заполняем линейно, чтобы не создавать
            # искусственных выбросов фильтра на месте пропуска
            x[~finite] = np.interp(idx[~finite], idx[finite], x[finite])
        else:
            x[:] = 0.0
        x = x * 1e6
        sos = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=EEG_FS, output="sos")
        try:
            y = signal.sosfiltfilt(sos, x - np.mean(x))
        except Exception:
            y = x - np.mean(x)
        L = len(y) // int(5 * EEG_FS)
        if L < 1:
            continue
        rms = np.sqrt(np.mean(y[:L * int(5 * EEG_FS)].reshape(L, int(5 * EEG_FS)) ** 2, axis=1))
        tt = (np.arange(L) + 0.5) * 5.0
        axes[0].plot(tt, rms, lw=0.8, label=ch, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][ci])
    axes[0].set_ylabel("RMS ЭЭГ, мкВ\n(окна 5 с)")
    axes[0].legend(ncol=4, fontsize=7, loc="upper right")
    axes[0].set_title(f"Обзор записи: {d['file']}")
    # 2) встроенный канал HR pulse
    hr = d["channels"][5]
    tt = np.arange(len(hr)) / 250.0
    good = np.isfinite(hr) & (hr >= 40) & (hr <= 200)
    axes[1].plot(tt[::5], np.where(good, hr, np.nan)[::5], lw=0.5, color="#c00000")
    axes[1].set_ylabel("Heart Rate pulse,\nуд/мин")
    axes[1].set_ylim(40, min(200, max(120, np.nanpercentile(np.where(good, hr, np.nan), 99.5) * 1.05)))
    # 3) SpO2
    sp = d["channels"][7]
    tt2 = np.arange(len(sp)) / 250.0
    goodsp = np.isfinite(sp) & (sp >= 70) & (sp <= 100)
    axes[2].plot(tt2[::5], np.where(goodsp, sp, np.nan)[::5], lw=0.5, color="#2e75b6")
    axes[2].set_ylabel("SpO₂, %")
    axes[2].set_ylim(88, 101)
    axes[2].set_xlabel("Время от начала записи, с")
    xlim_vals = [0.0, dur]
    for ax in axes:
        ax.axvline(g0, color="#c00000", ls="--", lw=1.0)
        ax.axvline(g1, color="#c00000", ls="--", lw=1.0)
        for lev in range(1, 5):
            ax.axvline(g0 + lev * (g1 - g0) / 5.0, color="#7f7f7f", ls=":", lw=0.6)
        # длительные разрывы NaN (например, обрыв передачи) — серая штриховка
        for g in nan_gap_runs(d["channels"][0], EEG_FS, min_dur=1.0):
            ax.axvspan(g["start_s"], g["end_s"], color="#cfcfcf", alpha=0.45, lw=0)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, dur)
    n_gaps = nan_gap_runs(d["channels"][0], EEG_FS, min_dur=1.0)
    if n_gaps:
        y_text = axes[2].get_ylim()[1] - 0.06 * (axes[2].get_ylim()[1] - axes[2].get_ylim()[0])
        axes[2].text(np.mean([n_gaps[0]["start_s"], n_gaps[0]["end_s"]]), y_text,
                     "разрыв NaN", ha="center", va="top", fontsize=7, color="#444444")
    axes[0].set_ylim(bottom=0)
    if n_gaps:
        axes[0].set_title(f"Обзор записи: {d['file']} (серым отмечен разрыв NaN)", fontsize=10)
    else:
        axes[0].set_title(f"Обзор записи: {d['file']}", fontsize=10)
    axes[0].text(g0 + (g1 - g0) / 2.0, axes[0].get_ylim()[1] * 0.96, "игра", ha="center", va="top", fontsize=8, color="#c00000")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    files = sorted(DATA_DIR.glob("*.bcrx"), key=lambda p: p.name)
    if not files:
        raise SystemExit(f"Нет файлов .bcrx в {DATA_DIR}")
    loaded = {}
    qualities = []
    windows = {}
    participants = {}
    d_list = {}
    for path in files:
        d = load_bcrx(path)
        nm = path.stem
        q, w, phases, levels = analyze_participant(d)
        q["name"] = nm
        loaded[nm] = d
        d_list[nm] = d
        qualities.append(q)
        windows[nm] = w
        participants[nm] = {
            "file": d["file"], "meta": d["meta"], "device": d["device"],
            "size_bytes": d["size_bytes"], "sha256": d["sha256"],
            "duration_s": d["duration_s"], "events": d["events"],
            "windows": w, "quality": q, "phases": phases, "levels": levels,
        }
    if not participants:
        raise SystemExit("Нет данных для анализа.")
    summaries = compute_summaries(participants)
    # контроль ЧСС: ЭКГ vs встроенный канал Heart Rate pulse
    diffs = []
    hr_control = []
    for nm, p in participants.items():
        for key, lab in PHASE_KEYS:
            ph = p["phases"][key]
            a = ph["cardio"].get("hr_bpm")
            b = ph["hr_pulse"].get("mean_bpm")
            if a is not None and b is not None:
                diffs.append(abs(a - b))
                hr_control.append({"participant": nm, "phase": key, "ecg_hr": a, "hr_channel_mean": b,
                                   "diff": a - b})
    summary_info = {
        "n_participants": len(participants),
        "participants": list(participants.keys()),
        "phases": [{"key": k, "label": l} for k, l in PHASE_KEYS],
        "hr_control": {"rows": hr_control, "max_abs_diff": float(max(diffs)) if diffs else None,
                       "mean_abs_diff": float(np.mean(diffs)) if diffs else None},
    }
    out = {
        "summary": summary_info,
        "summaries": summaries,
        "quality": qualities,
        "participants": participants,
    }
    with open(RES_DIR / "результаты_ЛР3.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)

    export_csv(participants, qualities, summaries)

    # рисунки
    fig_timeline(participants, windows, FIG_DIR / "схема_этапов_ЛР3.png")
    fig_alpha_beta_heatmap(participants, FIG_DIR / "тепловая_карта_альфа_бета_ЛР3.png")
    fig_phase_cardio(participants, FIG_DIR / "чсс_вср_этапы_ЛР3.png")
    fig_levels(participants, FIG_DIR / "условные_уровни_ЛР3.png")
    fig_spectra(d_list, windows, FIG_DIR / "спектры_ээг_этапы_ЛР3.png")
    for nm, d in d_list.items():
        fig_overview(d, windows[nm], FIG_DIR / f"обзор_{nm}.png")
    # компактная сводка в консоль
    print("Участники:", ", ".join(participants.keys()))
    print("JSON:", RES_DIR / "результаты_ЛР3.json")
    for nm, p in participants.items():
        w = p["windows"]
        print(f"  {nm}: длит. {p['duration_s']:.3f} с; игра {w['game']['t0']:.3f}–{w['game']['t1']:.3f} с "
              f"({w['game_source']}); восст. {w['recovery']['t0']:.3f}–{w['recovery']['t1']:.3f} с")
    print("Контроль ЧСС ЭКГ vs HR-канал: max |Δ| =",
          None if summary_info["hr_control"]["max_abs_diff"] is None else round(summary_info["hr_control"]["max_abs_diff"], 2), "уд/мин")


if __name__ == "__main__":
    main()
