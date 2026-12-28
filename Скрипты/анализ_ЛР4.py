#!/usr/bin/env python3
"""Расчёт показателей ЛР4 «Монотония» по измеренным записям .bcrx.

Протокол: фон ~2 мин — монотония ~40 мин — восстановление ~2 мин.
Дополнительно (по требованию преподавателя) игровой/рабочий интервал
монотонии делится на последовательные пятиминутные окна; после полных
пятиминутных окон остаток выделяется отдельным окном «Остаток».

Чтение .bcrx — тот же контейнер BioCapture (header.xml + *.rec, сырой
DEFLATE wbits=-15, float32 LE), что и в ЛР3. Методы ЭЭГ, ЭКГ/ВСР и SpO2
согласованы с ЛР3, чтобы результаты были сопоставимы.

Результаты: ЛР4/Результаты/результаты_ЛР4.json, CSV-таблицы и рисунки.
Запуск из корня репозитория:  python3 Скрипты/анализ_ЛР4.py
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
LAB_DIR = ROOT / "ЛР4"
DATA_DIR = LAB_DIR / "Данные"
RES_DIR = LAB_DIR / "Результаты"
FIG_DIR = RES_DIR / "рисунки"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CH_NAMES = ["EEGFR", "EEGFL", "EEGBR", "EEGBL", "ECG", "HR", "PPG", "SpO2"]
EEG_CH = CH_NAMES[:4]
FS = {"EEGFR": 500.0, "EEGFL": 500.0, "EEGBR": 500.0, "EEGBL": 500.0, "ECG": 500.0,
      "HR": 250.0, "PPG": 250.0, "SpO2": 250.0}
EEG_FS = 500.0
ECG_FS = 500.0
PHASE_KEYS = [("background", "Фон"), ("load", "Монотония"), ("recovery", "Восстановление")]
WINDOW_S = 300.0
COLORS = {"Легостаев": "#1f77b4", "Овчинников": "#d62728", "Рахман": "#2ca02c"}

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
            out.append({"start_s": float(a / fs), "end_s": float(b / fs),
                        "duration_s": float(dur), "n_samples": int(b - a)})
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
        "file": path.name, "path": path, "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "meta": meta, "device": dev, "signals": sigs, "events": events,
        "channels": channels, "seg_counts": seg_counts, "seg_lens": seg_lens,
        "duration_ticks_s": dur_ticks,
        "duration_data_s": dur_data, "duration_s": dur_eff,
    }


def event_times(d):
    return [e["time_s"] for e in d["events"]]


# ---------------------------------------------------------------------------
# Границы этапов и ECG-поправка для фона
# ---------------------------------------------------------------------------

def build_phase_windows(d):
    dur = d["duration_s"]
    ev = event_times(d)
    if len(ev) >= 2:
        g0, g1 = ev[0], ev[1]
        load_source = "events"
        markers = True
    else:
        g0, g1 = 120.0, dur - 120.0
        load_source = "protocol_2_40_2"
        markers = False
    bg_t0, bg_t1 = 3.0, max(4.0, g0 - 1.0)
    rec_t0, rec_t1 = g1, min(g1 + 120.0, dur - 1.0)
    w = {
        "background": {"t0": float(bg_t0), "t1": float(bg_t1), "ecg_t0": float(bg_t0),
                       "ecg_t1": float(bg_t1), "ecg_note": ""},
        "load": {"t0": float(g0), "t1": float(g1), "ecg_t0": float(g0),
                 "ecg_t1": float(g1), "ecg_note": ""},
        "recovery": {"t0": float(rec_t0), "t1": float(rec_t1), "ecg_t0": float(rec_t0),
                     "ecg_t1": float(rec_t1), "ecg_note": ""},
        "load_source": load_source, "has_markers": markers,
        "events_s": ev, "duration_s": float(dur),
        "initial_trim_s": 3.0, "final_trim_s": 1.0,
    }
    # Если фоновый интервал ЭКГ не проходит порог охвата (например, переходный
    # артефакт/дрейф в начале записи), ищем наиболее ранний подинтервал [t, bg_t1],
    # начиная с которого охват >= 99 %, все RR приняты и ВСР валидна (>=60 с).
    base = cardio_window(d, w["background"]["ecg_t0"], w["background"]["ecg_t1"])
    if (base.get("coverage_pct") or 0.0) < 70.0 or base.get("hr_bpm") is None:
        chosen = None
        t = bg_t0
        while t <= bg_t1 - 60.0 + 1e-9:
            cc = cardio_window(d, float(t), bg_t1)
            if (cc.get("coverage_pct") or 0.0) >= 99.0 and cc.get("hrv_valid") \
                    and cc.get("n_rr_kept", 0) == cc.get("n_rr_raw", -1):
                chosen = float(t)
                break
            t += 0.5
        if chosen is not None:
            w["background"]["ecg_t0"] = float(chosen)
            w["background"]["ecg_note"] = (
                f"ЭКГ в фоне анализируется с {chosen:.2f} с по {bg_t1:.2f} с "
                f"({bg_t1 - chosen:.2f} с): в начале окна 3,00–{chosen:.2f} с — "
                f"переходный артефакт/дрейф ЭКГ, исходный охват {base.get('coverage_pct', 0):.1f} %")
    return w


def quality_report(d):
    out = {
        "file": d["file"], "size_bytes": d["size_bytes"], "sha256": d["sha256"],
        "duration_s": d["duration_s"], "duration_ticks_s": d["duration_ticks_s"],
        "start": d["meta"].get("RecordingStartTime"),
        "app_version": d["meta"].get("ApplicationVersion"),
        "total_packets": int(d["meta"].get("TotalPackets") or 0),
        "missing_packets": int(d["meta"].get("MissingPacketCount") or 0),
        "device": d["device"], "signals": d["signals"], "events": d["events"],
        "seg_counts": d["seg_counts"], "n_segments_max": int(max(d["seg_counts"])),
        "channels": {},
    }
    for ci, name in enumerate(CH_NAMES):
        x = d["channels"][ci]
        fs = FS[name]
        finite = np.isfinite(x)
        gaps = nan_gap_runs(x, fs, min_dur=0.0)
        gaps_long = [g for g in gaps if g["duration_s"] >= 0.05]
        chan = {
            "n_samples": int(len(x)), "fs": fs, "duration_s": float(len(x) / fs),
            "n_segments": int(d["seg_counts"][ci]),
            "nan_pct": float((~finite).mean() * 100.0) if len(x) else 100.0,
            "n_nan": int((~finite).sum()), "gaps": gaps_long, "n_gaps": len(gaps),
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
                chan["flat_pct"] = float((np.abs(np.diff(vals)) < 1e-12).mean() * 100.0) if len(vals) > 1 else 100.0
            if name == "HR":
                chan["invalid_pct"] = float((~np.isfinite(x) | (x < 40) | (x > 200)).mean() * 100.0)
                chan["code_511_pct"] = float((x == 511).mean() * 100.0)
            if name == "SpO2":
                chan["invalid_pct"] = float((~np.isfinite(x) | (x < 70) | (x > 100)).mean() * 100.0)
                chan["code_127_pct"] = float((x == 127).mean() * 100.0)
        out["channels"][name] = chan
    gap_set = set()
    for name in ["EEGFR", "EEGFL", "EEGBR", "EEGBL", "ECG"]:
        for g in out["channels"][name]["gaps"]:
            gap_set.add((round(g["start_s"], 3), round(g["end_s"], 3), round(g["duration_s"], 3)))
    out["gaps_common"] = sorted(gap_set)
    return out


# ---------------------------------------------------------------------------
# ЭЭГ (методы согласованы с ЛР3)
# ---------------------------------------------------------------------------

def epoch_power_series(x, fs, t0, t1, win=4.0, step=2.0, collect_psd=False):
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
        y = w * 1e6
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
    per = {}
    spectra = {}
    f_axis = None
    for ci, ch in enumerate(EEG_CH):
        rows, f_axis = epoch_power_series(d["channels"][ci], EEG_FS, t0, t1, win=win,
                                          step=step, collect_psd=collect_psd)
        n_total = len(rows)
        valid_rows = [r for r in rows if r["valid"]]
        reasons = defaultdict(int)
        for r in rows:
            if not r["valid"]:
                reasons[r["reason"]] += 1
        n_valid = len(valid_rows)
        frac = n_valid / n_total if n_total else 0.0
        entry = {"ch": ch, "n_total": n_total, "n_valid": n_valid, "frac_valid": frac,
                 "reject": dict(reasons), "valid": False, "pa": None, "pb": None, "ratio": None}
        if n_valid > 0 and frac >= min_valid_frac:
            entry["valid"] = True
            entry["pa"] = float(np.median([r["pa"] for r in valid_rows]))
            entry["pb"] = float(np.median([r["pb"] for r in valid_rows]))
            entry["ratio"] = float(np.median([r["ratio"] for r in valid_rows]))
            if collect_psd:
                spectra[ch] = np.median(np.stack([r["psd"] for r in valid_rows], axis=0), axis=0)
        per[ch] = entry
    usable = [ch for ch in EEG_CH if per[ch]["valid"]]
    agg = {"n_channels": len(usable), "usable_channels": usable, "pa": None, "pb": None,
           "ratio": None, "ratio_sum": None, "min_channels_required": min_channels}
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
    agg, per, spec = eeg_window(d, t0, t1, win=win, step=step, collect_psd=True)
    usable = agg["usable_channels"]
    if not usable or spec is None or spec.get("f") is None:
        return None, None
    psds = [spec["by_channel"][ch] for ch in usable if ch in spec["by_channel"]]
    if not psds:
        return None, None
    return spec["f"], np.median(np.stack(psds, axis=0), axis=0)


# ---------------------------------------------------------------------------
# ЭКГ, ЧСС, ВСР, SpO2 (методы согласованы с ЛР3)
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
        "n_rr": int(len(rr)), "hr_bpm": float(60000.0 / np.mean(v)),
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
    return {"vlf_ms2": vlf, "lf_ms2": lf, "hf_ms2": hf, "tp_star_ms2": tp,
            "lf_hf": (lf / hf) if hf > 0 else None}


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
        "n_peaks": int(len(peaks)), "n_rr_raw": int(len(rr)), "n_rr_kept": int(len(rrc)),
        "rr_kept_pct": float(len(rrc) / len(rr) * 100.0) if len(rr) else 0.0,
        "coverage_pct": coverage, "coverage_valid_pct": coverage_valid,
        "valid_s": valid_s, "window_s": float(t1 - t0),
        "hr_bpm": None, "n_rr": int(len(rrc)), "sdnn_ms": None, "rmssd_ms": None,
        "pnn50_pct": None, "baevsky_si": None, "hrv_valid": False,
        "vlf_ms2": None, "lf_ms2": None, "hf_ms2": None, "lf_hf": None, "tp_star_ms2": None,
    }
    if coverage >= min_cov_hr and len(rrc) >= 3:
        ht = hrv_time(rrc)
        out["hr_bpm"] = ht.get("hr_bpm")
    if (coverage >= min_cov_hrv and len(rrc) >= 3 and (t1 - t0) >= min_dur_hrv
            and valid_s >= min_dur_hrv):
        out["hrv_valid"] = True
        ht = hrv_time(rrc)
        for k in ["sdnn_ms", "rmssd_ms", "pnn50_pct", "baevsky_si", "mo_ms", "amo_pct", "mxdmn_ms"]:
            out[k] = ht.get(k)
        fq = hrv_freq(rrc)
        dur = t1 - t0
        # пороги длительности: HF >= 60 с, LF >= 118 с, VLF/TP* >= 300 с
        if dur >= 60.0:
            out["hf_ms2"] = fq.get("hf_ms2")
        if dur >= 118.0:
            out["lf_ms2"] = fq.get("lf_ms2")
            out["lf_hf"] = fq.get("lf_hf")
        if dur >= 300.0:
            out["vlf_ms2"] = fq.get("vlf_ms2")
            out["tp_star_ms2"] = fq.get("tp_star_ms2")
            out["lf_ms2"] = fq.get("lf_ms2")
            out["hf_ms2"] = fq.get("hf_ms2")
            out["lf_hf"] = fq.get("lf_hf")
    return out


def hr_pulse_window(d, t0, t1):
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
# Сводка, сравнения, тренды
# ---------------------------------------------------------------------------

METRICS = [
    ("eeg_ratio", "α/β"), ("eeg_pa", "Pα, мкВ²"), ("eeg_pb", "Pβ, мкВ²"),
    ("hr_bpm", "ЧСС, уд/мин"), ("sdnn_ms", "SDNN, мс"), ("rmssd_ms", "RMSSD, мс"),
    ("pnn50_pct", "pNN50, %"), ("baevsky_si", "ИН Баевского"),
    ("lf_ms2", "LF, мс²"), ("hf_ms2", "HF, мс²"), ("lf_hf", "LF/HF"),
    ("vlf_ms2", "VLF, мс²"), ("tp_star_ms2", "TP*, мс²"),
    ("spo2_mean", "SpO₂, %"), ("hr_pulse_bpm", "HR-канал, уд/мин"),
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
    if metric == "hr_pulse_bpm":
        return entry.get("hr_pulse_ecg", entry.get("hr_pulse", {})).get("mean_bpm")
    return entry.get("cardio", {}).get(metric)


def describe(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "values": []}
    return {"n": len(vals), "median": float(np.median(vals)), "mean": float(np.mean(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals)), "values": vals}


_PERM_CACHE = {}


def _perm_matrix(n):
    if n not in _PERM_CACHE:
        _PERM_CACHE[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    return _PERM_CACHE[n]


def spearman_exact(x, y):
    """ρ Спирмена и точное двустороннее p по всем перестановкам (n ≤ 8)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) != len(y) or len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None, None
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx0 = rx - rx.mean()
    ry0 = ry - ry.mean()
    den = float(np.sqrt(np.sum(rx0 ** 2) * np.sum(ry0 ** 2)))
    if den <= 0:
        return None, None
    rho = float(np.dot(rx0, ry0) / den)
    n = len(x)
    if n <= 8:
        P = _perm_matrix(n)
        cnt = 0
        total = P.shape[0]
        for i in range(0, total, 20000):
            chunk = P[i:i + 20000]
            rr = (ry0[chunk] @ rx0) / den
            cnt += int(np.sum(np.abs(rr) >= abs(rho) - 1e-12))
        return rho, float(cnt / total)
    # для n > 8 точный перебор не используется
    if abs(rho) >= 1.0:
        return rho, 0.0
    tval = rho * math.sqrt((n - 2.0) / (1.0 - rho * rho))
    return rho, float(2.0 * stats.t.sf(abs(tval), n - 2))


def compute_summaries(participants):
    out = {"phases": {}, "windows": {}, "changes": {}, "trends": {}}
    for key, _ in PHASE_KEYS:
        out["phases"][key] = {metric: describe([get_metric(p["phases"][key], metric)
                                                for p in participants.values()])
                              for metric, _ in METRICS}
    max_full = max((max([w["index"] for w in p["windows"] if w["kind"] == "full"], default=0))
                   for p in participants.values())
    for idx in range(1, max_full + 1):
        row = {}
        for metric, _ in METRICS:
            vals = [get_metric(w, metric) for p in participants.values()
                    for w in p["windows"] if w["kind"] == "full" and w["index"] == idx]
            row[metric] = describe(vals)
        out["windows"][str(idx)] = row
    out["n_full_windows"] = int(max_full)
    for metric, _ in METRICS:
        changes = []
        trends = {}
        for nm, p in participants.items():
            full = [w for w in p["windows"] if w["kind"] == "full"]
            full = sorted(full, key=lambda w: w["index"])
            if not full:
                continue
            v_first = get_metric(full[0], metric)
            v_last = get_metric(full[-1], metric)
            if v_first is not None and v_last is not None:
                changes.append({
                    "participant": nm, "first_window": full[0]["index"],
                    "last_window": full[-1]["index"], "first": float(v_first),
                    "last": float(v_last), "delta": float(v_last - v_first),
                    "pct": float((v_last - v_first) / abs(v_first) * 100.0) if v_first != 0 else None,
                })
            vals = [get_metric(w, metric) for w in full]
            if all(v is not None and np.isfinite(v) for v in vals):
                rho, pval = spearman_exact([w["index"] for w in full], vals)
                trends[nm] = {"rho": rho, "p_exact": pval, "n_windows": len(vals),
                              "indices": [int(w["index"]) for w in full],
                              "values": [float(v) for v in vals]}
        out["changes"][metric] = changes
        out["trends"][metric] = trends
    return out


def analyze_participant(d):
    quality = quality_report(d)
    w = build_phase_windows(d)
    phases = {}
    for key, label in PHASE_KEYS:
        ph = w[key]
        t0, t1 = ph["t0"], ph["t1"]
        e0, e1 = ph["ecg_t0"], ph["ecg_t1"]
        eeg, _, _ = eeg_window(d, t0, t1)
        car = cardio_window(d, e0, e1)
        sp = spo2_window(d, t0, t1)
        hp = hr_pulse_window(d, t0, t1)
        hp_ecg = hr_pulse_window(d, e0, e1)
        phases[key] = {
            "label": label, "t0": float(t0), "t1": float(t1),
            "duration_s": float(t1 - t0),
            "ecg_t0": float(e0), "ecg_t1": float(e1),
            "ecg_duration_s": float(e1 - e0), "ecg_note": ph.get("ecg_note", ""),
            "eeg": eeg, "cardio": car, "spo2": sp,
            "hr_pulse": hp, "hr_pulse_ecg": hp_ecg,
        }
    g0, g1 = w["load"]["t0"], w["load"]["t1"]
    n_full = int(np.floor((g1 - g0) / WINDOW_S))
    rem = (g1 - g0) - n_full * WINDOW_S
    windows = []
    for k in range(n_full):
        t0 = g0 + k * WINDOW_S
        t1 = t0 + WINDOW_S
        windows.append(_window_entry(d, k + 1, "full", f"Окно {k + 1}", t0, t1))
    if rem > 1.0:
        t0 = g0 + n_full * WINDOW_S
        t1 = g1
        windows.append(_window_entry(d, n_full + 1, "tail", "Остаток", t0, t1))
    return quality, w, phases, windows


def _window_entry(d, idx, kind, label, t0, t1):
    eeg, _, _ = eeg_window(d, t0, t1)
    car = cardio_window(d, t0, t1)
    sp = spo2_window(d, t0, t1)
    hp = hr_pulse_window(d, t0, t1)
    return {"index": int(idx), "kind": kind, "label": label, "t0": float(t0), "t1": float(t1),
            "duration_s": float(t1 - t0), "eeg": eeg, "cardio": car,
            "spo2": sp, "hr_pulse": hp}


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def ru_num(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "да" if v else "нет"
    if not np.isfinite(v):
        return "—"
    return f"{float(v):.{nd}f}".replace(".", ",")


def csv_val(v, nd=2):
    if v is None or isinstance(v, str):
        return ""
    try:
        vf = float(v)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(vf):
        return ""
    return f"{vf:.{nd}f}".replace(".", ",")


def write_csv(path: Path, headers, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(headers)
        w.writerows(rows)


def export_csv(participants, quality_list, summaries):
    rows = []
    for q in quality_list:
        p = participants[q["name"]]
        ph = p["phases"]
        nch = "/".join(str(ph[k]["eeg"]["n_channels"]) for k, _ in PHASE_KEYS)
        cov = [ph[k]["cardio"].get("coverage_pct") for k, _ in PHASE_KEYS]
        cov_ok = [float(c) for c in cov if c is not None]
        gaps = "; ".join(f"{ru_num(g[0], 2)}–{ru_num(g[1], 2)} с" for g in q["gaps_common"][:6]) or "нет"
        n_full = sum(1 for w in p["windows"] if w["kind"] == "full")
        tails = [w for w in p["windows"] if w["kind"] == "tail"]
        tail_txt = f"{ru_num(tails[0]['duration_s'], 1)} с" if tails else "нет"
        rows.append([q["name"], q["file"], q["size_bytes"], q["sha256"], q["start"],
                     ru_num(q["duration_s"], 3), q["app_version"], q["missing_packets"],
                     q["total_packets"], q["n_segments_max"], gaps or "нет",
                     nch, f"{ru_num(min(cov_ok), 1)}–{ru_num(max(cov_ok), 1)}",
                     n_full, tail_txt,
                     ru_num(q["channels"]["SpO2"].get("invalid_pct"), 2),
                     ru_num(q["channels"]["HR"].get("invalid_pct"), 2)])
    write_csv(RES_DIR / "качество_записей_ЛР4.csv",
              ["Участник", "Файл", "Размер, байт", "SHA-256", "Начало записи",
               "Длительность, с", "Версия приложения", "Пропущено пакетов",
               "Всего пакетов", "Сегментов", "Разрывы NaN", "Каналов ЭЭГ (фон/монот./восст.)",
               "Охват ЭКГ, % (мин–макс по этапам)", "Полных 5-мин окон", "Остаток",
               "SpO2 невалид, %", "HR-канал невалид, %"], rows)

    metric_headers = ["Участник", "Этап", "Начало, с", "Конец, с", "Длительность, с",
                      "ЭКГ начало, с", "ЭКГ конец, с", "Каналов ЭЭГ", "Pα, мкВ²", "Pβ, мкВ²",
                      "α/β", "ЧСС (ЭКГ), уд/мин", "Охват ЭКГ, %", "RR принято",
                      "SDNN, мс", "RMSSD, мс", "pNN50, %", "ИН Баевского",
                      "VLF, мс²", "LF, мс²", "HF, мс²", "LF/HF", "TP*, мс²",
                      "SpO₂ среднее, %", "SpO₂ SD", "SpO₂ min", "SpO₂ max",
                      "HR-канал (среднее), уд/мин", "HR-канал валидных, %"]

    def metric_row(nm, label, e, kind=""):
        eeg = e["eeg"]; car = e["cardio"]; sp = e["spo2"]
        hp = e.get("hr_pulse_ecg", e.get("hr_pulse", {}))
        return [nm, label, ru_num(e["t0"], 2), ru_num(e["t1"], 2), ru_num(e["duration_s"], 2),
                ru_num(e.get("ecg_t0", e["t0"]), 2), ru_num(e.get("ecg_t1", e["t1"]), 2),
                str(eeg["n_channels"]), csv_val(eeg.get("pa"), 2), csv_val(eeg.get("pb"), 2),
                csv_val(eeg.get("ratio"), 3), csv_val(car.get("hr_bpm"), 2),
                csv_val(car.get("coverage_pct"), 1), str(car.get("n_rr_kept", 0)),
                csv_val(car.get("sdnn_ms"), 2), csv_val(car.get("rmssd_ms"), 2),
                csv_val(car.get("pnn50_pct"), 2), csv_val(car.get("baevsky_si"), 1),
                csv_val(car.get("vlf_ms2"), 1), csv_val(car.get("lf_ms2"), 1),
                csv_val(car.get("hf_ms2"), 1), csv_val(car.get("lf_hf"), 2),
                csv_val(car.get("tp_star_ms2"), 1), csv_val(sp.get("mean"), 2),
                csv_val(sp.get("sd"), 2), csv_val(sp.get("min"), 0), csv_val(sp.get("max"), 0),
                csv_val(hp.get("mean_bpm"), 2), csv_val(hp.get("valid_pct"), 1)]

    rows_ph, rows_win = [], []
    for nm, p in participants.items():
        for key, _ in PHASE_KEYS:
            rows_ph.append(metric_row(nm, p["phases"][key]["label"], p["phases"][key]))
        for w in p["windows"]:
            rows_win.append(metric_row(nm, w["label"], w))
    write_csv(RES_DIR / "показатели_этапов_ЛР4.csv", metric_headers, rows_ph)
    extra_headers = ["Тип окна", "Длительность, с (дубль)"] + metric_headers
    rows_win2 = []
    for nm, p in participants.items():
        for w in p["windows"]:
            base = metric_row(nm, w["label"], w)
            # тип окна и длительность уже есть в base[4]; добавляем тип первым столбцом
            rows_win2.append([("полное 5 мин" if w["kind"] == "full" else "остаток")] + base)
    # Уберём лишний столбец-заглушку: оставим тип + стандартные столбцы
    write_csv(RES_DIR / "показатели_пятиминутных_окон_ЛР4.csv",
              ["Тип окна"] + metric_headers, rows_win2)

    rows = []
    n_full = summaries["n_full_windows"]
    for idx in range(1, n_full + 1):
        srow = summaries["windows"][str(idx)]
        row = [f"Окно {idx}"]
        for metric, _ in METRICS:
            nd = 3 if metric == "eeg_ratio" else (1 if metric in ("baevsky_si", "hf_ms2", "lf_ms2", "vlf_ms2", "tp_star_ms2") else 2)
            row.append(csv_val(srow[metric]["median"], nd))
        row += [str(srow["hr_bpm"]["n"]), str(srow["eeg_ratio"]["n"])]
        rows.append(row)
    write_csv(RES_DIR / "сводка_окон_ЛР4.csv",
              ["Окно"] + [lbl for _, lbl in METRICS] + ["n (ЧСС)", "n (α/β)"], rows)

    rows = []
    for metric, label in METRICS:
        trends = summaries["trends"].get(metric, {})
        changes = {c["participant"]: c for c in summaries["changes"].get(metric, [])}
        for nm in participants:
            tr = trends.get(nm)
            ch = changes.get(nm)
            rows.append([label, nm,
                         csv_val(None if ch is None else ch["first"], 3 if metric == "eeg_ratio" else 2),
                         csv_val(None if ch is None else ch["last"], 3 if metric == "eeg_ratio" else 2),
                         csv_val(None if ch is None else ch["delta"], 3 if metric == "eeg_ratio" else 2),
                         csv_val(None if ch is None else ch["pct"], 1),
                         "" if ch is None else f"{ch['first_window']}→{ch['last_window']}",
                         csv_val(None if tr is None else tr["rho"], 2),
                         csv_val(None if tr is None else tr["p_exact"], 4),
                         "" if tr is None else str(tr["n_windows"])])
    write_csv(RES_DIR / "динамика_окон_ЛР4.csv",
              ["Показатель", "Участник", "Первое окно", "Последнее окно", "Δ", "Δ, %",
               "Окна", "ρ Спирмена", "p (точное)", "n окон"], rows)


# ---------------------------------------------------------------------------
# Рисунки
# ---------------------------------------------------------------------------

def fig_timeline(participants, windows_by_name, out_path):
    names = list(participants.keys())
    fig, ax = plt.subplots(figsize=(10.6, 3.0))
    for i, nm in enumerate(names):
        w = windows_by_name[nm]
        p = participants[nm]
        y = len(names) - 1 - i
        # этапы в минутах
        bg_t0, bg_t1 = 0.0, w["background"]["t1"] / 60.0
        g0, g1 = w["load"]["t0"] / 60.0, w["load"]["t1"] / 60.0
        rc0, rc1 = w["recovery"]["t0"] / 60.0, w["recovery"]["t1"] / 60.0
        ax.broken_barh([(bg_t0, bg_t1 - bg_t0)], (y - 0.28, 0.56),
                       facecolors="#d9e2ec", edgecolors="none")
        ax.broken_barh([(g0, g1 - g0)], (y - 0.28, 0.56),
                       facecolors="#4f81bd", edgecolors="none")
        ax.broken_barh([(rc0, rc1 - rc0)], (y - 0.28, 0.56),
                       facecolors="#9bbb59", edgecolors="none")
        # остаток после последнего полного 5-минутного окна
        full = [x for x in p["windows"] if x["kind"] == "full"]
        tail = [x for x in p["windows"] if x["kind"] == "tail"]
        if tail:
            t0 = full[-1]["t1"] / 60.0 if full else g0
            ax.broken_barh([(t0, g1 - t0)], (y - 0.28, 0.56),
                           facecolors="none", edgecolors="#c55a11", hatch="////", linewidth=0.7)
        # границы 5-минутных окон
        for k in range(1, len(full) + 1):
            x = (w["load"]["t0"] + k * WINDOW_S) / 60.0
            if x < g1:
                ax.plot([x, x], [y - 0.30, y + 0.30], color="white", lw=0.8, ls=":")
        # метки событий
        for j, ev in enumerate(w.get("events_s", [])[:2]):
            ax.plot([ev / 60.0, ev / 60.0], [y - 0.34, y + 0.34], color="#c00000", lw=1.3)
        ax.text(-0.6, y, nm, ha="right", va="center", fontsize=9)
        tail_s = f" + остаток {tail[0]['duration_s']:.0f} с" if tail else ""
        ax.text(w["duration_s"] / 60.0 + 0.5, y,
                f"{w['duration_s'] / 60.0:.1f} мин; окон: {len(full)}{tail_s}",
                ha="left", va="center", fontsize=7.5, color="#444")
    ax.set_xlim(0, max(w["duration_s"] for w in windows_by_name.values()) / 60.0 + 11.0)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("Время от начала записи, мин")
    ax.set_title("Схема этапов и пятиминутных окон монотонии (измеренные записи)")
    handles = [Patch(facecolor="#d9e2ec", label="фон"),
               Patch(facecolor="#4f81bd", label="монотония"),
               Patch(facecolor="#9bbb59", label="восстановление"),
               Patch(facecolor="none", edgecolor="#c55a11", hatch="////", label="остаток после полных 5-мин окон"),
               Line2D([0], [0], color="white", lw=1.2, ls=":", label="границы 5-мин окон"),
               Line2D([0], [0], color="#c00000", lw=1.3, label="событийные метки")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              ncol=3, frameon=False, fontsize=7.5)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _window_value_map(participants, metric, idx):
    vals = []
    for p in participants.values():
        for w in p["windows"]:
            if w["kind"] == "full" and w["index"] == idx:
                v = get_metric(w, metric)
                if v is not None and np.isfinite(v):
                    vals.append(float(v))
    return vals


def fig_windows(participants, out_path):
    panels = [("eeg_ratio", "α/β (медиана каналов)"),
              ("hr_bpm", "ЧСС по ЭКГ, уд/мин"),
              ("sdnn_ms", "SDNN, мс"), ("rmssd_ms", "RMSSD, мс"),
              ("baevsky_si", "Индекс Баевского (лог. шкала)"),
              ("lf_hf", "LF/HF"),
              ("hf_ms2", "HF, мс² (лог. шкала)"),
              ("spo2_mean", "SpO₂, %")]
    n_full = max(w["index"] for p in participants.values() for w in p["windows"] if w["kind"] == "full")
    xs = list(range(1, n_full + 1))
    fig, axes = plt.subplots(4, 2, figsize=(9.6, 9.4), sharex=True)
    for ax, (metric, ylabel) in zip(axes.ravel(), panels):
        for nm, p in participants.items():
            ys, xv = [], []
            for w in p["windows"]:
                if w["kind"] != "full":
                    continue
                v = get_metric(w, metric)
                if v is not None and np.isfinite(v):
                    xv.append(w["index"])
                    ys.append(float(v))
            if xv:
                ax.plot(xv, ys, marker="o", lw=1.4, ms=4.0, color=COLORS.get(nm, "k"),
                        label=nm, alpha=0.9, zorder=3)
        med = []
        for idx in xs:
            vals = _window_value_map(participants, metric, idx)
            med.append(np.median(vals) if vals else np.nan)
        ax.plot(xs, med, color="#111111", lw=1.8, ls="--", marker="s", ms=4.5,
                markerfacecolor="white", markeredgewidth=1.2, label="медиана группы", zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_ylabel(ylabel)
        if metric == "eeg_ratio":
            ax.set_ylim(0, 4.2)
        if metric in ("baevsky_si", "hf_ms2"):
            ax.set_yscale("log")
        if metric == "spo2_mean":
            ax.set_ylim(92, 99)
    axes[0, 0].legend(fontsize=6.5, ncol=2, loc="upper center", framealpha=0.95)
    axes[3, 0].set_xlabel("Пятиминутное окно монотонии")
    axes[3, 1].set_xlabel("Пятиминутное окно монотонии")
    fig.suptitle("Динамика показателей по полным пятиминутным окнам монотонии", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_phase_summary(participants, out_path):
    metrics = [("hr_bpm", "ЧСС по ЭКГ, уд/мин"), ("sdnn_ms", "SDNN, мс"),
               ("rmssd_ms", "RMSSD, мс"), ("baevsky_si", "Индекс Баевского (лог. шкала)")]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8), sharex=True)
    xs = [0, 1, 2]
    labels = ["Фон", "Монотония", "Восстановление"]
    for ax, (metric, ylabel) in zip(axes.ravel(), metrics):
        for nm, p in participants.items():
            ys = []
            for key, _ in PHASE_KEYS:
                v = get_metric(p["phases"][key], metric)
                ys.append(np.nan if v is None else float(v))
            ax.plot(xs, ys, marker="o", lw=1.6, ms=4.5, color=COLORS.get(nm, "k"), label=nm)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        if metric == "baevsky_si":
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=7, ncol=3, loc="best")
    fig.suptitle("Показатели по этапам: фон, монотония и восстановление", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_alpha_beta_heatmap(participants, out_path):
    """Тепловая карта α/β: этапы (3×3) и полные 5-минутные окна (3×8)."""
    names = list(participants)
    phase_keys = [k for k, _ in PHASE_KEYS]
    phase_labels = ["Фон", "Монотония", "Восстановление"]
    n_full = max(
        (w["index"] for p in participants.values() for w in p["windows"]
         if w["kind"] == "full"),
        default=0,
    )

    phase_vals = np.full((len(names), len(phase_keys)), np.nan)
    win_vals = np.full((len(names), n_full), np.nan)
    for i, nm in enumerate(names):
        p = participants[nm]
        for j, key in enumerate(phase_keys):
            v = p["phases"][key].get("eeg", {}).get("ratio")
            if v is not None and np.isfinite(v):
                phase_vals[i, j] = float(v)
        for w in p["windows"]:
            if w["kind"] != "full":
                continue
            idx = int(w["index"])
            if not (1 <= idx <= n_full):
                continue
            v = w.get("eeg", {}).get("ratio")
            if v is not None and np.isfinite(v):
                win_vals[i, idx - 1] = float(v)

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d9d9d9")
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=3.2)

    fig, axes = plt.subplots(
        1, 2, figsize=(10.2, 3.6), constrained_layout=True,
        gridspec_kw={"width_ratios": [3.2, 8]},
    )
    panels = [
        (axes[0], phase_vals, phase_labels, "По этапам",
         "x_phase"),
        (axes[1], win_vals, [str(x) for x in range(1, n_full + 1)],
         "По полным пятиминутным окнам монотонии", "Полное пятиминутное окно монотонии"),
    ]
    im = None
    for ax, vals, xlabels, title, mode in panels:
        im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=norm, aspect="auto")
        nrows, ncols = vals.shape
        ax.set_title(title, pad=6, fontsize=11.5)
        ax.set_yticks(range(nrows))
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=10.5)
        ax.set_xticks(range(ncols))
        ax.set_xticklabels(xlabels, fontsize=10)
        if mode == "x_phase":
            ax.tick_params(axis="x", labelsize=9.3)
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        else:
            ax.set_xlabel("Полное пятиминутное окно монотонии", fontsize=10)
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
                    txt, color = "—", "#555555"
                else:
                    txt = f"{v:.2f}".replace(".", ",")
                    r, g, b, _ = cmap(norm(float(v)))
                    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    color = "white" if lum < 0.45 else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=11.5,
                        color=color)

    cbar = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02,
                        ticks=[0, 0.5, 1, 1.5, 2, 2.5, 3])
    cbar.set_label("α/β (медиана по каналам ЭЭГ)", fontsize=10)
    cbar.ax.tick_params(labelsize=9.2)
    fig.suptitle("Отношение α/β по этапам и пятиминутным окнам монотонии", fontsize=12)
    fig.text(
        0.01, -0.02,
        "Шкала центрирована на 1,0: ниже 1 преобладает β-активность, выше 1 преобладает α-активность. "
        "Прочерк обозначает отсутствие данных (у Рахмана 5 полных пятиминутных окон).",
        ha="left", va="top", fontsize=9.2, color="#444444",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_spectra(d_list, phases_by_name, out_path):
    names = list(d_list.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(11.4, 3.8), sharey=True)
    if len(names) == 1:
        axes = [axes]
    phase_style = {"background": ("#1f4e79", "фон"), "load": ("#c00000", "монотония"),
                   "recovery": ("#548235", "восстановление")}
    for ax, nm in zip(axes, names):
        d = d_list[nm]
        ph = phases_by_name[nm]
        for key, _ in PHASE_KEYS:
            f, psd = phase_spectrum(d, ph[key]["t0"], ph[key]["t1"])
            if f is None:
                continue
            color, label = phase_style[key]
            y = 10.0 * np.log10(np.maximum(psd, 1e-12))
            ax.plot(f, y, color=color, lw=1.0, label=label)
        ax.axvspan(8, 13, color="#f4b183", alpha=0.28)
        ax.axvspan(14, 30, color="#9dc3e6", alpha=0.22)
        ax.set_xlim(1, 32)
        ax.set_title(nm)
        ax.set_xlabel("Частота, Гц")
        ax.legend(fontsize=6.8, loc="upper right")
    axes[0].set_ylabel("PSD, дБ (мкВ²/Гц)")
    fig.suptitle("Медианные спектры ЭЭГ по этапам (оранжевая полоса α 8–13 Гц, голубая полоса β 14–30 Гц)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_overview(d, w, windows_p, out_path):
    dur = w["duration_s"]
    g0, g1 = w["load"]["t0"], w["load"]["t1"]
    fig, axes = plt.subplots(3, 1, figsize=(10.4, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.3, 0.8]})
    # 1) ЭЭГ RMS по 5-с окнам
    for ci, ch in enumerate(EEG_CH):
        x = d["channels"][ci].astype(np.float64, copy=True)
        finite = np.isfinite(x)
        if finite.sum() > 2:
            idx = np.arange(len(x))
            x[~finite] = np.interp(idx[~finite], idx[finite], x[finite])
        else:
            x[:] = 0.0
        x = x * 1e6
        sos = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=EEG_FS, output="sos")
        try:
            y = signal.sosfiltfilt(sos, x - np.mean(x))
        except Exception:
            y = x - np.mean(x)
        win = int(5 * EEG_FS)
        L = len(y) // win
        if L < 1:
            continue
        rms = np.sqrt(np.mean(y[:L * win].reshape(L, win) ** 2, axis=1))
        tt = (np.arange(L) + 0.5) * 5.0
        axes[0].plot(tt, rms, lw=0.7, label=ch,
                     color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][ci])
    axes[0].set_ylabel("RMS ЭЭГ, мкВ\n(окна 5 с)")
    axes[0].legend(ncol=4, fontsize=7, loc="upper right")
    axes[0].set_title(f"Обзор записи: {d['file']}")
    # 2) HR pulse
    hr = d["channels"][5]
    tt = np.arange(len(hr)) / 250.0
    good = np.isfinite(hr) & (hr >= 40) & (hr <= 200)
    axes[1].plot(tt[::5], np.where(good, hr, np.nan)[::5], lw=0.45, color="#c00000")
    axes[1].set_ylabel("Heart Rate pulse,\nуд/мин")
    p_hi = np.nanpercentile(np.where(good, hr, np.nan), 99.5) if good.any() else 120.0
    axes[1].set_ylim(40, min(200, max(120.0, p_hi * 1.05)))
    # 3) SpO2
    sp = d["channels"][7]
    tt2 = np.arange(len(sp)) / 250.0
    goodsp = np.isfinite(sp) & (sp >= 70) & (sp <= 100)
    axes[2].plot(tt2[::5], np.where(goodsp, sp, np.nan)[::5], lw=0.45, color="#2e75b6")
    axes[2].set_ylabel("SpO₂, %")
    axes[2].set_ylim(88, 101)
    axes[2].set_xlabel("Время от начала записи, с")
    for ax in axes:
        ax.axvline(g0, color="#c00000", ls="--", lw=1.0)
        ax.axvline(g1, color="#c00000", ls="--", lw=1.0)
        # границы полных 5-минутных окон + начало остатка
        full = [x for x in windows_p if x["kind"] == "full"]
        for x in full:
            ax.axvline(x["t1"], color="#7f7f7f", ls=":", lw=0.5)
        tail = [x for x in windows_p if x["kind"] == "tail"]
        if tail:
            ax.axvspan(tail[0]["t0"], tail[0]["t1"], color="#fbe5d6", alpha=0.75, lw=0)
        for gap in nan_gap_runs(d["channels"][0], EEG_FS, min_dur=1.0):
            ax.axvspan(gap["start_s"], gap["end_s"], color="#cfcfcf", alpha=0.45, lw=0)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, dur)
    axes[0].set_ylim(bottom=0)
    axes[0].text(g0 + (g1 - g0) / 2.0, axes[0].get_ylim()[1] * 0.96, "монотония",
                 ha="center", va="top", fontsize=8, color="#c00000")
    tail = [x for x in windows_p if x["kind"] == "tail"]
    if tail and tail[0]["duration_s"] >= 60:
        axes[0].text(tail[0]["t0"] + tail[0]["duration_s"] / 2.0, axes[0].get_ylim()[1] * 0.80,
                     "остаток", ha="center", va="top", fontsize=6.5, color="#c55a11")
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
    loaded, qualities, windows_by_name = {}, [], {}
    participants, d_list = {}, {}
    for path in files:
        d = load_bcrx(path)
        nm = path.stem
        q, w, phases, windows = analyze_participant(d)
        q["name"] = nm
        loaded[nm] = d
        d_list[nm] = d
        qualities.append(q)
        windows_by_name[nm] = w
        participants[nm] = {
            "file": d["file"], "meta": d["meta"], "device": d["device"],
            "size_bytes": d["size_bytes"], "sha256": d["sha256"],
            "duration_s": d["duration_s"], "events": d["events"],
            "windows_phase": w, "quality": q, "phases": phases,
            "windows": windows,
        }
    if not participants:
        raise SystemExit("Нет данных для анализа.")
    summaries = compute_summaries(participants)

    # контроль ЧСС: ЭКГ vs встроенный канал Heart Rate pulse на совпадающих окнах
    hr_rows, diffs = [], []
    for nm, p in participants.items():
        for key, lab in PHASE_KEYS:
            ph = p["phases"][key]
            a = ph["cardio"].get("hr_bpm")
            b = ph["hr_pulse_ecg"].get("mean_bpm")
            if a is not None and b is not None:
                diffs.append(abs(a - b))
                hr_rows.append({"participant": nm, "phase": key, "window": lab,
                                "ecg_hr": float(a), "hr_channel_mean": float(b),
                                "diff": float(a - b)})
        for w in p["windows"]:
            a = w["cardio"].get("hr_bpm")
            b = w["hr_pulse"].get("mean_bpm")
            if a is not None and b is not None:
                diffs.append(abs(a - b))
                hr_rows.append({"participant": nm, "phase": w["kind"] + "_window",
                                "window": w["label"], "ecg_hr": float(a),
                                "hr_channel_mean": float(b), "diff": float(a - b)})

    summary_info = {
        "lab": 4,
        "title": "Монотония: анализ ЭЭГ, ЧСС, ВСР и SpO₂ по измеренным записям .bcrx",
        "n_participants": len(participants),
        "participants": list(participants.keys()),
        "phases": [{"key": k, "label": l} for k, l in PHASE_KEYS],
        "window_definition": {
            "window_s": WINDOW_S,
            "description": "Полные 5-минутные окна от начала монотонии; остаток после последнего полного окна (>1 с) выделяется отдельным окном «Остаток».",
        },
        "hr_control": {
            "rows": hr_rows,
            "max_abs_diff": float(max(diffs)) if diffs else None,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else None,
        },
    }
    out = {"summary": summary_info, "summaries": summaries,
           "quality": qualities, "participants": participants}
    with open(RES_DIR / "результаты_ЛР4.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)

    export_csv(participants, qualities, summaries)

    # рисунки
    fig_timeline(participants, windows_by_name, FIG_DIR / "схема_этапов_и_окон_ЛР4.png")
    fig_windows(participants, FIG_DIR / "динамика_пятиминутных_окон_ЛР4.png")
    fig_phase_summary(participants, FIG_DIR / "показатели_этапов_ЛР4.png")
    fig_alpha_beta_heatmap(participants, FIG_DIR / "тепловая_карта_альфа_бета_ЛР4.png")
    fig_spectra(d_list, {nm: p["phases"] for nm, p in participants.items()},
                FIG_DIR / "спектры_ээг_этапы_ЛР4.png")
    for nm, p in participants.items():
        fig_overview(d_list[nm], p["windows_phase"], p["windows"],
                     FIG_DIR / f"обзор_{nm}.png")

    print("Участники:", ", ".join(participants.keys()))
    print("JSON:", RES_DIR / "результаты_ЛР4.json")
    for nm, p in participants.items():
        w = p["windows_phase"]
        full = [x for x in p["windows"] if x["kind"] == "full"]
        tail = [x for x in p["windows"] if x["kind"] == "tail"]
        print(f"  {nm}: длит. {p['duration_s']:.3f} с; фон {w['background']['t0']:.2f}–{w['background']['t1']:.2f} с; "
              f"монотония {w['load']['t0']:.3f}–{w['load']['t1']:.3f} с ({w['load_source']}); "
              f"восст. {w['recovery']['t0']:.3f}–{w['recovery']['t1']:.3f} с; "
              f"полных 5-мин окон {len(full)}" + (f"; остаток {tail[0]['duration_s']:.2f} с" if tail else ""))
        if w["background"].get("ecg_note"):
            print("    " + w["background"]["ecg_note"])
    print("Контроль ЧСС ЭКГ vs HR-канал: max |Δ| =",
          None if summary_info["hr_control"]["max_abs_diff"] is None
          else round(summary_info["hr_control"]["max_abs_diff"], 2), "уд/мин")


if __name__ == "__main__":
    main()
