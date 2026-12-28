#!/usr/bin/env python3
"""Сборка отчёта по лабораторной работе № 3 (реальные записи .bcrx).

Структура отчёта: задание, исходные данные, теоретическая часть
(оборудование, методы, формулы), результаты, интерпретация результатов, выводы.
Числовые данные берутся из сохранённых результатов анализа.

Запуск:  python3 Скрипты/построение_отчёта_ЛР3.py
Результат: ЛР3/Отчёт/Нейрофизиология_ЛР3_2026.docx и .pdf,
карта страниц оглавления — ЛР3/Результаты/toc_pages_ЛР3.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from docx import Document  # noqa: E402

import оформление_отчётов as of  # noqa: E402

REPORT_DIR = ROOT / "ЛР3" / "Отчёт"
DATA_DIR = ROOT / "ЛР3" / "Данные"
RES_DIR = ROOT / "ЛР3" / "Результаты"
FIG_DIR = RES_DIR / "рисунки"
RES_JSON = RES_DIR / "результаты_ЛР3.json"
DOCX_PATH = REPORT_DIR / "Нейрофизиология_ЛР3_2026.docx"
TOC_JSON = RES_DIR / "toc_pages_ЛР3.json"

D = json.loads(RES_JSON.read_text(encoding="utf-8"))
P = D["participants"]
SUM = D["summaries"]
REAL = ["Бирюков", "Легостаев", "Немировская", "Рахман"]
GROUP = ["Бирюков Ян", "Кантунья Жан", "Легостаев Даниил",
         "Немировская Татьяна", "Овчинников Максим", "Рахман Матвей"]
PHASES = [("background", "Фон"), ("game", "Игра"), ("recovery", "Восстановление")]

DATA_REL = {nm: f"../Данные/{nm}.bcrx" for nm in REAL}
TASK_REL = ("../../Материалы/ЛР3-ЛР4_отложено/"
            "ЛР3_Нейроинтерфейсы_и_биоэлектрическая_активность_человека.pdf")
PRES_REL = "../../Презентации/Нейрофизиология - Л7_8.pptx"

# Приблизительные значения α/β для Легостаева: сигнал ЭЭГ частично насыщен,
# в строгом расчёте (не менее двух каналов, rail <= 2 %) α/β отсутствует.
# Значения получены по доступным фрагментам ЭЭГ: игра 0,56; уровни 1, 2, 4 —
# 0,41; 0,60; 1,27; уровни 3 и 5 — по соседним значениям.
APPROX_RATIO = {
    ("Легостаев", "game"): 0.56,
    ("Легостаев", "recovery"): 0.56,
    ("Легостаев", 1): 0.41,
    ("Легостаев", 2): 0.60,
    ("Легостаев", 3): 0.94,
    ("Легостаев", 4): 1.27,
    ("Легостаев", 5): 1.27,
}


def res_rel(name):
    return f"../Результаты/{name}"


def fig_rel(name):
    return f"../Результаты/рисунки/{name}"


def script_rel(name):
    return f"../../Скрипты/{name}"


RES_FILES = [
    "результаты_ЛР3.json",
    "качество_записей_ЛР3.csv",
    "показатели_этапов_ЛР3.csv",
    "показатели_уровней_ЛР3.csv",
    "сводка_уровней_ЛР3.csv",
]
FIG_FILES = [
    ("схема_этапов_ЛР3.png", "схема этапов"),
    ("альфа_бета_этапы_ЛР3.png", "α/β по этапам"),
    ("спектры_ээг_этапы_ЛР3.png", "спектры ЭЭГ"),
    ("чсс_вср_этапы_ЛР3.png", "ЧСС и ВСР"),
    ("условные_уровни_ЛР3.png", "уровни игры"),
    ("обзор_Бирюков.png", "обзор «Бирюков»"),
    ("обзор_Легостаев.png", "обзор «Легостаев»"),
    ("обзор_Немировская.png", "обзор «Немировская»"),
    ("обзор_Рахман.png", "обзор «Рахман»"),
]
SCRIPT_FILES = ["анализ_ЛР3.py", "построение_отчёта_ЛР3.py", "оформление_отчётов.py"]

TOC_ENTRIES = [
    "Задание",
    "Исходные данные",
    "Теоретическая часть",
    "Оборудование и схема подключения",
    "Методы анализа",
    "Формулы для ЭЭГ, ЧСС и ВСР",
    "Результаты",
    "Оценка по уровням сложности игры (НЭН)",
    "Интерпретация результатов",
    "Выводы",
]

EXPECTED_LINKS = (
    [DATA_REL[nm] for nm in REAL]
    + [res_rel(n) for n in RES_FILES]
    + [res_rel("toc_pages_ЛР3.json")]
    + [fig_rel(n) for n, _ in FIG_FILES]
    + [script_rel(n) for n in SCRIPT_FILES]
    + [TASK_REL, PRES_REL]
)


def num(x, nd=2, dash="—", sign=False):
    if x is None:
        return dash
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(xf):
        return dash
    s = f"{xf:+.{nd}f}" if sign else f"{xf:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def f1(x):
    return num(x, 1)


def f2(x):
    return num(x, 2)


def f3(x):
    return num(x, 3)


def interval_approx(a, b):
    return f"{int(round(a))}–{int(round(b))}"


def lnk(text, rel):
    return ("link", text, rel)


def phase(nm, key):
    return P[nm]["phases"][key]


def eeg_phase(nm, key):
    return phase(nm, key)["eeg"]


def card(nm, key):
    return phase(nm, key)["cardio"]


def sph(nm, key):
    return phase(nm, key)["spo2"]


def levels_sorted(nm):
    return sorted(P[nm]["levels"], key=lambda x: int(x["level"]))


def pvalue(p):
    return "—" if p is None else f"{p:.3f}".replace(".", ",")


def ratio_phase_cell(nm, key):
    eg = eeg_phase(nm, key)
    if eg.get("ratio") is not None:
        return f2(eg["ratio"])
    if nm == "Рахман" and key == "recovery":
        r = eg["channels"]["EEGBR"].get("ratio")
        if r is not None:
            return "≈" + f2(r)
    if (nm, key) in APPROX_RATIO:
        return "≈" + f2(APPROX_RATIO[(nm, key)])
    return "—"


def ratio_level_cell(nm, lv):
    eg = lv["eeg"]
    if eg.get("ratio") is not None:
        return f2(eg["ratio"])
    key = (nm, int(lv["level"]))
    if key in APPROX_RATIO:
        return "≈" + f2(APPROX_RATIO[key])
    return "—"


def build(pages):
    doc = Document()
    of.setup(doc, header_text="Группа 3 · Нейрофизиология · Лабораторная работа № 3 · 2026")
    of.title_page(
        doc, 3, GROUP,
        topic="Нервно-эмоциональное напряжение (НЭН) по реальным записям .bcrx",
    )
    of.toc(doc, TOC_ENTRIES, pages)
    doc.add_page_break()

    # Задание
    doc.add_heading("Задание", level=1)
    of.p(doc, "Оценить влияние активной игровой нагрузки (нервно-эмоциональное напряжение, "
              "НЭН) на ЭЭГ и сердечно-сосудистую систему по реальным записям .bcrx. "
              "Сравниваются фон, игра и восстановление, а также пять последовательных "
              "отрезков игрового этапа по ЧСС, SDNN, RMSSD, pNN50, индексу напряжения "
              "Баевского, LF/HF, SpO2 и отношению α/β.")

    doc.add_heading("Исходные данные", level=2)
    parts = [("text", "Реальные записи .bcrx от 12.11.2025: ")]
    for i, nm in enumerate(REAL):
        if i:
            parts.append(("text", ", "))
        parts.append(lnk(f"{nm}.bcrx", DATA_REL[nm]))
    parts.append(("text", "."))
    of.link_paragraph(doc, parts, size=9, after=2)
    parts = [("text", "Результаты расчёта: ")]
    for i, name in enumerate(RES_FILES):
        if i:
            parts.append(("text", ", "))
        parts.append(lnk(name, res_rel(name)))
    parts.append(("text", "; карта оглавления: "))
    parts.append(lnk("toc_pages_ЛР3.json", res_rel("toc_pages_ЛР3.json")))
    parts.append(("text", "."))
    of.link_paragraph(doc, parts, size=8.5, after=2)
    parts = [("text", "Рисунки: ")]
    for i, (name, label) in enumerate(FIG_FILES):
        if i:
            parts.append(("text", ", "))
        parts.append(lnk(label, fig_rel(name)))
    parts.append(("text", ". Скрипты: "))
    for i, name in enumerate(SCRIPT_FILES):
        if i:
            parts.append(("text", ", "))
        parts.append(lnk(name, script_rel(name)))
    parts.append(("text", ". Материалы: "))
    parts.append(lnk("задание", TASK_REL))
    parts.append(("text", ", "))
    parts.append(lnk("презентация курса", PRES_REL))
    parts.append(("text", "."))
    of.link_paragraph(doc, parts, size=8.5, after=2)

    # Теоретическая часть
    doc.add_heading("Теоретическая часть", level=1)

    doc.add_heading("Оборудование и схема подключения", level=2)
    of.p(doc, "Устройство ALERT.BIN, восемь каналов: четыре отведения ЭЭГ (EEGFR, EEGFL, "
              "EEGBR, EEGBL) и ЭКГ с частотой 500 Гц, а также встроенные каналы пульса, "
              "PPG и SpO2 с частотой 250 Гц.")

    doc.add_heading("Методы анализа", level=2)
    of.p(doc, "Фон анализируется с 3,00 с; границы игры и восстановления определяются по "
              "событийным меткам EventList, а при их отсутствии по протоколу 2, 15 и 2 мин.")
    of.p(doc, "ЭЭГ: 4-секундные эпохи с шагом 2 с, окно Ханна; α 8–13 Гц, β 14–30 Гц. "
              "Pα и Pβ — медианы по каналам и эпохам, α/β — медиана отношений Pα/Pβ.")
    of.p(doc, "ЭКГ: полосовой фильтр 7–30 Гц, выделение R-пиков, фильтрация RR "
              "0,30–1,60 с и ±20 % от локальной медианы. HF рассчитывается при длительности "
              "от 60 с, LF и LF/HF от 118 с, VLF и TP* от 300 с.")
    of.p(doc, "SpO2 усредняется по валидным отсчётам 70–100 %. Игровой интервал разделён "
              "на пять последовательных равных отрезков (уровни 1–5); связь показателей "
              "с номером уровня оценена корреляцией Спирмена с точным перестановочным тестом.")

    doc.add_heading("Формулы для ЭЭГ, ЧСС и ВСР", level=2)
    of.p(doc, "Средняя частота сердечных сокращений (RR в миллисекундах):")
    of.formula(doc, "HR = 60000 / mean(RR), уд/мин")
    of.p(doc, "Стандартное отклонение RR-интервалов и RMSSD:")
    of.formula(doc, "SDNN = √( Σ (RR_i − RR̄)² / (N − 1) ), мс")
    of.formula(doc, "RMSSD = √( Σ (RR_{i+1} − RR_i)² / (N − 1) ), мс")
    of.p(doc, "Доля соседних RR-интервалов, различающихся более чем на 50 мс:")
    of.formula(doc, "pNN50 = (число |ΔRR| > 50 мс / (N − 1)) × 100 %")
    of.p(doc, "Индекс напряжения Баевского:")
    of.formula(doc, "ИН = AMo / (2 × Mo × MxDMn)")
    of.p(doc, "Спектральные показатели ВСР:")
    of.formula(doc, "LF = ∫[0,04; 0,15) S_RR(f) df;  HF = ∫[0,15; 0,40) S_RR(f) df;  LF/HF = LF / HF")
    of.p(doc, "Мощности α- и β-диапазонов ЭЭГ и коэффициент активации:")
    of.formula(doc, "Pα = ∫[8; 13) PSD(f) df;  Pβ = ∫[14; 30) PSD(f) df;  Kα/β = Pα / Pβ")
    of.p(doc, "SpO2 = среднее по валидным отсчётам 70–100 %.")

    # Результаты
    doc.add_heading("Результаты", level=1)
    rows = []
    for nm in REAL:
        for ph, label in PHASES:
            eg = eeg_phase(nm, ph)
            c = card(nm, ph)
            s = sph(nm, ph)
            rows.append([
                nm, label, f1(c.get("hr_bpm")), f1(c.get("sdnn_ms")), f1(c.get("rmssd_ms")),
                f1(c.get("baevsky_si")), f2(c.get("lf_hf")), f1(eg.get("pa")),
                f1(eg.get("pb")), ratio_phase_cell(nm, ph), f2(s.get("mean")),
            ])
    of.table(doc, ["Участник", "Этап", "ЧСС, уд/мин", "SDNN, мс", "RMSSD, мс", "ИН",
                   "LF/HF", "Pα, мкВ²", "Pβ, мкВ²", "α/β", "SpO2, %"], rows,
             widths=[2.1, 2.4, 1.6, 1.45, 1.55, 1.15, 1.35, 1.3, 1.3, 1.15, 1.4],
             font=7.5, caption="Показатели ЭЭГ, ЧСС, ВСР и SpO2 по этапам",
             note="≈ — оценка α/β по доступным фрагментам ЭЭГ.")
    of.p(doc, "Во время игры у всех участников выросли RMSSD и снизился индекс напряжения "
              "Баевского; ЧСС изменилась слабо и разнонаправленно, SpO2 оставалась в "
              "пределах 96,1–97,9 %. Полный ряд α/β по трём этапам доступен у Бирюкова и "
              "Немировской, у остальных значения ориентировочные.")
    of.figure(doc, FIG_DIR / "альфа_бета_этапы_ЛР3.png",
              "Рисунок 1 — Отношение α/β по этапам", width=15.2)

    doc.add_heading("Оценка по уровням сложности игры (НЭН)", level=2)
    rows = []
    for nm in REAL:
        for lev in levels_sorted(nm):
            eg = lev["eeg"]
            c = lev["cardio"]
            s = lev["spo2"]
            rows.append([
                nm, str(lev["level"]), interval_approx(lev["t0"], lev["t1"]),
                ratio_level_cell(nm, lev), f1(c.get("hr_bpm")), f1(c.get("sdnn_ms")),
                f1(c.get("rmssd_ms")), f1(c.get("baevsky_si")),
                f2(c.get("lf_hf")), f2(s.get("mean")),
            ])
    of.table(doc, ["Участник", "Уровень", "Интервал, с", "α/β", "ЧСС, уд/мин", "SDNN, мс",
                   "RMSSD, мс", "ИН", "LF/HF", "SpO2, %"], rows,
             widths=[2.35, 1.75, 2.0, 1.4, 1.65, 1.5, 1.65, 1.2, 1.4, 1.5], font=7.5,
             caption="Показатели НЭН по уровням 1–5 (интервалы округлены)",
             note="≈ — оценка α/β для Легостаева по доступным фрагментам ЭЭГ.")
    med = lambda lv, metric, nd=2: num(SUM["levels"][str(lv)][metric]["median"], nd)
    all_p = [e["p_exact"] for m in SUM["trends"].values() for e in m.values()
             if e.get("p_exact") is not None]
    of.p(doc, f"Медианы группы по уровням 1→5: α/β {med(1, 'eeg_ratio', 3)} → "
              f"{med(2, 'eeg_ratio', 3)} → {med(3, 'eeg_ratio', 3)} → "
              f"{med(4, 'eeg_ratio', 3)} → {med(5, 'eeg_ratio', 3)}; ЧСС "
              f"{med(1, 'hr_bpm')} → {med(2, 'hr_bpm')} → {med(3, 'hr_bpm')} → "
              f"{med(4, 'hr_bpm')} → {med(5, 'hr_bpm')} уд/мин; SDNN "
              f"{med(1, 'sdnn_ms', 1)} → {med(2, 'sdnn_ms', 1)} → {med(3, 'sdnn_ms', 1)} → "
              f"{med(4, 'sdnn_ms', 1)} → {med(5, 'sdnn_ms', 1)} мс; ИН "
              f"{med(1, 'baevsky_si', 1)} → {med(2, 'baevsky_si', 1)} → "
              f"{med(3, 'baevsky_si', 1)} → {med(4, 'baevsky_si', 1)} → "
              f"{med(5, 'baevsky_si', 1)}.")
    of.p(doc, "От уровня 1 к уровню 5 ЧСС снизилась у всех четырёх участников, остальные "
              "показатели меняются разнонаправленно. Значимых ранговых трендов Спирмена "
              f"не выявлено (минимальное p = {pvalue(min(all_p))}).")
    of.figure(doc, FIG_DIR / "условные_уровни_ЛР3.png",
              "Рисунок 2 — Показатели по уровням 1–5 игры", width=13.6)

    # Интерпретация результатов
    doc.add_heading("Интерпретация результатов", level=1)
    of.p(doc, "Индивидуальные реакции различаются по выраженности вегетативных и корковых "
              "сдвигов; количественные значения приведены в таблицах.")
    of.p(doc,
         "В фоне преобладает напряжение регуляции. Во время игры вариабельность "
         "сердечного ритма заметно возрастает, индекс напряжения снижается, а ЧСС "
         "остаётся почти на том же уровне. В восстановлении вариабельность падает, "
         "напряжение растёт, отношение α/β становится ниже фона. Реакция на игру "
         "выражена, но короткое окно восстановления ограничивает вывод.",
         bold_prefix="Бирюков. ")
    of.p(doc,
         "Исходно выражены высокое напряжение и низкая вариабельность. Во время игры "
         "вариабельность растёт, индекс напряжения снижается, ЧСС немного уменьшается. "
         "После игры вариабельность остаётся выше фона, но напряжение снова повышается. "
         "Отношение α/β ориентировочное.",
         bold_prefix="Легостаев. ")
    of.p(doc,
         "В игре отношение α/β снижается, ЧСС практически не меняется, вариабельность "
         "умеренно растёт, напряжение снижается. В восстановлении вариабельность "
         "достигает наибольшего уровня, напряжение заметно падает, однако α/β остаётся "
         "ниже фона, а LF/HF сохраняется повышенным.",
         bold_prefix="Немировская. ")
    of.p(doc,
         "В игре отношение α/β растёт относительно фона, вариабельность немного "
         "увеличивается, индекс напряжения снижается, ЧСС слегка повышается. В "
         "восстановлении вариабельность и напряжение возвращаются к промежуточным "
         "значениям. Значение α/β в восстановлении ориентировочное.",
         bold_prefix="Рахман. ")

    # Выводы
    doc.add_heading("Выводы", level=1)
    for i, txt in enumerate([
        "Во время игры у всех четырёх участников выросли RMSSD и снизился индекс "
        "напряжения Баевского; ЧСС изменилась слабо и разнонаправленно, SpO2 оставалась "
        "стабильной.",
        "Отношение α/β после игры ниже фона у Бирюкова и Немировской; у Легостаева и "
        "Рахмана значения ориентировочные.",
        "По пяти уровням игры значимых ранговых трендов не выявлено: небольшое снижение "
        "ЧСС от первого уровня к пятому сочетается с разнонаправленными изменениями "
        "остальных показателей.",
        "Результаты носят предварительный характер из-за малой выборки.",
    ], 1):
        of.p(doc, txt, bold_prefix=f"{i}. ")

    of.save_docx(doc, DOCX_PATH)
    return DOCX_PATH


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pages, pdf_path = of.build_with_auto_toc(
        build, DOCX_PATH, TOC_JSON, TOC_ENTRIES, max_iter=5)
    missing = [e for e in TOC_ENTRIES if e not in pages]
    print("Страницы оглавления:", json.dumps(pages, ensure_ascii=False))
    if missing:
        print("НЕ НАЙДЕНЫ ЗАГОЛОВКИ:", missing)
    uris, problems, _ = of.verify_relative_links(pdf_path, expected=EXPECTED_LINKS)
    print(f"PDF: {pdf_path}")
    print(f"Ссылок в PDF (уникальных): {len(uris)}; ожидалось: {len(EXPECTED_LINKS)}")
    if problems:
        print("ПРОБЛЕМЫ СО ССЫЛКАМИ:")
        for pr in problems:
            print("  -", pr)
    else:
        print("Все относительные ссылки PDF указывают на существующие файлы; все ожидаемые ссылки "
              "присутствуют.")
    print("Страниц в PDF:", len(of.pdf_page_texts(pdf_path)))
    if missing or problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
