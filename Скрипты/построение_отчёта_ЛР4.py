#!/usr/bin/env python3
"""Сборка отчёта по лабораторной работе № 4 «Монотония» (реальные записи .bcrx).

Структура отчёта: задание, исходные данные, теоретическая часть
(оборудование, методы, формулы), результаты, интерпретация результатов, выводы.
Числовые данные берутся из сохранённых результатов анализа.

Запуск:  python3 Скрипты/построение_отчёта_ЛР4.py
Результат: ЛР4/Отчёт/Нейрофизиология_ЛР4_2026.docx и .pdf,
карта страниц оглавления — ЛР4/Результаты/toc_pages_ЛР4.json.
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

REPORT_DIR = ROOT / "ЛР4" / "Отчёт"
DATA_DIR = ROOT / "ЛР4" / "Данные"
RES_DIR = ROOT / "ЛР4" / "Результаты"
FIG_DIR = RES_DIR / "рисунки"
RES_JSON = RES_DIR / "результаты_ЛР4.json"
DOCX_PATH = REPORT_DIR / "Нейрофизиология_ЛР4_2026.docx"
TOC_JSON = RES_DIR / "toc_pages_ЛР4.json"

D = json.loads(RES_JSON.read_text(encoding="utf-8"))
P = D["participants"]
SUM = D["summaries"]
REAL = ["Легостаев", "Овчинников", "Рахман"]
GROUP = ["Бирюков Ян", "Кантунья Жан", "Легостаев Даниил",
         "Немировская Татьяна", "Овчинников Максим", "Рахман Матвей"]
PHASES = [("background", "Фон"), ("load", "Монотония"), ("recovery", "Восстановление")]

DATA_REL = {nm: f"../Данные/{nm}.bcrx" for nm in REAL}
PRES_REL = "../../Презентации/Нейрофизиология - Л7_8.pptx"
LR3_REL = "../../ЛР3/Отчёт/Нейрофизиология_ЛР3_2026.pdf"


def res_rel(name):
    return f"../Результаты/{name}"


def fig_rel(name):
    return f"../Результаты/рисунки/{name}"


def script_rel(name):
    return f"../../Скрипты/{name}"


RES_FILES = [
    "результаты_ЛР4.json",
    "качество_записей_ЛР4.csv",
    "показатели_этапов_ЛР4.csv",
    "показатели_пятиминутных_окон_ЛР4.csv",
    "сводка_окон_ЛР4.csv",
    "динамика_окон_ЛР4.csv",
]
FIG_FILES = [
    ("схема_этапов_и_окон_ЛР4.png", "схема этапов и 5-минутных окон"),
    ("спектры_ээг_этапы_ЛР4.png", "спектры ЭЭГ по этапам"),
    ("показатели_этапов_ЛР4.png", "показатели по этапам"),
    ("динамика_пятиминутных_окон_ЛР4.png", "динамика 5-минутных окон"),
    ("обзор_Легостаев.png", "обзор «Легостаев»"),
    ("обзор_Овчинников.png", "обзор «Овчинников»"),
    ("обзор_Рахман.png", "обзор «Рахман»"),
]
SCRIPT_FILES = ["анализ_ЛР4.py", "построение_отчёта_ЛР4.py", "оформление_отчётов.py"]

TOC_ENTRIES = [
    "Задание",
    "Исходные данные",
    "Теоретическая часть",
    "Оборудование и схема подключения",
    "Методы анализа",
    "Формулы для ЭЭГ, ЧСС и ВСР",
    "Результаты",
    "Данные за каждые 5 минут нагрузки (монотония)",
    "Интерпретация результатов",
    "Выводы",
]

EXPECTED_LINKS = (
    [DATA_REL[nm] for nm in REAL]
    + [res_rel(n) for n in RES_FILES]
    + [res_rel("toc_pages_ЛР4.json")]
    + [fig_rel(n) for n, _ in FIG_FILES]
    + [script_rel(n) for n in SCRIPT_FILES]
    + [PRES_REL, LR3_REL]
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


def full_windows(nm):
    return [w for w in P[nm]["windows"] if w["kind"] == "full"]


def pvalue(p):
    return "—" if p is None else f"{p:.3f}".replace(".", ",")


def build(pages):
    doc = Document()
    of.setup(doc, header_text="Группа 3 · Нейрофизиология · Лабораторная работа № 4 · 2026")
    of.title_page(
        doc, 4, GROUP,
        topic="Монотония: данные за каждые 5 минут нагрузки по реальным записям .bcrx",
    )
    of.toc(doc, TOC_ENTRIES, pages)
    doc.add_page_break()

    # Задание
    doc.add_heading("Задание", level=1)
    of.p(doc, "Проверить, достигается ли состояние спокойствия и снижения активации при "
              "длительной монотонной нагрузке по реальным записям .bcrx. Сравниваются фон, "
              "монотония и восстановление, а также динамика показателей за каждые 5 минут "
              "нагрузки по ЭЭГ (Pα, Pβ, α/β), ЧСС, SDNN, RMSSD, pNN50, индексу напряжения "
              "Баевского, LF/HF и SpO2.")

    doc.add_heading("Исходные данные", level=2)
    parts = [("text", "Реальные записи .bcrx от 03 и 08.12.2025: ")]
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
    parts.append(lnk("toc_pages_ЛР4.json", res_rel("toc_pages_ЛР4.json")))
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
    parts.append(lnk("презентация курса", PRES_REL))
    parts.append(("text", ", "))
    parts.append(lnk("отчёт по ЛР3", LR3_REL))
    parts.append(("text", "."))
    of.link_paragraph(doc, parts, size=8.5, after=2)

    # Теоретическая часть
    doc.add_heading("Теоретическая часть", level=1)

    doc.add_heading("Оборудование и схема подключения", level=2)
    of.p(doc, "Устройство ALERT.BIN, восемь каналов: четыре отведения ЭЭГ (EEGFR, EEGFL, "
              "EEGBR, EEGBL) и ЭКГ с частотой 500 Гц, а также встроенные каналы пульса, "
              "PPG и SpO2 с частотой 250 Гц.")

    doc.add_heading("Методы анализа", level=2)
    of.p(doc, "Фон анализируется с 3,00 с; границы монотонии и восстановления определяются "
              "по событийным меткам EventList, а при их отсутствии по протоколу 2, 40 и 2 мин.")
    of.p(doc, "ЭЭГ: 4-секундные эпохи с шагом 2 с, окно Ханна; α 8–13 Гц, β 14–30 Гц. "
              "Pα и Pβ — медианы по каналам и эпохам, α/β — медиана отношений Pα/Pβ.")
    of.p(doc, "ЭКГ: полосовой фильтр 7–30 Гц, выделение R-пиков, фильтрация RR "
              "0,30–1,60 с и ±20 % от локальной медианы. HF рассчитывается при длительности "
              "от 60 с, LF и LF/HF от 118 с, VLF и TP* от 300 с. SpO2 усредняется по "
              "валидным отсчётам 70–100 %.")
    of.p(doc, "Монотония разбита на последовательные полные окна по 300 с: 8 окон у "
              "Легостаева, 8 у Овчинникова и 5 у Рахмана. Динамика оценена корреляцией "
              "Спирмена с точным перестановочным тестом.")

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
                f1(eg.get("pb")), f2(eg.get("ratio")), f2(s.get("mean")),
            ])
    of.table(doc, ["Участник", "Этап", "ЧСС, уд/мин", "SDNN, мс", "RMSSD, мс", "ИН",
                   "LF/HF", "Pα, мкВ²", "Pβ, мкВ²", "α/β", "SpO2, %"], rows,
             widths=[2.1, 2.4, 1.6, 1.45, 1.55, 1.15, 1.35, 1.3, 1.3, 1.15, 1.4],
             font=7.5, caption="Показатели ЭЭГ, ЧСС, ВСР и SpO2 по этапам")
    of.p(doc, "В монотонии у всех трёх участников снизились ЧСС и индекс напряжения "
              "Баевского, выросли SDNN и pNN50. RMSSD увеличилась у Овчинникова и Рахмана, "
              "у Легостаева осталась на прежнем уровне. Отношение α/β выросло у Легостаева "
              "и Овчинникова, у Рахмана практически не изменилось. SpO2 оставалась в "
              "пределах 95,41–97,73 %.")
    of.figure(doc, FIG_DIR / "показатели_этапов_ЛР4.png",
              "Рисунок 1 — Показатели по этапам: фон, монотония, восстановление", width=15.2)

    doc.add_heading("Данные за каждые 5 минут нагрузки (монотония)", level=2)
    rows = []
    for nm in REAL:
        for w in full_windows(nm):
            eg, c, s = w["eeg"], w["cardio"], w["spo2"]
            rows.append([
                nm, str(w["index"]), interval_approx(w["t0"], w["t1"]), f2(eg.get("ratio")),
                f1(c.get("hr_bpm")), f1(c.get("sdnn_ms")), f1(c.get("rmssd_ms")),
                f1(c.get("baevsky_si")), f2(c.get("lf_hf")), f2(s.get("mean")),
            ])
    of.table(doc, ["Участник", "Окно", "Интервал, с", "α/β", "ЧСС, уд/мин", "SDNN, мс",
                   "RMSSD, мс", "ИН", "LF/HF", "SpO2, %"], rows,
             widths=[2.35, 1.75, 2.0, 1.4, 1.65, 1.5, 1.65, 1.2, 1.4, 1.5], font=7.5,
             caption="Полные пятиминутные окна монотонии (интервалы округлены)")
    of.p(doc, "Медианы группы в окнах 1→5: α/β 2,10 → 1,28; ЧСС 80,6 → 84,0; SDNN "
              "61,2 → 63,8; RMSSD 33,2 → 34,8; ИН 59,1 → 53,8; LF/HF 4,96 → 2,71. "
              "В окнах 6–8 участвуют двое. От первого окна к последнему у "
              "Легостаева выросли SDNN и LF/HF, у Овчинникова снизились SDNN, RMSSD, LF и HF и "
              "вырос ИН, у Рахмана выросли SDNN, RMSSD и HF и снизился ИН. Без поправки значимы 7 "
              "из 45 трендов (p < 0,05), после поправки Бонферрони значимых нет.")
    of.figure(doc, FIG_DIR / "динамика_пятиминутных_окон_ЛР4.png",
              "Рисунок 2 — Динамика показателей по полным пятиминутным окнам", width=12.6)

    # Интерпретация результатов
    doc.add_heading("Интерпретация результатов", level=1)
    of.p(doc, "Реакции участников на длительную монотонную нагрузку различаются; "
              "количественные значения приведены в таблицах.")
    of.p(doc,
         "В фоне вариабельность умеренная, напряжение повышенное. Во время монотонии "
         "ЧСС и индекс напряжения снижаются, вариабельность растёт; отношение α/β "
         "поначалу повышается относительно фона, но к концу нагрузки снижается. В "
         "восстановлении вариабельность остаётся высокой, полного возврата к исходному "
         "уровню нет.",
         bold_prefix="Легостаев. ")
    of.p(doc,
         "В фоне высокое напряжение и низкая вариабельность. Средние значения за "
         "монотонию выглядят благоприятнее фона, однако к концу нагрузки вариабельность "
         "заметно падает, индекс напряжения растёт, отношение α/β снижается. В "
         "восстановлении напряжение остаётся повышенным, а α/β ниже фона, что может "
         "отражать нарастающее утомление при монотонии.",
         bold_prefix="Овчинников. ")
    of.p(doc,
         "Монотонная нагрузка сопровождается выраженной вагусной реакцией: ЧСС "
         "снижается, вариабельность растёт, индекс напряжения падает, мощность HF "
         "увеличивается, отношение α/β немного снижается. В восстановлении ЧСС "
         "возвращается к фону, вариабельность остаётся высокой. Из-за меньшей "
         "длительности нагрузки выводы по этому участнику предварительны.",
         bold_prefix="Рахман. ")

    # Выводы
    doc.add_heading("Выводы", level=1)
    for i, txt in enumerate([
        "Во время монотонии у всех трёх участников снизились ЧСС и индекс напряжения "
        "Баевского, выросли SDNN и pNN50; RMSSD и α/β выросли каждый у двух из трёх, "
        "SpO2 оставалась стабильной.",
        "Общей динамики внутри нагрузки нет: у Легостаева и Рахмана преобладает рост "
        "вариабельности, у Овчинникова к концу нагрузки вариабельность падает, а "
        "напряжение растёт.",
        "После поправки на множественность значимых трендов по пятиминутным окнам не "
        "выявлено.",
        "В отличие от игровой нагрузки ЛР3, монотония чаще сопровождается снижением ЧСС "
        "и напряжения, а не только ростом вариабельности.",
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
