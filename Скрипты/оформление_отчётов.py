"""Общие функции оформления учебных отчётов (DOCX → PDF, оглавление, ссылки).

Модуль используется генераторами отчётов ЛР1–ЛР4. Он не зависит от конкретной
лабораторной работы: заголовки, таблицы, рисунки и гиперссылки оформляются в
едином стиле Times New Roman, A4, с нумерацией страниц и колонтитулом.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import unquote

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

LINK_COLOR = "0563C1"
FONT_NAME = "Times New Roman"


# ---------------------------------------------------------------------------
# Базовые элементы DOCX
# ---------------------------------------------------------------------------

def setup(doc: Document, header_text: str | None = None) -> None:
    """Параметры страницы, стили и нижний колонтитул с номером страницы."""
    doc.core_properties.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(1.8)
    sec.different_first_page_header_footer = True

    st = doc.styles["Normal"]
    st.font.name = FONT_NAME
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    st.paragraph_format.line_spacing = 1.15
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, before, after in [("Heading 1", 15, 14, 6),
                                      ("Heading 2", 13, 10, 4),
                                      ("Heading 3", 12, 8, 3)]:
        h = doc.styles[name]
        h.font.name = FONT_NAME
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    foot = sec.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # Поле PAGE должно быть прямым дочерним элементом абзаца (а не текстового
    # фрагмента), иначе LibreOffice не обновляет номер при экспорте в PDF.
    foot._p.append(parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr=" PAGE ">'
        f'<w:r><w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}"/>'
        f'<w:sz w:val="20"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>'))

    if header_text:
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rr = hdr.add_run(header_text)
        rr.font.name = FONT_NAME
        rr.font.size = Pt(8.5)
        rr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Явно пустые колонтитулы титульной страницы: без этого LibreOffice
    # может подставить основной нижний колонтитул с номером «1».
    sec.first_page_header.paragraphs[0].text = ""
    sec.first_page_footer.paragraphs[0].text = ""


def p(doc, text="", bold_prefix=None, italic=False, align=None, size=None,
      after=None, bullet=False, indent=None, bold=False):
    par = doc.add_paragraph(style="List Bullet" if bullet else None)
    if align is not None:
        par.alignment = align
    if indent is not None:
        par.paragraph_format.first_line_indent = Cm(indent)
    if after is not None:
        par.paragraph_format.space_after = Pt(after)
    if bold_prefix:
        r = par.add_run(bold_prefix)
        r.bold = True
        if size:
            r.font.size = Pt(size)
    r = par.add_run(text)
    if italic:
        r.italic = True
    if bold:
        r.bold = True
    if size:
        r.font.size = Pt(size)
    return par


def formula(doc, text):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(6)
    r = par.add_run(text)
    r.italic = True
    return par


# ---------------------------------------------------------------------------
# Гиперссылки
# ---------------------------------------------------------------------------

def add_hyperlink(paragraph, text, url, font_size=None, bold=False):
    """Добавить в параграф настоящую гиперссылку (w:hyperlink) с внешней целью."""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)
    rPr.append(rFonts)
    if bold:
        rPr.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), LINK_COLOR)
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    if font_size:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(round(font_size * 2))))
        rPr.append(sz)
        szcs = OxmlElement("w:szCs")
        szcs.set(qn("w:val"), str(int(round(font_size * 2))))
        rPr.append(szcs)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    h.append(r)
    paragraph._p.append(h)
    return h


def link_paragraph(doc, parts, size=None, align=None, bullet=False, after=None):
    """Параграф из фрагментов: ("text", строка) или ("link", текст, url)."""
    par = doc.add_paragraph(style="List Bullet" if bullet else None)
    if align is not None:
        par.alignment = align
    if after is not None:
        par.paragraph_format.space_after = Pt(after)
    for item in parts:
        if item[0] == "text":
            r = par.add_run(item[1])
            if size:
                r.font.size = Pt(size)
        elif item[0] == "link":
            add_hyperlink(par, item[1], item[2], font_size=size)
        elif item[0] == "bold":
            r = par.add_run(item[1])
            r.bold = True
            if size:
                r.font.size = Pt(size)
        else:
            raise ValueError(f"неизвестный фрагмент: {item[0]}")
    return par


# ---------------------------------------------------------------------------
# Таблицы и рисунки
# ---------------------------------------------------------------------------

def _set_cell_borders_none(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="nil"/><w:left w:val="nil"/>'
        '<w:bottom w:val="nil"/><w:right w:val="nil"/>'
        '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tcBorders>')
    tcPr.append(borders)


def table(doc, headers, rows, widths=None, font=9, first_left=True,
          caption=None, note=None, header_fill="D9E2EC", align_center_cols=None,
          keep_together=False):
    """Таблица в стиле «Table Grid».

    Значение ячейки может быть строкой/числом либо кортежем
    ("link", отображаемый_текст, url) для гиперссылки.
    """
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = cp.add_run(caption)
        r.font.size = Pt(10)
        r.italic = True
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True

    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tbl = t._tbl
    tblPr = tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    if widths:
        total_twips = int(sum(widths) * 567)
        tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_twips}" w:type="dxa"/>'))
        grid = tbl.find(qn("w:tblGrid"))
        if grid is not None:
            for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
                gc.set(qn("w:w"), str(int(w * 567)))
        for i, w in enumerate(widths):
            for cell in t.columns[i].cells:
                cell.width = Cm(w)

    def fill_cell(cell, value, bold=False, fill=None, center=True):
        cell.text = ""
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        par = cell.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        par.paragraph_format.space_after = Pt(1)
        par.paragraph_format.space_before = Pt(1)
        par.paragraph_format.line_spacing = 1.0
        if isinstance(value, tuple) and value and value[0] == "link":
            add_hyperlink(par, str(value[1]), value[2], font_size=font, bold=bold)
        else:
            r = par.add_run(str(value))
            r.font.size = Pt(font)
            r.bold = bold
        if fill:
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>')
            cell._tc.get_or_add_tcPr().append(shd)

    # шапка
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        fill_cell(t.rows[0].cells[j], h, bold=True, fill=header_fill, center=True)

    for i, row in enumerate(rows):
        trPr = t.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            center = not (j == 0 and first_left)
            if align_center_cols is not None and j in align_center_cols:
                center = True
            fill_cell(t.rows[i + 1].cells[j], v, bold=False, fill=None, center=center)

    # Не отрывать шапку таблицы от первых строк внизу страницы
    for ri in range(min(3, len(t.rows))):
        for cell in t.rows[ri].cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True

    # При необходимости удерживать таблицу целиком на одной странице
    if keep_together:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True

    endp = doc.add_paragraph()
    endp.paragraph_format.space_after = Pt(1)
    endp.paragraph_format.space_before = Pt(0)
    if note:
        np_ = doc.add_paragraph()
        r = np_.add_run(note)
        r.font.size = Pt(8.5)
        r.italic = True
        np_.paragraph_format.space_after = Pt(6)
        np_.paragraph_format.space_before = Pt(0)
    return t


def figure(doc, path, caption, width=16.2, missing_ok=False):
    path = Path(path)
    if not path.exists():
        if missing_ok:
            p(doc, f"[рисунок отсутствует: {path}]", italic=True)
            return None
        raise FileNotFoundError(path)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.space_after = Pt(2)
    par.paragraph_format.keep_with_next = True
    par.add_run().add_picture(str(path), width=Cm(width))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(caption)
    r.font.size = Pt(10)
    r.italic = True
    cp.paragraph_format.space_after = Pt(8)
    return par


# ---------------------------------------------------------------------------
# Титульный лист и содержание
# ---------------------------------------------------------------------------

def title_page(doc, lab_no, members, teacher="Билый Андрей Михайлович",
               topic=None, group_line=None, year="2026"):
    for txt, size, bold, after in [
        ("НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ ИТМО", 13, True, 2),
        ("Факультет «Программной инженерии и компьютерной техники»", 12, False, 18),
    ]:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(txt)
        r.font.size = Pt(size)
        r.bold = bold
        par.paragraph_format.space_after = Pt(after)
    for txt, size, after in [("Нейрофизиология", 20, 6),
                             (f"Лабораторная работа № {lab_no}", 18, 10)]:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(txt)
        r.font.size = Pt(size)
        r.bold = True
        par.paragraph_format.space_after = Pt(after)
    if topic:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(topic)
        r.font.size = Pt(15)
        r.bold = True
        par.paragraph_format.space_after = Pt(20)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = par.add_run(group_line or "Выполнили студенты группы 3:")
    r.font.size = Pt(13)
    r.bold = True
    for nm in members:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = par.add_run(nm)
        r.font.size = Pt(13)
        par.paragraph_format.space_after = Pt(1)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = par.add_run(f"Преподаватель: {teacher}")
    r.font.size = Pt(13)
    r.bold = True
    par.paragraph_format.space_before = Pt(18)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run("Санкт-Петербург")
    r.font.size = Pt(13)
    par.paragraph_format.space_before = Pt(36)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(year)
    r.font.size = Pt(13)
    doc.add_page_break()


def toc(doc, entries, pages):
    doc.add_heading("Содержание:", level=1)
    t = doc.add_table(rows=len(entries), cols=2)
    t.autofit = False
    t.columns[0].width = Cm(15.2)
    t.columns[1].width = Cm(1.8)
    for i, title in enumerate(entries):
        c0, c1 = t.rows[i].cells
        for c in (c0, c1):
            for par in c.paragraphs:
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.space_before = Pt(1)
            _set_cell_borders_none(c)
        r = c0.paragraphs[0].add_run(title)
        r.font.size = Pt(10.5)
        page = pages.get(title, "")
        r2 = c1.paragraphs[0].add_run(str(page) if page else "")
        r2.font.size = Pt(10.5)
        c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT


# ---------------------------------------------------------------------------
# PDF, оглавление, проверка ссылок
# ---------------------------------------------------------------------------

def convert_to_pdf(docx_path, outdir=None, timeout=240):
    docx_path = Path(docx_path).resolve()
    outdir = Path(outdir).resolve() if outdir else docx_path.parent
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / (docx_path.stem + ".pdf")
    if pdf_path.exists():
        pdf_path.unlink()
    profile = Path(tempfile.gettempdir()) / f"lo_profile_{os.getpid()}"
    cmd = ["soffice", "--headless",
           f"-env:UserInstallation=file://{profile}",
           "--convert-to", "pdf", "--outdir", str(outdir), str(docx_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 or not pdf_path.exists():
        # на некоторых системах бинарник называется libreoffice
        cmd[0] = "libreoffice"
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if not pdf_path.exists():
        raise RuntimeError(f"Не удалось преобразовать {docx_path} в PDF: {res.stderr[-800:]}")
    return pdf_path


def pdf_page_texts(pdf_path):
    res = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"],
                         capture_output=True, text=True, check=True)
    pages = res.stdout.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def norm_text(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u00a0", " ").replace("\u2011", "-").replace("\u2013", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def find_heading_pages(pdf_path, entries):
    """Найти страницы заголовков по строкам PDF; страницы содержания пропускаются."""
    pages = pdf_page_texts(pdf_path)
    # последняя страница оглавления — первая, после которой начинается тело
    toc_pages = {i for i, txt in enumerate(pages) if "Содержание:" in txt}
    if not toc_pages:
        toc_end = 1
    else:
        toc_end = max(toc_pages) + 1
    # если оглавление всё же перенеслось на следующую страницу, в ней много
    # строк с точечными/числовыми окончаниями; ориентируемся на первое вхождение
    # тела «Основная часть» после страницы с «Содержание:».
    lines_all = []
    for txt in pages:
        lines = [norm_text(ln) for ln in txt.splitlines()]
        lines_all.append([ln for ln in lines if ln])
    body_start = toc_end
    target = norm_text("Основная часть")
    for i in range(toc_end, len(pages)):
        if target in lines_all[i]:
            body_start = i
            break
    result = {}
    for e in entries:
        ne = norm_text(e)
        found = None
        for i in range(body_start, len(pages)):
            for ln in lines_all[i]:
                if ln == ne:
                    found = i + 1
                    break
                # длинный заголовок мог перенестись на две строки
                if len(ne) > 45 and ln and ne.startswith(ln) and len(ln) >= 25:
                    # проверим следующую строку
                    idx = lines_all[i].index(ln)
                    if idx + 1 < len(lines_all[i]):
                        joined = norm_text(ln + " " + lines_all[i][idx + 1])
                        if joined == ne:
                            found = i + 1
                    if found:
                        break
            if found:
                break
        if found:
            result[e] = found
    return result


def extract_pdf_link_uris(pdf_path):
    """Вернуть список уникальных URI из аннотаций ссылок PDF (в порядке появления)."""
    pdf_path = Path(pdf_path)
    with tempfile.TemporaryDirectory(prefix="pdftohtml_") as td:
        out = Path(td) / "links.xml"
        subprocess.run(["pdftohtml", "-xml", "-hidden", "-i", "-stdout", str(pdf_path)],
                       capture_output=True, text=True)
        res = subprocess.run(["pdftohtml", "-xml", "-hidden", "-i", str(pdf_path), str(out)],
                             capture_output=True, text=True)
        if not out.exists():
            raise RuntimeError(f"pdftohtml не создал файл: {res.stderr[-400:]}")
        xml = out.read_text(encoding="utf-8", errors="ignore")
    uris = []
    for m in re.finditer(r'href="([^"]+)"', xml):
        u = m.group(1)
        if u not in uris:
            uris.append(u)
    # встроенные якоря и пустые ссылки не интересуют
    return [u for u in uris if u and not u.startswith("#")]


def verify_relative_links(pdf_path, expected=None):
    """Проверить, что все относительные ссылки PDF указывают на существующие файлы.

    Возвращает (uris, problems, resolved). expected — список относительных путей,
    которые обязательно должны встретиться среди ссылок.
    """
    pdf_path = Path(pdf_path).resolve()
    uris = extract_pdf_link_uris(pdf_path)
    problems = []
    resolved = {}
    for u in uris:
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", u):
            problems.append(f"внешняя/абсолютная ссылка: {u}")
            continue
        path_rel = unquote(u)
        target = (pdf_path.parent / path_rel).resolve()
        ok = target.exists()
        resolved[u] = (path_rel, str(target), ok)
        if not ok:
            problems.append(f"цель не найдена: {path_rel} -> {target}")
    if expected:
        normalized_uris = {unquote(u) for u in uris}
        for exp in expected:
            if exp not in normalized_uris:
                problems.append(f"нет ожидаемой ссылки: {exp}")
    return uris, problems, resolved


def save_docx(doc, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path


def build_with_auto_toc(build_docx, docx_path, toc_path, toc_entries, max_iter=4):
    """Многопроходная сборка: DOCX → PDF → страницы оглавления → DOCX/PDF.

    build_docx(pages: dict) должна создать и сохранить DOCX.
    Возвращает (pages, pdf_path).
    """
    docx_path = Path(docx_path).resolve()
    toc_path = Path(toc_path).resolve()
    pages = {}
    if toc_path.exists():
        try:
            pages = json.loads(toc_path.read_text(encoding="utf-8"))
        except Exception:
            pages = {}
    pdf_path = None
    for _ in range(max_iter):
        build_docx(pages)
        pdf_path = convert_to_pdf(docx_path)
        new_pages = find_heading_pages(pdf_path, toc_entries)
        missing = [e for e in toc_entries if e not in new_pages]
        if missing:
            print("[внимание] не найдены страницы заголовков:", missing)
        toc_path.write_text(json.dumps(new_pages, ensure_ascii=False, indent=1), encoding="utf-8")
        if new_pages == pages:
            break
        pages = new_pages
    # финальная сборка с актуальными номерами
    build_docx(pages)
    pdf_path = convert_to_pdf(docx_path)
    final_pages = find_heading_pages(pdf_path, toc_entries)
    if final_pages != pages:
        toc_path.write_text(json.dumps(final_pages, ensure_ascii=False, indent=1), encoding="utf-8")
        build_docx(final_pages)
        pdf_path = convert_to_pdf(docx_path)
    return final_pages, pdf_path
