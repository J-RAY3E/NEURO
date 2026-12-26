#set page(paper: "a4", margin: 20mm)
#set text(font: "Liberation Serif", size: 10pt)
#import "analisis/synthetic_l7_8/typst_data.typ": *
#show figure.where(kind: image): set figure(supplement: [Рисунок])
#show figure.where(kind: table): set figure(supplement: [Таблица])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 9.5pt)

#let datatable(rows, widths: none, size: 8.5pt) = {
  set text(size: size)
  set table(inset: (x: 3.5pt, y: 2.6pt), stroke: none)
  let header = rows.first()
  let body = rows.slice(1)
  table(
    columns: if widths == none { header.len() } else { widths },
    align: left,
    table.hline(stroke: 0.8pt),
    table.header(..header.map(c => [#c])),
    table.hline(stroke: 0.5pt),
    ..body.map(r => r.map(c => [#c])).flatten(),
    table.hline(stroke: 0.8pt),
  )
}

#figure(datatable(nen_summary, widths: (1.3fr, 1fr, 1fr, 1fr)), caption: [Тестовая таблица]) <tab:test>

Ссылка: таблица #ref(<tab:test>).

#figure(image("analisis/synthetic_l7_8/figs_typst/nen_hr_curve.png", width: 100%), caption: [Тестовый рисунок]) <fig:test>

Ссылка: рисунок #ref(<fig:test>).
