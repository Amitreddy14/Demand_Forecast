"""Generate the ER diagram and the schema diagram from the built Parquet tables.

Reading column names and types from the files themselves keeps the diagrams
in sync with the data. Output: docs/diagrams/{er_diagram,schema_diagram}.{png,svg,pdf}
"""
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data" / "processed", ROOT / "docs" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)

# table -> (group, primary key columns)
TABLES = {
    "category": ("dim", ["category_id"]), "department": ("dim", ["dept_id"]), "product": ("dim", ["sku_id"]),
    "region": ("dim", ["region_id"]), "store": ("dim", ["store_id"]),
    "calendar_week": ("dim", ["week_id"]), "calendar_day": ("dim", ["date"]),
    "calendar_event": ("dim", ["date", "event_name"]), "benefit_day": ("fact", ["region_id", "date"]),
    "weekly_sales": ("fact", ["sku_id", "store_id", "week_id"]), "price": ("fact", ["sku_id", "store_id", "week_id"]),
    "stock_status": ("fact", ["sku_id", "store_id", "date"]),
    "promotion": ("dim", ["promo_id"]), "promotion_item": ("bridge", ["promo_id", "sku_id", "store_id"]),
}
# (child table, child column, parent table, parent column)
FKS = [
    ("department", "category_id", "category", "category_id"), ("product", "dept_id", "department", "dept_id"),
    ("store", "region_id", "region", "region_id"), ("calendar_day", "week_id", "calendar_week", "week_id"),
    ("calendar_event", "date", "calendar_day", "date"), ("benefit_day", "region_id", "region", "region_id"),
    ("benefit_day", "date", "calendar_day", "date"),
    ("weekly_sales", "sku_id", "product", "sku_id"), ("weekly_sales", "store_id", "store", "store_id"),
    ("weekly_sales", "week_id", "calendar_week", "week_id"),
    ("price", "sku_id", "product", "sku_id"), ("price", "store_id", "store", "store_id"),
    ("price", "week_id", "calendar_week", "week_id"),
    ("stock_status", "sku_id", "product", "sku_id"), ("stock_status", "store_id", "store", "store_id"),
    ("stock_status", "date", "calendar_day", "date"),
    ("promotion", "dept_id", "department", "dept_id"),
    ("promotion", "start_week_id", "calendar_week", "week_id"), ("promotion", "end_week_id", "calendar_week", "week_id"),
    ("promotion_item", "promo_id", "promotion", "promo_id"), ("promotion_item", "sku_id", "product", "sku_id"),
    ("promotion_item", "store_id", "store", "store_id"),
]
COLORS = {"dim": ("#E6F1FB", "#185FA5"), "fact": ("#E1F5EE", "#0F6E56"), "bridge": ("#FAEEDA", "#854F0B")}


def short_type(t) -> str:
    s = str(t)
    for k, v in [("dictionary", "string"), ("large_string", "string"), ("timestamp", "date"), ("date32", "date"),
                 ("int", "int"), ("float", "float"), ("double", "float"), ("bool", "bool"), ("string", "string")]:
        if k in s:
            return v
    return s


def meta(name):
    f = pq.ParquetFile(PROC / f"{name}.parquet")
    return [(c.name, short_type(c.type)) for c in f.schema_arrow], f.metadata.num_rows


def render(dot_src: str, stem: str):
    (OUT / f"{stem}.dot").write_text(dot_src)
    for fmt in ("png", "svg", "pdf"):
        args = ["dot", f"-T{fmt}", "-o", str(OUT / f"{stem}.{fmt}"), str(OUT / f"{stem}.dot")]
        if fmt == "png":
            args.insert(1, "-Gdpi=170")
        subprocess.run(args, check=True)


def schema_diagram():
    fk_cols = {(c, col) for c, col, _, _ in FKS}
    lines = ['digraph schema {', 'graph [rankdir=LR, splines=true, nodesep=0.5, ranksep=1.1, fontname="Helvetica",'
             ' label=<<B>Northfield forecasting — physical schema</B><BR/><FONT POINT-SIZE="11">Tables, columns, types, keys and row counts (M5 build). '
             'PK = primary key, FK = foreign key. Blue = dimension, green = fact, amber = bridge.</FONT>>, labelloc=t, fontsize=18];',
             'node [shape=plain, fontname="Helvetica"]; edge [color="#666666", arrowhead=crow, arrowtail=tee, dir=both];']
    for t, (grp, pk) in TABLES.items():
        cols, n = meta(t)
        bg, fg = COLORS[grp]
        rows = [f'<TR><TD BGCOLOR="{fg}" COLSPAN="3"><FONT COLOR="white"><B>{t}</B></FONT>'
                f'<FONT COLOR="white" POINT-SIZE="10">  {n:,} rows</FONT></TD></TR>']
        for c, ty in cols:
            key = "PK" + (", FK" if (t, c) in fk_cols else "") if c in pk else ("FK" if (t, c) in fk_cols else "")
            name = f"<B>{c}</B>" if c in pk else c
            rows.append(f'<TR><TD ALIGN="LEFT" PORT="{c}" BGCOLOR="{bg}">{name}</TD>'
                        f'<TD ALIGN="LEFT" BGCOLOR="{bg}"><FONT COLOR="#555555">{ty}</FONT></TD>'
                        f'<TD ALIGN="LEFT" BGCOLOR="{bg}"><FONT COLOR="{fg}">{key or "&#160;"}</FONT></TD></TR>')
        lines.append(f'{t} [label=<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4" COLOR="{fg}">'
                     + "".join(rows) + '</TABLE>>];')
    for c, ccol, p, pcol in FKS:
        lines.append(f'{p}:{pcol} -> {c}:{ccol};')
    lines.append("}")
    render("\n".join(lines), "schema_diagram")


def er_diagram():
    rels = [  # parent, child, label, child cardinality: "crow" = 1..N mandatory, "ocrow" = 0..N
        ("category", "department", "contains", "crowtee"), ("department", "product", "contains", "crowtee"),
        ("region", "store", "contains", "crowtee"), ("calendar_week", "calendar_day", "has 7", "crowtee"),
        ("calendar_day", "calendar_event", "has", "crowodot"), ("region", "benefit_day", "pays", "crowodot"),
        ("calendar_day", "benefit_day", "on", "crowodot"),
        ("product", "weekly_sales", "sold as", "crowodot"), ("store", "weekly_sales", "sells", "crowodot"),
        ("calendar_week", "weekly_sales", "in", "crowodot"),
        ("product", "price", "priced", "crowodot"), ("store", "price", "sets", "crowodot"),
        ("calendar_week", "price", "in", "crowodot"),
        ("product", "stock_status", "tracked", "crowodot"), ("store", "stock_status", "holds", "crowodot"),
        ("calendar_day", "stock_status", "on", "crowodot"),
        ("promotion", "promotion_item", "covers 1..N", "crowtee"), ("product", "promotion_item", "in", "crowodot"),
        ("store", "promotion_item", "runs", "crowodot"), ("department", "promotion", "owns", "crowodot"),
    ]
    _, n = None, None
    lines = ['digraph er {', 'graph [rankdir=TB, nodesep=0.6, ranksep=0.9, fontname="Helvetica", labelloc=t, fontsize=18,'
             ' label=<<B>Northfield forecasting — entity relationship diagram</B><BR/><FONT POINT-SIZE="11">'
             'Crow\'s foot notation: bar = exactly one, crow = many, circle = optional (zero allowed). '
             'Grain of the forecast = product × store × week.</FONT>>];',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, margin="0.15,0.08"];',
             'edge [fontname="Helvetica", fontsize=9, fontcolor="#444444", color="#666666", dir=both, arrowtail=tee];']
    for t, (grp, pk) in TABLES.items():
        bg, fg = COLORS[grp]
        _, rows = meta(t)
        lines.append(f'{t} [label=<<B>{t}</B><BR/><FONT POINT-SIZE="9">PK: {", ".join(pk)}<BR/>{rows:,} rows</FONT>>, '
                     f'fillcolor="{bg}", color="{fg}"];')
    lines += ['{rank=same; category; region; calendar_week; promotion;}',
              '{rank=same; department; store; calendar_day;}',
              '{rank=same; weekly_sales; price; stock_status; promotion_item; calendar_event; benefit_day;}']
    for p, c, lab, head in rels:
        lines.append(f'{p} -> {c} [label="{lab}", arrowhead={head}];')
    lines.append("}")
    render("\n".join(lines), "er_diagram")


if __name__ == "__main__":
    schema_diagram()
    er_diagram()
    print("written to", OUT)
