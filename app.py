import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent

# Kompatibilitas: parameter delta_arrow baru ada di Streamlit versi terbaru
import inspect
from streamlit.delta_generator import DeltaGenerator
if "delta_arrow" not in inspect.signature(DeltaGenerator.metric).parameters:
    _orig_metric = DeltaGenerator.metric

    def _metric(self, *a, delta_arrow=None, **k):
        return _orig_metric(self, *a, **k)
    DeltaGenerator.metric = _metric
st.set_page_config(page_title="Kiva Microloan Segmentation", page_icon="🌱",
                   layout="wide", initial_sidebar_state="expanded")

# ============================================================ GAYA
INK, INK2, MUTED, GRID, SURF2 = "#191919", "#555b63", "#8a9099", "#ececec", "#f6f7f9"
GENDER_COLORS = {"Perempuan": "#6a4ce2", "Campuran": "#9aa3ad", "Laki-laki": "#008a17"}
NEUTRAL_A, NEUTRAL_B = "#b8c0ca", "#2b3440"
SIZE_BINS = [0, 250, 500, 750, 1000, 1500, 2500, np.inf]
SIZE_LABELS = ["< $250", "$250–499", "$500–749", "$750–999", "$1.000–1.499", "$1.500–2.499", "≥ $2.500"]
TERM_BINS = [0, 7, 13, 19, 25, np.inf]
TERM_LABELS = ["≤ 6 bln", "7–12 bln", "13–18 bln", "19–24 bln", "> 24 bln"]

st.markdown(f"""
<style>
  .block-container {{padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1400px;}}
  h1 {{font-weight: 700; letter-spacing: -0.02em;}}
  h2, h3 {{letter-spacing: -0.01em;}}
  .eyebrow {{font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin-bottom: .2rem;}}
  .lede {{color: {INK2}; font-size: 1.02rem; margin-top: -.4rem; margin-bottom: 1.2rem; max-width: 900px;}}
  .seg-card {{border: 1px solid #e6e8eb; border-radius: 12px; padding: 14px 16px 12px 16px; background: #fff;
              border-left: 6px solid var(--c); height: 100%;}}
  .seg-card .nm {{font-weight: 700; font-size: .98rem; color: {INK}; line-height: 1.25;}}
  .seg-card .tg {{font-size: .82rem; color: {INK2}; margin: 6px 0 10px 0; min-height: 6.2em;}}
  .seg-card .row {{display: flex; justify-content: space-between; font-size: .82rem; color: {INK2}; padding: 2px 0;}}
  .seg-card .row b {{color: {INK}; font-variant-numeric: tabular-nums;}}
  .insight {{background: {SURF2}; border-radius: 12px; padding: 14px 16px; height: 100%; border: 1px solid #eceef1;}}
  .insight .k {{font-size: 1.6rem; font-weight: 700; color: {INK}; line-height: 1.1; font-variant-numeric: tabular-nums;}}
  .insight .t {{font-size: .86rem; color: {INK2}; margin-top: 6px;}}
  .note {{font-size: .85rem; color: {INK2}; background: #fbfbfc; border-left: 3px solid #c9ced6; padding: 8px 12px; border-radius: 4px;}}
  .pill {{display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;}}
  .pill.Tinggi {{background:#fde8e8; color:#a61b1b;}} .pill.Sedang {{background:#fff4dc; color:#8a5a00;}}
  .pill.Rendah {{background:#e6f4ea; color:#1e6b34;}}
  .dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align: middle;}}
  div[data-testid="stMetric"] {{background: #fff;}}
  div[data-testid="stMetricValue"] {{font-variant-numeric: tabular-nums; font-size: 1.55rem;}}
  div[data-testid="stMetricLabel"] p {{font-size: .82rem;}}
</style>
""", unsafe_allow_html=True)


# ============================================================ FORMAT (gaya Indonesia)
def nf(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{nf(x * 100, d)}%"


def usd(x):
    if pd.isna(x):
        return "–"
    if abs(x) >= 1e9:
        return f"US${nf(x / 1e9, 2)} M"
    if abs(x) >= 1e6:
        return f"US${nf(x / 1e6, 0 if abs(x) >= 1e8 else 1)} jt"
    if abs(x) >= 1e3:
        return f"US${nf(x / 1e3, 1)} rb"
    return f"US${nf(x, 0)}"


def style(fig, h=380, title=None, legend=True, legend_top=False):
    fig.update_layout(
        template="plotly_white", height=h, separators=",.",
        margin=dict(l=8, r=8, t=(88 if legend_top and legend else 56) if title else 16, b=8),
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left", y=0.985, yanchor="top",
                   yref="container") if title else None,
        font=dict(family="Inter, 'Segoe UI', system-ui, sans-serif", size=12.5, color=INK2),
        hoverlabel=dict(bgcolor="white", font_size=12.5, bordercolor="#dddddd"),
        showlegend=legend, barcornerradius=4,
        legend=dict(orientation="h", yanchor="bottom", y=1.01 if legend_top else -0.28, x=0, title=None,
                    font=dict(size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d9dce1", ticks="", zeroline=False, title_font=dict(size=12))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor="#d9dce1", zeroline=False, title_font=dict(size=12))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def header(eyebrow, title, lede):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="lede">{lede}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# ============================================================ DATA
@st.cache_resource(show_spinner="Memuat data pinjaman…")
def load():
    df = pd.read_parquet(BASE / "data" / "kiva_dashboard.parquet")
    segs = json.load(open(BASE / "segments.json", encoding="utf-8"))
    params = json.load(open(BASE / "data" / "model_params.json"))
    segs = {int(k): v for k, v in segs.items()}
    order = [segs[k]["name"] for k in sorted(segs)]
    df["seg"] = pd.Categorical(df["cluster"].map({k: v["name"] for k, v in segs.items()}), categories=order)
    df["size_bin"] = pd.cut(df["loan_amount"], SIZE_BINS, labels=SIZE_LABELS, right=False)
    df["term_bin"] = pd.cut(df["term_in_months"], TERM_BINS, labels=TERM_LABELS, right=False)
    df["gender_group"] = pd.Categorical(df["gender_group"].astype(str), categories=["Perempuan", "Campuran", "Laki-laki"])
    return df, segs, params


df_all, SEGS, PARAMS = load()
SEG_ORDER = [SEGS[k]["name"] for k in sorted(SEGS)]
SEG_COLOR = {SEGS[k]["name"]: SEGS[k]["color"] for k in SEGS}
SEG_SHORT = {SEGS[k]["name"]: SEGS[k]["short"] for k in SEGS}
NAME2ID = {SEGS[k]["name"]: k for k in SEGS}


def seg_profile(d):
    g = d.groupby("seg", observed=True)
    p = pd.DataFrame({
        "n": g.size(),
        "dana": g["funded_amount"].sum(),
        "gap": g["funding_gap"].sum(),
        "median_pinjaman": g["loan_amount"].median(),
        "tenor": g["term_in_months"].median(),
        "ukuran_grup": g["group_size"].mean(),
        "perempuan": g["n_female"].sum() / g["group_size"].sum(),
        "terdanai": g["fully_funded"].mean(),
        "terkumpul": g["funding_ratio"].mean(),
        "hari": g["days_to_fund"].median(),
        "lender": g["lender_count"].median(),
        "per_lender": g["amount_per_lender"].median(),
    })
    p["porsi_n"] = p["n"] / p["n"].sum()
    p["porsi_dana"] = p["dana"] / p["dana"].sum()
    p["porsi_gap"] = p["gap"] / max(p["gap"].sum(), 1)
    return p


# ============================================================ FILTER (sidebar)
with st.sidebar:
    st.markdown("### 🌱 Kiva Microloan\n**Segmentation Dashboard**")
    st.caption("Big Data Analytics · K-Means Clustering")
    st.divider()

def filtered():
    m = np.ones(len(df_all), dtype=bool)
    if len(f_year) != len(years):
        m &= df_all["year"].isin(f_year).values
    if len(f_seg) != len(SEG_ORDER):
        m &= df_all["seg"].isin(f_seg).values
    if f_sector:
        m &= df_all["sector"].isin(f_sector).values
    if f_country:
        m &= df_all["country"].isin(f_country).values
    return df_all if m.all() else df_all[m]


def filter_badge(d):
    if len(d) == len(df_all):
        st.caption(f"Menampilkan **seluruh data**: {nf(len(d))} pinjaman.")
    else:
        st.caption(f"🔎 Filter aktif: **{nf(len(d))}** dari {nf(len(df_all))} pinjaman ({pct(len(d) / len(df_all))}).")


def empty_guard(d, min_n=30):
    if len(d) < min_n:
        st.warning("Data terlalu sedikit untuk filter ini. Longgarkan filter di sidebar.")
        st.stop()


def stratified_gap(d, by="size_bin"):
    """Selisih % terdanai penuh Perempuan − Laki-laki pada strata yang sama (ditimbang jumlah pinjaman)."""
    t = d[d["gender_group"].isin(["Perempuan", "Laki-laki"])]
    p = t.pivot_table(index=by, columns="gender_group", values="fully_funded", aggfunc="mean", observed=True)
    n = t.groupby(by, observed=True).size()
    if not {"Perempuan", "Laki-laki"} <= set(p.columns):
        return None
    diff = (p["Perempuan"] - p["Laki-laki"]).dropna()
    if diff.empty:
        return None
    w = n.reindex(diff.index)
    return float((diff * w).sum() / w.sum())


# ============================================================ HALAMAN 1: RINGKASAN
def page_ringkasan():
    d = filtered()
    header("Ringkasan Eksekutif", "Siapa yang terlayani, dan siapa yang tertinggal?",
           "Segmentasi K-Means atas pinjaman mikro di platform crowdfunding Kiva untuk menemukan pola pendanaan UMKM "
           "dan kesenjangan akses modal, khususnya bagi perempuan (SDG 5) dan pelaku usaha mikro (SDG 8).")
    filter_badge(d)
    empty_guard(d)

    fem_share = d["n_female"].sum() / d["group_size"].sum()
    c = st.columns(6)
    c[0].metric("Pinjaman", nf(len(d)), border=True, help="Jumlah pinjaman setelah cleaning.")
    c[1].metric("Dana tersalurkan", usd(d["funded_amount"].sum()), border=True)
    c[2].metric("Terdanai penuh", pct(d["fully_funded"].mean()), border=True,
                help="Proporsi pinjaman yang dananya terkumpul 100%.")
    c[3].metric("Waktu terdanai", f"{nf(d['days_to_fund'].median(), 1)} hari", border=True,
                help="Dari diposting sampai terdanai penuh (hanya pinjaman yang terdanai penuh).")
    c[4].metric("Perempuan", pct(fem_share), border=True,
                help="Proporsi individu peminjam (bukan pinjaman) yang perempuan.")
    c[5].metric("Funding gap", usd(d["funding_gap"].sum()), border=True,
                help="Total selisih antara dana yang diminta dan dana yang terkumpul.")

    st.markdown("#### Tiga temuan utama")
    p = seg_profile(d)
    ins = st.columns(3)
    under = SEGS[3]["name"]
    with ins[0]:
        if under in p.index and p.loc[under, "n"] > 0:
            st.markdown(f"""<div class="insight"><div class="k">{pct(p.loc[under, 'porsi_gap'], 0)}</div>
            <div class="t">dari total funding gap berasal dari segmen <b>{SEG_SHORT[under]}</b>, padahal segmen ini hanya
            <b>{pct(p.loc[under, 'porsi_n'])}</b> dari jumlah pinjaman. Intervensi yang terarah pada segmen kecil ini
            menyelesaikan sebagian besar masalah pendanaan.</div></div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="insight"><div class="t">Segmen Kurang Terdanai tidak ada dalam filter ini.</div></div>',
                        unsafe_allow_html=True)
    with ins[1]:
        g = stratified_gap(d)
        if g is not None:
            arah = "lebih sering" if g > 0 else "lebih jarang"
            st.markdown(f"""<div class="insight"><div class="k">{'+' if g > 0 else ''}{nf(g * 100, 1)} poin</div>
            <div class="t">Pada <b>nominal pinjaman yang sama</b>, pinjaman perempuan {arah} terdanai penuh dibanding
            pinjaman laki-laki. Perbandingan dilakukan per kelompok nominal agar tidak bias oleh ukuran pinjaman.</div></div>""",
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="insight"><div class="t">Perbandingan gender tidak tersedia untuk filter ini.</div></div>',
                        unsafe_allow_html=True)
    with ins[2]:
        short = d.loc[d["term_in_months"] <= 12, "fully_funded"].mean()
        long_ = d.loc[d["term_in_months"] > 18, "fully_funded"].mean()
        if pd.notna(short) and pd.notna(long_):
            st.markdown(f"""<div class="insight"><div class="k">{pct(long_, 0)} vs {pct(short, 0)}</div>
            <div class="t">Tingkat terdanai penuh untuk tenor <b>&gt; 18 bulan</b> dibanding tenor <b>≤ 12 bulan</b>.
            Tenor panjang adalah sinyal risiko yang bisa dikendalikan platform saat pengajuan.</div></div>""",
                        unsafe_allow_html=True)

    st.markdown("#### Lima segmen pinjaman")
    cols = st.columns(len(p))
    for col, (name, r) in zip(cols, p.iterrows()):
        sid = NAME2ID[name]
        col.markdown(f"""<div class="seg-card" style="--c:{SEG_COLOR[name]}">
          <div class="nm">{name}</div>
          <div class="tg">{SEGS[sid]['tagline']}</div>
          <div class="row"><span>Porsi pinjaman</span><b>{pct(r['porsi_n'])}</b></div>
          <div class="row"><span>Median pinjaman</span><b>${nf(r['median_pinjaman'])}</b></div>
          <div class="row"><span>Terdanai penuh</span><b>{pct(r['terdanai'])}</b></div>
          <div class="row"><span>Median hari terdanai</span><b>{nf(r['hari'], 1)}</b></div>
          <div class="row"><span>Prioritas</span><span class="pill {SEGS[sid]['priority']}">{SEGS[sid]['priority']}</span></div>
        </div>""", unsafe_allow_html=True)

    st.write("")
    a, b = st.columns([1, 1])
    with a:
        q = p.reset_index().melt(id_vars="seg", value_vars=["porsi_n", "porsi_dana", "porsi_gap"],
                                 var_name="ukuran", value_name="porsi")
        q["ukuran"] = q["ukuran"].map({"porsi_n": "% jumlah pinjaman", "porsi_dana": "% dana tersalurkan",
                                       "porsi_gap": "% funding gap"})
        q["label"] = q["seg"].map(SEG_SHORT)
        fig = px.bar(q, y="label", x="porsi", color="ukuran", orientation="h", barmode="group",
                     color_discrete_map={"% jumlah pinjaman": NEUTRAL_A, "% dana tersalurkan": NEUTRAL_B,
                                         "% funding gap": "#ec4647"},
                     category_orders={"label": [SEG_SHORT[s] for s in p.index]},
                     hover_data={"porsi": ":.1%", "label": False})
        fig.update_xaxes(tickformat=".0%", title=None, showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title=None, showgrid=False, autorange="reversed")
        fig.update_traces(hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<extra></extra>")
        show(style(fig, 400, "Porsi pinjaman, dana, dan funding gap per segmen", legend_top=True))
        note("Bandingkan panjang batang: segmen yang batang <b>merah</b>-nya jauh lebih panjang dari batang abu-abunya "
             "menanggung kekurangan dana yang tidak sebanding dengan jumlah pinjamannya.")
    with b:
        r = p.reset_index()
        r["label"] = r["seg"].map(SEG_SHORT)
        r = r.sort_values("n", ascending=False)
        fig = px.scatter(r, x="median_pinjaman", y="terdanai", size="n", color="seg", text="label",
                         color_discrete_map=SEG_COLOR, size_max=46, log_x=True,
                         category_orders={"seg": list(r["seg"])}, custom_data=["n", "hari", "porsi_gap"])
        pos = {SEGS[0]["name"]: "middle left", SEGS[1]["name"]: "bottom center", SEGS[2]["name"]: "bottom center",
               SEGS[3]["name"]: "top center", SEGS[4]["name"]: "top center"}
        for tr in fig.data:
            tr.textposition = pos.get(tr.name, "top center")
        fig.update_traces(textfont=dict(size=12, color=INK),
                          marker=dict(line=dict(color="white", width=2), opacity=.9),
                          hovertemplate="<b>%{text}</b><br>Median pinjaman: $%{x:,.0f}<br>Terdanai penuh: %{y:.1%}"
                                        "<br>Jumlah: %{customdata[0]:,}<br>Median hari: %{customdata[1]:.1f}"
                                        "<br>Porsi gap: %{customdata[2]:.1%}<extra></extra>")
        fig.update_yaxes(tickformat=".0%", title="% terdanai penuh", range=[-0.1, 1.18])
        xs = r["median_pinjaman"]
        fig.update_xaxes(title="Median nominal pinjaman (US$, skala log)", showgrid=True, gridcolor=GRID,
                         range=[np.log10(xs.min() / 2.2), np.log10(xs.max() * 1.6)],
                         tickvals=[100, 200, 300, 500, 1000, 2000, 3000], tickprefix="$")
        show(style(fig, 400, "Matriks prioritas: makin besar pinjaman, makin sulit terdanai", legend=False))
        note("Ukuran gelembung = jumlah pinjaman. Segmen di <b>kanan bawah</b> (nominal besar, jarang terdanai penuh) "
             "adalah prioritas intervensi.")


# ============================================================ HALAMAN 2: PROFIL
def page_profil():
    d = filtered()
    header("Profil Segmen", "Apa yang membedakan setiap segmen?",
           "Bagian atas membandingkan semua segmen terhadap rata-rata platform. Bagian bawah membedah satu segmen: "
           "sektor dan negara mana yang terlalu banyak atau terlalu sedikit terwakili.")
    filter_badge(d)
    empty_guard(d)
    p = seg_profile(d)

    overall = {
        "median_pinjaman": d["loan_amount"].median(), "tenor": d["term_in_months"].median(),
        "ukuran_grup": d["group_size"].mean(), "perempuan": d["n_female"].sum() / d["group_size"].sum(),
        "terdanai": d["fully_funded"].mean(), "hari": d["days_to_fund"].median(),
        "lender": d["lender_count"].median(), "per_lender": d["amount_per_lender"].median(),
    }
    rows = [("median_pinjaman", "Median pinjaman", lambda v: f"${nf(v)}"),
            ("tenor", "Median tenor (bulan)", lambda v: nf(v)),
            ("ukuran_grup", "Rata-rata ukuran kelompok", lambda v: nf(v, 1)),
            ("perempuan", "% peminjam perempuan", lambda v: pct(v, 0)),
            ("terdanai", "% terdanai penuh", lambda v: pct(v)),
            ("hari", "Median hari terdanai", lambda v: nf(v, 1)),
            ("lender", "Median jumlah lender", lambda v: nf(v)),
            ("per_lender", "Median dana per lender", lambda v: f"${nf(v)}")]
    z, txt = [], []
    for key, _, f in rows:
        vals = p[key].values.astype(float)
        base = overall[key]
        ratio = np.log2(np.clip(vals, 1e-6, None) / max(base, 1e-6))
        z.append(np.clip(ratio, -2, 2))
        txt.append([f(v) for v in vals])
    xlab = [SEG_SHORT[s] for s in p.index]
    fig = go.Figure(go.Heatmap(
        z=z, x=xlab, y=[r[1] for r in rows], text=txt, texttemplate="%{text}", textfont=dict(size=12.5),
        colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]], zmin=-2, zmax=2, xgap=3, ygap=3,
        colorbar=dict(title=dict(text="vs rata-rata", side="right"), tickvals=[-2, -1, 0, 1, 2],
                      ticktext=["¼×", "½×", "sama", "2×", "4×"], thickness=10, len=.8),
        hovertemplate="%{y}<br>%{x}: <b>%{text}</b><extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top")
    fig = style(fig, 460, "Sidik jari segmen: nilai aktual, diwarnai relatif terhadap rata-rata platform", legend=False)
    fig.update_layout(margin=dict(t=90))
    show(fig)
    note("<b>Merah</b> = lebih tinggi dari rata-rata platform, <b>biru</b> = lebih rendah, abu-abu = setara. "
         "Contoh: segmen Lender Tunggal sangat menonjol pada <i>dana per lender</i>; segmen Kurang Terdanai menonjol pada nominal dan tenor.")

    st.divider()
    sel = st.selectbox("Bedah satu segmen", list(p.index), format_func=lambda s: s)
    sid = NAME2ID[sel]
    s = d[d["seg"] == sel]
    st.markdown(f"<span class='dot' style='background:{SEG_COLOR[sel]}'></span> **{SEGS[sid]['tagline']}**",
                unsafe_allow_html=True)
    st.caption(SEGS[sid]["description"])

    c = st.columns(5)
    c[0].metric("Jumlah pinjaman", nf(len(s)), f"{pct(len(s) / len(d))} dari data", delta_color="off", delta_arrow="off", border=True)
    c[1].metric("Median pinjaman", f"${nf(s['loan_amount'].median())}",
                f"{nf(s['loan_amount'].median() - overall['median_pinjaman'], 0)} vs rata-rata", delta_color="off", delta_arrow="off", border=True)
    c[2].metric("Terdanai penuh", pct(s["fully_funded"].mean()),
                f"{nf((s['fully_funded'].mean() - overall['terdanai']) * 100, 1)} poin", border=True)
    c[3].metric("Median hari terdanai", nf(s["days_to_fund"].median(), 1),
                f"{nf(s['days_to_fund'].median() - overall['hari'], 1)} hari" if s["days_to_fund"].notna().any() else None,
                delta_color="inverse", border=True)
    c[4].metric("% peminjam perempuan", pct(s["n_female"].sum() / s["group_size"].sum(), 0), border=True)

    a, b = st.columns(2)
    with a:
        bins = np.logspace(np.log10(25), np.log10(10000), 22)
        h_all, _ = np.histogram(d["loan_amount"].clip(25, 10000), bins=bins)
        h_s, _ = np.histogram(s["loan_amount"].clip(25, 10000), bins=bins)
        mids = np.sqrt(bins[:-1] * bins[1:])
        fig = go.Figure()
        fig.add_bar(x=mids, y=h_all / h_all.sum(), name="Seluruh data", marker_color="#d5d9df",
                    width=np.diff(bins) * .92, hovertemplate="~$%{x:,.0f}: %{y:.1%}<extra>Seluruh data</extra>")
        fig.add_scatter(x=mids, y=h_s / max(h_s.sum(), 1), name=SEG_SHORT[sel],
                        line=dict(color=SEG_COLOR[sel], width=2.5), marker=dict(size=6), mode="lines+markers",
                        hovertemplate="~$%{x:,.0f}: %{y:.1%}<extra>" + SEG_SHORT[sel] + "</extra>")
        fig.update_xaxes(type="log", title="Nominal pinjaman (US$, log)", tickvals=[25, 50, 100, 250, 500, 1000, 2500, 5000, 10000],
                         tickprefix="$")
        fig.update_yaxes(tickformat=".0%", title="% pinjaman")
        show(style(fig, 360, "Distribusi nominal pinjaman", legend_top=True))
    with b:
        share_s = s["sector"].value_counts(normalize=True)
        share_a = d["sector"].value_counts(normalize=True)
        lift = pd.DataFrame({"seg": share_s, "all": share_a}).fillna(0)
        lift = lift[lift["all"] > 0.005]
        lift["idx"] = lift["seg"] / lift["all"] * 100
        lift = lift.sort_values("idx")
        fig = go.Figure(go.Bar(
            x=lift["idx"] - 100, y=lift.index.astype(str), base=100, orientation="h",
            marker_color=[SEG_COLOR[sel] if v >= 100 else "#c4c9d0" for v in lift["idx"]],
            customdata=np.c_[lift["seg"], lift["all"], lift["idx"]],
            hovertemplate="<b>%{y}</b><br>Indeks: %{customdata[2]:.0f}<br>Porsi di segmen: %{customdata[0]:.1%}"
                          "<br>Porsi di seluruh data: %{customdata[1]:.1%}<extra></extra>"))
        fig.add_vline(x=100, line_color="#8a9099", line_width=1)
        fig.update_xaxes(title="Indeks keterwakilan (100 = sama dengan rata-rata)", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        show(style(fig, 360, "Sektor yang terlalu banyak / sedikit terwakili", legend=False))
    note("<b>Indeks keterwakilan</b> = porsi sektor di segmen ÷ porsi sektor di seluruh data × 100. Nilai 200 berarti sektor tersebut "
         "dua kali lebih sering muncul di segmen ini dibanding rata-rata. Metrik ini lebih informatif daripada sekadar 'sektor terbanyak', "
         "karena pertanian dan pangan memang dominan di hampir semua segmen.")

    a, b = st.columns(2)
    with a:
        top = s["country"].value_counts().head(10)
        fig = go.Figure(go.Bar(x=top.values, y=top.index.astype(str), orientation="h", marker_color=SEG_COLOR[sel],
                               text=[pct(v / len(s), 0) for v in top.values], textposition="outside",
                               hovertemplate="%{y}: %{x:,} pinjaman<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=True, gridcolor=GRID, title="Jumlah pinjaman", range=[0, top.max() * 1.15])
        show(style(fig, 380, "10 negara terbanyak", legend=False))
    with b:
        rep = pd.DataFrame({"Segmen ini": s["repayment_interval"].value_counts(normalize=True),
                            "Seluruh data": d["repayment_interval"].value_counts(normalize=True)}).fillna(0)
        rep = rep[rep.max(axis=1) > 0.002].reset_index(names="pola").melt(id_vars="pola", var_name="grup", value_name="porsi")
        rep["pola"] = rep["pola"].astype(str).map({"monthly": "Bulanan", "irregular": "Tidak tetap", "bullet": "Sekaligus (bullet)",
                                                   "weekly": "Mingguan"})
        fig = px.bar(rep, x="pola", y="porsi", color="grup", barmode="group",
                     color_discrete_map={"Segmen ini": SEG_COLOR[sel], "Seluruh data": "#c4c9d0"})
        fig.update_traces(hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>")
        fig.update_yaxes(tickformat=".0%", title=None)
        fig.update_xaxes(title=None)
        show(style(fig, 380, "Pola cicilan dibanding seluruh data", legend_top=True))

    st.markdown("##### Aktivitas usaha terbanyak di segmen ini")
    act = (s.groupby("activity", observed=True)
           .agg(Pinjaman=("id", "size"), Median_pinjaman=("loan_amount", "median"),
                Terdanai_penuh=("fully_funded", "mean"), Median_hari=("days_to_fund", "median"))
           .sort_values("Pinjaman", ascending=False).head(10).reset_index())
    st.dataframe(act, hide_index=True, width="stretch", column_config={
        "activity": "Aktivitas", "Pinjaman": st.column_config.NumberColumn(format="localized"),
        "Median_pinjaman": st.column_config.NumberColumn("Median pinjaman (US$)", format="localized"),
        "Terdanai_penuh": st.column_config.ProgressColumn("Terdanai penuh", min_value=0, max_value=1, format="percent"),
        "Median_hari": st.column_config.NumberColumn("Median hari terdanai", format="%.1f")})


# ============================================================ HALAMAN 3: GENDER
def page_gender():
    d = filtered()
    header("SDG 5 · Kesetaraan Gender", "Apakah perempuan mendapat akses modal yang setara?",
           "SDG 5.a menuntut akses yang setara bagi perempuan terhadap sumber daya ekonomi dan layanan keuangan. "
           "Halaman ini menguji apakah gender peminjam berkaitan dengan peluang dan kecepatan terdanai.")
    filter_badge(d)
    empty_guard(d)
    t = d[d["gender_group"].isin(["Perempuan", "Laki-laki"])]
    f, m = t[t["gender_group"] == "Perempuan"], t[t["gender_group"] == "Laki-laki"]

    c = st.columns(4)
    c[0].metric("Pinjaman dengan peminjam perempuan saja", pct((d["gender_group"] == "Perempuan").mean()), border=True)
    c[1].metric("Individu peminjam perempuan", pct(d["n_female"].sum() / d["group_size"].sum()), border=True)
    if len(f) and len(m):
        c[2].metric("Terdanai penuh: perempuan", pct(f["fully_funded"].mean()),
                    f"{nf((f['fully_funded'].mean() - m['fully_funded'].mean()) * 100, 1)} poin vs laki-laki ({pct(m['fully_funded'].mean())})",
                    border=True)
        c[3].metric("Median hari terdanai: perempuan", f"{nf(f['days_to_fund'].median(), 1)} hari",
                    f"{nf(f['days_to_fund'].median() - m['days_to_fund'].median(), 1)} hari vs laki-laki",
                    delta_color="inverse", border=True)

    note("⚠️ <b>Mengapa dibandingkan per kelompok nominal?</b> Rata-rata pinjaman perempuan lebih kecil, dan pinjaman kecil memang "
         "lebih mudah terdanai. Membandingkan rata-rata keseluruhan saja bisa menyesatkan (<i>confounding</i> / Simpson's paradox). "
         "Karena itu grafik di bawah membandingkan perempuan dan laki-laki <b>pada nominal pinjaman yang sama</b>.")
    st.write("")

    def by_size(val, agg):
        q = d.groupby(["size_bin", "gender_group"], observed=True).agg(v=(val, agg), n=("id", "size")).reset_index()
        return q[q["n"] >= 30]

    a, b = st.columns(2)
    with a:
        q = by_size("fully_funded", "mean")
        fig = px.line(q, x="size_bin", y="v", color="gender_group", markers=True, color_discrete_map=GENDER_COLORS,
                      custom_data=["n"], category_orders={"size_bin": SIZE_LABELS, "gender_group": list(GENDER_COLORS)})
        fig.update_traces(line_width=2.5, marker_size=8,
                          hovertemplate="%{x}<br>%{fullData.name}: <b>%{y:.1%}</b><br>n = %{customdata[0]:,}<extra></extra>")
        fig.update_yaxes(tickformat=".0%", title="% terdanai penuh")
        fig.update_xaxes(title="Nominal pinjaman")
        show(style(fig, 400, "% terdanai penuh menurut nominal & gender", legend_top=True))
    with b:
        q = by_size("days_to_fund", "median")
        fig = px.line(q, x="size_bin", y="v", color="gender_group", markers=True, color_discrete_map=GENDER_COLORS,
                      custom_data=["n"], category_orders={"size_bin": SIZE_LABELS, "gender_group": list(GENDER_COLORS)})
        fig.update_traces(line_width=2.5, marker_size=8,
                          hovertemplate="%{x}<br>%{fullData.name}: <b>%{y:.1f} hari</b><br>n = %{customdata[0]:,}<extra></extra>")
        fig.update_yaxes(title="Median hari terdanai", rangemode="tozero")
        fig.update_xaxes(title="Nominal pinjaman")
        show(style(fig, 400, "Kecepatan terdanai menurut nominal & gender", legend_top=True))

    g = stratified_gap(d)
    if g is not None:
        st.success(f"**Interpretasi.** Setelah nominal pinjaman disamakan, pinjaman perempuan rata-rata "
                   f"**{'+' if g >= 0 else ''}{nf(g * 100, 1)} poin persentase** {'lebih' if g >= 0 else 'kurang'} sering terdanai penuh "
                   f"dibanding pinjaman laki-laki. Selisihnya melebar pada nominal besar. Ini kabar baik untuk SDG 5, "
                   f"tetapi sekaligus menunjukkan bahwa **peminjam laki-laki dengan nominal besar** adalah kelompok yang paling tertinggal, "
                   f"sesuai dengan komposisi segmen *Kurang Terdanai*.")

    a, b = st.columns([1.15, 1])
    with a:
        s = t.groupby(["sector", "gender_group"], observed=True)["fully_funded"].agg(["mean", "size"]).reset_index()
        s = s[s["size"] >= 50].pivot(index="sector", columns="gender_group", values="mean").dropna()
        if {"Perempuan", "Laki-laki"} <= set(s.columns) and len(s):
            s["gap"] = s["Perempuan"] - s["Laki-laki"]
            s = s.sort_values("gap")
            fig = go.Figure()
            for i, (sec, r) in enumerate(s.iterrows()):
                fig.add_shape(type="line", x0=r["Laki-laki"], x1=r["Perempuan"], y0=i, y1=i,
                              line=dict(color="#c9ced6", width=2), layer="below")
            for gname in ["Laki-laki", "Perempuan"]:
                fig.add_scatter(x=s[gname], y=list(range(len(s))), mode="markers", name=gname,
                                marker=dict(size=11, color=GENDER_COLORS[gname], line=dict(color="white", width=1.5)),
                                customdata=np.c_[s.index.astype(str), s["gap"]],
                                hovertemplate="<b>%{customdata[0]}</b><br>" + gname +
                                              ": %{x:.1%}<br>Selisih P−L: %{customdata[1]:+.1%}<extra></extra>")
            fig.update_yaxes(tickvals=list(range(len(s))), ticktext=s.index.astype(str), showgrid=False)
            fig.update_xaxes(tickformat=".0%", title="% terdanai penuh", showgrid=True, gridcolor=GRID)
            show(style(fig, 470, "Kesenjangan per sektor (diurutkan dari selisih terbesar)", legend_top=True))
    with b:
        y = d.groupby(["year", "gender_group"], observed=True).agg(v=("fully_funded", "mean"), n=("id", "size")).reset_index()
        share = d.groupby("year").apply(lambda x: x["n_female"].sum() / x["group_size"].sum(), include_groups=False)
        fig = px.line(y[y["gender_group"] != "Campuran"], x="year", y="v", color="gender_group", markers=True,
                      color_discrete_map=GENDER_COLORS)
        fig.update_traces(line_width=2.5, marker_size=8, hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>")
        fig.update_xaxes(dtick=1, title=None)
        fig.update_yaxes(tickformat=".0%", title="% terdanai penuh")
        show(style(fig, 300, "Tren tahunan % terdanai penuh", legend_top=True))
        st.markdown("**Proporsi individu peminjam perempuan per tahun**")
        st.dataframe(pd.DataFrame({"Tahun": share.index.astype(str), "Perempuan": share.values}), hide_index=True,
                     width="stretch", column_config={"Perempuan": st.column_config.ProgressColumn(
                         min_value=0, max_value=1, format="percent")})


# ============================================================ HALAMAN 4: FUNDING GAP
def page_gap():
    d = filtered()
    header("SDG 8 · Akses Modal UMKM", "Di mana dana gagal terkumpul?",
           "Funding gap adalah modal yang sudah diminta pelaku usaha mikro tetapi tidak berhasil dihimpun platform. "
           "Halaman ini memetakan faktor pinjaman yang berkaitan dengan kegagalan pendanaan, sehingga platform tahu "
           "di mana harus turun tangan (SDG 8.3 & 8.10).")
    filter_badge(d)
    empty_guard(d)
    nf_ = d[d["fully_funded"] == 0]
    c = st.columns(4)
    c[0].metric("Total funding gap", usd(d["funding_gap"].sum()), border=True)
    c[1].metric("Pinjaman tidak terdanai penuh", nf(len(nf_)), f"{pct(len(nf_) / len(d))} dari pinjaman",
                delta_color="off", delta_arrow="off", border=True)
    c[2].metric("Dana terkumpul (yg gagal)", pct(nf_["funding_ratio"].mean() if len(nf_) else np.nan, 0),
                border=True, help="Pada pinjaman yang tidak terdanai penuh, berapa persen dana rata-rata berhasil terkumpul.")
    c[3].metric("Median nominal (yang gagal)", f"${nf(nf_['loan_amount'].median())}",
                f"vs ${nf(d['loan_amount'].median())} keseluruhan", delta_color="off", delta_arrow="off", border=True)

    a, b = st.columns([1.2, 1])
    with a:
        h = d.groupby(["term_bin", "size_bin"], observed=False).agg(r=("fully_funded", "mean"), n=("id", "size")).reset_index()
        h.loc[h["n"] < 50, "r"] = np.nan
        piv = h.pivot(index="term_bin", columns="size_bin", values="r").reindex(index=TERM_LABELS, columns=SIZE_LABELS)
        npv = h.pivot(index="term_bin", columns="size_bin", values="n").reindex(index=TERM_LABELS, columns=SIZE_LABELS)
        risk = 1 - piv
        fig = go.Figure(go.Heatmap(
            z=risk.values, x=SIZE_LABELS, y=TERM_LABELS, customdata=np.dstack([piv.values, npv.values]),
            text=[[("" if pd.isna(v) else pct(v, 0)) for v in row] for row in risk.values], texttemplate="%{text}",
            textfont=dict(size=12), colorscale=[[0, "#fff5eb"], [0.5, "#f47230"], [1, "#8c2d04"]], zmin=0, zmax=0.4,
            xgap=3, ygap=3, colorbar=dict(title=dict(text="% gagal", side="right"), tickformat=".0%", thickness=10),
            hovertemplate="Tenor %{y} · Nominal %{x}<br>Gagal terdanai penuh: <b>%{z:.1%}</b>"
                          "<br>n = %{customdata[1]:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Tenor", showgrid=False)
        fig.update_xaxes(title="Nominal pinjaman", side="bottom")
        show(style(fig, 400, "Peta risiko: % pinjaman yang GAGAL terdanai penuh", legend=False))
        note("Setiap sel = kombinasi tenor × nominal. Warna makin gelap berarti makin sering gagal. Sel kosong berisi &lt; 50 pinjaman. "
             "Pola diagonal menunjukkan bahwa <b>nominal besar dan tenor panjang bersama-sama</b> melipatgandakan risiko. "
             "Ini dasar untuk aturan plafon dan tenor saat pengajuan.")
    with b:
        rep = d.groupby("repayment_interval", observed=True).agg(r=("fully_funded", "mean"), n=("id", "size")).reset_index()
        rep = rep[rep["n"] >= 100]
        rep["label"] = rep["repayment_interval"].astype(str).map({"monthly": "Bulanan", "irregular": "Tidak tetap",
                                                                  "bullet": "Sekaligus (bullet)", "weekly": "Mingguan"})
        rep = rep.sort_values("r")
        fig = go.Figure(go.Bar(x=rep["r"], y=rep["label"], orientation="h", marker_color="#257de0",
                               text=[pct(v) for v in rep["r"]], textposition="outside", customdata=rep["n"],
                               hovertemplate="%{y}: %{x:.1%}<br>n = %{customdata:,}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", range=[0, 1.2], title="% terdanai penuh", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        show(style(fig, 230, "Pola cicilan", legend=False))
        g = d.groupby("seg", observed=True)["funding_gap"].sum()
        g = g[g > 0].sort_values()
        fig = go.Figure(go.Bar(x=g.values, y=[SEG_SHORT[s] for s in g.index], orientation="h",
                               marker_color=[SEG_COLOR[s] for s in g.index],
                               text=[usd(v) for v in g.values], textposition="outside",
                               hovertemplate="%{y}: US$%{x:,.0f}<extra></extra>"))
        fig.update_xaxes(title="Funding gap (US$)", showgrid=True, gridcolor=GRID, range=[0, g.max() * 1.25 if len(g) else 1])
        fig.update_yaxes(showgrid=False)
        show(style(fig, 240, "Funding gap per segmen", legend=False))

    a, b = st.columns(2)
    for col, dim, ttl in [(a, "sector", "Funding gap per sektor"), (b, "country", "15 negara dengan funding gap terbesar")]:
        with col:
            q = d.groupby(dim, observed=True).agg(gap=("funding_gap", "sum"), r=("fully_funded", "mean"),
                                                  n=("id", "size")).reset_index()
            q = q[q["gap"] > 0].sort_values("gap", ascending=False).head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=q["gap"], y=q[dim].astype(str), orientation="h", marker_color="#f47230",
                                   customdata=np.c_[q["r"], q["n"]], text=[usd(v) for v in q["gap"]], textposition="outside",
                                   hovertemplate="<b>%{y}</b><br>Gap: US$%{x:,.0f}<br>Terdanai penuh: %{customdata[0]:.1%}"
                                                 "<br>n = %{customdata[1]:,}<extra></extra>"))
            fig.update_xaxes(title="Funding gap (US$)", showgrid=True, gridcolor=GRID, range=[0, q["gap"].max() * 1.22 if len(q) else 1])
            fig.update_yaxes(showgrid=False)
            show(style(fig, 460, ttl, legend=False))

    st.markdown("##### Daftar prioritas intervensi: kombinasi negara × sektor dengan kekurangan dana terbesar")
    q = (d.groupby(["country", "sector"], observed=True)
         .agg(Pinjaman=("id", "size"), Gap=("funding_gap", "sum"), Terdanai=("fully_funded", "mean"),
              Median=("loan_amount", "median"), Tenor=("term_in_months", "median"))
         .reset_index())
    q = q[(q["Pinjaman"] >= 100) & (q["Gap"] > 0)].sort_values("Gap", ascending=False).head(15)
    q["Porsi gap"] = q["Gap"] / d["funding_gap"].sum()
    st.dataframe(q, hide_index=True, width="stretch", column_config={
        "country": "Negara", "sector": "Sektor", "Pinjaman": st.column_config.NumberColumn(format="localized"),
        "Gap": st.column_config.NumberColumn("Funding gap (US$)", format="localized"),
        "Porsi gap": st.column_config.ProgressColumn("Porsi dari total gap", min_value=0,
                                                     max_value=float(max(q["Porsi gap"].max(), 0.01)) if len(q) else 1, format="percent"),
        "Terdanai": st.column_config.NumberColumn("% terdanai penuh", format="percent"),
        "Median": st.column_config.NumberColumn("Median pinjaman (US$)", format="localized"),
        "Tenor": st.column_config.NumberColumn("Median tenor (bln)", format="%.0f")})
    st.caption("Hanya kombinasi dengan minimal 100 pinjaman. Daftar ini bisa langsung dipakai tim kemitraan untuk menentukan "
               "field partner atau sponsor dana pendamping (SDG 17).")


# ============================================================ HALAMAN 5: GEOGRAFI
def page_geo():
    d = filtered()
    header("Peta Geografis", "Bagaimana pola pendanaan tersebar di dunia?",
           "Pilih metrik untuk melihat sebarannya per negara. Metrik berbentuk persentase hanya ditampilkan untuk negara "
           "dengan minimal 100 pinjaman agar tidak menyesatkan.")
    filter_badge(d)
    empty_guard(d)
    g = d.groupby(["iso3", "country"], observed=True).agg(
        n=("id", "size"), dana=("funded_amount", "sum"), r=("fully_funded", "mean"), gap=("funding_gap", "sum"),
        fem=("n_female", "sum"), people=("group_size", "sum"), hari=("days_to_fund", "median")).reset_index()
    g["fem"] = g["fem"] / g["people"]
    dom = d.groupby(["iso3", "seg"], observed=True).size().reset_index(name="k")
    dom = dom.sort_values("k").drop_duplicates("iso3", keep="last")
    g = g.merge(dom[["iso3", "seg"]], on="iso3", how="left")

    metrics = {"Jumlah pinjaman": ("n", ",.0f", False), "Dana tersalurkan (US$)": ("dana", ",.0f", False),
               "% terdanai penuh": ("r", ".1%", True), "% peminjam perempuan": ("fem", ".1%", True),
               "Funding gap (US$)": ("gap", ",.0f", False), "Median hari terdanai": ("hari", ".1f", True),
               "Segmen dominan": ("seg", None, False)}
    pick = st.radio("Metrik peta", list(metrics), horizontal=True)
    col, fmt, is_rate = metrics[pick]
    gg = g[g["n"] >= 100] if is_rate else g
    if col == "seg":
        fig = px.choropleth(gg, locations="iso3", color="seg", hover_name="country", color_discrete_map=SEG_COLOR,
                            category_orders={"seg": SEG_ORDER}, custom_data=["n"])
        fig.for_each_trace(lambda t: t.update(hovertemplate="<b>%{hovertext}</b><br>" + t.name + "<br>n = %{customdata[0]:,}<extra></extra>"))
    else:
        scale = "Oranges" if col == "gap" else "Blues"
        fig = px.choropleth(gg, locations="iso3", color=col, hover_name="country", color_continuous_scale=scale,
                            custom_data=["n"])
        fig.update_traces(hovertemplate="<b>%{hovertext}</b><br>" + pick + ": %{z:" + fmt + "}<br>n = %{customdata[0]:,}<extra></extra>")
        fig.update_coloraxes(colorbar=dict(title=None, thickness=10, tickformat=".0%" if "%" in fmt else None))
    fig.update_geos(showframe=False, showcoastlines=False, showland=True, landcolor="#f1f2f4", showcountries=True,
                    countrycolor="#ffffff", projection_type="natural earth", bgcolor="rgba(0,0,0,0)")
    show(style(fig, 520, f"{pick} per negara", legend=(col == "seg"), legend_top=True))

    st.markdown("##### Bedah negara")
    a, b = st.columns([1, 2])
    with a:
        opts = g.sort_values("n", ascending=False)["country"].astype(str).tolist()
        default = opts.index("Indonesia") if "Indonesia" in opts else 0
        ctry = st.selectbox("Pilih negara", opts, index=default)
        r = g[g["country"] == ctry].iloc[0]
        st.metric("Pinjaman", nf(r["n"]), border=True)
        st.metric("% terdanai penuh", pct(r["r"]), f"{nf((r['r'] - d['fully_funded'].mean()) * 100, 1)} poin vs rata-rata", border=True)
        st.metric("% peminjam perempuan", pct(r["fem"], 0), border=True)
        st.metric("Funding gap", usd(r["gap"]), border=True)
    with b:
        cd = d[d["country"] == ctry]
        comp = pd.DataFrame({"Negara ini": cd["seg"].value_counts(normalize=True),
                             "Seluruh data": d["seg"].value_counts(normalize=True)}).reindex(SEG_ORDER).fillna(0)
        fig = go.Figure()
        for sname in SEG_ORDER:
            fig.add_bar(y=["Negara ini", "Seluruh data"], x=comp.loc[sname].values, name=SEG_SHORT[sname],
                        orientation="h", marker=dict(color=SEG_COLOR[sname], line=dict(color="white", width=2)),
                        hovertemplate="%{y}<br>" + SEG_SHORT[sname] + ": %{x:.1%}<extra></extra>")
        fig.update_layout(barmode="stack", barcornerradius=0)
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(style(fig, 260, f"Komposisi segmen: {ctry} vs seluruh data", legend_top=True))
        sec = cd.groupby("sector", observed=True).agg(n=("id", "size"), r=("fully_funded", "mean")).reset_index()
        sec = sec.sort_values("n", ascending=False).head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=sec["n"], y=sec["sector"].astype(str), orientation="h", marker_color="#257de0",
                               customdata=sec["r"], text=[f"{pct(v, 0)} terdanai" for v in sec["r"]], textposition="outside",
                               hovertemplate="%{y}: %{x:,} pinjaman<br>Terdanai penuh: %{customdata:.1%}<extra></extra>"))
        fig.update_xaxes(showgrid=True, gridcolor=GRID, range=[0, sec["n"].max() * 1.3], title="Jumlah pinjaman")
        fig.update_yaxes(showgrid=False)
        show(style(fig, 300, f"Sektor utama di {ctry}", legend=False))


# ============================================================ HALAMAN 6: MODEL
def page_model():
    header("Kualitas Model", "Seberapa dapat dipercaya segmentasi ini?",
           "Ringkasan metodologi, alasan pemilihan jumlah klaster, dan batasan model. Halaman ini selalu memakai seluruh data.")
    m = PARAMS["metrics"]
    sil = m["silhouette (sampel 30k)"]
    band = ("struktur kuat" if sil > .7 else "struktur wajar" if sil > .5 else
            "lemah tapi ada" if sil > .25 else "tanpa struktur")
    c = st.columns(5)
    c[0].metric("Data dimodelkan", nf(m["n_data"]), border=True)
    c[1].metric("Jumlah klaster (k)", m["k"], border=True)
    c[2].metric("Silhouette ↑", nf(sil, 3), band, delta_color="off", delta_arrow="off", border=True,
                help="−1 s.d. 1; makin tinggi makin baik. Dihitung pada sampel acak 30 ribu titik (O(n²)).")
    c[3].metric("Davies-Bouldin ↓", nf(m["davies_bouldin"], 3), border=True, help="Makin rendah makin baik.")
    c[4].metric("Calinski-Harabasz ↑", nf(m["calinski_harabasz"]), border=True, help="Makin tinggi makin baik.")

    st.markdown("##### Alur metode")
    steps = [("1", "PySpark ETL", "Baca 671 rb baris, cleaning, parsing gender"),
             ("2", "Feature engineering", "6 fitur perilaku pinjaman"),
             ("3", "Transformasi", "Winsorizing 1–99%, log1p, StandardScaler"),
             ("4", "Pemilihan k", "Elbow, Silhouette, DBI pada k = 2–10"),
             ("5", "K-Means", f"k = {m['k']}, k-means++, n_init = 10"),
             ("6", "Profiling", "PCA, penamaan segmen, rekomendasi")]
    cols = st.columns(len(steps))
    for col, (n, t, dsc) in zip(cols, steps):
        col.markdown(f"""<div class="insight"><div class="eyebrow">Langkah {n}</div><b>{t}</b>
                     <div class="t">{dsc}</div></div>""", unsafe_allow_html=True)

    ke = PARAMS.get("k_eval")
    if ke:
        st.markdown("##### Mengapa k = 5?")
        a, b, c3 = st.columns(3)
        chosen, elbow = ke.get("chosen_k", m["k"]), ke.get("elbow_k")
        for col, key, ttl, better in [(a, "inertia", "Elbow (inertia)", None),
                                      (b, "silhouette", "Silhouette ↑", "max"),
                                      (c3, "davies_bouldin", "Davies-Bouldin ↓", "min")]:
            with col:
                ys = ke[key]
                fig = go.Figure(go.Scatter(x=ke["k"], y=ys, mode="lines+markers", line=dict(color="#8a9099", width=2),
                                           marker=dict(size=8, color=["#257de0" if k == chosen else "#8a9099" for k in ke["k"]]),
                                           hovertemplate="k = %{x}: %{y:,.4~f}<extra></extra>"))
                fig.add_vline(x=chosen, line_color="#257de0", line_width=1.5)
                fig.add_annotation(x=chosen, y=max(ys), text=f"dipilih k={chosen}", showarrow=False, yshift=12,
                                   font=dict(color="#257de0", size=11), xanchor="left", xshift=4)
                if key == "inertia" and elbow:
                    fig.add_vline(x=elbow, line_color="#c4c9d0", line_width=1)
                    fig.add_annotation(x=elbow, y=min(ys), text=f"elbow k={elbow}", showarrow=False, yshift=-4,
                                       font=dict(color=MUTED, size=11), xanchor="left", xshift=4)
                fig.update_xaxes(dtick=1, title="k")
                show(style(fig, 280, ttl, legend=False))
        note(f"Elbow menunjuk k = {elbow}, tetapi Silhouette (tertinggi, {nf(max(ke['silhouette']), 3)}) dan Davies-Bouldin "
             f"(terendah, {nf(min(ke['davies_bouldin']), 3)}) sama-sama menunjuk k = {chosen}. Dari k = 5 ke k = 6, Silhouette turun tajam, "
             "yang berarti klaster ke-6 memecah kelompok yang sudah kohesif. Karena itu k = 5 dipilih: didukung 2 dari 3 metrik "
             "dan menghasilkan jumlah segmen yang masih mudah ditindaklanjuti.")

    a, b = st.columns([1, 1.15])
    with a:
        feats = ["Nominal", "Tenor", "Ukuran grup", "% perempuan", "% terkumpul", "Dana/lender"]
        C = np.array(PARAMS["centers"])
        names = [SEG_SHORT[SEGS[k]["name"]] for k in range(len(C))]
        fig = go.Figure(go.Heatmap(z=C, x=feats, y=names, text=np.round(C, 2), texttemplate="%{text}",
                                   colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]], zmid=0, zmin=-3, zmax=3,
                                   xgap=3, ygap=3, colorbar=dict(thickness=10, title=dict(text="z", side="right")),
                                   hovertemplate="%{y} · %{x}: z = %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(side="top")
        fig = style(fig, 360, "Centroid klaster (z-score)", legend=False)
        fig.update_layout(margin=dict(t=90))
        show(fig)
        note("Angka = jarak centroid dari rata-rata dalam satuan standar deviasi. |z| &gt; 1 adalah ciri pembeda utama sebuah segmen. "
             "Contoh: Kurang Terdanai sangat rendah pada <i>% terkumpul</i> (z ≈ −4), Lender Tunggal sangat tinggi pada <i>dana/lender</i>.")
    with b:
        hl = st.selectbox("Sorot segmen pada PCA", ["(semua)"] + SEG_ORDER, format_func=lambda s: SEG_SHORT.get(s, s))
        smp = df_all.sample(min(15000, len(df_all)), random_state=7)
        fig = go.Figure()
        for sname in SEG_ORDER:
            q = smp[smp["seg"] == sname]
            on = hl in ("(semua)", sname)
            fig.add_scattergl(x=q["pca1"], y=q["pca2"], mode="markers", name=SEG_SHORT[sname],
                              marker=dict(size=4, color=SEG_COLOR[sname] if on else "#d9dde2", opacity=.65 if on else .35),
                              hovertemplate=SEG_SHORT[sname] + "<extra></extra>")
        fig.update_xaxes(title="PC1", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title="PC2")
        show(style(fig, 420, "Proyeksi PCA 2D (sampel 15.000 pinjaman)", legend_top=True))

    with st.expander("⚖️ Batasan model & catatan metodologis", expanded=True):
        st.markdown(f"""
- **Silhouette {nf(sil, 3)} ({band}).** Untuk data perilaku nyata, batas antar segmen bersifat gradual, jadi nilai ini wajar. Segmentasi tetap berguna karena profil tiap segmen berbeda tajam dan dapat ditindaklanjuti.
- **`funding_ratio` adalah fitur sekaligus hasil.** Fitur ini membuat segmen *Kurang Terdanai* terpisah jelas. Konsekuensinya, untuk pinjaman **baru** yang belum digalang, segmen hanya bisa ditebak dengan asumsi progres pendanaan (lihat Simulator).
- **`days_to_fund` tidak dipakai sebagai fitur** karena kosong pada pinjaman yang gagal terdanai. Fitur ini hanya dipakai untuk profiling.
- **K-Means mengasumsikan klaster berbentuk bulat** dan berukuran relatif seimbang. Alternatif seperti Gaussian Mixture atau K-Prototypes (dengan variabel kategorikal sektor/negara) bisa diuji sebagai pengembangan.
- **Data 2014–2017.** Pola lender bisa berubah, jadi model sebaiknya dilatih ulang secara berkala dengan data terbaru (*data snapshot* Kiva).
""")


# ============================================================ HALAMAN 7: SIMULATOR
def predict(vals):
    feats = PARAMS["features"]
    x = np.array([vals[f] for f in feats], dtype=float)
    for i, f in enumerate(feats):
        if f in PARAMS["skewed_log1p"]:
            lo, hi = PARAMS["clip_bounds"][f]
            x[i] = np.log1p(np.clip(x[i], lo, hi))
    z = (x - np.array(PARAMS["scaler_mean"])) / np.array(PARAMS["scaler_scale"])
    dist = np.sqrt(((np.array(PARAMS["centers"]) - z) ** 2).sum(axis=1))
    return int(dist.argmin()), dist, z


def page_sim():
    header("Simulator Segmen", "Pinjaman baru ini masuk segmen mana, dan seberapa besar peluangnya terdanai?",
           "Masukkan karakteristik pinjaman. Model K-Means menentukan segmen terdekat, lalu peluang terdanai "
           "diperkirakan dari pinjaman historis yang mirip. Simulator ini cocok dipakai tim platform saat meninjau pengajuan.")
    a, b = st.columns([1, 1.6], gap="large")
    with a:
        with st.container(border=True):
            st.markdown("**Karakteristik pinjaman**")
            loan = st.number_input("Nominal pinjaman (US$)", 25, 50000, 600, step=25)
            term = st.slider("Tenor (bulan)", 1, 60, 14)
            grp = st.number_input("Jumlah peminjam (1 = individu)", 1, 50, 1)
            nfem = st.number_input("Jumlah peminjam perempuan", 0, int(grp), min(1, int(grp)))
            apl = st.number_input("Perkiraan kontribusi per lender (US$)", 5, 5000, 30, step=5,
                                  help="Median platform ±$30. Nilai ≥ $100 menandakan pinjaman didanai segelintir lender besar.")
            prog = st.slider("Progres dana terkumpul (%)", 0, 100, 100,
                             help="Untuk pinjaman yang sedang digalang, isi progres saat ini. Biarkan 100% untuk skenario "
                                  "'jika berhasil terdanai penuh'.")
            sector = st.selectbox("Sektor (untuk pembanding historis)", ["(semua)"] + sorted(df_all["sector"].astype(str).unique()))
            rep = st.selectbox("Pola cicilan (untuk pembanding historis)", ["(semua)", "monthly", "irregular", "bullet"],
                               format_func=lambda x: {"(semua)": "(semua)", "monthly": "Bulanan", "irregular": "Tidak tetap",
                                                      "bullet": "Sekaligus (bullet)"}[x])
    vals = {"loan_amount": loan, "term_in_months": term, "group_size": grp, "female_ratio": nfem / grp,
            "funding_ratio": prog / 100, "amount_per_lender": apl}
    cid, dist, z = predict(vals)
    name = SEGS[cid]["name"]
    with b:
        st.markdown(f"""<div class="seg-card" style="--c:{SEG_COLOR[name]}; padding: 18px 20px;">
          <div class="eyebrow">Prediksi segmen</div>
          <div class="nm" style="font-size:1.35rem">{name}</div>
          <div class="tg" style="min-height:auto">{SEGS[cid]['tagline']}</div>
          <span class="pill {SEGS[cid]['priority']}">Prioritas {SEGS[cid]['priority']}</span>
        </div>""", unsafe_allow_html=True)
        st.write("")

        # pembanding historis: nominal, tenor & gender serupa (dilonggarkan bila data sedikit)
        gender = "Perempuan" if nfem == grp else "Laki-laki" if nfem == 0 else "Campuran"
        h = df_all[(df_all["loan_amount"].between(loan * .75, loan * 1.25)) & (df_all["term_in_months"].between(term - 3, term + 3))]
        layers = [("gender", h["gender_group"] == gender), ("sector", h["sector"] == sector if sector != "(semua)" else None),
                  ("rep", h["repayment_interval"] == rep if rep != "(semua)" else None)]
        crit = ["nominal ±25%", "tenor ±3 bln"]
        for lbl, msk in layers:
            if msk is None:
                continue
            cand = h[msk]
            if len(cand) >= 50:
                h = cand
                crit.append({"gender": f"gender {gender.lower()}", "sector": f"sektor {sector}", "rep": "pola cicilan sama"}[lbl])
        c = st.columns(3)
        if len(h) >= 30:
            c[0].metric("Peluang terdanai penuh*", pct(h["fully_funded"].mean()),
                        f"{nf((h['fully_funded'].mean() - df_all['fully_funded'].mean()) * 100, 1)} poin vs platform", border=True)
            c[1].metric("Waktu terdanai*", f"{nf(h['days_to_fund'].median(), 0)} hari",
                        f"rentang umum {nf(h['days_to_fund'].quantile(.25), 0)}–{nf(h['days_to_fund'].quantile(.75), 0)} hari",
                        delta_color="off", delta_arrow="off", border=True, help="Rentang umum = kuartil 1 sampai kuartil 3.")
            c[2].metric("Data pembanding", nf(len(h)), border=True)
            st.caption("*Estimasi empiris dari pinjaman historis dengan " + ", ".join(crit) +
                       ". Ini frekuensi historis, bukan model probabilistik.")
        else:
            st.info("Pinjaman historis yang mirip terlalu sedikit untuk estimasi peluang.")

        x, y = st.columns([1, 1])
        with x:
            order = np.argsort(dist)
            labels = [SEG_SHORT[SEGS[int(i)]["name"]] for i in order]
            fig = go.Figure(go.Bar(x=dist[order], y=labels, orientation="h",
                                   marker_color=[SEGS[int(i)]["color"] if int(i) == cid else "#d5d9df" for i in order],
                                   text=[nf(v, 2) for v in dist[order]], textposition="outside",
                                   hovertemplate="%{y}: jarak %{x:.2f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(title="Jarak ke centroid", showgrid=True, gridcolor=GRID,
                             range=[0, dist.max() * 1.25])
            show(style(fig, 300, "Kedekatan dengan setiap segmen", legend=False))
            if np.sort(dist)[1] - np.sort(dist)[0] < 0.3:
                st.warning("Pinjaman ini berada di **perbatasan** dua segmen. Interpretasikan prediksi dengan hati-hati.")
        with y:
            seg = df_all[df_all["cluster"] == cid]
            comp = pd.DataFrame({
                "Fitur": ["Nominal (US$)", "Tenor (bln)", "Jumlah peminjam", "% perempuan", "% terkumpul", "Dana/lender (US$)"],
                "Input": [nf(loan), nf(term), nf(grp), pct(nfem / grp, 0), f"{prog}%", nf(apl)],
                "Median segmen": [nf(seg["loan_amount"].median()), nf(seg["term_in_months"].median()),
                                  nf(seg["group_size"].median()), pct(seg["female_ratio"].mean(), 0),
                                  pct(seg["funding_ratio"].median(), 0), nf(seg["amount_per_lender"].median())]})
            st.markdown("**Input vs profil segmen**")
            st.dataframe(comp, hide_index=True, width="stretch")
        st.markdown("**Tindakan yang disarankan untuk segmen ini**")
        for s_ in SEGS[cid]["strategies"][:3]:
            st.markdown(f"- {s_}")
        if term > 18 or loan > 1500:
            st.warning("Nominal atau tenor berada di zona risiko tinggi (lihat *Peta risiko* di halaman Funding Gap). "
                       "Pertimbangkan plafon bertahap atau tenor lebih pendek.")


# ============================================================ HALAMAN 8: REKOMENDASI
def page_rek():
    d = filtered()
    header("Rekomendasi Strategi", "Apa yang harus dilakukan platform untuk setiap segmen?",
           "Setiap rekomendasi dikaitkan dengan bukti dari data, KPI untuk memantau keberhasilannya, dan target SDG yang didukung. "
           "Urutan mengikuti prioritas: segmen dengan dampak terbesar terhadap kegagalan pendanaan didahulukan.")
    filter_badge(d)
    empty_guard(d)
    p = seg_profile(d)
    rank = {"Tinggi": 0, "Sedang": 1, "Rendah": 2}
    order = sorted(p.index, key=lambda s: (rank[SEGS[NAME2ID[s]]["priority"]], -p.loc[s, "porsi_gap"]))

    tbl = pd.DataFrame({
        "Segmen": order, "Prioritas": [SEGS[NAME2ID[s]]["priority"] for s in order],
        "Porsi pinjaman": [p.loc[s, "porsi_n"] for s in order], "Porsi dana": [p.loc[s, "porsi_dana"] for s in order],
        "Porsi funding gap": [p.loc[s, "porsi_gap"] for s in order], "% terdanai penuh": [p.loc[s, "terdanai"] for s in order],
        "Median hari": [p.loc[s, "hari"] for s in order]})
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "Porsi pinjaman": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
        "Porsi dana": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
        "Porsi funding gap": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
        "% terdanai penuh": st.column_config.NumberColumn(format="percent"),
        "Median hari": st.column_config.NumberColumn(format="%.1f")})

    for sname in order:
        sid = NAME2ID[sname]
        sg, r = SEGS[sid], p.loc[sname]
        with st.container(border=True):
            h1, h2 = st.columns([4, 1])
            h1.markdown(f"<span class='dot' style='background:{sg['color']}'></span> <b style='font-size:1.15rem'>{sname}</b>",
                        unsafe_allow_html=True)
            h2.markdown(f"<div style='text-align:right'><span class='pill {sg['priority']}'>Prioritas {sg['priority']}</span></div>",
                        unsafe_allow_html=True)
            ev, act = st.columns([1, 1.4], gap="large")
            with ev:
                st.markdown("**Bukti dari data** (sesuai filter)")
                st.markdown(f"""
- {nf(r['n'])} pinjaman ({pct(r['porsi_n'])}), dana {usd(r['dana'])}
- Median pinjaman **${nf(r['median_pinjaman'])}**, tenor {nf(r['tenor'])} bln, {nf(r['ukuran_grup'], 1)} peminjam/pinjaman
- **{pct(r['terdanai'])}** terdanai penuh · {('median **' + nf(r['hari'], 1) + ' hari** hingga terdanai') if pd.notna(r['hari']) else 'tidak ada yang terkumpul 100%'}
- {pct(r['perempuan'], 0)} peminjam perempuan · median {nf(r['lender'])} lender (${nf(r['per_lender'])}/lender)
- Menyumbang **{pct(r['porsi_gap'])}** dari funding gap ({usd(r['gap'])})
""")
                st.markdown(f"**Risiko:** {sg['risk']}")
            with act:
                st.markdown("**Strategi**")
                for i, s_ in enumerate(sg["strategies"], 1):
                    st.markdown(f"{i}. {s_}")
                st.markdown("**KPI pemantauan:** " + " · ".join(sg["kpis"]))
                st.caption("🎯 " + sg["sdg"])

    out = []
    for sname in order:
        sg = SEGS[NAME2ID[sname]]
        out.append({"Cluster": NAME2ID[sname], "Name Segmentation": sname, "priority": sg["priority"],
                    "description": sg["description"], "risk": sg["risk"], "strategies": sg["strategies"], "kpis": sg["kpis"],
                    "sdg": sg["sdg"]})
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh rekomendasi (JSON)", json.dumps(out, ensure_ascii=False, indent=2),
                       "recommendations_final.json", "application/json", width="stretch")
    c2.download_button("⬇️ Unduh profil segmen (CSV)", p.reset_index().to_csv(index=False), "profil_segmen.csv", "text/csv",
                       width="stretch")


# ============================================================ NAVIGASI & FILTER
pages = {
    "Analisis": [
        st.Page(page_ringkasan, title="Ringkasan Eksekutif", icon="🏠", url_path="ringkasan", default=True),
        st.Page(page_profil, title="Profil Segmen", icon="🧩", url_path="profil"),
        st.Page(page_gender, title="Gender & Inklusi (SDG 5)", icon="♀️", url_path="gender"),
        st.Page(page_gap, title="Funding Gap (SDG 8)", icon="💸", url_path="funding-gap"),
        st.Page(page_geo, title="Peta Geografis", icon="🌍", url_path="geografi"),
    ],
    "Model & Aksi": [
        st.Page(page_model, title="Kualitas Model", icon="🧪", url_path="model"),
        st.Page(page_sim, title="Simulator Segmen", icon="🔮", url_path="simulator"),
        st.Page(page_rek, title="Rekomendasi Strategi", icon="💡", url_path="rekomendasi"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("**Filter data**")
    years = sorted(df_all["year"].unique())
    f_year = st.multiselect("Tahun", years, default=years, key="f_year")
    f_seg = st.multiselect("Segmen", SEG_ORDER, default=SEG_ORDER, key="f_seg",
                           format_func=lambda s: SEG_SHORT[s])
    sectors = sorted(df_all["sector"].astype(str).unique())
    f_sector = st.multiselect("Sektor usaha", sectors, placeholder="Semua sektor", key="f_sector")
    countries = sorted(df_all["country"].astype(str).unique())
    f_country = st.multiselect("Negara", countries, placeholder="Semua negara", key="f_country")
    st.caption("Filter berlaku untuk halaman analisis & rekomendasi. Halaman *Kualitas Model* dan *Simulator* selalu memakai seluruh data.")
    st.divider()
    with st.expander("ℹ️ Tentang data"):
        st.markdown(f"""
**Sumber:** Kiva.org via Kaggle, *Data Science for Good: Kiva Crowdfunding*.
**Periode:** {min(years)}–{max(years)} · **{nf(len(df_all))}** pinjaman bersih · {df_all['country'].nunique()} negara.
**Metode:** PySpark ETL → feature engineering → winsorizing + log + StandardScaler → K-Means (k = {PARAMS['metrics']['k']}).
**Fitur model:** nominal, tenor, ukuran kelompok, % perempuan, % dana terkumpul, dana per lender.
""")



nav.run()
