"""
🌍 Sustainable Festival Travel: Carbon Footprint & Journey Choices
Author: Anuja Gaikwad · MSc Data Science (Distinction), Coventry University
Data: provided by National Highways for the DigData Career Challenge (festival journeys, emission factors,
congestion factors). Independent analysis, not affiliated with or endorsed by National Highways.
"""

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from scipy.stats import chi2_contingency

from travel_core import (CONG_KEY, MODE_G_PER_MILE, SOLO_G_PER_MILE, adjusted_time, g_per_mile, load_raw,
                         prepare)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Sustainable Festival Travel · Carbon Footprint Analytics",
                   page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────── Theme ───────────────────────────────
NAVY, FOREST, GREEN, LEAF, MINT = "#0B1F3A", "#00703C", "#00703C", "#3FB27F", "#A8E6C1"
MOTORWAY, SIGN_YELLOW = "#1D5FAF", "#FFD200"  # UK road-sign inspired palette
AMBER, RED, BLUE, GREY, PLUM = "#E9A23B", "#D64545", "#2F6FB0", "#7A8A99", "#7B4F9E"
MODE_COLOURS = {"Petrol Car (Solo)": RED, "Petrol Car (Shared)": "#F08A5D", "Electric Car (Solo)": PLUM,
                "Electric Car (Shared)": "#B48ED6", "Bus": AMBER, "Train": GREEN, "Walk": LEAF,
                "Petrol Car": RED, "Electric Car": PLUM}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.4rem; }}
.hero {{
  background: linear-gradient(-45deg, {NAVY}, {MOTORWAY}, #154C8C, {FOREST});
  background-size: 400% 400%; animation: grad 14s ease infinite;
  border-radius: 18px; padding: 2.2rem 2.4rem 1.8rem; color: #fff; margin-bottom: 1.2rem;
  box-shadow: 0 10px 30px rgba(29,95,175,.25); position: relative; overflow: hidden;
  border-bottom: 6px solid {SIGN_YELLOW};
}}
.hero:after {{ content:""; position:absolute; right:-80px; top:-80px; width:280px; height:280px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,210,0,.35), transparent 70%); animation: pulse 6s ease-in-out infinite; }}
@keyframes grad {{ 0%{{background-position:0% 50%}} 50%{{background-position:100% 50%}} 100%{{background-position:0% 50%}} }}
@keyframes pulse {{ 0%,100%{{transform:scale(1);opacity:.8}} 50%{{transform:scale(1.15);opacity:1}} }}
@keyframes fadeUp {{ from{{opacity:0;transform:translateY(12px)}} to{{opacity:1;transform:none}} }}
.hero h1 {{ font-size: 2.1rem; font-weight: 800; margin: 0 0 .4rem; color:#fff; animation: fadeUp .8s ease both; }}
.hero p {{ font-size: 1.02rem; opacity: .92; margin: 0; max-width: 950px; animation: fadeUp 1.1s ease both; }}
.hero .tag {{ display:inline-block; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.25);
  padding: .18rem .7rem; border-radius: 999px; font-size: .78rem; margin: .9rem .35rem 0 0; }}
.kpi {{ background:#fff; border-radius:14px; padding:1rem 1.1rem; border:1px solid #E1E7EF;
  border-top: 4px solid {MOTORWAY}; box-shadow: 0 2px 10px rgba(14,77,60,.06); height: 100%; }}
.kpi .v {{ font-size:1.65rem; font-weight:800; color:{NAVY}; line-height:1.1; }}
.kpi .l {{ font-size:.78rem; color:#4B5D57; text-transform:uppercase; letter-spacing:.04em; }}
.kpi .s {{ font-size:.78rem; color:#7A8A99; margin-top:.2rem; }}
.kpi.green {{ border-top-color:{GREEN}; }} .kpi.red {{ border-top-color:{RED}; }} .kpi.amber {{ border-top-color:{AMBER}; }} .kpi.blue {{ border-top-color:{BLUE}; }}
.section {{ font-size:1.25rem; font-weight:800; color:{NAVY}; margin:1.2rem 0 .3rem;
  border-left:5px solid {SIGN_YELLOW}; padding-left:.6rem; }}
.note {{ background:#EEF3FA; border-left:4px solid {MOTORWAY}; padding:.7rem 1rem; border-radius:8px;
  font-size:.9rem; color:#1D2B27; }}
.warn {{ background:#FFF6E8; border-left:4px solid {AMBER}; padding:.7rem 1rem; border-radius:8px;
  font-size:.9rem; color:#1D2B27; }}
.rq {{ background:#FFFFFF; border:1px solid #E1E7EF; border-left:6px solid {MOTORWAY}; border-radius:14px;
  padding:1.1rem 1.3rem; box-shadow:0 2px 12px rgba(14,77,60,.06); color:#1D2B27; }}
.rq-main {{ font-size:1.08rem; font-weight:600; line-height:1.55; color:{NAVY}; }}
.logos {{ margin:.9rem 0 .2rem; }}
.logos span {{ display:inline-block; color:#fff; font-weight:700; font-size:.74rem; letter-spacing:.05em;
  text-transform:uppercase; padding:.32rem .7rem; border-radius:6px; margin:3px 6px 3px 0;
  box-shadow:0 2px 6px rgba(0,0,0,.12); }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #123A6B 100%); }}
[data-testid="stSidebar"] * {{ color: #E8F3EE !important; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, value, label, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(family="Inter, sans-serif", color="#1D2B27"),
                      title_font=dict(size=15, color=NAVY), legend_title_text="")
    return fig


@st.cache_data(show_spinner=False)
def load():
    j, em, cong, tables, log = prepare()
    raw, _, _ = load_raw()
    return j, em, cong, tables, log, raw


df, EM, CONG, TABLES, LOG, RAW = load()
ORDER = ["Petrol Car (Solo)", "Petrol Car (Shared)", "Electric Car (Solo)", "Electric Car (Shared)", "Bus", "Train"]
by = (df.groupby("Mode detail").agg(Journeys=("CO2 kg", "size"), Avg_distance=("Distance", "mean"),
                                    Avg_CO2=("CO2 kg", "mean"), Total_CO2=("CO2 kg", "sum"),
                                    Base_time=("Travel Time", "mean"), Adj_time=("Adjusted Time (h)", "mean"))
      .reindex(ORDER))
TOTAL_T = df["CO2 kg"].sum() / 1000
ps = df["Mode detail"] == "Petrol Car (Solo)"
SOLO_SHARE_J = ps.mean()
SOLO_SHARE_C = df.loc[ps, "CO2 kg"].sum() / df["CO2 kg"].sum()

# ─────────────────────────────── Sidebar ───────────────────────────────
with st.sidebar:
    st.markdown("## 🌍 Sustainable Travel")
    st.markdown("**Anuja Gaikwad**  \nMSc Data Science, Distinction  \nCoventry University")
    st.markdown("---")
    st.markdown("**Dataset**")
    st.caption("Provided by National Highways for the DigData Career Challenge: festival journeys, emission factors and congestion factors")
    st.markdown(f"- {len(RAW):,} journeys recorded\n- {len(df):,} after cleaning\n- 6 UK origin cities\n"
                f"- 5 modes of transport")
    st.markdown("---")
    st.markdown("📂 [GitHub repo](https://github.com/anujag14/sustainable_travel)  \n"
                "🔗 [LinkedIn](https://www.linkedin.com/in/anujagaikwad)")

# ─────────────────────────────── Hero ───────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🌍 Sustainable Festival Travel: Carbon Footprint & Journey Choices</h1>
  <p>How do different travel choices change the carbon footprint of getting to a festival? This app combines
  journey records, emission factors and congestion factors to compare every mode on CO2 and real travel time,
  and lets you test what happens when people switch.</p>
  <span class="tag">Data: National Highways</span><span class="tag">Data cleaning & validation</span><span class="tag">Emissions modelling</span>
  <span class="tag">Congestion-adjusted travel time</span><span class="tag">Journey planner</span>
  <span class="tag">Modal-shift scenarios</span><span class="tag">Statistical testing</span>
</div>
""", unsafe_allow_html=True)

c = st.columns(5)
kpi(c[0], f"{len(df):,}", "Journeys analysed", f"from {len(RAW):,} records")
kpi(c[1], f"{TOTAL_T:,.1f} t", "Total CO2", "all festival journeys")
kpi(c[2], f"{df['CO2 kg'].mean():.1f} kg", "Average per traveller", "per one-way journey", "blue")
kpi(c[3], f"{SOLO_SHARE_C:.0%}", "CO2 from solo petrol cars", f"only {SOLO_SHARE_J:.0%} of journeys", "red")
saving_all = (df.loc[ps, "CO2 kg"].sum() - (df.loc[ps, "Distance"] * MODE_G_PER_MILE["Train"] / 1000).sum()) / \
    df["CO2 kg"].sum()
kpi(c[4], f"−{saving_all:.0%}", "If solo drivers took the train", "total CO2 reduction", "amber")

LOGOS = [("🐍 Python", "#3776AB"), ("🐼 Pandas", "#150458"), ("📊 R / ggplot2", "#276DC3"),
         ("📈 statsmodels", "#4B8BBE"), ("🧪 SciPy", "#0C55A5"), ("📊 Plotly", "#3F4F75"), ("🎈 Streamlit", "#FF4B4B")]
st.markdown('<div class="logos">' + "".join(f'<span style="background:{c_}">{t}</span>' for t, c_ in LOGOS)
            + "</div>", unsafe_allow_html=True)

tabs = st.tabs(["📌 Overview", "🏭 Emissions by Mode", "⏱️ Travel Time & Congestion", "🧭 Journey Planner",
                "🔄 Modal-Shift Simulator", "👥 Who Travels How", "📐 Statistics", "🧹 Data Quality & Methods"])

# ─────────────────────────────── Overview ───────────────────────────────
with tabs[0]:
    st.markdown('<div class="section">Research question</div>', unsafe_allow_html=True)
    st.markdown('<div class="rq"><div class="rq-main">How do different travel choices (mode of transport, car '
                'sharing, time of travel, weather and day of the week) affect the carbon footprint and travel time '
                'of journeys to a festival, and which options give festival-goers the best balance between low '
                'emissions and a reasonable journey?</div></div>', unsafe_allow_html=True)
    l, r = st.columns([1.15, 1])
    with l:
        st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
        st.markdown(f"""
- **Solo petrol cars dominate the footprint.** They make up **{SOLO_SHARE_J:.0%}** of journeys but
  **{SOLO_SHARE_C:.0%}** of all CO2, at **{by.loc['Petrol Car (Solo)', 'Avg_CO2']:.1f} kg** per traveller.
- **The lowest-carbon options** are a **shared electric car ({by.loc['Electric Car (Shared)', 'Avg_CO2']:.1f} kg)**,
  the **bus ({by.loc['Bus', 'Avg_CO2']:.1f} kg)** and the **train ({by.loc['Train', 'Avg_CO2']:.1f} kg)**:
  roughly **5 to 8 times lower** than driving alone.
- **The train gives the best balance.** Once peak-time and weather congestion are applied, it has the shortest
  average journey (**{by.loc['Train', 'Adj_time']:.2f} h** vs **{by.loc['Petrol Car (Solo)', 'Adj_time']:.2f} h**
  for a solo petrol car), because rail is not slowed by rain or road traffic.
- **Car sharing halves the footprint and saves time.** Sharing a petrol car cuts CO2 per person from
  {by.loc['Petrol Car (Solo)', 'Avg_CO2']:.1f} to {by.loc['Petrol Car (Shared)', 'Avg_CO2']:.1f} kg and reduces
  congestion delays.
- **Mode choice matters far more than distance.** Mode and car sharing explain **78%** of the variation in a
  journey's CO2; distance alone explains **17%**.
- **The biggest lever:** if every solo petrol driver took the train instead, total festival-travel CO2 would fall by
  **{saving_all:.0%}**.
""")
    with r:
        st.markdown('<div class="section">Share of journeys vs share of CO2</div>', unsafe_allow_html=True)
        sh = pd.DataFrame({"Mode": ORDER, "Journeys": by.Journeys / by.Journeys.sum(),
                           "CO2": by.Total_CO2 / by.Total_CO2.sum()}).melt(id_vars="Mode", var_name="Measure",
                                                                              value_name="Share")
        fig = px.bar(sh, x="Share", y="Measure", color="Mode", orientation="h", color_discrete_map=MODE_COLOURS,
                     category_orders={"Mode": ORDER, "Measure": ["Journeys", "CO2"]},
                     text=sh.Share.map(lambda v: f"{v:.0%}" if v > .06 else ""))
        fig.update_xaxes(tickformat=".0%", title="")
        fig.update_layout(legend=dict(orientation="h", y=-0.25), yaxis_title="")
        st.plotly_chart(style(fig, 360), width="stretch")
        st.markdown('<div class="note">Read it like this: solo petrol cars are 41% of trips (top bar) but nearly '
                    'three quarters of the CO2 (bottom bar).</div>', unsafe_allow_html=True)

# ─────────────────────────────── Emissions by mode ───────────────────────────────
with tabs[1]:
    st.markdown('<div class="section">Emission factors: grams of CO2 per passenger-mile</div>',
                unsafe_allow_html=True)
    l, r = st.columns([1, 1.2])
    ef = pd.DataFrame({"Mode": ["Petrol Car (Solo)", "Petrol Car (2 people)", "Petrol Car (4 people)",
                                "Electric Car (Solo)", "Electric Car (2 people)", "Train", "Bus", "Walk"],
                       "g": [268, 134, 67, 88, 44, 57, 44, 0]}).sort_values("g")
    fig = px.bar(ef, x="g", y="Mode", orientation="h", text="g",
                 color="g", color_continuous_scale=[[0, LEAF], [.4, AMBER], [1, RED]],
                 title="Per-person emission factor (sharing divides a car's emissions)")
    l.plotly_chart(style(fig, 400).update_coloraxes(showscale=False).update_layout(yaxis_title="",
                   xaxis_title="g CO2 per passenger-mile"), width="stretch")
    fig = px.box(df, x="Mode detail", y="CO2 kg", color="Mode detail", color_discrete_map=MODE_COLOURS,
                 category_orders={"Mode detail": ORDER}, points=False,
                 title="CO2 per traveller per journey (kg)")
    r.plotly_chart(style(fig, 400).update_layout(showlegend=False, xaxis_title=""), width="stretch")

    st.markdown('<div class="section">Total and average footprint by mode</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    t = by.reset_index().rename(columns={"Mode detail": "Mode"})
    fig = px.bar(t, x="Mode", y="Total_CO2", color="Mode", color_discrete_map=MODE_COLOURS,
                 text=t.Total_CO2.map(lambda v: f"{v / 1000:.1f} t"), title="Total CO2 by mode (all journeys)")
    l.plotly_chart(style(fig, 380).update_layout(showlegend=False, yaxis_title="kg CO2", xaxis_title=""),
                   width="stretch")
    fig = px.bar(t, x="Mode", y="Avg_CO2", color="Mode", color_discrete_map=MODE_COLOURS,
                 text=t.Avg_CO2.map(lambda v: f"{v:.1f} kg"), title="Average CO2 per traveller")
    r.plotly_chart(style(fig, 380).update_layout(showlegend=False, yaxis_title="kg CO2", xaxis_title=""),
                   width="stretch")
    fig = px.scatter(df, x="Distance", y="CO2 kg", color="Mode detail", color_discrete_map=MODE_COLOURS,
                     category_orders={"Mode detail": ORDER}, opacity=.6,
                     title="Each journey: distance vs CO2. The slope of each band is the mode's emission factor")
    fig.update_layout(xaxis_title="distance (miles)", yaxis_title="kg CO2 per traveller")
    st.plotly_chart(style(fig, 440), width="stretch")

# ─────────────────────────────── Travel time & congestion ───────────────────────────────
with tabs[2]:
    st.markdown('<div class="section">Congestion-adjusted travel time</div>', unsafe_allow_html=True)
    st.caption("Adjusted time = base time × peak multiplier × (1 + weather delay + car-sharing effect + weekend "
               "effect), using the challenge's Congestion Factor dataset.")
    l, r = st.columns([1, 1.2])
    base, wt, cp, dy = TABLES
    cf = pd.DataFrame({"Factor": ["Peak multiplier", "Rain delay", "Cloudy delay"],
                       **{m: [base.loc[CONG_KEY[m], "Peak time"], wt.loc[CONG_KEY[m], "Rain"],
                              wt.loc[CONG_KEY[m], "Cloudy"]] for m in ["Petrol Car", "Electric Car", "Bus", "Train"]}})
    l.markdown("**Congestion factors from the dataset**")
    l.dataframe(cf, width="stretch", hide_index=True)
    l.markdown(f"Car sharing: 2 people **{cp.get('2 passengers', 0):+.0%}**, 3 **{cp.get('3 passengers', 0):+.0%}**, "
               f"4 **{cp.get('4 passengers', 0):+.0%}** (cars only) · Weekend **{dy.get('Weekend', 0):+.0%}**")
    tt = by.reset_index().rename(columns={"Mode detail": "Mode"}).melt(
        id_vars="Mode", value_vars=["Base_time", "Adj_time"], var_name="Time", value_name="Hours")
    tt["Time"] = tt.Time.map({"Base_time": "Base travel time", "Adj_time": "Congestion-adjusted"})
    fig = px.bar(tt, x="Mode", y="Hours", color="Time", barmode="group",
                 color_discrete_map={"Base travel time": "#B9D9C9", "Congestion-adjusted": GREEN},
                 text=tt.Hours.map(lambda v: f"{v:.2f}"), title="Average journey time by mode (hours)")
    r.plotly_chart(style(fig, 380).update_layout(xaxis_title=""), width="stretch")

    st.markdown('<div class="section">The trade-off: CO2 vs time</div>', unsafe_allow_html=True)
    t = by.reset_index().rename(columns={"Mode detail": "Mode"})
    fig = px.scatter(t, x="Adj_time", y="Avg_CO2", size="Journeys", color="Mode", text="Mode",
                     color_discrete_map=MODE_COLOURS, size_max=55,
                     title="Bottom-left is best: low CO2 and short journeys (bubble = number of journeys)")
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False, xaxis_title="average adjusted travel time (h)",
                      yaxis_title="average kg CO2 per traveller")
    st.plotly_chart(style(fig, 460), width="stretch")
    l, r = st.columns(2)
    hm = df.pivot_table(index="Mode detail", columns="Weather", values="Adjusted Time (h)", aggfunc="mean").reindex(ORDER)
    fig = px.imshow(hm, text_auto=".2f", aspect="auto", color_continuous_scale="Greens",
                    title="Adjusted time (h) by mode and weather")
    l.plotly_chart(style(fig, 360), width="stretch")
    hp = df.pivot_table(index="Mode detail", columns="Peak/NoPeak", values="Adjusted Time (h)", aggfunc="mean").reindex(ORDER)
    fig = px.imshow(hp, text_auto=".2f", aspect="auto", color_continuous_scale="Greens",
                    title="Adjusted time (h) by mode, peak vs off-peak")
    r.plotly_chart(style(fig, 360), width="stretch")

# ─────────────────────────────── Journey planner ───────────────────────────────
with tabs[3]:
    st.markdown('<div class="section">🧭 Plan a festival journey</div>', unsafe_allow_html=True)
    st.caption("Enter your trip and compare every option on CO2 and expected travel time.")
    a, b, c_ = st.columns(3)
    dist = a.slider("Distance (miles)", 10, 200, 100, 5)
    base_t = a.slider("Typical travel time off-peak, dry weather (hours)", 0.5, 4.0, 1.5, 0.1)
    peak = b.radio("Time of travel", ["Peak", "No Peak"], horizontal=True)
    weather = b.radio("Weather", ["Sunny", "Cloudy", "Rain"], horizontal=True, index=2)
    day = c_.radio("Day", ["Weekday", "Weekend"], horizontal=True, index=1)
    occ = c_.slider("People sharing the car", 1, 4, 1)
    opts = [("Petrol Car", occ), ("Electric Car", occ), ("Bus", 1), ("Train", 1)]
    rows = []
    for m, o in opts:
        g = g_per_mile(m, o)
        rows.append({"Option": f"{m} ({o} {'person' if o == 1 else 'people'})" if m in SOLO_G_PER_MILE else m,
                     "Mode": m, "CO2 per person (kg)": dist * g / 1000,
                     "Travel time (h)": adjusted_time(m, base_t, peak, weather, day, o, TABLES)})
    pl = pd.DataFrame(rows)
    solo_petrol = dist * SOLO_G_PER_MILE["Petrol Car"] / 1000
    pl["CO2 saved vs driving alone (kg)"] = solo_petrol - pl["CO2 per person (kg)"]
    pl["Score"] = (pl["CO2 per person (kg)"] / pl["CO2 per person (kg)"].max() +
                   pl["Travel time (h)"] / pl["Travel time (h)"].max())
    best_co2 = pl.loc[pl["CO2 per person (kg)"].idxmin()]
    best_time = pl.loc[pl["Travel time (h)"].idxmin()]
    best_bal = pl.loc[pl["Score"].idxmin()]
    k = st.columns(3)
    kpi(k[0], best_co2.Option, "🌱 Lowest CO2", f"{best_co2['CO2 per person (kg)']:.1f} kg per person")
    kpi(k[1], best_time.Option, "⏱️ Fastest", f"{best_time['Travel time (h)']:.2f} h", "blue")
    kpi(k[2], best_bal.Option, "⚖️ Best balance", "CO2 and time combined", "amber")
    l, r = st.columns(2)
    colmap = {"Petrol Car": RED, "Electric Car": PLUM, "Bus": AMBER, "Train": GREEN}
    fig = px.bar(pl, x="Option", y="CO2 per person (kg)", color="Mode", color_discrete_map=colmap,
                 text=pl["CO2 per person (kg)"].map(lambda v: f"{v:.1f} kg"), title="CO2 per person for this trip")
    l.plotly_chart(style(fig, 380).update_layout(showlegend=False, xaxis_title=""), width="stretch")
    fig = px.bar(pl, x="Option", y="Travel time (h)", color="Mode", color_discrete_map=colmap,
                 text=pl["Travel time (h)"].map(lambda v: f"{v:.2f} h"), title="Expected travel time")
    r.plotly_chart(style(fig, 380).update_layout(showlegend=False, xaxis_title=""), width="stretch")
    st.dataframe(pl.drop(columns=["Mode", "Score"]).style.format({"CO2 per person (kg)": "{:.1f}",
                 "Travel time (h)": "{:.2f}", "CO2 saved vs driving alone (kg)": "{:.1f}"}),
                 width="stretch", hide_index=True)
    st.markdown('<div class="note">"Best balance" gives equal weight to CO2 and travel time, each scaled to the '
                'worst option for this trip. Walking and cycling are zero-emission but are only realistic for short '
                'local trips, so they are not offered for long-distance festival travel.</div>',
                unsafe_allow_html=True)

# ─────────────────────────────── Modal-shift simulator ───────────────────────────────
with tabs[4]:
    st.markdown('<div class="section">🔄 What if people changed how they travel?</div>', unsafe_allow_html=True)
    st.caption(f"Move a share of the {int(ps.sum())} solo petrol-car journeys to other options. Each moved journey "
               "keeps its distance; only the emission factor changes.")
    a, b = st.columns(2)
    s_train = a.slider("Switch to train", 0, 100, 20, 5, format="%d%%")
    s_bus = a.slider("Switch to bus", 0, 100, 10, 5, format="%d%%")
    s_share = b.slider("Share a petrol car (2 people)", 0, 100, 15, 5, format="%d%%")
    s_ev = b.slider("Switch to a solo electric car", 0, 100, 5, 5, format="%d%%")
    total_pct = s_train + s_bus + s_share + s_ev
    if total_pct > 100:
        st.error(f"The switches add up to {total_pct}%. Please keep the total at 100% or less.")
    else:
        dist_solo = df.loc[ps, "Distance"].sum()
        before = df["CO2 kg"].sum()
        moved = {"Train": s_train, "Bus": s_bus, "Petrol Car (Shared)": s_share, "Electric Car (Solo)": s_ev}
        gmap = {"Train": 57, "Bus": 44, "Petrol Car (Shared)": 134, "Electric Car (Solo)": 88}
        solo_after = dist_solo * (1 - total_pct / 100) * 268 / 1000
        new_parts = {k_: dist_solo * v / 100 * gmap[k_] / 1000 for k_, v in moved.items()}
        after = before - df.loc[ps, "CO2 kg"].sum() + solo_after + sum(new_parts.values())
        k = st.columns(4)
        kpi(k[0], f"{before / 1000:,.2f} t", "CO2 today")
        kpi(k[1], f"{after / 1000:,.2f} t", "CO2 in this scenario", "", "blue")
        kpi(k[2], f"−{(before - after) / 1000:,.2f} t", "CO2 saved", "", "amber")
        kpi(k[3], f"−{(before - after) / before:.1%}", "Reduction", f"{total_pct}% of solo drivers switch")
        sc = (df.groupby("Mode detail")["CO2 kg"].sum().reindex(ORDER).fillna(0).rename("Today").to_frame())
        sc["Scenario"] = sc["Today"]
        sc.loc["Petrol Car (Solo)", "Scenario"] = solo_after
        for k_, v in new_parts.items():
            sc.loc[k_, "Scenario"] += v
        scl = (sc / 1000).reset_index().rename(columns={"Mode detail": "Mode"}).melt(
            id_vars="Mode", var_name="Case", value_name="Tonnes CO2")
        fig = px.bar(scl, x="Case", y="Tonnes CO2", color="Mode", color_discrete_map=MODE_COLOURS,
                     category_orders={"Mode": ORDER}, title="Total CO2 by mode: today vs scenario")
        st.plotly_chart(style(fig, 440), width="stretch")
        st.markdown('<div class="note">Even modest shifts make a large difference, because each solo petrol '
                    'journey emits several times more than the alternatives. Policies that make the train or bus '
                    'easy (shuttle links, combined festival and rail tickets, car-share matching) target the biggest '
                    'source directly.</div>', unsafe_allow_html=True)

# ─────────────────────────────── Who travels how ───────────────────────────────
with tabs[5]:
    st.markdown('<div class="section">👥 Travel patterns by group</div>', unsafe_allow_html=True)
    group = st.radio("Break down by", ["Origin", "Age Group", "Weather", "Day", "Peak/NoPeak"], horizontal=True)
    sub = df[df[group] != "Unknown"]
    mix = sub.groupby([group, "Mode detail"]).size().reset_index(name="Journeys")
    mix["Share"] = mix.Journeys / mix.groupby(group).Journeys.transform("sum")
    l, r = st.columns([1.3, 1])
    fig = px.bar(mix, x="Share", y=group, color="Mode detail", orientation="h", color_discrete_map=MODE_COLOURS,
                 category_orders={"Mode detail": ORDER}, title=f"Mode share by {group.lower()}")
    fig.update_xaxes(tickformat=".0%")
    l.plotly_chart(style(fig, 420), width="stretch")
    avg = sub.groupby(group)["CO2 kg"].mean().reset_index()
    fig = px.bar(avg, x=group, y="CO2 kg", text=avg["CO2 kg"].map(lambda v: f"{v:.1f}"),
                 color_discrete_sequence=[GREEN], title=f"Average CO2 per traveller by {group.lower()}")
    r.plotly_chart(style(fig, 420).update_layout(yaxis_title="kg CO2"), width="stretch")
    st.markdown('<div class="note">Travel habits look very similar across cities, age groups, weather and days. '
                'The Statistics tab tests this formally: none of these differences is statistically significant, so '
                'the footprint is driven by <b>which mode people choose</b>, not by who they are.</div>',
                unsafe_allow_html=True)

# ─────────────────────────────── Statistics ───────────────────────────────
with tabs[6]:
    st.markdown('<div class="section">📐 What drives a journey\'s CO2?</div>', unsafe_allow_html=True)
    m = df.rename(columns={"CO2 kg": "co2", "Mode detail": "mode"})
    fits = {"Distance only": "co2 ~ Distance", "Mode and car sharing only": "co2 ~ C(mode)",
            "Distance + mode": "co2 ~ Distance + C(mode)", "Distance × mode": "co2 ~ Distance * C(mode)"}
    r2 = pd.DataFrame({"Model": list(fits), "R²": [smf.ols(f, m).fit().rsquared for f in fits.values()]})
    l, r = st.columns([1.2, 1])
    fig = px.bar(r2, x="R²", y="Model", orientation="h", text=r2["R²"].map(lambda v: f"{v:.2f}"),
                 color="R²", color_continuous_scale=[[0, "#CDEBDA"], [1, GREEN]],
                 title="Share of variation in CO2 per journey explained (OLS R²)")
    l.plotly_chart(style(fig, 330).update_coloraxes(showscale=False).update_layout(yaxis_title=""), width="stretch")
    r.markdown('<div class="note"><b>Mode choice explains 78%</b> of the differences between journeys; distance '
               'alone explains 17%. Combined, they explain over 92%, and almost 99% once each mode has its own '
               'distance slope (which is exactly how CO2 is calculated). The practical message: <b>changing how '
               'people travel matters far more than how far they travel.</b></div>', unsafe_allow_html=True)

    st.markdown('<div class="section">Is mode choice linked to who is travelling? (chi-square tests)</div>',
                unsafe_allow_html=True)
    tests = []
    for g in ["Age Group", "Origin", "Weather", "Day", "Peak/NoPeak"]:
        sub = df[df[g] != "Unknown"]
        chi, p, dof, _ = chi2_contingency(pd.crosstab(sub[g], sub["Mode of Transport"]))
        tests.append({"Factor": g, "Chi-square": round(chi, 1), "df": dof, "p-value": round(p, 3),
                      "Significant at 5%?": "Yes" if p < .05 else "No"})
    st.dataframe(pd.DataFrame(tests), width="stretch", hide_index=True)
    st.caption("None of the factors is significantly associated with the mode people chose (all p > 0.2).")

    st.markdown('<div class="section">A note on the original regression</div>', unsafe_allow_html=True)
    circ = smf.ols("Distance ~ co2", m[m["Mode of Transport"].isin(["Bus", "Train"])]).fit()
    st.markdown(f'<div class="warn">The original analysis fitted <code>Distance ~ Total_Emissions</code> and reported '
                f'R² = 0.87. Because emissions were <i>calculated</i> as distance × emission factor, that regression '
                f'is circular: it partly recovers the formula used to build the data (re-fitting it on the same bus '
                f'and train journeys gives R² = {circ.rsquared:.2f}). It cannot say which travel choices reduce the '
                f'footprint, so this app uses the decomposition above instead.</div>', unsafe_allow_html=True)

# ─────────────────────────────── Data quality & methods ───────────────────────────────
with tabs[7]:
    st.markdown('<div class="section">🧹 Cleaning log</div>', unsafe_allow_html=True)
    lg = pd.DataFrame(LOG, columns=["Step", "Rows remaining"])
    lg["Rows removed"] = (-lg["Rows remaining"].diff()).fillna(0).astype(int)
    st.dataframe(lg, width="stretch", hide_index=True)

    st.markdown('<div class="section">Corrections to the original analysis</div>', unsafe_allow_html=True)
    corr = pd.DataFrame([
        ["Joining journeys to emission factors",
         "Mode names did not match (e.g. 'Petrol Car' vs 'Petrol Car (Solo Travel)'), so every car journey got no "
         "emission value and was left out", "Mapped each journey to the right factor, using car occupancy for "
         "solo vs shared cars"],
        ["Most eco-friendly mode", "Bus (cars were missing from the comparison)",
         "Shared electric car, bus and train are all low; solo petrol car is highest by far"],
        ["Emission units", "Totals labelled kg CO2 (values were grams)", "Converted grams to kg"],
        ["Travel time", "Read as minutes; 'Walk' reported as fastest", "Read as hours (about 100 miles in 1.5 h); "
         "the single 76-mile 'Walk' record was removed as implausible"],
        ["Congestion factors", "Loaded but not used", "Applied to give congestion-adjusted travel times"],
        ["Regression", "Distance ~ Emissions, R² 0.87 (circular)", "Variance decomposition by mode and distance, "
         "plus chi-square tests"],
        ["Data errors", "Negative distances kept", "3 negative distances and 15 rows with no mode removed"],
    ], columns=["Topic", "Original", "Corrected"])
    st.dataframe(corr, width="stretch", hide_index=True)

    st.markdown('<div class="section">Method and assumptions</div>', unsafe_allow_html=True)
    st.markdown("""
- **Emission factors** (Emissions dataset) are grams of CO2 per passenger-mile: train 57, bus 44, petrol car 268
  solo, electric car 88 solo. For cars, the per-person value is the solo factor divided by the number of people
  sharing, which matches the dataset's own car-sharing values for two people (134 and 44).
- **Car occupancy** comes from the *Carpooling* column (1 to 4 people). A blank value for a car is treated as solo
  travel. Carpooling values recorded for buses and trains are ignored, as they do not apply.
- **Congestion-adjusted time** = base time × peak multiplier × (1 + weather delay + car-sharing effect + weekend
  effect), with all factors taken from the Congestion Factor dataset.
- **CO2 per journey** is for one traveller, one way.
- **Data source:** the three datasets were provided by **National Highways** for the DigData Career Challenge.
  They are challenge datasets designed for the exercise, so the patterns illustrate the method rather than
  describe measured UK travel. This is an independent analysis and is not affiliated with or endorsed by
  National Highways.
""")
    st.download_button("⬇️ Download the cleaned journey data (CSV)", df.to_csv(index=False).encode(),
                       "festival_journeys_clean.csv", "text/csv")

st.markdown("---")
st.caption("Built with Streamlit · Anuja Gaikwad · MSc Data Science, Coventry University · "
           "Data provided by National Highways for the DigData Career Challenge · Independent analysis, "
           "not affiliated with National Highways")
