import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os, sys, re

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="CineMatch · TMDB Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=Outfit:wght@300;400;500;600&display=swap');
:root{
  --noir:#080810;--dark:#10101c;--card:#181826;--card2:#1f1f30;
  --gold:#c9a84c;--amber:#f0a500;--pale:#e8e4d8;--muted:#6a6a88;
  --red:#e05252;--teal:#52b0e0;--radius:10px;
}
html,body,[data-testid="stApp"]{background:var(--noir)!important;color:var(--pale)!important;font-family:'Outfit',sans-serif!important}
[data-testid="stSidebar"]{background:var(--dark)!important;border-right:1px solid rgba(201,168,76,.14)!important}
[data-testid="stSidebar"] *{color:var(--pale)!important}
h1,h2,h3,h4{font-family:'Cormorant Garamond',serif!important}
h1{color:var(--gold)!important;letter-spacing:.5px}
h2{color:var(--amber)!important}
h3{color:var(--pale)!important}
/* tabs */
[data-testid="stTabs"] button{font-family:'Outfit',sans-serif!important;font-weight:500!important;color:var(--muted)!important;border:none!important;background:transparent!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--gold)!important;border-bottom:2px solid var(--gold)!important}
/* inputs */
[data-testid="stTextInput"] input,.stSelectbox>div>div,[data-testid="stSelectbox"] div{background:var(--card)!important;border:1px solid rgba(201,168,76,.22)!important;color:var(--pale)!important;border-radius:var(--radius)!important;font-family:'Outfit',sans-serif!important}
/* buttons */
.stButton>button{background:linear-gradient(135deg,var(--gold),var(--amber))!important;color:#08080e!important;font-family:'Outfit',sans-serif!important;font-weight:600!important;border:none!important;border-radius:8px!important;letter-spacing:.4px;transition:all .18s ease}
.stButton>button:hover{opacity:.85;transform:translateY(-1px)}
/* metrics */
[data-testid="stMetric"]{background:var(--card)!important;border:1px solid rgba(201,168,76,.1)!important;border-radius:var(--radius)!important;padding:1rem!important}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:.72rem!important;text-transform:uppercase;letter-spacing:.5px}
[data-testid="stMetricValue"]{color:var(--gold)!important;font-family:'Cormorant Garamond',serif!important;font-size:1.8rem!important}
/* dataframe */
[data-testid="stDataFrame"]{background:var(--card)!important;border-radius:var(--radius)!important}
/* slider */
[data-testid="stSlider"] .st-bo,[data-testid="stSlider"] .st-bp{background:var(--gold)!important}
/* expander */
details>summary{color:var(--gold)!important;font-family:'Cormorant Garamond',serif!important;font-size:1.05rem!important}
details{border:1px solid rgba(201,168,76,.12)!important;border-radius:var(--radius)!important;margin-bottom:8px}
hr{border-color:rgba(201,168,76,.1)!important}
/* alert */
[data-testid="stAlert"]{background:var(--card)!important;border:1px solid rgba(201,168,76,.18)!important;border-radius:var(--radius)!important}
/* scrollbar */
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:var(--dark)}::-webkit-scrollbar-thumb{background:var(--muted);border-radius:3px}
/* radio */
[data-testid="stRadio"] label{color:var(--pale)!important}
/* movie card */
.movie-card{background:var(--card);border:1px solid rgba(201,168,76,.1);border-radius:12px;padding:16px;margin-bottom:10px;transition:border-color .2s}
.movie-card:hover{border-color:rgba(201,168,76,.35)}
.rank-badge{background:linear-gradient(135deg,var(--gold),var(--amber));color:#080810;font-weight:700;border-radius:6px;padding:2px 10px;font-size:.78rem;display:inline-block}
.sim-bar-bg{background:rgba(201,168,76,.1);border-radius:4px;height:6px;overflow:hidden;margin-top:4px}
.sim-bar-fill{background:linear-gradient(90deg,var(--gold),var(--amber));height:6px;border-radius:4px}
.genre-pill{background:rgba(201,168,76,.1);color:#c9a84c;border:1px solid rgba(201,168,76,.25);border-radius:20px;padding:2px 10px;font-size:.7rem;margin:2px;display:inline-block}
.info-chip{background:rgba(82,176,224,.1);color:#52b0e0;border:1px solid rgba(82,176,224,.2);border-radius:6px;padding:2px 9px;font-size:.7rem;margin:2px;display:inline-block}
.seed-card{background:var(--card2);border:1px solid rgba(201,168,76,.3);border-radius:14px;padding:20px;margin-bottom:20px}
</style>
""", unsafe_allow_html=True)

PT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(16,16,28,.9)",
    font=dict(family="Outfit", color="#a8a8c8", size=12),
    colorway=["#c9a84c","#e05252","#52b0e0","#52e09c","#b052e0",
               "#e09c52","#529ce0","#e05298","#84e052","#e05252"],
)

def star_bar(r, mx=10):
    pct = r / mx
    filled = int(round(pct * 5))
    return "★"*filled + "☆"*(5-filled)

def genre_pills(genres_str):
    return " ".join(
        f'<span class="genre-pill">{g.strip()}</span>'
        for g in str(genres_str).split("|") if g.strip()
    )

def info_chip(label, value):
    return f'<span class="info-chip"><b>{label}</b> {value}</span>'

def fmt_money(v):
    if v >= 1e9: return f"${v/1e9:.1f}B"
    if v >= 1e6: return f"${v/1e6:.0f}M"
    return f"${v:,.0f}"

def sim_bar(score):
    pct = int(score * 100)
    return (
        f'<div class="sim-bar-bg">'
        f'<div class="sim-bar-fill" style="width:{pct}%"></div></div>'
    )

@st.cache_resource(show_spinner="🎬  Loading TMDB data & building TF-IDF matrix…")
def load_engine():
    from recommender import bootstrap
    return bootstrap()

with st.sidebar:
    st.markdown(
        "<h1 style='font-size:2rem;margin-bottom:2px'>🎬 CineMatch</h1>"
        "<p style='color:#6a6a88;font-size:.78rem;margin-bottom:20px'>"
        "TMDB 5000 · Content-Based · TF-IDF + Cosine Similarity</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### ⚙️  Controls")
    n_recs     = st.slider("Results", 5, 25, 10)
    min_votes  = st.slider("Min. vote count", 10, 500, 50, step=10)
    weighted   = st.toggle("🏆 Blend with vote quality", value=False,
                            help="Weights similarity 65% + Bayesian rating 35%")
    st.markdown("---")
    st.markdown("### 🎭  Genre filter")
    genre_opts = ["All genres"]  # populated after load
    genre_sel  = st.empty()
    st.markdown("---")
    st.markdown("### 📅  Year range")
    yr_slider  = st.empty()
    st.markdown("---")
    st.markdown(
        "<p style='color:#6a6a88;font-size:.72rem'>"
        "Dataset: TMDB 5000 Movies<br>"
        "4,392 films · 2,047 directors<br>"
        "Powered by scikit-learn + Streamlit</p>",
        unsafe_allow_html=True,
    )

df, cb, eda = load_engine()

all_genres  = ["All genres"] + cb.get_all_genres()
genre_pick  = genre_sel.selectbox("Genre", all_genres, label_visibility="collapsed", key="gf")
gf          = None if genre_pick == "All genres" else genre_pick

yr_min, yr_max = int(df[df["year"]>0]["year"].min()), int(df["year"].max())
yr_range = yr_slider.slider("Year", yr_min, yr_max, (1990, yr_max), label_visibility="collapsed")

st.markdown("""
<div style="text-align:center;padding:1.8rem 0 .8rem">
  <h1 style="font-size:3.2rem;margin-bottom:.2rem;letter-spacing:1px">🎬 CineMatch</h1>
  <p style="color:#6a6a88;font-size:1rem;font-family:'Outfit',sans-serif">
    Real TMDB data · 4,392 films · genres · keywords · cast · directors
  </p>
</div>
""", unsafe_allow_html=True)

t_rec, t_eda, t_browse, t_director, t_eval = st.tabs([
    "🔍  Recommend",
    "📊  EDA Dashboard",
    "🎞  Browse",
    "🎬  Directors",
    "🧪  Eval",
])

with t_rec:
    st.markdown("### Find Movies Like…")
    c_in, c_btn = st.columns([5, 1])
    with c_in:
        raw_query = st.text_input("Movie title", placeholder="e.g. Inception, The Dark Knight, Toy Story…",
                                   label_visibility="collapsed", key="search_q")
    with c_btn:
        go_btn = st.button("Search 🎯", use_container_width=True)

    st.markdown("<p style='color:#6a6a88;font-size:.78rem;margin:.4rem 0 .3rem'>Quick picks:</p>",
                unsafe_allow_html=True)
    QP = ["Avatar","The Dark Knight","Toy Story","Inception","The Godfather",
          "Interstellar","Pulp Fiction","The Matrix","Forrest Gump","Parasite"]
    qcols = st.columns(5)
    for i, q in enumerate(QP):
        if qcols[i % 5].button(q, key=f"qp{i}", use_container_width=True):
            raw_query = q; go_btn = True

    if raw_query:
        suggestions = cb.search_titles(raw_query, top=6)
        if suggestions and suggestions[0].lower() != raw_query.lower():
            chosen = st.selectbox("Did you mean?", suggestions, key="sug_box")
            query = chosen
        else:
            query = raw_query

        seed = cb.get_movie(query)
        if seed is None:
            st.warning("🎭 Movie not found — try the auto-complete suggestions above.")
        else:
            cast_list = seed["cast_list"] if isinstance(seed["cast_list"], list) else []
            kw_list   = seed["keywords_list"] if isinstance(seed["keywords_list"], list) else []
            budget_str  = fmt_money(seed["budget"])  if seed["budget"]  > 0 else "N/A"
            revenue_str = fmt_money(seed["revenue"]) if seed["revenue"] > 0 else "N/A"
            runtime_str = f"{int(seed['runtime'])} min" if seed["runtime"] > 0 else "N/A"
            yr_str = f"({int(seed['year'])})" if seed["year"] else ""

            st.markdown(f"""
<div class="seed-card">
  <div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap">
    <h2 style="margin:0">{seed['title']}</h2>
    <span style="color:#6a6a88;font-size:.9rem">{yr_str}</span>
    <span style="color:#c9a84c;font-size:1.1rem">{star_bar(seed['vote_average'])}
      <span style="font-size:.85rem;color:#6a6a88"> {seed['vote_average']:.1f}/10
      ({int(seed['vote_count']):,} votes)</span>
    </span>
  </div>
  <div style="margin:.5rem 0">{genre_pills(seed['genres_str'])}</div>
  <p style="color:#9898b8;font-style:italic;margin:.4rem 0;font-size:.9rem">"{seed['tagline']}"</p>
  <p style="color:#b8b8d0;font-size:.88rem;margin:.4rem 0">{seed['overview'][:280]}{"…" if len(seed['overview'])>280 else ""}</p>
  <div style="margin:.5rem 0">
    {info_chip("🎬 Director", seed['director'])}
    {info_chip("⭐ Cast", ', '.join(cast_list[:3]))}
    {info_chip("⏱", runtime_str)}
    {info_chip("💰 Budget", budget_str)}
    {info_chip("💵 Revenue", revenue_str)}
  </div>
  <div style="margin:.4rem 0">
    {''.join(f'<span style="color:#6a6a88;font-size:.68rem;background:rgba(255,255,255,.04);border-radius:4px;padding:1px 6px;margin:2px;display:inline-block">{k}</span>' for k in kw_list[:8])}
  </div>
</div>
""", unsafe_allow_html=True)

            with st.spinner("Scanning 4,392 films…"):
                recs = cb.recommend(
                    query, n=n_recs, min_votes=min_votes,
                    genre_filter=gf,
                    year_range=yr_range,
                    weighted=weighted,
                )

            if recs.empty:
                st.warning("No results — try relaxing the filters.")
            else:
                sort_col = "final_score" if weighted else "similarity"
                mode_label = "Blended (similarity + vote quality)" if weighted else "Pure Content Similarity"
                st.markdown(f"#### Top {len(recs)} Recommendations — *{mode_label}*")

                for rank, (_, row) in enumerate(recs.iterrows(), 1):
                    yr_lbl = f"({row['year']})" if row["year"] else ""
                    score  = row["final_score"] if weighted else row["similarity"]
                    st.markdown(f"""
<div class="movie-card">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px">
    <div style="flex:1;min-width:200px">
      <span class="rank-badge">#{rank}</span>
      <span style="font-size:1.05rem;font-weight:600;color:#e8e4d8;margin-left:8px">{row['title']}</span>
      <span style="color:#6a6a88;font-size:.82rem"> {yr_lbl}</span>
      <div style="margin:.35rem 0">{genre_pills(row['genres'])}</div>
      <p style="color:#9898b8;font-size:.8rem;margin:.25rem 0;font-style:italic">"{row['tagline']}"</p>
      <p style="color:#8888a8;font-size:.78rem;margin:.2rem 0">{row['overview']}</p>
      <div style="margin:.3rem 0">
        {info_chip("🎬", row['director'])}
        {info_chip("⭐", row['cast'])}
      </div>
    </div>
    <div style="text-align:right;min-width:120px">
      <div style="color:#c9a84c;font-size:1rem">{star_bar(row['vote_average'])}</div>
      <div style="color:#6a6a88;font-size:.78rem">{row['vote_average']}/10 · {row['vote_count']:,} votes</div>
      <div style="margin-top:8px;font-size:.72rem;color:#6a6a88">Match</div>
      <div style="font-size:1.1rem;font-weight:700;color:#c9a84c">{score:.1%}</div>
      {sim_bar(score)}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

                st.markdown("#### 📡 Match Score Distribution")
                fig = go.Figure(go.Bar(
                    x=recs["title"].str[:28],
                    y=recs[sort_col],
                    marker=dict(
                        color=recs[sort_col],
                        colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]],
                        line=dict(width=0),
                    ),
                    text=recs[sort_col].apply(lambda s: f"{s:.1%}"),
                    textposition="outside",
                    textfont=dict(size=10),
                ))
                fig.update_layout(**PT, height=280,
                    margin=dict(l=0,r=0,t=8,b=60),
                    xaxis=dict(tickangle=-35,gridcolor="rgba(100,100,140,.08)"),
                    yaxis=dict(range=[0,1],gridcolor="rgba(100,100,140,.08)",tickformat=".0%"),
                    showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### 🎭 Rating vs Match Score")
                fig2 = go.Figure(go.Scatter(
                    x=recs[sort_col], y=recs["vote_average"],
                    mode="markers+text",
                    text=recs["title"].str[:20],
                    textposition="top center",
                    textfont=dict(size=9, color="#8888a8"),
                    marker=dict(
                        size=recs["vote_count"].apply(lambda v: min(max(v/500,6),22)),
                        color=recs["vote_average"],
                        colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]],
                        line=dict(width=0),
                        showscale=True,
                        colorbar=dict(title="Rating", thickness=10, len=.7),
                    ),
                ))
                fig2.update_layout(**PT, height=380,
                    margin=dict(l=0,r=0,t=8,b=30),
                    xaxis=dict(title="Match Score",tickformat=".0%",gridcolor="rgba(100,100,140,.08)"),
                    yaxis=dict(title="TMDB Rating (/10)",gridcolor="rgba(100,100,140,.08)"),
                )
                st.plotly_chart(fig2, use_container_width=True)

with t_eda:
    st.markdown("### 📊 Exploratory Data Analysis — TMDB 5000")

    k1,k2,k3,k4,k5,k6 = st.columns(6)
    k1.metric("🎬 Movies",    f"{eda['n_movies']:,}")
    k2.metric("🎭 Genres",    f"{eda['n_genres']}")
    k3.metric("🎬 Directors", f"{eda['n_directors']:,}")
    k4.metric("🌍 Languages", f"{eda['n_languages']}")
    k5.metric("⭐ Avg Rating",f"{eda['avg_rating']}/10")
    k6.metric("⏱ Avg Runtime",f"{eda['avg_runtime']} min")
    st.markdown("---")

    r1l, r1r = st.columns(2)

    with r1l:
        st.markdown("#### Genre Distribution")
        gc = pd.Series(eda["genre_counts"]).sort_values().tail(20)
        fig = go.Figure(go.Bar(
            x=gc.values, y=gc.index, orientation="h",
            marker=dict(color=gc.values,
                        colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]]),
        ))
        fig.update_layout(**PT, height=420, margin=dict(l=0,r=0,t=8,b=10),
            xaxis=dict(gridcolor="rgba(100,100,140,.08)"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, use_container_width=True)

    with r1r:
        st.markdown("#### Vote Average Distribution")
        vd  = {k: v for k, v in eda["vote_dist"].items() if v > 0}
        fig = go.Figure(go.Bar(
            x=list(vd.keys()), y=list(vd.values()),
            marker=dict(color="#c9a84c", opacity=.85),
        ))
        fig.update_layout(**PT, height=420, margin=dict(l=0,r=0,t=8,b=60),
            xaxis=dict(tickangle=-55, gridcolor="rgba(100,100,140,.08)", title="Rating Range"),
            yaxis=dict(gridcolor="rgba(100,100,140,.08)", title="Movies"))
        st.plotly_chart(fig, use_container_width=True)

    r2l, r2r = st.columns(2)

    with r2l:
        st.markdown("#### Movies Released per Decade")
        dc = pd.Series(eda["decade_counts"]).sort_index()
        fig = go.Figure(go.Bar(
            x=dc.index, y=dc.values,
            marker=dict(color="#e05252", opacity=.85),
        ))
        fig.update_layout(**PT, height=320, margin=dict(l=0,r=0,t=8,b=10),
            xaxis=dict(gridcolor="rgba(100,100,140,.08)"),
            yaxis=dict(title="Movies", gridcolor="rgba(100,100,140,.08)"))
        st.plotly_chart(fig, use_container_width=True)

    with r2r:
        st.markdown("#### Top Languages")
        lc  = pd.Series(eda["lang_counts"])
        fig = go.Figure(go.Pie(
            labels=lc.index, values=lc.values,
            hole=.45, textinfo="label+percent",
            textfont=dict(size=11),
            marker=dict(
                colors=["#c9a84c","#e05252","#52b0e0","#52e09c","#b052e0",
                         "#e09c52","#529ce0","#e05298","#84e052","#5252e0",
                         "#e0c952","#52e0b0","#c952e0","#e0524a","#4ae052"],
                line=dict(color="#10101c", width=1.5),
            ),
        ))
        fig.update_layout(**PT, height=320, margin=dict(l=0,r=0,t=8,b=10),
            showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 💰 Budget vs Revenue")
    bvr = df[(df["budget"] > 1_000_000) & (df["revenue"] > 1_000_000)].copy()
    bvr["roi"] = bvr["revenue"] / bvr["budget"]
    fig = go.Figure(go.Scatter(
        x=bvr["budget"]/1e6, y=bvr["revenue"]/1e6,
        mode="markers",
        text=bvr["title"],
        marker=dict(
            size=bvr["vote_average"].apply(lambda v: max(v*1.2, 4)),
            color=bvr["roi"],
            colorscale=[[0,"#181826"],[.4,"#e05252"],[.7,"#c9a84c"],[1,"#52e09c"]],
            showscale=True,
            colorbar=dict(title="ROI ×", thickness=10, len=.7),
            opacity=.7,
            line=dict(width=0),
        ),
    ))
    mx = bvr[["budget","revenue"]].max().max() / 1e6
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines",
        line=dict(dash="dash", color="#6a6a88", width=1),
        name="Breakeven", hoverinfo="skip"))
    fig.update_layout(**PT, height=420, margin=dict(l=0,r=0,t=8,b=10),
        xaxis=dict(title="Budget ($M)", gridcolor="rgba(100,100,140,.08)"),
        yaxis=dict(title="Revenue ($M)", gridcolor="rgba(100,100,140,.08)"),
        showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    r3l, r3r = st.columns(2)

    with r3l:
        st.markdown("#### 🏆 Top 10 Rated Films (≥500 votes)")
        tm = eda["top_movies"].copy()
        tm["label"] = tm["title"].str[:30]
        fig = go.Figure(go.Bar(
            x=tm["weighted_rating"], y=tm["label"], orientation="h",
            marker=dict(color="#52b0e0", opacity=.88),
            text=tm["weighted_rating"].round(2), textposition="outside",
        ))
        fig.update_layout(**PT, height=360, margin=dict(l=0,r=20,t=8,b=10),
            xaxis=dict(range=[0,10],title="Weighted Rating",gridcolor="rgba(100,100,140,.08)"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with r3r:
        st.markdown("#### 🔥 Most Popular Films")
        tp = eda["top_popular"].copy()
        tp["label"] = tp["title"].str[:28]
        fig = go.Figure(go.Bar(
            x=tp["popularity"], y=tp["label"], orientation="h",
            marker=dict(color="#b052e0", opacity=.88),
            text=tp["popularity"].round(1), textposition="outside",
        ))
        fig.update_layout(**PT, height=360, margin=dict(l=0,r=20,t=8,b=10),
            xaxis=dict(title="TMDB Popularity",gridcolor="rgba(100,100,140,.08)"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Top keywords
    st.markdown("#### 🏷 Top 25 Keywords")
    kw = pd.Series(eda["top_keywords"]).sort_values()
    fig = go.Figure(go.Bar(
        x=kw.values, y=kw.index, orientation="h",
        marker=dict(color=kw.values,
                    colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]]),
    ))
    fig.update_layout(**PT, height=440, margin=dict(l=0,r=0,t=8,b=10),
        xaxis=dict(title="Frequency",gridcolor="rgba(100,100,140,.08)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, use_container_width=True)

    # Genre co-occurrence heatmap
    st.markdown("#### 🔗 Genre Co-occurrence Heatmap (Top 14)")
    top_g = pd.Series(eda["genre_counts"]).nlargest(14).index.tolist()
    co = pd.DataFrame(0, index=top_g, columns=top_g)
    for g_str in df["genres_str"]:
        gs = [g for g in str(g_str).split("|") if g in top_g]
        for a in gs:
            for b in gs:
                co.loc[a, b] += 1
    np.fill_diagonal(co.values, 0)
    fig = go.Figure(go.Heatmap(
        z=co.values, x=co.columns, y=co.index,
        colorscale=[[0,"#10101c"],[.5,"#c9a84c"],[1,"#f0a500"]],
        showscale=True,
        text=co.values, texttemplate="%{text}",
        textfont=dict(size=9),
    ))
    fig.update_layout(**PT, height=480, margin=dict(l=0,r=0,t=8,b=60),
        xaxis=dict(tickangle=-40))
    st.plotly_chart(fig, use_container_width=True)

    # Rating trend over years
    st.markdown("#### 📈 Average Rating Trend by Year (1980–2017)")
    yr_trend = (
        df[(df["year"] >= 1980) & (df["year"] <= 2017)]
        .groupby("year")
        .agg(avg_rating=("vote_average","mean"), count=("title","count"))
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yr_trend["year"], y=yr_trend["avg_rating"],
        mode="lines+markers", name="Avg Rating",
        line=dict(color="#c9a84c", width=2),
        marker=dict(size=yr_trend["count"].apply(lambda c: min(c/4+4,14)),
                    color="#c9a84c"),
    ))
    fig.update_layout(**PT, height=300, margin=dict(l=0,r=0,t=8,b=10),
        xaxis=dict(title="Year",gridcolor="rgba(100,100,140,.08)"),
        yaxis=dict(title="Avg Rating",gridcolor="rgba(100,100,140,.08)"),
        showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with t_browse:
    st.markdown("### 🎞 Browse All 4,392 Films")

    bc1, bc2, bc3 = st.columns([2,2,2])
    with bc1:
        b_genre = st.selectbox("Genre", ["All"] + cb.get_all_genres(), key="b_g")
    with bc2:
        b_sort  = st.selectbox("Sort by", ["weighted_rating","vote_average","vote_count","popularity","year","title"], key="b_s")
    with bc3:
        b_lang  = st.selectbox("Language", ["All"] + list(df["original_language"].value_counts().head(15).index), key="b_l")

    bc4, bc5 = st.columns([2, 4])
    with bc4:
        b_yr = st.slider("Year range", yr_min, yr_max, (2000, yr_max), key="b_yr")
    with bc5:
        b_search = st.text_input("Search title / director", placeholder="Search…", key="b_q")

    bdf = df.copy()
    if b_genre != "All":
        bdf = bdf[bdf["genres_str"].str.contains(b_genre, case=False, na=False)]
    if b_lang != "All":
        bdf = bdf[bdf["original_language"] == b_lang]
    bdf = bdf[(bdf["year"] >= b_yr[0]) & (bdf["year"] <= b_yr[1])]
    if b_search:
        q = b_search.lower()
        bdf = bdf[
            bdf["title"].str.lower().str.contains(q, regex=False, na=False) |
            bdf["director"].str.lower().str.contains(q, regex=False, na=False)
        ]
    bdf = bdf.sort_values(b_sort, ascending=(b_sort == "title"))

    st.markdown(
        f"<p style='color:#6a6a88'>Showing <b style='color:#c9a84c'>{len(bdf):,}</b> movies</p>",
        unsafe_allow_html=True,
    )

    show = bdf[["title","year","genres_str","director","vote_average","vote_count","weighted_rating","popularity"]].rename(columns={
        "title":"Title","year":"Year","genres_str":"Genres","director":"Director",
        "vote_average":"Rating","vote_count":"Votes","weighted_rating":"W.Rating","popularity":"Popularity"
    }).reset_index(drop=True)
    show["Rating"] = show["Rating"].round(1)
    show["W.Rating"] = show["W.Rating"].round(2)
    show["Popularity"] = show["Popularity"].round(1)

    st.dataframe(show, use_container_width=True, height=520, hide_index=True,
        column_config={
            "Title":      st.column_config.TextColumn(width="large"),
            "Genres":     st.column_config.TextColumn(width="large"),
            "Rating":     st.column_config.NumberColumn(format="%.1f ★"),
            "W.Rating":   st.column_config.NumberColumn(format="%.2f"),
            "Votes":      st.column_config.NumberColumn(format="%d"),
            "Popularity": st.column_config.NumberColumn(format="%.1f"),
        }
    )

    # Rating vs Popularity scatter for filtered set
    if len(bdf) > 1:
        st.markdown("#### Filtered Set — Rating × Popularity")
        sf = bdf[bdf["vote_count"] >= 20].copy()
        fig = px.scatter(sf, x="popularity", y="vote_average",
            hover_name="title", color="weighted_rating",
            color_continuous_scale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]],
            labels={"popularity":"TMDB Popularity","vote_average":"Rating"},
        )
        fig.update_layout(**PT, height=380, margin=dict(l=0,r=0,t=8,b=10),
            coloraxis_colorbar=dict(title="W.Rating", thickness=10))
        fig.update_traces(marker=dict(size=7, line=dict(width=0), opacity=.75))
        st.plotly_chart(fig, use_container_width=True)

with t_director:
    st.markdown("### 🎬 Director Explorer")

    dc1, dc2 = st.columns([3, 1])
    with dc1:
        all_dirs = cb.get_all_directors(top=150)
        dir_pick = st.selectbox("Select a director", all_dirs, key="dir_sel")
    with dc2:
        st.markdown("<br>", unsafe_allow_html=True)
        show_dir_btn = st.button("Load Filmography", use_container_width=True)

    if dir_pick:
        films = cb.director_films(dir_pick)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Films", len(films))
        d2.metric("Avg Rating", f"{films['vote_average'].mean():.1f}/10" if len(films) else "—")
        d3.metric("Best Film", films.iloc[0]["title"][:20] + "…" if len(films) else "—")
        d4.metric("Top Score", f"{films.iloc[0]['weighted_rating']:.2f}" if len(films) else "—")

        if not films.empty:
            # Filmography chart
            st.markdown(f"#### All Films by {dir_pick}")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=films["title"].str[:30], y=films["vote_average"],
                name="Rating", marker=dict(color="#c9a84c", opacity=.85),
                text=films["vote_average"].round(1), textposition="outside",
            ))
            fig.add_trace(go.Scatter(
                x=films["title"].str[:30], y=films["weighted_rating"],
                name="Bayesian Weighted", mode="markers+lines",
                marker=dict(color="#52b0e0", size=8),
                line=dict(color="#52b0e0", dash="dot"),
            ))
            fig.update_layout(**PT, height=360, margin=dict(l=0,r=0,t=8,b=80),
                xaxis=dict(tickangle=-40, gridcolor="rgba(100,100,140,.08)"),
                yaxis=dict(title="Score /10", range=[0,11], gridcolor="rgba(100,100,140,.08)"),
                barmode="overlay", legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)

            # Filmography table
            show_f = films[["title","year","genres_str","vote_average","vote_count","weighted_rating"]].rename(columns={
                "title":"Title","year":"Year","genres_str":"Genres",
                "vote_average":"Rating","vote_count":"Votes","weighted_rating":"W.Rating"
            })
            st.dataframe(show_f, use_container_width=True, height=min(420, len(films)*38+40),
                hide_index=True,
                column_config={
                    "Rating":   st.column_config.NumberColumn(format="%.1f ★"),
                    "W.Rating": st.column_config.NumberColumn(format="%.2f"),
                    "Votes":    st.column_config.NumberColumn(format="%d"),
                }
            )

    # Top 20 most prolific directors
    st.markdown("---")
    st.markdown("#### Top 20 Most Prolific Directors")
    td = pd.Series(eda["top_directors"]).sort_values()
    fig = go.Figure(go.Bar(
        x=td.values, y=td.index, orientation="h",
        marker=dict(color=td.values,
                    colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]]),
        text=td.values, textposition="outside",
    ))
    fig.update_layout(**PT, height=500, margin=dict(l=0,r=30,t=8,b=10),
        xaxis=dict(title="Films",gridcolor="rgba(100,100,140,.08)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with t_eval:
    st.markdown("### 🧪 Qualitative Evaluation — Sample Queries")
    st.markdown(
        "<p style='color:#6a6a88;font-size:.88rem'>"
        "Qualitative evaluation checks whether recommendations <em>make intuitive sense</em> "
        "for known seed films. Since TMDB has no user-level rating history, we use the "
        "content similarity score and expert inspection.</p>",
        unsafe_allow_html=True,
    )

    EVAL_CASES = [
        {
            "seed":   "The Dark Knight",
            "expect": "Dark superhero / crime thrillers",
            "note":   "Expect Batman sequels/prequels, other Nolan films, and gritty crime dramas.",
        },
        {
            "seed":   "Toy Story",
            "expect": "Pixar / animated family films",
            "note":   "Should surface Toy Story 2 & 3, Monsters Inc., Finding Nemo — shared cast/director metadata.",
        },
        {
            "seed":   "The Godfather",
            "expect": "Crime family epics / mob dramas",
            "note":   "Godfather Part II should rank #1; Goodfellas, Scarface, Casino expected.",
        },
        {
            "seed":   "Inception",
            "expect": "Sci-fi / mind-bending thrillers",
            "note":   "Interstellar, The Prestige (same director) should rank high alongside Matrix-style cerebral sci-fi.",
        },
        {
            "seed":   "Avengers: Age of Ultron",
            "expect": "MCU / superhero ensemble films",
            "note":   "Other Avengers films, Iron Man, Captain America expected — shared cast dominates.",
        },
        {
            "seed":   "Titanic",
            "expect": "Romance / historical drama / James Cameron",
            "note":   "Avatar (same director) should appear; historical epics, romance dramas expected.",
        },
    ]

    for qi, case in enumerate(EVAL_CASES):
        with st.expander(f"Query {qi+1}: '{case['seed']}'  →  {case['expect']}"):
            recs = cb.recommend(case["seed"], n=8, min_votes=20)
            seed_m = cb.get_movie(case["seed"])
            st.markdown(
                f"<p style='color:#6a6a88;font-size:.82rem;font-style:italic'>💡 {case['note']}</p>",
                unsafe_allow_html=True,
            )
            if recs.empty:
                st.warning("No results.")
                continue

            # Mini bar chart
            fig = go.Figure(go.Bar(
                x=recs["title"].str[:28], y=recs["similarity"],
                marker=dict(color=recs["similarity"],
                            colorscale=[[0,"#181826"],[.5,"#c9a84c"],[1,"#f0a500"]]),
                text=recs["similarity"].apply(lambda s: f"{s:.1%}"),
                textposition="outside", textfont=dict(size=9),
            ))
            fig.update_layout(**PT, height=220, margin=dict(l=0,r=0,t=4,b=60),
                xaxis=dict(tickangle=-35, gridcolor="rgba(0,0,0,0)"),
                yaxis=dict(range=[0,1], gridcolor="rgba(100,100,140,.08)", tickformat=".0%"),
                showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key=f"ev_{qi}")

            # Result table
            for _, row in recs.iterrows():
                sc1, sc2, sc3, sc4 = st.columns([3, 2, 1, 1])
                with sc1:
                    yr = f"({row['year']})" if row["year"] else ""
                    st.markdown(f"**{row['title']}** <span style='color:#6a6a88;font-size:.78rem'>{yr}</span>",
                                unsafe_allow_html=True)
                    st.markdown(genre_pills(row["genres"]), unsafe_allow_html=True)
                with sc2:
                    st.markdown(
                        f"<span style='color:#c9a84c'>{star_bar(row['vote_average'])}</span> "
                        f"<span style='color:#6a6a88;font-size:.78rem'>{row['vote_average']}/10</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🎬 {row['director']}")
                with sc3:
                    st.markdown(
                        f"<div style='text-align:center'>"
                        f"<div style='font-size:.68rem;color:#6a6a88'>Match</div>"
                        f"<div style='font-weight:700;color:#c9a84c'>{row['similarity']:.1%}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with sc4:
                    st.metric("Votes", f"{row['vote_count']:,}", label_visibility="collapsed")
                st.markdown("<hr style='margin:4px 0;border-color:rgba(100,100,140,.1)'>",
                            unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔬 How It Works")
    with st.expander("Step-by-step: TF-IDF Content-Based Filtering"):
        st.markdown("""
**1. Feature Engineering — the "Soup"**
```python
soup = (genres × 2)  +  title_keywords  +  top5_cast  +  director  +  overview_text
```
Genres are doubled to give them extra weight in the TF-IDF matrix.
Cast and director names have spaces stripped so *"James Cameron"* becomes `jamescameron` —
ensuring it's treated as one token, not two separate common words.

**2. TF-IDF Vectorisation**
```python
TfidfVectorizer(ngram_range=(1,2), max_features=20_000, sublinear_tf=True)
```
- **TF-IDF** weights rare-but-meaningful terms (e.g. `sciencefiction samworthington`)
  higher than common words.
- **Bigrams** capture phrases like `"science fiction"` or `"crime drama"`.
- **sublinear_tf** (`log(1+tf)`) dampens high-frequency term dominance.

**3. Cosine Similarity Matrix**
```python
sim_matrix = cosine_similarity(tfidf_matrix)   # shape: (4392 × 4392)
```
For any two movies A, B:  
$$\\text{cos}(A, B) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|}$$  
Score of **1.0** = identical feature profiles. **0.0** = nothing in common.

**4. Ranking & Filtering**
The seed movie's row is extracted from `sim_matrix`, sorted descending.
Optional filters (genre, year range, min votes) are applied post-sort.

**5. Bayesian Weighted Mode (optional)**
$$\\text{score} = 0.65 \\times \\text{cos\\_sim} + 0.35 \\times \\frac{\\text{weighted\\_rating}}{10}$$
where weighted_rating uses the IMDB-style Bayesian formula to shrink low-vote movies toward the mean.

**Strengths**: No cold-start; instant for any movie in the catalogue; explainable.  
**Weaknesses**: Bounded by metadata richness; can't capture latent user taste patterns.
        """)

    with st.expander("Evaluation methodology & limitations"):
        st.markdown("""
| Aspect | Detail |
|---|---|
| **Method** | Qualitative inspection — human judgment on 6 representative seed movies |
| **Dataset** | TMDB 5000 movies, aggregated public ratings (no individual user histories) |
| **Why no offline metrics?** | Precision@K / NDCG require held-out user interaction logs (e.g. MovieLens) |
| **Observation** | Franchise films (same director/cast) dominate high-similarity slots — expected |
| **Limitation** | Similarity ≠ quality; a high-sim result may be a poor sequel |
| **Improvement areas** | Add plot embedding (BERT), user feedback loop, A/B testing |
        """)