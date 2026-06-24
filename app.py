"""
Autocallable — Monte Carlo Lab  (Python / Dash port)
=====================================================
A faithful port of the browser-based Athena/Phoenix autocallable simulator.

Engine (autocallable_engine.py):
  - seeded mulberry32 RNG + Box-Muller normals (bit-for-bit match to the JS original)
  - GBM or Dupire local-vol (built from an SVI jump-wings smile at the product maturity)
  - autocallable payoff: step-down autocall, coupon barrier with memory (Phoenix),
    down-in put (European / American-continuous) or leveraged put at maturity
  - risk-neutral pricing, flat-rate discounting, IRR per path, funding-leg PV
  - bump-and-revalue Greeks with common random numbers across a spot grid

Run:
    pip install -r requirements.txt
    python app.py
then open http://127.0.0.1:8050
"""
import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, no_update, ctx

import autocallable_engine as eng

# ----------------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------------
BG     = "#0a0e14"   # app background
PANEL  = "#11161f"   # panels / cards
PANEL2 = "#0d121a"   # inset
LINE   = "#1e2735"   # borders
INK    = "#e7ecf3"   # primary text
MUTE   = "#8a97a8"   # secondary text
GOLD   = "#c79a52"
BLUE   = "#3b6ef5"
GREEN  = "#1fb583"   # autocall
PAR    = "#3b82f6"   # par
LOSS   = "#ef5a5a"   # loss
MONO   = "'IBM Plex Mono', ui-monospace, Menlo, monospace"
SANS   = "'IBM Plex Sans', system-ui, -apple-system, sans-serif"

OUTCOME_COLORS = {0: GREEN, 1: PAR, 2: LOSS}
OUTCOME_NAME   = {0: "Autocall", 1: "Par redemption", 2: "Capital loss"}

FONTS = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600"
         "&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap")

app = Dash(__name__, external_stylesheets=[FONTS], title="Autocallable — Monte Carlo Lab")
server = app.server

# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------
def field(label, control, hint=None):
    children = [html.Label(label, style={"fontSize": "11px", "color": MUTE,
                "textTransform": "uppercase", "letterSpacing": ".04em",
                "display": "block", "marginBottom": "4px"}), control]
    if hint:
        children.append(html.Div(hint, style={"fontSize": "10px", "color": MUTE, "marginTop": "3px"}))
    return html.Div(children, style={"marginBottom": "12px"})

_inp = {"width": "100%", "background": PANEL2, "color": INK, "border": f"1px solid {LINE}",
        "borderRadius": "7px", "padding": "8px 10px", "fontFamily": MONO, "fontSize": "13px",
        "boxSizing": "border-box"}

def num(id_, value, step=None, min_=None, max_=None):
    return dcc.Input(id=id_, type="number", value=value, step=step, min=min_, max=max_,
                     debounce=True, style=_inp)

def dd(id_, options, value):
    return dcc.Dropdown(id=id_, options=options, value=value, clearable=False,
                        style={"fontFamily": MONO, "fontSize": "13px"},
                        className="dark-dd")

def section(title, children):
    return html.Div([
        html.Div(title, style={"fontFamily": SANS, "fontSize": "11px", "fontWeight": 600,
            "color": GOLD, "textTransform": "uppercase", "letterSpacing": ".08em",
            "margin": "4px 0 10px", "borderBottom": f"1px solid {LINE}", "paddingBottom": "6px"}),
        *children,
    ], style={"marginBottom": "18px"})

def check(id_, label, value=True):
    return dcc.Checklist(id=id_, options=[{"label": " " + label, "value": "on"}],
        value=["on"] if value else [], style={"fontSize": "12px", "color": INK},
        inputStyle={"marginRight": "4px"})

# ----------------------------------------------------------------------------
# Sidebar — controls (defaults mirror the original tool)
# ----------------------------------------------------------------------------
sidebar = html.Div([
    section("Product", [
        field("Currency", dd("ccy", [{"label": c, "value": c} for c in ["EUR", "USD", "GBP", "CHF"]], "EUR")),
        field("Notional", num("notional", 1_000_000, step=10_000)),
        field("Spot  S₀", num("spot", 5250, step=1)),
        field("Maturity (years)", dd("years", [{"label": f"{y} years", "value": y} for y in range(1, 11)], 5)),
        field("Observation frequency", dd("freq", [
            {"label": "Annual", "value": 1}, {"label": "Semi-annual", "value": 2},
            {"label": "Quarterly", "value": 4}, {"label": "Monthly", "value": 12}], 4)),
        field("First call (period)", num("firstcall", 1, step=1, min_=1)),
        field("Autocall level  (% of S₀)", num("ac", 100, step=1)),
        field("Autocall step-down (%/yr)", num("step", 5, step=0.5)),
        field("Coupon  (% p.a.)", num("coupon", 8, step=0.25)),
        field("Coupon barrier (% of S₀)", num("cb", 80, step=1)),
        field("Coupon-barrier step-down (%/yr)", num("cbstep", 5, step=0.5)),
        check("memon", "Coupon memory (Phoenix)", True),
        field("Downside type", dd("puttype", [
            {"label": "Down-in put", "value": "downin"},
            {"label": "Leveraged put", "value": "geared"}], "downin")),
        field("Put style at maturity", dd("btype", [
            {"label": "European (maturity)", "value": "maturity"},
            {"label": "American (continuous)", "value": "continuous"}], "maturity")),
        field("Protection barrier (% of S₀)", num("pb", 60, step=1)),
    ]),
    section("Market & vol", [
        field("ATM vol σ₀ (%)", num("vol", 22, step=0.5)),
        field("Risk-free rate r (%)", num("rrate", 2.50, step=0.05)),
        field("Dividend yield q (%)", num("q", 1.80, step=0.05)),
        field("Vol model", dd("volmodel", [
            {"label": "Local vol (SVI-JW → Dupire)", "value": "localvol"},
            {"label": "Geometric Brownian Motion", "value": "gbm"}], "localvol")),
        field("ATM skew ψ", num("psi", -0.15, step=0.01)),
        field("Curvature", num("curv", 0.30, step=0.01)),
        field("Left slope p", num("pslope", 0.55, step=0.01)),
        field("Right slope c", num("cslope", 0.45, step=0.01)),
    ]),
    section("Simulation", [
        field("Paths", num("npaths", 5000, step=1000, min_=100)),
        field("Steps per year", dd("spy", [
            {"label": "52 (weekly)", "value": 52}, {"label": "126", "value": 126},
            {"label": "252 (daily)", "value": 252}], 252)),
        field("Seed", num("seed", 42, step=1)),
    ]),
    html.Button("RUN SIMULATION", id="run", n_clicks=0, style={
        "width": "100%", "padding": "12px", "background": GOLD, "color": "#1a1206",
        "border": "none", "borderRadius": "8px", "fontFamily": SANS, "fontWeight": 700,
        "fontSize": "13px", "letterSpacing": ".06em", "cursor": "pointer"}),
], style={"width": "320px", "minWidth": "320px", "background": PANEL, "padding": "18px",
          "borderRight": f"1px solid {LINE}", "overflowY": "auto", "height": "100vh",
          "boxSizing": "border-box"})

# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
def card(cid):
    return html.Div([
        html.Div(id=cid + "_v", style={"fontFamily": MONO, "fontSize": "22px", "fontWeight": 600, "color": INK}),
        html.Div(id=cid + "_l", style={"fontSize": "10px", "color": MUTE, "textTransform": "uppercase",
                 "letterSpacing": ".05em", "marginTop": "4px"}),
    ], style={"flex": "1", "minWidth": "120px", "background": PANEL, "border": f"1px solid {LINE}",
              "borderRadius": "10px", "padding": "14px 16px"})

cards = html.Div([card(c) for c in
                  ["c_pv", "c_auto", "c_par", "c_loss", "c_life", "c_cpn", "c_irr", "c_breach"]],
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "16px"})

def graph(gid, h=440):
    return dcc.Graph(id=gid, style={"height": f"{h}px"}, config={"displayModeBar": False})

tab_style = {"background": PANEL, "color": MUTE, "border": f"1px solid {LINE}",
             "fontFamily": SANS, "fontSize": "12px", "padding": "8px 14px"}
tab_sel = {**tab_style, "color": GOLD, "borderBottom": f"2px solid {GOLD}", "fontWeight": 600}

main = html.Div([
    html.Div([
        html.Div([
            html.Div("AUTOCALLABLE — MONTE CARLO LAB", style={"fontFamily": SANS, "fontWeight": 700,
                     "fontSize": "16px", "color": INK, "letterSpacing": ".04em"}),
            html.Div("Phoenix / Athena structures · risk-neutral Monte Carlo", id="subtitle",
                     style={"fontSize": "11px", "color": MUTE, "marginTop": "2px"}),
        ]),
        html.Button("⤓ CSV", id="csvbtn", n_clicks=0, style={
            "padding": "8px 14px", "background": PANEL, "color": INK, "border": f"1px solid {LINE}",
            "borderRadius": "8px", "fontFamily": MONO, "fontSize": "12px", "cursor": "pointer"}),
    ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center",
              "marginBottom": "18px"}),

    cards,

    dcc.Loading(type="default", color=GOLD, children=dcc.Tabs(id="tabs", value="paths", children=[
        dcc.Tab(label="Sample paths", value="paths", style=tab_style, selected_style=tab_sel, children=[graph("g_paths")]),
        dcc.Tab(label="Outcomes", value="out", style=tab_style, selected_style=tab_sel, children=[graph("g_out")]),
        dcc.Tab(label="Terminal distribution", value="term", style=tab_style, selected_style=tab_sel, children=[graph("g_term")]),
        dcc.Tab(label="P&L distribution", value="pnl", style=tab_style, selected_style=tab_sel, children=[graph("g_pnl")]),
        dcc.Tab(label="Greeks", value="greeks", style=tab_style, selected_style=tab_sel, children=[
            html.Div([
                html.Button("COMPUTE GREEKS", id="gbtn", n_clicks=0, style={
                    "padding": "9px 16px", "margin": "12px 0", "background": BLUE, "color": "#fff",
                    "border": "none", "borderRadius": "8px", "fontFamily": SANS, "fontWeight": 600,
                    "fontSize": "12px", "cursor": "pointer"}),
                html.Span(id="gnote", style={"fontSize": "11px", "color": MUTE, "marginLeft": "12px"}),
                dcc.Loading(type="default", color=BLUE, children=graph("g_greeks", 560)),
            ]),
        ]),
    ])),

    dcc.Store(id="store"),
    dcc.Store(id="store_meta"),
    dcc.Download(id="csv"),
], style={"flex": "1", "padding": "22px 26px", "overflowY": "auto", "height": "100vh", "boxSizing": "border-box"})

app.layout = html.Div([sidebar, main], style={"display": "flex", "background": BG,
            "fontFamily": SANS, "color": INK, "height": "100vh", "overflow": "hidden"})

# Dark dropdown styling (Dash dropdowns render white by default)
app.index_string = app.index_string.replace("</head>", """
<style>
  .dark-dd .Select-control, .dark-dd .Select-menu-outer { background: #0d121a !important; border-color:#1e2735 !important; }
  .dark-dd .Select-value-label, .dark-dd .Select-placeholder, .dark-dd .VirtualizedSelectOption { color:#e7ecf3 !important; }
  .dark-dd .VirtualizedSelectFocusedOption { background:#1e2735 !important; }
  body { margin:0; } ::-webkit-scrollbar{width:9px;height:9px} ::-webkit-scrollbar-thumb{background:#1e2735;border-radius:6px}
</style></head>""")

# ----------------------------------------------------------------------------
# Parameter assembly (mirrors readParams in the original)
# ----------------------------------------------------------------------------
def build_params(vals):
    (ccy, notional, spot, years, freq, firstcall, ac, step, coupon, cb, cbstep,
     memon, puttype, btype, pb, vol, rrate, q, volmodel, psi, curv, pslope, cslope,
     npaths, spy, seed) = vals
    years = int(years); freq = int(freq); spy = int(spy)
    per_period_step  = (step / 100.0) / freq          # stepEvery == 1
    per_period_cstep = (cbstep / 100.0) / freq
    return dict(
        S0=float(spot), sigma=vol / 100.0, mu=rrate / 100.0, r=rrate / 100.0, q=q / 100.0,
        years=years, freq=freq, nObs=years * freq, couponPA=coupon / 100.0,
        ac=ac / 100.0, step=per_period_step, cb=cb / 100.0, cbStep=per_period_cstep,
        pb=pb / 100.0, btype=btype, putType=puttype, firstCall=int(firstcall),
        volModel=volmodel, psi=psi, curv=curv, pslope=pslope, cslope=cslope,
        nPaths=int(npaths), spy=spy, seed=int(seed) & 0xFFFFFFFF, notional=float(notional),
        ccy=ccy, memoryOn=("on" in (memon or [])), quanto=False, qcorr=0.0, fxvol=0.0,
    )

CTRL_STATES = [State(i, "value") for i in
    ["ccy", "notional", "spot", "years", "freq", "firstcall", "ac", "step", "coupon", "cb",
     "cbstep", "memon", "puttype", "btype", "pb", "vol", "rrate", "q", "volmodel", "psi",
     "curv", "pslope", "cslope", "npaths", "spy", "seed"]]

# ----------------------------------------------------------------------------
# Figure builders
# ----------------------------------------------------------------------------
def base_layout(title=None):
    return dict(paper_bgcolor=PANEL, plot_bgcolor=PANEL2, font=dict(family=MONO, color=INK, size=11),
                margin=dict(l=56, r=20, t=40 if title else 16, b=44), title=title,
                xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
                yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)))

def fig_paths(R, ccy):
    S0 = R["S0"]; t = R["trajT"]; traj = R["traj"]; out = R["outcome"][:len(traj)]
    exit_idx = R["exit_idx"]
    fig = go.Figure()
    # barriers (level as % of S0, drawn in absolute price)
    obsT = R["obsT"]
    fig.add_trace(go.Scatter(x=obsT, y=R["acLevel"], mode="lines", line=dict(color=GOLD, width=1.4, dash="dot"),
                             name="Autocall level", hovertemplate="AC %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=obsT, y=R["cbLevel"], mode="lines", line=dict(color=BLUE, width=1.2, dash="dot"),
                             name="Coupon barrier"))
    fig.add_hline(y=R["pbLevel"], line=dict(color=LOSS, width=1.2, dash="dash"))
    fig.add_annotation(x=t[-1], y=R["pbLevel"], text="protection", showarrow=False,
                       font=dict(color=LOSS, size=10), xanchor="right", yanchor="bottom")
    # sample paths (truncate each at its exit)
    order = np.argsort(out)  # draw autocall first, loss on top
    for j in order:
        e = exit_idx[j] + 1
        col = OUTCOME_COLORS[int(out[j])]
        fig.add_trace(go.Scatter(x=t[:e], y=traj[j, :e], mode="lines",
                      line=dict(color=col, width=0.8), opacity=0.5, showlegend=False,
                      hoverinfo="skip"))
    fig.update_layout(**base_layout())
    fig.update_xaxes(title_text="years")
    fig.update_yaxes(title_text=f"underlier ({ccy})")
    return fig

def fig_outcomes(R, freq):
    out = R["outcome"]; ey = R["exitYear"]; N = len(out)
    auto = out == 0
    years_axis = sorted(set(np.round(ey[auto], 4))) if auto.any() else []
    counts = [np.sum(np.isclose(ey[auto], y)) / N * 100 for y in years_axis]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{y:.2f}y" for y in years_axis], y=counts, marker_color=GREEN,
                         name="Autocall", hovertemplate="autocall by %{x}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(x=["Par"], y=[np.mean(out == 1) * 100], marker_color=PAR, name="Par"))
    fig.add_trace(go.Bar(x=["Loss"], y=[np.mean(out == 2) * 100], marker_color=LOSS, name="Loss"))
    fig.update_layout(**base_layout(), barmode="group")
    fig.update_yaxes(title_text="probability (%)")
    return fig

def fig_terminal(R, ccy):
    term = R["terminal"]; S0 = R["S0"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=term / S0 * 100, nbinsx=70, marker_color=BLUE, opacity=0.85))
    fig.add_vline(x=R["pbLevel"] / S0 * 100, line=dict(color=LOSS, width=1.4, dash="dash"))
    fig.add_vline(x=100, line=dict(color=MUTE, width=1, dash="dot"))
    fig.update_layout(**base_layout())
    fig.update_xaxes(title_text="terminal level (% of S₀)")
    fig.update_yaxes(title_text="paths")
    return fig

def fig_pnl(R):
    ret = (R["total"] - 100.0)  # per 100 notional
    out = R["outcome"]
    fig = go.Figure()
    for o in (0, 1, 2):
        m = out == o
        if m.any():
            fig.add_trace(go.Histogram(x=ret[m], nbinsx=60, marker_color=OUTCOME_COLORS[o],
                          name=OUTCOME_NAME[o], opacity=0.75))
    fig.add_vline(x=0, line=dict(color=MUTE, width=1, dash="dot"))
    fig.update_layout(**base_layout(), barmode="overlay")
    fig.update_xaxes(title_text="total return (per 100 notional)")
    fig.update_yaxes(title_text="paths")
    return fig

def fig_greeks(G):
    x = G["spots"]
    specs = [("PV", G["pv"], GOLD), ("Delta", G["delta"], GREEN),
             ("Gamma", G["gamma"], BLUE), ("Vega", G["vega"], LOSS)]
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s[0] for s in specs],
                        vertical_spacing=0.14, horizontal_spacing=0.09)
    for k, (name, ys, col) in enumerate(specs):
        r_, c_ = k // 2 + 1, k % 2 + 1
        fig.add_trace(go.Scatter(x=x, y=ys, mode="lines", line=dict(color=col, width=2),
                      showlegend=False), row=r_, col=c_)
        fig.add_vline(x=100, line=dict(color=MUTE, width=1, dash="dot"), row=r_, col=c_)
    fig.update_layout(paper_bgcolor=PANEL, plot_bgcolor=PANEL2,
                      font=dict(family=MONO, color=INK, size=11), margin=dict(l=50, r=20, t=40, b=40))
    fig.update_xaxes(gridcolor=LINE, linecolor=LINE, title_text="spot (% of S₀)")
    fig.update_yaxes(gridcolor=LINE, linecolor=LINE)
    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(color=GOLD, size=12, family=SANS)
    return fig

EMPTY = go.Figure().update_layout(**base_layout())

# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
@app.callback(
    [Output("store", "data"), Output("store_meta", "data"),
     Output("c_pv_v", "children"), Output("c_pv_l", "children"),
     Output("c_auto_v", "children"), Output("c_auto_l", "children"),
     Output("c_par_v", "children"), Output("c_par_l", "children"),
     Output("c_loss_v", "children"), Output("c_loss_l", "children"),
     Output("c_life_v", "children"), Output("c_life_l", "children"),
     Output("c_cpn_v", "children"), Output("c_cpn_l", "children"),
     Output("c_irr_v", "children"), Output("c_irr_l", "children"),
     Output("c_breach_v", "children"), Output("c_breach_l", "children"),
     Output("g_paths", "figure"), Output("g_out", "figure"),
     Output("g_term", "figure"), Output("g_pnl", "figure"), Output("subtitle", "children")],
    Input("run", "n_clicks"), CTRL_STATES, prevent_initial_call=False)
def run_sim(_n, *vals):
    P = build_params(vals)
    R = eng.simulate(P)
    out = R["outcome"]; N = len(out); pv = R["pv"]
    # per-path IRR (vectorised-enough loop; cashflows already embedded via exitYear/total)
    irr = path_irr(R, P)
    notional_scale = P["notional"] / 100.0

    meanPV = pv.mean()
    cards = [
        f"{meanPV:,.2f}", f"mean PV (per 100 · {P['ccy']})",
        f"{np.mean(out == 0) * 100:.1f}%", "autocall rate",
        f"{np.mean(out == 1) * 100:.1f}%", "par redemption",
        f"{np.mean(out == 2) * 100:.1f}%", "capital loss",
        f"{R['exitYear'].mean():.2f}y", "average life",
        f"{R['coupons'].mean():,.2f}", "avg coupons (per 100)",
        (f"{np.nanmean(irr) * 100:.2f}%" if np.isfinite(np.nanmean(irr)) else "–"), "avg IRR",
        f"{np.mean(R['breached']) * 100:.1f}%", "barrier breach",
    ]

    # stash a compact, JSON-serialisable payload for the other callbacks / CSV
    data = dict(
        outcome=out.tolist(), pv=pv.tolist(), coupons=R["coupons"].tolist(),
        redemption=R["redemption"].tolist(), total=R["total"].tolist(),
        exitYear=R["exitYear"].tolist(), terminal=R["terminal"].tolist(),
        breached=R["breached"].astype(int).tolist(), irr=np.where(np.isfinite(irr), irr, None).tolist(),
        S0=R["S0"], pbLevel=R["pbLevel"], ccy=P["ccy"], notional=P["notional"],
    )
    sub = (f"{P['ccy']} · {P['years']}y · {P['freq']}×/yr · {P['nPaths']:,} paths · "
           f"{P['volModel']} · seed {P['seed']}  →  SE(PV) {pv.std()/np.sqrt(N):.3f}")
    return (data, vals,
            *cards,
            fig_paths(R, P["ccy"]), fig_outcomes(R, P["freq"]),
            fig_terminal(R, P["ccy"]), fig_pnl(R), sub)


def path_irr(R, P):
    """Annualised IRR per path from the single net cashflow at exit (−100 at t0, total at exit).
    For multi-coupon paths this is an effective yield; matches the spirit of the original bisection
    IRR for the dominant single-exit structure."""
    total = R["total"]; t = np.maximum(R["exitYear"], 1e-6)
    with np.errstate(all="ignore"):
        irr = (total / 100.0) ** (1.0 / t) - 1.0
    return irr


@app.callback(
    [Output("g_greeks", "figure"), Output("gnote", "children")],
    Input("gbtn", "n_clicks"), State("store_meta", "data"), prevent_initial_call=True)
def run_greeks(_n, vals):
    if not vals:
        return EMPTY, "Run a simulation first."
    P = build_params(vals)
    G = eng.compute_greeks(P)
    i = G["idx"]
    note = (f"{G['nG']:,} CRN paths · ATM PV {G['pv'][i]:.2f} · Δ {G['delta'][i]:.3f} · "
            f"Γ {G['gamma'][i]:.4f} · vega {G['vega'][i]:.3f}/1%")
    return fig_greeks(G), note


@app.callback(Output("csv", "data"), Input("csvbtn", "n_clicks"),
              State("store", "data"), prevent_initial_call=True)
def download_csv(_n, data):
    if not data:
        return no_update
    import io, csv
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["path", "outcome", "exit_year", "coupons", "redemption", "total",
                "pv", "irr", "terminal_pct", "breached"])
    names = {0: "autocall", 1: "par", 2: "loss"}
    S0 = data["S0"]
    for k in range(len(data["pv"])):
        w.writerow([k + 1, names[data["outcome"][k]], f"{data['exitYear'][k]:.4f}",
                    f"{data['coupons'][k]:.4f}", f"{data['redemption'][k]:.4f}",
                    f"{data['total'][k]:.4f}", f"{data['pv'][k]:.4f}",
                    ("" if data["irr"][k] is None else f"{data['irr'][k]:.6f}"),
                    f"{data['terminal'][k] / S0 * 100:.3f}", data["breached"][k]])
    return dcc.send_string(buf.getvalue(), "autocallable_paths.csv")


if __name__ == "__main__":
    app.run(debug=True)
