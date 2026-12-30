"""Gauss peak fit + Plotly figure for the /gauss tab."""
import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

DEFAULTS = dict(
    g_n="3", g_wl="260,280", g_q="", g_shift_window="100", g_scale_tol="0.05",
    g_uv_weight="1", g_show_wl="280", g_xmin="0", g_xmax="3000",
    g_file="gauss_fit.json",
)
CHECKS = dict(g_baseline=False, g_tau=True, g_align=True, g_scale=False,
              g_apply=False, g_components=True, g_rg=True, g_minutes=False)


def parse_wl(text):
    """'280', '260,280' or '260-300' -> list of ints."""
    out = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def parse_q(text):
    """'' -> I0 from autorg, '0.1' -> one q, '0.01,0.2' -> q range."""
    q = [float(x) for x in text.split(",") if x.strip()]
    if len(q) > 2:
        raise ValueError("SAXS q: leave empty, or give q or qmin,qmax")
    return None if not q else q[0] if len(q) == 1 else tuple(q)


def run_fit(cm, v, checks):
    n = int(v["g_n"])
    if n < 1:
        raise ValueError("Number of peaks must be at least 1")
    fit = cm.fit_gauss_peaks(
        n, wl=parse_wl(v["g_wl"]), q=parse_q(v["g_q"]),
        baseline=checks["g_baseline"], with_tau=checks["g_tau"],
        fit_alignment=checks["g_align"], fit_scale=checks["g_scale"],
        shift_window=float(v["g_shift_window"]),
        scale_tol=float(v["g_scale_tol"]),
        uv_weight=float(v["g_uv_weight"]),
        apply=checks["g_apply"])
    fit["ms"] = dict(sequis=[m.seqi for m in cm.saxs_list])  # for load_gauss_peaks

    if checks["g_apply"] and checks["g_align"]:
        cm.reload_saxs()  # SAXS is now on the UV time axis
        t = (np.asarray(fit["saxs"]["time"]) - fit["shift"]) / fit["scale"]
        fit["saxs"]["time"] = t
        fit["saxs"]["data"].index = t
        fit["saxs"]["fit"].index = t
        fit.update(scale=1.0, shift=0.0, centers_saxs=fit["centers"],
                   sigmas_saxs=fit["sigmas"], taus_saxs=fit["taus"])
    return fit


def figure(cm, fit, v, checks):
    saxs, uv = fit["saxs"], fit["uv"]
    unit = 60 if checks["g_minutes"] else 1
    # everything is drawn in UV time
    t_x = (np.asarray(saxs["time"]) - fit["shift"]) / fit["scale"] / unit
    t_u = np.asarray(uv["time"]) / unit

    ch = saxs["data"].columns[0]
    k_wl = int(np.argmin(np.abs(uv["wl"] - float(v["g_show_wl"]))))
    col = uv["data"].columns[k_wl]

    fig = make_subplots(
        rows=3, cols=1, vertical_spacing=0.09, row_heights=[0.37, 0.37, 0.26],
        specs=[[{"secondary_y": True}], [{}], [{}]],
        subplot_titles=(f"SAXS {ch}", f"UV {col}", "Peak spectra (normalized)"))

    for row, t, block, name in ((1, t_x, saxs, ch), (2, t_u, uv, col)):
        fig.add_trace(go.Scatter(
            x=t, y=block["data"][name], mode="markers", name="data",
            marker=dict(size=4, color="#999"), showlegend=False), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=t, y=block["fit"][name], name="total fit", legendgroup="total",
            showlegend=row == 1, line=dict(color="black")), row=row, col=1)

    colors = qualitative.Plotly
    for i, peak in enumerate(uv["amplitudes"].columns):
        style = dict(name=f"P{i} ({fit['centers'][i] / unit:.4g})",
                     legendgroup=peak, line=dict(color=colors[i % len(colors)]))
        if checks["g_components"]:
            fig.add_trace(go.Scatter(x=t_x, y=saxs["peaks"][ch][peak], **style),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=t_u, y=uv["peaks"][col][peak],
                                     showlegend=False, **style), row=2, col=1)
        amp = uv["amplitudes"][peak].to_numpy()
        fig.add_trace(go.Scatter(
            x=uv["wl"], y=amp / (amp.max() or 1), mode="lines+markers",
            showlegend=not checks["g_components"], **style), row=3, col=1)

    if checks["g_rg"]:
        df = cm.load_autorg()
        ok = np.isfinite(df.Rg) & (df.I0 > 0.1 * np.nanmax(df.I0))
        t = (df.time[ok] - fit["shift"]) / fit["scale"] / unit
        fig.add_trace(go.Scatter(
            x=t, y=df.Rg[ok], mode="markers", name="Rg (autorg)",
            marker=dict(size=4, color="green")), row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Rg (Å)", showgrid=False,
                         row=1, col=1, secondary_y=True)

    xmin, xmax = float(v["g_xmin"]), float(v["g_xmax"])
    if xmax > xmin:
        fig.update_xaxes(range=[xmin / unit, xmax / unit], row=1, col=1)
        fig.update_xaxes(range=[xmin / unit, xmax / unit], row=2, col=1)
    fig.update_xaxes(matches="x", row=2, col=1)  # zoom both elutions together
    fig.update_xaxes(title_text="UV time (min)" if unit == 60 else "UV time (s)",
                     row=2, col=1)
    fig.update_xaxes(title_text="Wavelength (nm)", row=3, col=1)
    fig.update_layout(height=850, margin=dict(l=60, r=20, t=40, b=40))
    return fig.to_html(full_html=False, include_plotlyjs=False)
