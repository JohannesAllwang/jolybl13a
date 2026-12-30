"""SEC-SAXS / UV overview: FastAPI + htmx + Tailwind.

  pip install fastapi uvicorn python-multipart
  SEC_DATA_ROOT=/path/to/data uvicorn app:app --host 127.0.0.1 --port 8000
"""
import base64, io, os, shutil, threading, traceback
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from jinja2 import Environment, FileSystemLoader
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version

from jolysec.sas.CoupledMeasurement import CoupledMeasurement, ms_from_folder
from jolysec.uv.onlineUV import onlineUV
from jolysec.sas.SEC_SWAXS import SEC_SWAXS
from jolybl13a.sas.biosaxs13A import biosaxs13A

ROOT = Path(os.environ.get("SEC_DATA_ROOT", ".")).resolve()
CONSOLE = os.environ.get("SEC_CONSOLE") == "1"  # runs arbitrary Python!
HOSTS = os.environ.get("SEC_HOSTS", "localhost,127.0.0.1").split(",")

# One shared session: run uvicorn with a single worker.
state = SEC_SWAXS(CM=CoupledMeasurement([], None, None))
lock = threading.Lock()
logs: list[str] = []
v = dict(  # form values
    uv_path="", refwl="280", outwl_from="280", outwl_to="280",
    alignment_time="1600", mintime="0", maxtime="1000000",
    saxs_dir="", pattern="B3", autorg="autorg.dat",
    method="From Para", min_t="400", max_t="1000000", i0_min="0",
    scale0="1", shift0="0",
    wl_min="260", wl_max="290", plot_refwl="280", xmin="0", xmax="3000",
    label="", state_file="regals_state.json", code="",
)
CHECKS = dict(refine=False, apply_shift=True, minutes=False)
align_result = "not aligned yet"
plot_src = ""
plot_div = ""
templates = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"), autoescape=True)

from jolybl13a.htmx.sec_plot import gauss
v.update(gauss.DEFAULTS)
CHECKS.update(gauss.CHECKS)
gauss_fit_result = None
gauss_div = ""

def log(msg):
    logs.append(str(msg).rstrip())
    del logs[:-200]


def safe(p):
    """Resolve a path and refuse anything outside the data root."""
    if not p:
        raise ValueError("Path is empty")
    path = (ROOT / p).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path is outside {ROOT}")
    return path


def num(key):
    return float(v[key])


def image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------- actions (ported from SecMainWindow) ----------------
def need_data(saxs=True):
    if state.CM.uv is None:
        raise ValueError("Load UV data first")
    if saxs and not state.CM.saxs_list:
        raise ValueError("Load SAXS data first")


def load_uv():
    path = safe(v["uv_path"])
    if not path.is_file():
        raise ValueError("Invalid UV file path")
    a, b = num("outwl_from"), num("outwl_to")
    outwl = a if np.isclose(a, b) else list(range(round(a), round(b) + 1))
    uv = onlineUV(spec_filename=path.name, path=str(path.parent),
                  refwl=num("refwl"), outwl=outwl,
                  alignment_time=num("alignment_time"),
                  mintime=num("mintime"), maxtime=num("maxtime"))
    uv.get_data()
    state.CM.uv = uv
    log(f"Loaded UV: {path}")


def saxs_folder():
    d = safe(v["saxs_dir"])
    if not d.is_dir():
        raise ValueError("Invalid SAXS directory")
    return d


def run_autorg():
    out = state.CM.run_autorg(autorg_name=v["autorg"],
                              pattern=f"{v['pattern']}_*.dat",
                              directory=saxs_folder())
    log(f"autorg written to {out}")


def load_saxs():
    detector_immage = biosaxs13A(path=saxs_folder(),
                                 file_prefix=v["pattern"],
                             filename=f"{v['pattern']}_2.dat")
    state.CM.saxs_list = detector_immage.get_ms(file_prefix=v['pattern'],
                                min_seqi=0, max_seqi=100000,
                                q_beamstop=0.0065
                                )
    log(f"Loaded {len(state.CM.saxs_list)} SAXS frames")
    if state.CM.uv is not None:
        old = state.CM.uv.get_filename()
        state.CM.uv.ellution_path = state.CM.saxs_list[0].path
        new = state.CM.uv.get_filename()
        if old != new:
            shutil.copy2(old, new)


def load_autorg(**kw):
    d = saxs_folder()
    if not safe(d / v["autorg"]).exists():
        run_autorg()
    return state.CM.load_autorg(autorg_filename=v["autorg"], directory=d, **kw)


def align():
    global align_result
    need_data()
    if v["method"] == "From H5":
        state.align_from_h5()
    elif v["method"] == "From Para":
        # state.align_from_Para()
        log("Current loading already asigns times from Para file")
        if CHECKS["refine"]:
            state.refine_alignment()
    else:
        load_autorg()
        r = state.CM.align_uv_to_saxs(
            saxs_kind="autorg", min_t_saxs=num("min_t"),
            max_t_saxs=num("max_t"), I0_min=num("i0_min"),
            scale0shift0=[num("scale0"), num("shift0")])
        align_result = (f"scale={r['scale']:.4f}  shift={r['shift']:.1f}  "
                        f"score={r['score']:.3f}  success={r['success']}")
        log(f"Alignment: {r}")
        if CHECKS["apply_shift"]:
            for m in state.CM.saxs_list:
                m.time = (m.time - r["shift"]) / r["scale"]
    update_plot()


def update_plot():
    global plot_src
    need_data()
    saxs = state.CM.saxs_list
    state.CM.uv.ellution_path = saxs[0].path
    df = load_autorg(wavelength=[num("refwl")])
    fig = Figure(figsize=(10, 5.5))
    ax = fig.add_subplot(111)
    axU = ax.twinx()
    state.CM.uv.plot_full_wavelength_map(
        wl_min=num("wl_min"), wl_max=num("wl_max"), refwl=num("plot_refwl"),
        ax=axU, alignment_time=num("alignment_time"))
    dfUV = state.CM.get_dfUV()
    ax.plot(df.time, df.Rg, color="green")
    df.to_csv(Path(saxs[0].path, "autorg-UV.dat"), sep="\t", index=False)
    dfUV.to_csv(Path(saxs[0].path, f"UV{state.CM.uv.refwl}.dat"), sep="\t", index=False)
    ax.set_ylabel(r"$R_g$ ($\AA$)", color="green")
    ax.tick_params(axis="y", colors="green")
    axI = ax.twinx()
    axI.spines["right"].set_position(("outward", 50))
    axI.plot(df.time, df.I0, color="black")
    axI.set_ylabel(r"$I(0)$ (cm$^{-1}$)")
    if num("xmax") > num("xmin"):
        ax.set_xlim(num("xmin"), num("xmax"))
    x0, x1 = ax.get_xlim()
    ticks = np.arange(np.ceil(x0 / 30) * 30, x1 + 30, 30)
    ax.xaxis.set_major_locator(FixedLocator(ticks[::max(1, int(np.ceil(len(ticks) / 8)))]))
    ax.xaxis.set_minor_locator(MultipleLocator(30))
    scale = 60 if CHECKS["minutes"] else 1
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x / scale:g}"))
    ax.set_xlabel("Time (min)" if CHECKS["minutes"] else "Time (s)")
    top = ax.twiny()
    top.set_xlim(x0, x1)
    shown = [(m.time, m.seqi) for m in saxs if x0 <= m.time <= x1]
    shown = shown[::max(1, int(np.ceil(len(shown) / 8)))]
    top.set_xticks([t for t, _ in shown], [str(int(f)) for _, f in shown])
    top.set_xlabel("X-ray frame")
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, 150)
    if v["label"]:
        ax.annotate(v["label"], xy=(0.5, 0.9), xycoords="axes fraction")
    fig.tight_layout()
    plot_src = image(fig)
    log("Plot updated.")


def plot3d():
    global plot_src, plot_div
    plot_div = ""
    need_data(saxs=False)
    uv = state.CM.uv
    df = uv.load_data()
    data = df[[c for c in df.columns if c.startswith("Abs")]].to_numpy(float)
    wl, t = df["wl"].to_numpy(float), np.asarray(uv.get_time(), float)
    if len(t) != data.shape[1]:
        raise ValueError(f"Time length {len(t)} != {data.shape[1]} columns")
    fig = go.Figure(go.Surface(x=t, y=wl, z=data, colorscale="Viridis"))
    fig.update_layout(height=650, scene=dict(
        xaxis_title="Time (s)", yaxis_title="Wavelength (nm)",
        zaxis_title="Absorbance"))
    plot_src = ""
    plot_div = fig.to_html(full_html=False, include_plotlyjs=False)


def save_state():
    state.to_json(safe(v["state_file"]))
    log("State saved.")


def load_state():
    state.load_from_json(safe(v["state_file"]))
    uv = state.CM.uv
    if uv is not None:
        for key in ("refwl", "alignment_time", "mintime", "maxtime"):
            if getattr(uv, key, None) is not None:
                v[key] = str(getattr(uv, key))
        if getattr(uv, "outwl", None) is not None:
            w = np.atleast_1d(uv.outwl)
            v["outwl_from"], v["outwl_to"] = str(w[0]), str(w[-1])
        if getattr(uv, "path", None) and getattr(uv, "spec_filename", None):
            v["uv_path"] = str(Path(uv.path, uv.spec_filename))
    try:
        v["saxs_dir"] = str(state.CM.get_saxs_path() or v["saxs_dir"])
    except Exception:
        pass
    log("State loaded.")


def console():
    if not CONSOLE:
        raise ValueError("Console is off. Start with SEC_CONSOLE=1.")
    ns = dict(state=state, cm=state.CM, np=np)
    log(f">>> {v['code']}")
    try:
        result = eval(compile(v["code"], "console", "eval"), ns)
        if result is not None:
            print(repr(result))
    except SyntaxError:
        exec(v["code"], ns)


def gauss_fit():
    global gauss_fit_result
    need_data()
    state.CM.autorg_filename = v["autorg"]
    load_autorg()  # runs autorg with your file pattern if missing
    gauss_fit_result = gauss.run_fit(state.CM, v, CHECKS)
    f = gauss_fit_result
    log(f"Fit: cost={f['cost']:.4g} scale={f['scale']:.4f} "
        f"shift={f['shift']:.1f} success={f['result'].success}")
    gauss_plot()


def gauss_plot():
    global gauss_div
    if gauss_fit_result is None:
        raise ValueError("Run a fit first")
    gauss_div = gauss.figure(state.CM, gauss_fit_result, v, CHECKS)


def gauss_save():
    if gauss_fit_result is None:
        raise ValueError("Run a fit first")
    state.CM.save_gauss_peaks(safe(v["g_file"]), gauss_fit_result)
    log("Fit saved.")


ACTIONS = {f.__name__: f for f in (load_uv, load_saxs, run_autorg, align,
           update_plot, plot3d, save_state, load_state, console, gauss_fit, gauss_plot,
                                   gauss_save)}


# ---------------- HTML (see templates/) ----------------
def render(name, **extra):
    ctx = dict(v=v, checks=CHECKS, console=CONSOLE, plot_src=plot_src,
               plot_div=plot_div, plotly_version=get_plotlyjs_version(),
               log_text="\n".join(logs), result=align_result)
    ctx.update(extra)
    return templates.get_template(name).render(ctx)




# ---------------- routes ----------------
def local_only(request: Request):
    # Custom header blocks cross-site form posts.
    if request.headers.get("x-app") != "1":
        raise HTTPException(403)


app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)


@app.get("/", response_class=HTMLResponse)
def index():
    with lock:
        return render("index.html")


@app.get("/browse", response_class=HTMLResponse)
def browse(key: str, dir: str = ""):
    if key not in ("uv_path", "saxs_dir"):
        raise HTTPException(400)
    try:
        d = safe(dir or ".")
        items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
    except (ValueError, OSError) as e:
        return HTMLResponse(str(e), media_type="text/plain")
    return templates.get_template("partials/browse.html").render(
        key=key, folder=str(d), parent=str(d.parent) if d != ROOT else "",
        items=[(p.name, str(p), p.is_dir()) for p in items])


@app.post("/action/{name}", response_class=HTMLResponse, dependencies=[Depends(local_only)])
async def action(name: str, request: Request):
    from starlette.concurrency import run_in_threadpool
    if name not in ACTIONS:
        raise HTTPException(404)
    data = dict(await request.form())
    return await run_in_threadpool(run, name, data, request)

@app.get("/gauss", response_class=HTMLResponse)
def gauss_page():
    with lock:
        return render("gauss.html", plot_src="", plot_div=gauss_div)


def run(name, data, request):
    with lock:
        v.update({k: str(x) for k, x in data.items() if k in v})
        is_gauss = data.get("page") == "gauss"
        CHECKS.update({k: k in data for k in CHECKS if k.startswith("g_") == is_gauss})
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                ACTIONS[name]()
        except Exception as e:
            log(f"Error in {name}: {e}\n{traceback.format_exc()}")
        if out.getvalue():
            log(out.getvalue())
        headers = {"HX-Refresh": "true"} if name == "load_state" else {}
        extra = dict(plot_src="", plot_div=gauss_div) if is_gauss else {}
        return HTMLResponse(render("partials/output.html", oob=True, **extra),
                            headers=headers)

def main():
    import argparse
    import uvicorn

    global ROOT
    p = argparse.ArgumentParser(description="SEC-SAXS / UV web app")
    p.add_argument("root", nargs="?", default=os.environ.get("SEC_DATA_ROOT", "."),
                   help="data folder (default: current folder)")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    ROOT = Path(args.root).resolve()
    print(f"Data root: {ROOT}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)
