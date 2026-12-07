from pathlib import Path
import argparse
import json
from math import cos, radians

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, dates as mdates, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Polygon, Rectangle, Patch
import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
OUT = WORK / "figures"
OUT.mkdir(exist_ok=True)
BUNDLE_INPUTS = WORK / "reference_inputs"
ML = WORK / "PM10_Future_1_3_6_24h_Forecast_Diagnostics.xlsx"
SAR_NAME = "PM10_SARIMAX_Diagnostics.xlsx"
SAR = WORK / SAR_NAME
STATIONS = ["Aliağa", "Bornova", "Menemen"]
HORIZONS = [1, 3, 6, 24]
KEYS = ["Station", "Horizon_h", "Issue_Time", "Target_Time"]
STYLE = {
    "Measured": ("#202124", "-", None, 1.07),
    "Stacking": ("#0072B2", "-", "o", 1.38),
    "Persistence": ("#6B5C4E", "--", "s", 1.01),
    "SARIMAX": ("#CC4A24", "-.", "^", 1.06),
    "ExtraTrees": ("#007A5E", "-", "D", .87),
    "XGBoost": ("#B26C09", "--", "v", .87),
    "LightGBM": ("#8064A2", ":", "P", .90),
    "HistGB": ("#526999", "-.", "X", .82),
}
PRIMARY = ["Stacking", "Persistence", "SARIMAX"]
MODELS = ["ExtraTrees", "XGBoost", "LightGBM", "HistGB", *PRIMARY]
TS = ["Measured", *PRIMARY]
NAMES = {"Measured": "Measured", "Persistence": "Persistence"}
WIDTH = 174 / 25.4
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.2, "axes.labelsize": 9,
    "axes.titlesize": 9.2, "axes.titleweight": "semibold",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .64,
    "savefig.facecolor": "white",
})


def finish(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=600)
    plt.close(fig)
    print("Rendered", name, flush=True)


def polygons(geometry):
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    return geometry["coordinates"]


def draw_map():
    land = json.loads((WORK / "ne_land_git.geojson").read_text())
    countries = json.loads((WORK / "ne_countries_git.geojson").read_text())
    fig = plt.figure(figsize=(WIDTH, 122 / 25.4))
    ax = fig.add_axes([.094, .174, .858, .795], facecolor="#E8F3FA")
    region = (26.55, 27.54, 38.33, 38.91)
    x0, x1, y0, y1 = region
    for feature in land["features"]:
        for rings in polygons(feature["geometry"]):
            ring = np.asarray(rings[0])
            if (ring[:, 0].max() < x0 or ring[:, 0].min() > x1
                    or ring[:, 1].max() < y0 or ring[:, 1].min() > y1):
                continue
            ax.add_patch(Polygon(ring, fc="#F7F4EC", ec="#557284", lw=.52, zorder=1))
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[26.6, 26.8, 27, 27.2, 27.4],
           yticks=[38.4, 38.5, 38.6, 38.7, 38.8, 38.9])
    ax.set_aspect(1 / cos(radians(38.62)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.1f}° E"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:.1f}° N"))
    ax.spines[["top", "right"]].set_visible(True)
    ax.grid(True, linestyle=":", lw=.6, color="#82939D", alpha=.46, zorder=0)

    zones = [
        ((26.927, 38.773), .132, .072, 15, "#9D582C"),
        ((27.013, 38.576), .168, .097, -20, "#3F6F48"),
        ((27.188, 38.453), .180, .080, 9, "#8C4376"),
    ]
    for (xy, w, h, a, color) in zones:
        ax.add_patch(Ellipse(xy, w, h, angle=a, ec=color, fc=color, alpha=.15, zorder=3))
        ax.add_patch(Ellipse(xy, w, h, angle=a, ec=color, fc="none", lw=.8,
                             ls=(0, (3, 2)), zorder=4))
    coords = {"Aliağa": (26.972, 38.799), "Bornova": (27.220, 38.470),
              "Menemen": (27.070, 38.610)}
    for station, (x, y) in coords.items():
        ax.scatter(x, y, s=34, c="#1B3850", edgecolors="white", linewidths=.9, zorder=6)
        ax.annotate(station, (x, y), xytext=(7, 5), textcoords="offset points",
                    fontsize=9.1, fontweight="bold", color="#16374D", zorder=7)
    labels = [
        ("Refining, steel and port activity", (26.927, 38.763), (27.003, 38.747), "#86491F"),
        ("Gediz Plain agriculture", (27.015, 38.567), (27.126, 38.558), "#345F3B"),
        ("Urban traffic and heating", (27.207, 38.433), (27.303, 38.416), "#773D66"),
    ]
    for label, xy, xytext, color in labels:
        ax.annotate(label, xy, xytext, color=color, fontsize=8.1, ha="left",
                    arrowprops=dict(arrowstyle="-", color=color, lw=.65), zorder=5)
    ax.text(26.632, 38.714, "Aegean Sea", color="#365A75", fontstyle="italic", fontsize=9)
    ax.text(26.853, 38.452, "İzmir Gulf", color="#365A75", fontstyle="italic", fontsize=8.1)
    ax.annotate("N", (27.478, 38.836), (27.478, 38.873), ha="center", va="center",
                fontsize=9, color="#243845",
                arrowprops=dict(arrowstyle="<|-", color="#243845", lw=.85))
    sx, sy = 27.286, 38.359
    span = 10 / (111.32 * cos(radians(sy)))
    ax.plot([sx, sx + span], [sy, sy], lw=1.45, color="#243845")
    ax.vlines([sx, sx + span], sy - .004, sy + .004, lw=.85, color="#243845")
    ax.text(sx + span / 2, sy + .009, "10 km", ha="center", va="bottom", fontsize=8)
    inset = ax.inset_axes([.028, .033, .268, .219], facecolor="#F2F8FB")
    turkey = next(f for f in countries["features"] if f["properties"].get("ADM0_A3") == "TUR")
    for rings in polygons(turkey["geometry"]):
        inset.add_patch(Polygon(rings[0], fc="#D9E3EB", ec="#5A7386", lw=.45))
    inset.scatter(27.08, 38.6, color="#284F75", s=13, zorder=4)
    inset.text(35.4, 37.1, "Türkiye", fontsize=7.8, ha="center", color="#243845")
    inset.set(xlim=(24, 45.2), ylim=(35.6, 42.7), xticks=[], yticks=[])
    inset.spines[["top","right"]].set_visible(True)
    fig.legend(
        handles=[Line2D([], [], color="#1B3850", marker="o", linestyle="", label="Monitoring location"),
                 Patch(facecolor="#D6D5D1", edgecolor="#826D5A", alpha=.62,
                       linestyle="--", label="Indicative potential source area")],
        loc="lower center", bbox_to_anchor=(.51, .019), ncol=2, frameon=False,
    )
    finish(fig, "Fig1_study_area")


def legend(fig, names, *, y=.008, columns=None):
    handles = [Line2D([], [], color=STYLE[n][0], linestyle=STYLE[n][1],
                      marker=STYLE[n][2], markersize=3.4, lw=STYLE[n][3],
                      label=NAMES.get(n,n)) for n in names]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.515, y),
               ncol=columns or len(names), frameon=False, handletextpad=.4,
               columnspacing=1.16)


def panel(ax, index, title=""):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#9AA7AF", alpha=.28, linewidth=.48)
    ax.tick_params(length=2.6, pad=2.5, width=.55)
    if title:
        ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=4)
    else:
        ax.text(.032, .943, f"({chr(97 + index)})", transform=ax.transAxes, ha="left",
                va="top", fontsize=7.5, color="#53616B")


def points(ax, x, y, name, series=True):
    c, ls, m, width = STYLE[name]
    ax.plot(x, y, color=c, linestyle=ls, marker=m if series else None,
            markersize=3.3, lw=width if series else width * .88, zorder=4 if name=="Stacking" else 3)


def horizon_axis(ax):
    ax.set_xticks(HORIZONS)
    ax.set_xlim(-.2, 25)


def scores(data):
    keys = ["RMSE", "MAE", "R2"]
    labels = ["RMSE (µg/m³)", "MAE (µg/m³)", "R²"]
    fig, axs = plt.subplots(3, 3, figsize=(WIDTH, 143 / 25.4), sharex=True)
    fig.subplots_adjust(left=.113, right=.986, bottom=.146, top=.951, wspace=.18, hspace=.22)
    for r, (metric, lab) in enumerate(zip(keys, labels)):
        for j, station in enumerate(STATIONS):
            ax = axs[r,j]
            panel(ax, 3*r+j, station if r==0 else "")
            g = data[data.Station.eq(station)]
            for name in MODELS:
                s = g[g.Display_Model.eq(name)].sort_values("Horizon_h")
                points(ax, s.Horizon_h, s[metric], name)
            horizon_axis(ax)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
            ax.set_ylim(*[(0,51), (0,38), (-.63,1.02)][r])
            if j == 0:
                ax.set_ylabel(lab)
            else:
                ax.tick_params(labelleft=False)
    fig.supxlabel("Forecast horizon (h)", fontsize=9, y=.094)
    legend(fig, MODELS, y=.011, columns=4)
    finish(fig, "Fig2_concentration_metrics")


def timeseries(data, *, peak):
    fig, axs = plt.subplots(4, 3, figsize=(WIDTH, 159 / 25.4), sharey="col", sharex=True)
    fig.subplots_adjust(left=.126, right=.978, bottom=.127, top=.953, wspace=.13, hspace=.19)
    peak_time = {}
    data = data.rename(columns={"Actual_PM10": "Measured", **{f"Pred_{n}": n for n in PRIMARY}})
    for j, station in enumerate(STATIONS):
        by_station = data[data.Station.eq(station)]
        base = by_station[by_station.Horizon_h.eq(1)].sort_values("Target_Time")
        peak_time[station] = base.loc[base.Measured.idxmax(), "Target_Time"]
        for i, h in enumerate(HORIZONS):
            ax = axs[i,j]
            panel(ax, i*3+j, station if i==0 else "")
            sub = by_station[by_station.Horizon_h.eq(h)].set_index("Target_Time")[TS].sort_index()
            if peak:
                t = peak_time[station]
                index = pd.date_range(t-pd.Timedelta(15, "d"), t+pd.Timedelta(15, "d"), freq="h")
                plot = sub.reindex(index)
                x = (index - t) / pd.Timedelta(1, "d")
                ax.axvline(0, color="#97A2A9", linestyle=":", lw=.67, zorder=1)
                ax.set(xlim=(-15, 15), xticks=[-15,-10,0,10,15])
            else:
                plot = sub.resample("D").mean()
                x = plot.index
                ax.set_xlim(pd.Timestamp("2025-06-16"), pd.Timestamp("2026-06-17"))
                ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[8,11,2,5]))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            for name in ["SARIMAX", "Persistence", "Stacking", "Measured"]:
                points(ax, x, plot[name], name, series=False)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
            ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(f"{h} h", rotation=0, labelpad=13, fontweight="semibold")
    fig.supylabel("Hourly PM₁₀ (µg/m³)" if peak else "Daily mean PM₁₀ (µg/m³)",
                  x=.021, fontsize=9)
    fig.supxlabel("Days from station peak" if peak else "Target date (June 2025–June 2026)",
                  fontsize=9, y=.068)
    legend(fig, TS, y=.008)
    finish(fig, "Fig4_peak_windows" if peak else "Fig3_daily_trajectories")


def menemen(m):
    fig, axs = plt.subplots(3, 1, figsize=(WIDTH, 115 / 25.4), sharex=True,
                            gridspec_kw={"height_ratios":[2.15,1,1]})
    fig.subplots_adjust(left=.116, right=.977, bottom=.135, top=.961, hspace=.24)
    a, b, c = axs
    palette = {"Aliağa": "#4E718D", "Bornova": "#B65A3A", "Menemen": "#1C614E"}
    for ax in axs:
        ax.axvspan(-.5, 1.5, fc="#DDEBE1", ec="none", alpha=.9, zorder=.5)
        ax.axvline(0, color="#3D6255", ls=":", lw=.8)
    for name, g in m.groupby("Station"):
        a.plot(g.Hours_from_Menemen_Peak, g.Observed_PM10_ug_m3, color=palette[name],
               lw=1.36 if name=="Menemen" else .91, label=name)
    q = m.loc[m.Station.eq("Menemen"), "Station_Q95_ug_m3"].iloc[0]
    a.axhline(q, c="#69816D", ls="--", lw=.8)
    a.text(-47, q+9, "Menemen Q₉₅", fontsize=7.9, color="#416748")
    g = m[m.Station.eq("Menemen")]
    a.annotate("455.04", (0,455.04), (8,410), fontsize=8.4, color="#1C614E",
               arrowprops=dict(arrowstyle="-", color="#1C614E", lw=.65))
    a.set(ylabel="PM₁₀ (µg/m³)", ylim=(0,485))
    a.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.5)
    b.plot(g.Hours_from_Menemen_Peak, g.Windspeed, color="#2D6F83", lw=1.05)
    b.set(ylabel="10-m speed\n(km/h)")
    c.scatter(g.Hours_from_Menemen_Peak, g.Winddirection, c="#2D6F83", s=7,
              lw=0, zorder=3)
    c.set(ylabel="10-m wind\nfrom", yticks=[0,90,180,270,360],
          yticklabels=["N","E","S","W","N"], ylim=(-18,378))
    for i, ax in enumerate(axs):
        panel(ax, i)
        ax.set(xlim=(-48,48), xticks=list(range(-48,49,12)))
    a.text(.939,.86,"(a)", transform=a.transAxes, ha="right", color="#53616B", fontsize=7.6)
    for ax in axs:
        for txt in list(ax.texts):
            if txt.get_text() in ["(a)","(b)","(c)"] and txt.get_position()==(.032,.943):
                txt.remove()
    for i,ax in enumerate(axs[1:],1):
        ax.text(.985,.87,f"({chr(97+i)})", transform=ax.transAxes, ha="right", color="#53616B", fontsize=7.6)
    fig.supxlabel("Hours relative to 5 May 2026, 14:00 (UTC+03:00)", fontsize=9, y=.021)
    finish(fig,"Fig5_Menemen_episode")


def events(data, *, daily):
    fig, axs = plt.subplots(3, 2, figsize=(WIDTH, 139 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.982, bottom=.127, top=.958, wspace=.15, hspace=.35)
    for i, station in enumerate(STATIONS):
        for j in range(2):
            ax = axs[i,j]
            rows = data[data.Station.eq(station)]
            if daily:
                q = [45,50][j]
                rows = rows[rows.Threshold_ug_m3.eq(q)]
                metric = "Critical_Success_Index_CSI"
                title = f"{station} · {q} µg/m³"
            else:
                metric = ["Sensitivity_Recall_POD", "Critical_Success_Index_CSI"][j]
                title = station + " · " + ["Sensitivity", "CSI"][j]
            for name in PRIMARY:
                sub = rows[rows.Model.eq(name)].sort_values("Horizon_h")
                points(ax, sub.Horizon_h, sub[metric], name)
                ax.fill_between(sub.Horizon_h.to_numpy(), sub[metric+"_CI_Lower"].to_numpy(),
                                sub[metric+"_CI_Upper"].to_numpy(), color=STYLE[name][0],
                                alpha=.12, lw=0)
            panel(ax, i*2+j, title)
            horizon_axis(ax)
            ax.set_ylim(-.027,1.045)
            ax.set_yticks([0,.25,.5,.75,1])
    if daily:
        fig.supylabel("Critical success index", x=.022, fontsize=9)
    fig.supxlabel("Forecast horizon (h)", fontsize=9, y=.07)
    legend(fig, PRIMARY)
    finish(fig, "Fig6_daily_exceedance" if daily else "Fig7_hourly_exceedance")


def read_results_sheet(workbook, title, legacy_index):
    if title in workbook.sheet_names:
        return workbook.parse(title)
    # The original focused-revision workbook wrote a fixed 21-sheet layout.
    if "Read_Me" not in workbook.sheet_names and len(workbook.sheet_names) == 21:
        return workbook.parse(legacy_index)
    raise ValueError(f"Missing results worksheet: {title}")


def main():
    parser = argparse.ArgumentParser(description="Reproduce revised AQAH figures from the analysis workbook.")
    published_workbook = WORK / "AQAH_PM10_Results.xlsx"
    results_name = "AQAH_Revision_Results.xlsx"
    candidates = (
        published_workbook,
        WORK / results_name,
        WORK / "AQAH_Revision_Results" / results_name,
    )
    default_input = next((item for item in candidates if item.is_file()), published_workbook)
    parser.add_argument("--workbook", type=Path, default=default_input)
    args = parser.parse_args()
    w = pd.ExcelFile(args.workbook)
    draw_map()
    menemen(read_results_sheet(w, "Menemen_Peak_Window", 13))
    events(read_results_sheet(w, "Daily_45_50", 7), daily=True)
    events(read_results_sheet(w, "Hourly_Q95", 6), daily=False)
    sar = pd.ExcelFile(BUNDLE_INPUTS / SAR_NAME if BUNDLE_INPUTS.is_dir() else SAR)
    keep = ["Station", "Horizon_h", "Model", "RMSE","MAE","R2"]
    if BUNDLE_INPUTS.is_dir():
        metrics = pd.read_csv(BUNDLE_INPUTS / "original_ml_metrics.csv")[keep].copy()
    else:
        ml = pd.ExcelFile(ML)
        metrics = ml.parse("All_Metrics")[keep].copy()
    metrics["Display_Model"] = metrics.Model.replace({
        "Stacking Ensemble (RidgeCV-OOF)": "Stacking",
        "Persistence (Current PM10)": "Persistence",
    })
    is_persistence = metrics.Model.str.startswith("Persistence")
    metrics.loc[is_persistence, "Display_Model"] = "Persistence"
    sarm = sar.parse("SARIMAX_Metrics")[keep].assign(Display_Model="SARIMAX")
    original = pd.concat([metrics, sarm], ignore_index=True)
    original = original.loc[original.Display_Model.isin(MODELS)].copy()
    original["Station"] = original.Station.replace({"Aliaga":"Aliağa"})
    assert len(original)==84, original.groupby("Model").size()
    scores(original)
    use = [*KEYS, "Actual_PM10","Pred_Stacking","Pred_Persistence"]
    if BUNDLE_INPUTS.is_dir():
        trajectory_file = BUNDLE_INPUTS / "original_ml_trajectory_rows.csv"
        if not trajectory_file.is_file():
            trajectory_file = trajectory_file.with_suffix(".csv.gz")
        left = pd.read_csv(trajectory_file, usecols=use,
                           parse_dates=["Issue_Time", "Target_Time"])
    else:
        left = ml.parse("Test_Predictions",usecols=use)
    right = sar.parse("Test_Predictions",usecols=[*KEYS, "Actual_PM10","Pred_SARIMAX"])
    aggregate = left.merge(right,on=KEYS,validate="one_to_one",suffixes=("","_SAR"))
    assert len(left)==len(right)==len(aggregate)==95444
    assert np.allclose(aggregate.Actual_PM10,aggregate.Actual_PM10_SAR,atol=1e-8,rtol=0)
    aggregate["Station"]=aggregate.Station.replace({"Aliaga":"Aliağa"})
    timeseries(aggregate,peak=False)
    timeseries(aggregate,peak=True)


if __name__=="__main__":
    main()
