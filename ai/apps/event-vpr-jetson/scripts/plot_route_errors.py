"""Plot GPS-labeled top-1 outcomes and errors for the frozen held-out route."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "evaluation", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    result = json.loads(args.evaluation.read_text())
    windows = selection["windows"]
    radius = selection["thresholds"]["positive_radius_m"]
    source = {w["id"]:w for w in windows}
    queries = result["per_query"]
    refs = [w for w in windows if w["role"] == "reference"]
    lat0, lon0 = np.mean([(w["lat"],w["lon"]) for w in refs], axis=0)

    def xy(ws):
        lat,lon = np.array([(w["lat"],w["lon"]) for w in ws]).T
        return (6371.0088*np.cos(np.radians(lat0))*np.radians(lon-lon0),
                6371.0088*np.radians(lat-lat0))

    fig, (ax,err) = plt.subplots(1,2,figsize=(10,4.3),layout="constrained",facecolor="white")
    ax.plot(*xy(refs), color="#999999", linewidth=1.2,zorder=1,label="Sunset2 gallery route")
    for hit, marker, color, label in [(True,"o","#0072B2","Within 70 m"),(False,"X","#D55E00","Outside 70 m")]:
        subset = [q for q in queries if q["top1_error_m"] is not None and q["hit"]["1"]==hit]
        if subset:
            points = [source[q["id"]] for q in subset]
            ax.scatter(*xy(points),s=24,marker=marker,color=color,linewidths=.4,
                       edgecolors="white",zorder=2,label=label)
            err.scatter([p["elapsed_s"]/60 for p in points],[q["top1_error_m"] for q in subset],
                        s=26,marker=marker,color=color,edgecolors="white",linewidths=.35,zorder=3)
    ax.set(xlabel="East of gallery center (km)",ylabel="North of gallery center (km)",
           title="Morning query locations",aspect="equal")
    ax.legend(loc="best",fontsize=8)
    err.axhline(radius,color="#222222",ls="--",lw=1,label="70 m criterion")
    err.set(xlabel="Time into Morning traversal (min)",ylabel="Distance to top match (m)",
            title="Top-1 geographic error")
    err.set_yscale("symlog",linthresh=5)
    max_distance=max(q["top1_error_m"] or 0 for q in queries)
    ticks=[t for t in (0,5,10,30,70,150,400,1000,3000,6000) if t <= max(85,max_distance*1.15)]
    err.set_yticks(ticks,labels=[str(t) for t in ticks])
    err.set_ylim(bottom=0)
    err.legend(fontsize=8)
    for a in (ax,err):
        a.spines[["top","right"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(color="#dedede",linewidth=.5)
    fig.savefig(args.out,dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
