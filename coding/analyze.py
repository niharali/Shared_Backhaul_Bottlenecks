#!/usr/bin/env python3
"""Create publication figures and comparison tables from completed seed-level runs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROPOSED = "joint_risk"
INDEP = "independent_risk"
POLICIES = {
    "primary_only": "Primary only",
    "random_backup": "Random backup",
    "latency_cdf_ucb": "Latency CDF-UCB",
    "shortest_queue": "Shortest predicted delay",
    "path_diverse": "Path diversity",
    "slack_threshold": "Slack threshold",
    INDEP: "Independent risk",
    "bandit_rescue": "Bandit rescue",
    "delayed_hedge": "Delayed hedge",
    "quantile_hedge": "Quantile hedge",
    PROPOSED: "Joint risk",
    "joint_fixed_price": "Fixed price",
    "joint_no_calibration": "Fixed dependence",
}
MAIN = list(POLICIES)[:11]
MECHANISMS = [PROPOSED, INDEP, "path_diverse", "quantile_hedge", "primary_only"]
ABLATIONS = [PROPOSED, INDEP, "joint_no_calibration", "joint_fixed_price"]
FACTORS = ["mobility", "load", "coupling", "budget"]
SEED_KEY = FACTORS + ["seed", "policy"]
DARK, GREEN, GRAY, RED = "#172F39", "#006C66", "#546C77", "#9A373A"
PALETTE = {
    PROPOSED: GREEN, INDEP: "#AB4D16", "path_diverse": "#3F689D",
    "quantile_hedge": "#71528C", "primary_only": "#637584",
    "joint_no_calibration": "#5366A1", "joint_fixed_price": "#A15F37",
}
SHAPES = {PROPOSED:"o", INDEP:"s", "path_diverse":"^", "quantile_hedge":"D", "primary_only":"v"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.3, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "axes.labelcolor": DARK, "axes.edgecolor": "#B6C2C4",
    "xtick.color": DARK, "ytick.color": DARK, "text.color": DARK,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def probability_ci(draws: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(draws, [0.025, 0.975]))


def sign_test(d: np.ndarray) -> float:
    """Exact two-sided sign test on nonzero paired seed averages."""
    diffs = np.round(d, decimals=12)
    n = int(np.count_nonzero(diffs))
    if not n:
        return 1.0
    k = min(int((diffs > 0).sum()), int((diffs < 0).sum()))
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n)


def holm(raw: dict) -> dict:
    ordered = sorted(raw, key=raw.get)
    adjusted = np.maximum.accumulate([raw[p] * (len(ordered) - i) for i,p in enumerate(ordered)])
    return {p: min(1.0, float(v)) for p,v in zip(ordered, adjusted)}


def fixed(x: float, digits: int = 2) -> str:
    if not np.isfinite(x):
        return "—"
    if abs(x) < .5 * 10**-digits:
        x = 0.0
    return f"{x:.{digits}f}"


def bound(lo: float, hi: float, digits: int = 2) -> str:
    return f"{fixed(lo,digits)} to {fixed(hi,digits)}"


def grid_axis(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DCE5E5", linewidth=.6)
    ax.tick_params(length=2.5, width=.65)


def policy_color(p):
    return PALETTE.get(p, GRAY)


def scenario_name(value):
    lookup = {"weak": "Weak", "strong":"Strong","light":"Light","heavy":"Heavy",
              "procedural":"Procedural","lust":"Luxembourg", "chicago":"Chicago", "monaco":"Monaco", "tight":"Tight",
              "standard":"Standard", "relaxed":"Relaxed"}
    return lookup.get(str(value).lower(), str(value).replace("_"," "))


class Study:
    def __init__(self, directory: Path, bootstrap_reps: int):
        self.dir = directory
        self.analysis = directory / "analysis"
        self.figures = directory / "figures"
        self.analysis.mkdir(exist_ok=True, parents=True)
        self.figures.mkdir(exist_ok=True, parents=True)
        self.r = pd.read_csv(directory / "seed_metrics.csv")
        self.c = pd.read_csv(directory / "class_metrics.csv")
        if self.r.duplicated(SEED_KEY).any() or self.c.duplicated(SEED_KEY+["class_id"]).any():
            raise ValueError("Repeated policy/seed/scenario rows in raw inputs")
        self.r["duplicate_work_per_task_ms"] = self.r.duplicate_work_ms / self.r.tasks
        self.m = self.r[self.r.policy.isin(MAIN)].copy()
        self.s = self.m.pivot(index=FACTORS+["seed"], columns="policy", values="miss_rate")[MAIN]
        if self.s.isna().any().any():
            raise ValueError("All ten baselines and the proposed method must have paired records")
        self.seeds = sorted(self.m.seed.unique())
        if (self.m.groupby(FACTORS+["policy"]).seed.nunique() != len(self.seeds)).any():
            raise ValueError("Not all cells contain all seeds")
        self.cells = self.m[FACTORS].drop_duplicates().shape[0]
        if self.cells != math.prod(self.m[x].nunique() for x in FACTORS):
            raise ValueError("Incomplete scenario factorial")
        self.loads = [x for x in ["light","heavy"] if x in self.m.load.unique()]
        self.couplings = [x for x in ["weak","strong"] if x in self.m.coupling.unique()]
        self.budgets = sorted(self.m.budget.unique())
        self.mobility = [v for v in ["lust", "chicago"] if v in self.m.mobility.unique()]
        if set(self.mobility) != set(self.m.mobility.unique()) or "lust" not in self.mobility:
            raise ValueError("Expected primary Luxembourg input and named external road workload")
        self.classes = ["tight","standard","relaxed"]
        self.reps = bootstrap_reps
        self.sample = np.random.default_rng(4815172).integers(
            0, len(self.seeds),size=(bootstrap_reps,len(self.seeds)))
        self.seed_rates = self.s.xs("lust",level="mobility").groupby("seed").mean().loc[self.seeds] * 100
        self.all_seed_rates = self.s.groupby("seed").mean().loc[self.seeds] * 100
        self.summ = self.m.groupby("policy").mean(numeric_only=True)
        self.manifest = {"analysis":{"seed_count":len(self.seeds),"cell_count":int(self.cells),
                        "bootstrap_repetitions":bootstrap_reps,"seed_bounds":[int(min(self.seeds)),int(max(self.seeds))],
                        "primary_estimand":"Luxembourg mean run-level miss percentage, equal weights over fixed load/coupling/budget cells and seed blocks. Chicago uses the same policy parameters; both workload inputs combined are secondary."},
                        "figures":[],"tables":[],"findings":{}}

    def fig(self, fig, n: int, slug: str, title: str, caption: str):
        stem = f"fig{n:02d}_{slug}"
        fig.savefig(self.figures/(stem+".png"), dpi=300, bbox_inches="tight", pad_inches=.065)
        fig.savefig(self.figures/(stem+".pdf"), bbox_inches="tight", pad_inches=.065)
        plt.close(fig)
        self.manifest["figures"].append(dict(number=n,title=title,caption=caption,
                    png="results/figures/"+stem+".png",pdf="results/figures/"+stem+".pdf"))

    def table(self,n,slug,title,headers,rows,caption):
        path=f"table{n:02d}_{slug}.csv"
        pd.DataFrame(rows,columns=headers).to_csv(self.analysis/path,index=False)
        self.manifest["tables"].append(dict(number=n,title=title,caption=caption,headers=headers,
                                       rows=rows,csv="results/analysis/"+path))

    def ordered(self):
        return list(self.seed_rates[MAIN].mean().sort_values().index)

    def ci(self, x):
        return probability_ci(np.asarray(x)[self.sample].mean(axis=1))

    def matrix(self,grouping,metric,source=None,scale=1):
        src=self.m if source is None else source
        return src.pivot_table(index="policy",columns=grouping,values=metric,aggfunc="mean")*scale

    def write_manifest(self):
        self.manifest["tables"].sort(key=lambda x:x["number"])
        self.manifest["figures"].sort(key=lambda x:x["number"])
        (self.analysis/"manifest.json").write_text(json.dumps(self.manifest,indent=2,ensure_ascii=False)+"\n")


def diagram():
    fig,ax=plt.subplots(figsize=(7.15,3.8))
    ax.set_xlim(0,12); ax.set_ylim(0,7); ax.axis("off")
    def box(x,y,w,h,head,body,fill="#F1F5F5",stroke="#839A9D"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.045,rounding_size=.10",
                     linewidth=.9,facecolor=fill,edgecolor=stroke))
        ax.text(x+.17,y+h-.26,head,va="top",fontsize=8.15,color=DARK,fontweight="bold")
        ax.text(x+.17,y+h-.73,body,va="top",fontsize=7.2,color=DARK,linespacing=1.28)
    def arr(x,y,xx,yy,linestyle="-",color="#4D6770"):
        ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=9,
                                    linewidth=1,linestyle=linestyle,color=color))
    box(.14,4.2,3.38,1.95,"1  Observe","Task bytes and deadline\nLink and server queues\nCandidate routes")
    box(4.24,4.2,3.45,1.95,"2  Predict route delay","Estimate delays and the\nprobability of missing the\ndeadline on each route")
    box(8.42,4.2,3.43,1.95,"3  Estimate joint risk","Combine per-route risks\nusing the observed route\npair’s dependence","#E3F1F0","#33867F")
    box(8.42,1.08,3.43,1.95,"4  Select a backup","Score rescues per byte\nApply the current price\nand the hard byte cap","#E3F1F0","#33867F")
    box(4.24,1.08,3.45,1.95,"5  Execute","Schedule the selected copies\non their modeled links\nand roadside servers")
    box(.14,1.08,3.38,1.95,"6  Update","Use completed tasks and\npaired outcomes to update\nforecasts and dependence")
    for x,xx in [(3.56,4.18),(7.73,8.37)]: arr(x,5.17,xx,5.17)
    arr(10.14,4.13,10.14,3.10)
    for x,xx in [(8.37,7.73),(4.18,3.56)]: arr(x,2.05,xx,2.05)
    arr(1.80,3.09,1.80,4.12,linestyle="--",color=GREEN)
    ax.text(2.01,3.59,"later tasks",va="center",fontsize=7.6,color=GREEN)
    return fig


def main_comparison(st):
    rates=st.seed_rates; order=st.ordered()
    stats = {p:(rates[p].mean(),*st.ci(rates[p])) for p in MAIN}
    transfer = st.s.xs("chicago",level="mobility").groupby("seed").mean().loc[st.seeds]*100
    rows=[]
    for p in order:
        est,lo,hi=stats[p]
        rows.append([POLICIES[p],fixed(est),bound(lo,hi),fixed(transfer[p].mean()),bound(*st.ci(transfer[p])),fixed(st.all_seed_rates[p].mean())])
    st.table(1,"deadline_outcomes","End-to-end deadline outcomes",["Policy","Luxembourg (%)","95% CI (%)","Chicago (%)","95% CI, Chicago (%)","Combined (%)"],rows,
        "Miss percentages are equal-weight run means. Luxembourg is the primary workload and Chicago the external workload. The combined column weights both equally. Intervals resample seed blocks over the fixed scenario cells of each workload.")
    fig,ax=plt.subplots(figsize=(6.7,3.5),layout="constrained")
    for y,p in enumerate(order):
        a,b,c=stats[p]
        ax.plot([b,c],[y,y],lw=2,color=policy_color(p),solid_capstyle="round")
        ax.scatter(a,y,s=34 if p==PROPOSED else 22,c=policy_color(p),marker="D" if p==PROPOSED else "o",zorder=3)
    ax.set_yticks(range(len(order)),[POLICIES[p] for p in order]);ax.invert_yaxis()
    ax.set_xlabel("Tasks missing their deadline (%)");grid_axis(ax)
    st.fig(fig,2,"miss_rate","Deadline misses across policies on the Luxembourg workload",
           "Points are equally weighted mean miss percentages in the primary Luxembourg experiment. Bars show 95% seed-block bootstrap intervals. Policies are ordered by the observed primary mean.")
    baseline_list=[p for p in MAIN if p!=PROPOSED]
    diffs={p:rates[p]-rates[PROPOSED] for p in baseline_list}
    ps=holm({p:sign_test(np.asarray(diffs[p])) for p in baseline_list})
    paired={}; rows=[]
    cells=st.s.xs("lust",level="mobility").groupby([f for f in FACTORS if f!="mobility"]).mean()
    for p in sorted(baseline_list,key=lambda x:diffs[x].mean()):
        delta=diffs[p];v,lo,hi=delta.mean(),*st.ci(delta)
        cellwins=(cells[p]-cells[PROPOSED]).round(12)
        rawp=ps[p]
        wins=int((cellwins>0).sum());ties=int((cellwins==0).sum());losses=int((cellwins<0).sum())
        rows.append([POLICIES[p],fixed(v,3),bound(lo,hi,3),f"{wins}/{ties}/{losses}",
                     "<0.001" if rawp<.001 else fixed(rawp,3)])
        paired[p]={"delta_pp":float(v),"ci":[float(lo),float(hi)],"wins":wins,"ties":ties,"losses":losses,"holm_sign_p":rawp}
    st.table(2,"paired_comparisons","Paired comparisons with all ten baselines",
      ["Baseline","Δ (pp)","95% CI (pp)","W/T/L","Holm p"],rows,
      "Δ equals baseline minus joint-risk miss percentage on the primary Luxembourg workload. W/T/L counts fixed scenario cells with lower/equal/higher joint-risk miss rate after averaging seeds. Two-sided exact sign tests use seed-level scenario means and Holm correction across ten tests. Intervals are nominal.")
    best=order[0];bestbase=min(baseline_list,key=lambda x:rates[x].mean())
    st.manifest["findings"].update(overall={p:float(rates[p].mean()) for p in order},paired=paired,
        best_policy=best,best_baseline=bestbase,proposed_rank=order.index(PROPOSED)+1,
        combined_miss_pct={p:float(st.all_seed_rates[p].mean()) for p in MAIN},
        external_workload_miss_pct={p:float(transfer[p].mean()) for p in MAIN},
        external_paired={p:{"delta_pp":float((transfer[p]-transfer[PROPOSED]).mean()),"ci":list(st.ci(transfer[p]-transfer[PROPOSED]))} for p in baseline_list},
        independent_risk_delta_pp=paired[INDEP]["delta_pp"])
    fig,ax=plt.subplots(figsize=(6.7,3.1),layout="constrained")
    # One dot per fixed scenario cell, preserving sign reversals hidden by pooled comparisons.
    vv=(cells[baseline_list].subtract(cells[PROPOSED],axis=0)*100)
    order_b=sorted(baseline_list,key=lambda p:vv[p].mean())
    for i,p in enumerate(order_b):
        vals=vv[p].to_numpy()
        jitter=np.linspace(-.21,.21,len(vals))
        ax.scatter(vals,i+jitter,s=12,color="#7596A1",alpha=.72,linewidths=0)
        ax.scatter(vals.mean(),i,marker="D",s=29,color=GREEN,zorder=5,linewidths=.4,edgecolors="white")
    ax.axvline(0,color=RED,ls="--",lw=.9)
    ax.set_yticks(range(len(order_b)),[POLICIES[p] for p in order_b]);ax.invert_yaxis()
    ax.set_xlabel("Baseline minus joint-risk deadline misses (percentage points)");grid_axis(ax)
    st.fig(fig,3,"scenario_paired","Variation in the paired advantage across scenarios",
      "Each small dot is one fixed Luxembourg scenario averaged over paired seeds. Diamonds are means over all scenarios. Values to the right of zero favor joint risk; values to the left favor the named baseline.")


def factors(st):
    order=st.ordered()
    strata=st.matrix(["load","coupling"],"miss_rate",scale=100)
    conds=[(x,y) for x in st.loads for y in st.couplings]
    st.table(3,"load_coupling","Miss percentage by offered load and backhaul coupling",
             ["Policy"]+[f"{scenario_name(l)} / {c}" for l,c in conds],
             [[POLICIES[p]]+[fixed(strata.loc[p,c]) for c in conds] for p in order],
             "Coupling concerns shared backhaul behavior. Both workload inputs receive equal weight. Values average over budgets, mobility inputs and seeds within each fixed load/coupling condition.")
    fig,axes=plt.subplots(1,len(st.couplings),figsize=(7.1,3.2),sharey=True,layout="constrained")
    for ax,coup in zip(np.atleast_1d(axes),st.couplings):
        for p in MECHANISMS:
            ax.plot(range(len(st.loads)),[strata.loc[p,(l,coup)] for l in st.loads],
                    c=policy_color(p),marker=SHAPES[p],lw=2 if p==PROPOSED else 1.1,ms=4.8,label=POLICIES[p])
        ax.set_xticks(range(len(st.loads)),[scenario_name(l) for l in st.loads]);ax.set_xlim(-.12,len(st.loads)-.88)
        ax.set_title(scenario_name(coup)+" coupling");grid_axis(ax,"y")
    axes[0].set_ylabel("Deadline misses (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=7,handlelength=1.6)
    st.fig(fig,4,"load_coupling","Response to offered load and shared congestion",
      "Five prespecified comparison policies are shown. Each point averages the remaining scenario factors and all seeds. The corresponding table includes every baseline.")
    cap=st.matrix("budget","miss_rate",scale=100)
    st.table(4,"budget","Miss percentage at each duplicate-byte cap",["Policy"]+[f"{100*b:g}% cap" for b in st.budgets],
             [[POLICIES[p]]+[fixed(cap.loc[p,b]) for b in st.budgets] for p in order],
             "Equal-weight means over both workload inputs. The cap is an upper bound on cumulative backup input bytes relative to primary input bytes. A policy may leave part of its allowance unused.")
    # Benefit by shared-path dependence relative to the independence-only comparator.
    u=st.m[st.m.policy.isin([INDEP,PROPOSED])].pivot_table(
        index=["load","coupling","budget"],columns="policy",values="miss_rate")*100
    effects=(u[INDEP]-u[PROPOSED]).unstack("budget").loc[conds,st.budgets]
    fig,ax=plt.subplots(figsize=(5.85,2.75),layout="constrained")
    lim=max(.01,float(np.abs(effects).max().max()))
    cmap=LinearSegmentedColormap.from_list("effect",["#8F403F","#FCFAF6","#026A67"])
    im=ax.imshow(effects.values,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    for i in range(len(conds)):
        for j in range(len(st.budgets)):
            v=effects.iat[i,j];ax.text(j,i,f"{v:+.2f}",ha="center",va="center",fontweight="bold",color="white" if abs(v)>.60*lim else DARK)
    ax.set_yticks(range(len(conds)),[f"{scenario_name(l)} / {c}" for l,c in conds])
    ax.set_xticks(range(len(st.budgets)),[f"{100*b:g}%" for b in st.budgets])
    ax.set_xlabel("Duplicate-byte cap");cb=fig.colorbar(im,ax=ax,shrink=.87,pad=.035)
    cb.set_label("Miss difference (pp)")
    st.fig(fig,5,"dependence_sensitivity","Effect of modeling joint delay by load, coupling and budget",
      "Entries are independent-risk minus joint-risk miss percentages. Positive values favor dependence modeling. Each entry averages mobility inputs and paired seeds.")
    st.manifest["findings"]["dependence_cells_pp"]={f"{l}/{c}/{b}":float(effects.loc[(l,c),b]) for l,c in conds for b in st.budgets}

    mob=st.matrix("mobility","miss_rate",scale=100)
    # Each city has a different underlying task mix: compare the policy's gain over
    # that city's own primary-only control before comparing between city inputs.
    mob_gains = mob.loc["primary_only"] - mob
    city_seed = {city:st.s.xs(city,level="mobility").groupby("seed").mean().loc[st.seeds]*100
                for city in st.mobility}
    city_gains = {city:df.rsub(df.primary_only,axis=0) for city,df in city_seed.items()}
    movement=city_gains["chicago"]-city_gains["lust"]
    mobile_rows = []
    for p in order:
        d=movement[p]
        mobile_rows.append([POLICIES[p],fixed(mob_gains.loc[p,"lust"]),fixed(mob_gains.loc[p,"chicago"]),
                            fixed(d.mean()),bound(*st.ci(d))])
    st.table(6,"mobility","Transfer of deadline savings across road workloads",
             ["Policy","Luxembourg gain (pp)","Chicago gain (pp)","Gain change (pp)","95% CI for change (pp)"],
             mobile_rows,
             "Gain is the reduction in miss percentage versus the same workload's primary-only control. Change equals Chicago gain minus Luxembourg gain. Intervals resample matched seed identifiers across both fixed workload inputs.")
    fig,ax=plt.subplots(figsize=(6.8,3.0),layout="constrained")
    mat=mob_gains.loc[order,st.mobility].to_numpy()
    for j,m in enumerate(st.mobility):
        off=(j-(len(st.mobility)-1)/2)*.16
        ax.scatter(np.arange(len(order))+off,mat[:,j],s=24,marker=["o","s","^","D"][j%4],
                   facecolors=[GREEN,"#FFFFFF","#82628D","#8B4B2E"][j%4],
                   edgecolors=[GREEN,"#865024","#82628D","#8B4B2E"][j%4],lw=.9,label=scenario_name(m),zorder=3)
    for i in range(len(order)):
        ax.plot([i-.08,i+.08],[mat[i,0],mat[i,-1]],lw=.9,c="#A5B2B3")
    ax.set_xticks(range(len(order)),[POLICIES[p] for p in order],rotation=35,ha="right",fontsize=7.4)
    ax.axhline(0,color=GRAY,ls="--",lw=.7,zorder=0)
    ax.set_ylabel("Fewer misses than primary only (pp)");ax.legend(loc="best",ncol=2,fontsize=7);grid_axis(ax,"y")
    st.fig(fig,7,"mobility_inputs","Policy performance across mobility inputs",
      "Markers show the miss percentage saved versus each workload’s own primary-only policy. Negative values indicate more misses than the local primary-only control. Lines connect the same policy across both workloads.")
    st.manifest["findings"]["mobility_miss_pct"]={p:{str(m):float(mob.loc[p,m]) for m in st.mobility} for p in MAIN}


def latency_and_classes(st):
    fields=["mean_latency_ms","p50_ms","p95_ms","p99_ms"]
    order=st.ordered();s=st.summ
    st.table(5,"latency","Response-time distribution (ms)",["Policy","Mean","P50","P95","P99"],
        [[POLICIES[p]]+[fixed(s.loc[p,x],1) for x in fields] for p in order],
        "Values combine both workload inputs with equal weights. Response time is measured to the first returned result. Each value averages run-level statistics equally and is not a quantile of pooled tasks.")
    fig,ax=plt.subplots(figsize=(6.7,3.5),layout="constrained")
    for i,p in enumerate(order):
        vals=s.loc[p,["p50_ms","p95_ms","p99_ms"]].to_numpy(dtype=float)
        ax.plot([vals[0],vals[2]],[i,i],lw=1,c="#9AADB0")
        for v,m,c,lab in zip(vals,["o","s","D"],["#F9FBFB","#6D949D",GREEN],["P50","P95","P99"]):
            ax.scatter(v,i,c=c,marker=m,s=23,edgecolors="#536F75" if m=="o" else c,lw=.65,label=lab if i==0 else None,zorder=3)
    ax.set_yticks(range(len(order)),[POLICIES[p] for p in order]);ax.invert_yaxis()
    ax.set_xlabel("Response time (ms)");ax.legend(loc="best",ncol=3,fontsize=7,handletextpad=.2,columnspacing=.7);grid_axis(ax)
    st.fig(fig,6,"latency_tails","Central and tail response times",
       "Each mark is the equal-weight mean of the corresponding run-level first-result quantile. Segments connect the median and 99th percentile for the same policy.")
    class_m=st.matrix("class_id","miss_rate",source=st.c,scale=100)
    if set(st.classes)-set(class_m.columns):
        raise ValueError("Missing deadline classes")
    st.table(7,"deadline_classes","Deadline misses within each task class",["Policy"]+[scenario_name(v)+" (%)" for v in st.classes],
             [[POLICIES[p]]+[fixed(class_m.loc[p,c]) for c in st.classes] for p in order],
             "Both workload inputs receive equal weight. Within each class, run-level miss percentages are weighted equally across fixed scenarios and seeds.")
    fig,ax=plt.subplots(figsize=(6.35,3.1),layout="constrained")
    delta=class_m.loc[[p for p in MAIN if p!=PROPOSED],st.classes]-class_m.loc[PROPOSED,st.classes].values
    matrix=delta.T.to_numpy();lim=max(.01,float(np.abs(matrix).max()))
    im=ax.imshow(matrix,aspect="auto",cmap=LinearSegmentedColormap.from_list("diff",["#9D4E4E","#FAF8F3","#066964"]),norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    ax.set_yticks(range(3),[scenario_name(c) for c in st.classes])
    ax.set_xticks(range(len(delta)),[POLICIES[p] for p in delta.index],ha="right",rotation=39,fontsize=7.4)
    cb=fig.colorbar(im,ax=ax,orientation="horizontal",shrink=.65,aspect=38,pad=.03)
    cb.set_label("Baseline minus joint-risk deadline misses (pp)",fontsize=7.8)
    st.fig(fig,8,"deadline_classes","Paired miss-rate differences across task classes",
        "Color shows baseline minus joint-risk miss percentage within each class. Green indicates lower miss percentage for joint risk and red indicates lower miss percentage for the named baseline.")
    st.manifest["findings"]["class_miss_pct"]={p:{c:float(class_m.loc[p,c]) for c in st.classes} for p in MAIN}
    st.manifest["findings"]["latency_ms"]={p:{f:float(s.loc[p,f]) for f in fields} for p in MAIN}


def resources(st):
    order=st.ordered(); s=st.summ
    st.table(8,"resource_use","Resources consumed by replication",
      ["Policy","Duplicated tasks (%)","Extra input bytes (%)","Duplicate work (ms/task)"],
      [[POLICIES[p],fixed(100*s.loc[p,"replica_rate"]),fixed(100*s.loc[p,"extra_byte_ratio"]),fixed(s.loc[p,"duplicate_work_per_task_ms"])]
       for p in order],
      "Both workload inputs receive equal weight. Extra input bytes use total primary input bytes as the denominator. Duplicate work is the mean backup processing time per original task. Values are equal-weight means of run-level ratios.")
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    for p in MECHANISMS:
        grouped=st.m[st.m.policy==p].groupby("budget")[["extra_byte_ratio","miss_rate"]].mean().loc[st.budgets]*100
        for ax,field in zip(axes,["extra_byte_ratio","miss_rate"]):
            ax.plot([b*100 for b in st.budgets],grouped[field],c=policy_color(p),marker=SHAPES[p],
                    lw=1.9 if p==PROPOSED else 1.15,ms=4.6,label=POLICIES[p])
    for ax in axes:
        ax.set_xlabel("Duplicate-byte cap (%)");ax.set_xticks([b*100 for b in st.budgets]);grid_axis(ax,"y")
    axes[0].set_ylabel("Actual extra input bytes (%)");axes[1].set_ylabel("Deadline misses (%)")
    ax=axes[0];ax.plot([min(st.budgets)*100,max(st.budgets)*100],[min(st.budgets)*100,max(st.budgets)*100],
                        ls=":",c="#9BA7A8",zorder=0,lw=.9)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=7,handlelength=1.6)
    st.fig(fig,9,"budget_use","Resource consumption and deadline outcomes as the cap increases",
          "Policy allowance and actual spending are reported separately. The dotted line marks full use of the allowed input bytes. The plotted policies were prespecified.")
    # Aggregate the counts inside each run before averaging across scenarios and seeds.
    t=st.m.copy()
    t.loc[t.copies.eq(0),["same_path_share","late_both_rate"]]=np.nan
    t["rescues_100_tasks"]=100*t.rescues/t.tasks
    t["rescues_100_replicas"]=100*t.rescues/t.copies.replace(0,np.nan)
    stats=t.groupby("policy")[["rescues_100_tasks","rescues_100_replicas","same_path_share","late_both_rate"]].mean()
    rows=[]
    for p in order:
        vals=stats.loc[p]
        rows.append([POLICIES[p],fixed(vals.rescues_100_tasks),fixed(vals.rescues_100_replicas),
                     fixed(100*vals.same_path_share) if p!="primary_only" else "—",
                     fixed(100*vals.late_both_rate) if p!="primary_only" else "—"])
    st.table(9,"backup_outcomes","Backup selection and paired outcomes",
        ["Policy","Rescues / 100 tasks","Rescues / 100 copies","Same trunk (%)","Both late (%)"],rows,
        "Both workload inputs receive equal weight. A rescue is a replicated task for which only the backup meets the deadline. Path and paired-outcome percentages condition on tasks with a backup; zero-backup policies have no conditional value. Rescue counts describe the realized system, not a counterfactual no-replication run.")
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),sharey=True,layout="constrained")
    active=[p for p in order if p!="primary_only"]
    for i,p in enumerate(active):
        c=policy_color(p)
        axes[0].scatter(stats.loc[p,"same_path_share"]*100,i,s=24,c=c,marker="D" if p==PROPOSED else "o")
        axes[1].scatter(stats.loc[p,"rescues_100_replicas"],i,s=24,c=c,marker="D" if p==PROPOSED else "o")
    axes[0].set_yticks(range(len(active)),[POLICIES[p] for p in active]);axes[0].invert_yaxis()
    axes[0].set_xlabel("Backups sharing primary trunk (%)");axes[1].set_xlabel("Rescues per 100 backups")
    for ax in axes: grid_axis(ax)
    st.fig(fig,10,"backup_selection","Path selection and realized usefulness of backups",
      "Both outcomes are conditional on issuing a backup. These comparisons describe each policy’s selected tasks; they do not estimate a causal effect of using a path.")
    st.manifest["findings"]["resources"]={p:{
        "replica_pct":float(100*s.loc[p,"replica_rate"]),"extra_bytes_pct":float(100*s.loc[p,"extra_byte_ratio"]),
        "duplicate_work_per_task_ms":float(s.loc[p,"duplicate_work_per_task_ms"]),
        "rescues_100_tasks":float(stats.loc[p,"rescues_100_tasks"]),
        "rescues_100_replicas":None if pd.isna(stats.loc[p,"rescues_100_replicas"]) else float(stats.loc[p,"rescues_100_replicas"])}
        for p in MAIN}


def ablation(st):
    allrows=st.r[st.r.policy.isin(ABLATIONS)]
    m=allrows.pivot_table(index=FACTORS+["seed"],columns="policy",values="miss_rate")
    if set(ABLATIONS)-set(m) or m[ABLATIONS].isna().any().any():
        raise ValueError("All proposed-component ablations must run for all paired units")
    av=m.groupby("seed").mean().loc[st.seeds]*100
    by=st.matrix("coupling","miss_rate",source=allrows,scale=100)
    rows=[];effects={}
    for p in ABLATIONS:
        diff=av[p]-av[PROPOSED];v=diff.mean();lo,hi=st.ci(diff)
        rows.append([POLICIES[p],fixed(av[p].mean()),fixed(v,3),bound(lo,hi,3)]+[fixed(by.loc[p,c]) for c in st.couplings])
        effects[p]={"miss_pct":float(av[p].mean()),"delta_pp":float(v),"ci":[float(lo),float(hi)]}
    st.table(10,"ablation","Controlled component removals",
      ["Variant","Miss (%)","Δ (pp)","95% CI (pp)"]+[scenario_name(c)+" (%)" for c in st.couplings],rows,
      "Results combine both workload inputs with equal weights. Positive Δ means higher misses after removing the named component. Independent risk is the dependence-removal control and is also one of the ten main baselines.")
    fig,ax=plt.subplots(figsize=(6.8,2.8),layout="constrained")
    candidates=ABLATIONS[1:]
    for i,p in enumerate(candidates):
        for j,c in enumerate(st.couplings):
            sample=m.xs(c,level="coupling").groupby("seed").mean().loc[st.seeds]
            d=(sample[p]-sample[PROPOSED])*100
            v=d.mean();lo,hi=st.ci(d);y=i+(j-.5)*.22
            col=[GREEN,"#A2522F"][j];ax.plot([lo,hi],[y,y],lw=1.5,c=col)
            ax.scatter(v,y,s=26,marker=["o","s"][j],c=col,label=scenario_name(c)+" coupling" if i==0 else None,zorder=4)
    ax.axvline(0,c=GRAY,ls="--",lw=.75);ax.set_yticks(range(len(candidates)),[POLICIES[p] for p in candidates]);ax.invert_yaxis()
    ax.set_xlabel("Variant minus full-policy miss percentage (percentage points)");ax.legend(loc="best",fontsize=7.5);grid_axis(ax)
    st.fig(fig,11,"component_ablation","Effect of component removal at each coupling level",
      "Positive changes in misses favor the full policy. Whiskers show nominal 95% intervals obtained by resampling seed blocks within each fixed coupling level.")
    st.manifest["findings"]["ablation"]=effects


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--bootstrap-reps",type=int,default=10000)
    parser.add_argument("--architecture-only",action="store_true")
    args=parser.parse_args()
    if args.architecture_only:
        out=args.results/"figures";out.mkdir(parents=True,exist_ok=True)
        fig=diagram()
        for ext in ["png","pdf"]:
            fig.savefig(out/f"fig01_architecture.{ext}",dpi=300,bbox_inches="tight",pad_inches=.065)
        plt.close(fig);return
    st=Study(args.results,args.bootstrap_reps)
    st.fig(diagram(),1,"architecture","Hybrid replication architecture",
           "Causal queue observations feed a route-delay model and a dependence-aware joint-risk model. A priced decision with a hard duplicate-byte ceiling selects an optional backup. Delayed completion feedback updates the estimates.")
    main_comparison(st);factors(st);latency_and_classes(st);resources(st);ablation(st)
    st.write_manifest()
    print(f"Created {len(st.manifest['tables'])} tables and {len(st.manifest['figures'])} figures in {st.dir}.")


if __name__=="__main__":
    main()
