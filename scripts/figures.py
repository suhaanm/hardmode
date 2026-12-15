"""README figures (light theme, PNG @2x). Reads results/analysis.json (and readout/fluency within it)."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RED, BLUE, GRAY = "#ec4647", "#257de0", "#8a8a8a"
BLUE_L, RED_L = "#84b9f3", "#f59a9a"
TEXT, TEXT2, RULE = "#191919", "#666666", "#e4e4e0"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": RULE, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
R = pathlib.Path("results")
OUT = R / "figures"


def series(C, cond):
    pts = sorted(((float(k.split(":")[1]), v) for k, v in C.items() if k.split(":")[0] == cond), key=lambda z: z[0])
    return pts


def dial_axis(ax):
    ax.axvline(0, color=RULE, lw=1.2, zorder=0)
    ax.set_xticks([-4, -2, 0, 2, 4], ["−4", "−2", "0", "+2", "+4"])
    ax.set_xlabel("← easier      dial      harder →")


def fig_dial(A):
    C = A["conditions"]
    panels = [("correct", "Accuracy (%)", 100), ("n_tokens", "Tokens written", 1),
              ("any_verify", "Solutions that check their work (%)", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (m, title, k) in zip(axes, panels):
        hard = series(C, "hard")
        x = np.array([a for a, _ in hard])
        y = np.array([v[m] for _, v in hard]) * k
        lo = np.array([v[m + "_ci"][0] for _, v in hard]) * k
        hi = np.array([v[m + "_ci"][1] for _, v in hard]) * k
        ax.fill_between(x, lo, hi, color=RED, alpha=0.12, lw=0)
        ax.plot(x, y, color=RED, lw=2, marker="o", ms=5, label="difficulty direction", zorder=3)
        first = True
        for cond in sorted({c.split(":")[0] for c in C if c.startswith("rand")}):
            pts = series(C, cond)
            ax.scatter([a for a, _ in pts], [v[m] * k for _, v in pts], s=36, facecolor="white", edgecolor=GRAY,
                       lw=1.6, zorder=4, label="random directions, same length" if first else None)
            first = False
        dial_axis(ax)
        ax.set_title(title)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Turning the \"this is hard\" dial on Qwen2.5-1.5B-Instruct", x=0.07, ha="left", fontsize=14, fontweight="bold",
                 y=1.04)
    fig.savefig(OUT / "fig_dial.png")
    plt.close(fig)


def fig_readout(A):
    if "readout" not in A:
        return
    C = A["readout"]["conditions"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    hard = series(C, "hard")
    ax.plot([a for a, _ in hard], [v["mean_p_correct"] for _, v in hard], color=RED, lw=2, marker="o", ms=5,
            label="difficulty direction")
    first = True
    for cond in sorted({c.split(":")[0] for c in C if c.startswith("rand")}):
        pts = series(C, cond)
        ax.scatter([a for a, _ in pts], [v["mean_p_correct"] for _, v in pts], s=36, facecolor="white",
                   edgecolor=GRAY, lw=1.6, zorder=4, label="random directions, same length" if first else None)
        first = False
    dial_axis(ax)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Mean P(correct)")
    ax.set_title(f"A probe's estimate of P(correct), read at layer {A['readout']['readout_layer']}")
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(OUT / "fig_readout.png")
    plt.close(fig)


def fig_buckets(A):
    Bk = A["by_bucket"]
    alphas = [a for a in [-4, -2, 2, 4] if f"hard:{a:+g}" in Bk]
    buckets = ["never (0/4)", "sometimes (1-3/4)", "always (4/4)"]
    cols = {-4: BLUE, -2: BLUE_L, 2: RED_L, 4: RED}
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.8 / max(1, len(alphas))
    for i, a in enumerate(alphas):
        e = Bk[f"hard:{a:+g}"]
        xs = np.arange(len(buckets)) + (i - (len(alphas) - 1) / 2) * w
        ys = [100 * e[b]["diff_vs_base"] if b in e else np.nan for b in buckets]
        lo = [100 * (e[b]["diff_vs_base"] - e[b]["ci"][0]) if b in e else 0 for b in buckets]
        hi = [100 * (e[b]["ci"][1] - e[b]["diff_vs_base"]) if b in e else 0 for b in buckets]
        ax.bar(xs, ys, width=w * 0.92, color=cols[a], label=f"dial {a:+g}", yerr=[lo, hi], ecolor=TEXT2, capsize=2,
               error_kw={"lw": 0.8})
    ax.axhline(0, color=TEXT2, lw=1)
    n = {b: Bk["hard:+0"][b]["n"] for b in buckets if b in Bk.get("hard:+0", {})}
    ax.set_xticks(range(len(buckets)), [f"{b}\nn={n.get(b, '?')}" for b in buckets])
    ax.set_xlabel("How often the model solved the problem in hunch (4 sampled attempts)")
    ax.set_ylabel("Accuracy change vs dial 0 (points)")
    ax.set_title("Accuracy change from steering, by how hard the problem is")
    ax.set_ylim(-62, 6)
    ax.legend(fontsize=9, ncol=4, loc="lower left")
    fig.savefig(OUT / "fig_buckets.png")
    plt.close(fig)


def fig_quality(A):
    C = A["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    hard = series(C, "hard")
    ax = axes[0]
    ax.plot([a for a, _ in hard], [100 * v["rep4"] for _, v in hard], color=RED, lw=2, marker="o", ms=5)
    for cond in sorted({c.split(":")[0] for c in C if c.startswith("rand")}):
        pts = series(C, cond)
        ax.scatter([a for a, _ in pts], [100 * v["rep4"] for _, v in pts], s=36, facecolor="white", edgecolor=GRAY,
                   lw=1.6, zorder=4)
    dial_axis(ax)
    ax.set_title("Repeated 4-grams (%)")
    if "fluency" in A:
        F = A["fluency"]["conditions"]
        ax = axes[1]
        fh = series(F, "hard")
        ax.plot([a for a, _ in fh], [v["mean_nll"] for _, v in fh], color=RED, lw=2, marker="o", ms=5,
                label="difficulty direction")
        first = True
        for cond in sorted({c.split(":")[0] for c in F if c.startswith("rand")}):
            pts = series(F, cond)
            ax.scatter([a for a, _ in pts], [v["mean_nll"] for _, v in pts], s=36, facecolor="white",
                       edgecolor=GRAY, lw=1.6, zorder=4, label="random directions" if first else None)
            first = False
        dial_axis(ax)
        ax.set_title("Surprise to the unsteered model (NLL/token)")
        ax.legend(fontsize=9, loc="upper center")
    else:
        axes[1].axis("off")
    fig.savefig(OUT / "fig_quality.png")
    plt.close(fig)


def fig_confidence(A):
    """Exploratory: share of solutions that check their work against where the readout ended up."""
    E = A.get("exploratory_readout_vs_behaviour")
    if not E:
        return
    m = E["measures"]["any_verify"]
    x = -np.array(E["readout_logit"])  # log-odds of failing
    y = 100 * np.array(m["values"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for name, xi, yi in zip(E["conditions"], x, y):
        cond, a = name.split(":")
        hard = cond == "hard"
        ax.scatter(xi, yi, s=40, zorder=4, lw=1.6, facecolor=RED if hard else "white",
                   edgecolor=RED if hard else GRAY)
        lab = ("dial " + ("0" if float(a) == 0 else a.replace("-", "−"))) if hard else \
            f"random {cond[-1]}, {a.replace('-', '−')}"
        left = name == "rand1:+4"  # keeps its label clear of the neighbouring point
        ax.annotate(lab, (xi, yi), xytext=(-6 if left else 6, -3), textcoords="offset points", fontsize=8,
                    color=TEXT if hard else TEXT2, ha="right" if left else "left")
    ps = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    ax.set_xticks(np.log(ps / (1 - ps)), ["0.1%", "1%", "10%", "50%", "90%", "99%", "99.9%"])
    ax.set_xlim(-7.6, 9.4)
    ax.set_xlabel("Probe's forecast that the model will fail, layer 24 (at the mean log-odds)")
    ax.set_ylabel("Solutions that check their work (%)")
    ax.set_title("Self-checking tends to rise as the probe's confidence falls")
    ax.scatter([], [], s=40, facecolor=RED, edgecolor=RED, label="difficulty direction")
    ax.scatter([], [], s=40, facecolor="white", edgecolor=GRAY, lw=1.6, label="random directions")
    ax.legend(loc="upper left", fontsize=9)
    ax.text(0.99, 0.03, f"Spearman \u03c1 = {-m['rho']:.2f} across {E['n_conditions']} conditions\n"
            f"(95% interval {-m['ci'][1]:.2f} to {-m['ci'][0]:.2f}; exploratory)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    fig.savefig(OUT / "fig_confidence.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    A = json.load(open(R / "analysis.json"))
    for f in [fig_dial, fig_readout, fig_buckets, fig_quality, fig_confidence]:
        f(A)
    print("figures ->", OUT)
