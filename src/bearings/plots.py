import os

from .analysis import FEATURES, MIN_SAMPLES, MODES, OUT, TYPES

os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent / ".mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

COLORS = ["#147766", "#b44618", "#315aa5", "#943874", "#c38a13", "#008ba5"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#818996",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#dee5eb",
        "grid.linewidth": 0.6,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#192839",
        "text.color": "#192839",
        "legend.frameon": False,
    }
)


def export(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=250, facecolor="white")
    plt.close(fig)


def plots(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.55), layout="constrained")
    ranks = np.arange(1, len(FEATURES) + 1)
    for j, mode in enumerate(MODES):
        frac = d["spectra"][j] * 100
        a.bar(
            ranks + (j - 0.5) * 0.37,
            frac,
            width=0.37,
            color=COLORS[j],
            alpha=0.65,
            label=mode,
        )
        a.plot(ranks, frac.cumsum(), color=COLORS[j], marker=".", lw=1.6)
        err = [row for row in d["errors"] if row[0] == mode]
        for i, style in [(4, "--"), (5, "-")]:
            b.plot(
                ranks,
                [r[i] for r in err],
                style,
                color=COLORS[j],
                marker="." if i == 5 else None,
                label=("Обучение" if i == 4 else "Проверка") if j == 0 else None,
            )
    a.set(
        title="Доля и накопленная сумма",
        ylabel="Дисперсия, %",
        xlabel="Номер компоненты",
        xticks=ranks,
    )
    b.set(
        title="Восстановление признаков",
        ylabel="RMSE, ед. σ",
        xlabel="Число компонент",
        xticks=ranks,
    )
    a.legend(loc="center right", fontsize=9)
    b.legend(fontsize=9)
    export(fig, "spectrum")

    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(8, 4.45), layout="constrained", width_ratios=[4, 5, 1.8]
    )
    cmap = LinearSegmentedColormap.from_list("div", ["#a43812", "#fffefa", "#145c80"])
    for ax, m, prefix in [
        (a, d["axes"][:4].T, "PC"),
        (b, d["fa"][5].components_.T, "F"),
    ]:
        ax.grid(False)
        ax.imshow(m, aspect="auto", vmin=-1, vmax=1, cmap=cmap)
        ax.set(
            xticks=np.arange(m.shape[1]),
            xticklabels=[f"{prefix}{i + 1}" for i in range(m.shape[1])],
            yticks=np.arange(len(m)),
            yticklabels=FEATURES if ax == a else [],
            title="Веса PCA" if ax == a else "Нагрузки FA",
        )
        for (i, j), v in np.ndenumerate(m):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(v) > 0.6 else "#102237",
            )
    c.barh(np.arange(len(FEATURES)), d["fa"][5].noise_variance_, color=COLORS[2])
    c.set(
        ylim=(len(FEATURES) - 0.5, -0.5),
        yticks=[],
        xlim=(0, 1.03),
        title="Шум FA",
        xlabel="Дисперсия, σ²",
    )
    export(fig, "weights")

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    a.plot(range(1, 16), d["dist"][-15:][::-1], ".-", color=COLORS[2])
    a.set(
        xlabel="Число групп после слияния",
        ylabel="Расстояние Ward, усл. ед.",
        title="Последние слияния",
        xticks=[1, 3, 5, 7, 9, 11, 13, 15],
    )
    b.plot(np.arange(len(d["knn"])) + 1, d["knn"], color=COLORS[0])
    b.axhline(
        d["chosen"][2][1], color=COLORS[1], ls="--", label="ε по 90-му процентилю"
    )
    b.set(
        xlabel="Ранг окна",
        ylabel="Расстояние, усл. ед.",
        title=f"Сосед № {MIN_SAMPLES} с учётом себя",
    )
    b.legend(fontsize=9)
    export(fig, "selection")

    tr = d["train"]
    pcs = d["pcs"]
    fig, axes = plt.subplots(
        1, 3, figsize=(8.4, 3.45), sharex=True, sharey=True, layout="constrained"
    )
    for ax, row, labels in zip(axes, d["chosen"], d["preds"]):
        for k in np.unique(labels):
            x, y = pcs[tr][labels == k, :2].T
            ax.scatter(
                x,
                y,
                s=13,
                marker="x" if k < 0 else "o",
                color="#414751" if k < 0 else COLORS[k],
                alpha=0.77,
                linewidths=0.65 if k < 0 else 0,
                label="Шум" if k < 0 else str(k + 1),
            )
        ax.set(title=row[0], xlabel="PC1, усл. ед.")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            ncol=3,
            fontsize=8.5,
            handletextpad=0,
            columnspacing=0.45,
            markerscale=1.35,
        )
    axes[0].set_ylabel("PC2, усл. ед.")
    export(fig, "clusters")

    fig, axes = plt.subplots(
        1, 2, figsize=(8, 3.9), sharex=True, sharey=True, layout="constrained"
    )
    for ax, mask, title in zip(axes, [tr, ~tr], ["Обучение, 0–2 hp", "Проверка, 3 hp"]):
        for j, name in enumerate(TYPES):
            m = mask & (d["labels"] == j)
            ax.scatter(
                *pcs[m, :2].T,
                s=155 * d["X"][m, 0],
                alpha=0.56,
                color=COLORS[j],
                linewidths=0,
                label=name,
            )
        ax.set(title=title, xlabel="PC1, усл. ед.")
    axes[0].set_ylabel("PC2, усл. ед.")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        markerscale=1.3,
        handletextpad=0.2,
    )
    for v in [0.1, 0.3]:
        axes[1].scatter([], [], s=155 * v, color="#505b66", label=f"{v:.1f}")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(
        handles[-2:],
        labels[-2:],
        title="RMS, усл. ед.",
        loc="upper right",
        ncol=2,
        fontsize=8,
        title_fontsize=8,
        handletextpad=0.1,
        columnspacing=0.5,
    )
    export(fig, "physical")

    fig, axes = plt.subplots(
        2, 2, figsize=(8, 4.7), sharex=True, sharey=True, layout="constrained"
    )
    for j, ax in enumerate(axes.flat):
        m = d["labels"] == j
        ax.boxplot(
            d["bands"][m & tr] * 100,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": COLORS[j], "alpha": 0.75},
            medianprops={"color": "black"},
            widths=0.55,
            whis=(5, 95),
        )
        ax.scatter(
            range(1, 7),
            np.median(d["bands"][m & ~tr], axis=0) * 100,
            marker="D",
            s=24,
            facecolor="white",
            edgecolor="#172839",
            zorder=4,
        )
        ax.set(
            title=TYPES[j],
            xticks=range(1, 7),
            xticklabels=[f"{i}–{i + 1}" for i in range(6)],
            ylim=(-4, 104),
        )
    fig.supxlabel("Полоса частот, кГц", fontsize=10)
    fig.supylabel("Доля энергии, %", fontsize=10)
    export(fig, "bands")
