"""CWRU, вариант 18. Все преобразования обучаются на файлах 0–2 hp."""

import csv
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from scipy import io, signal, stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, FactorAnalysis, FastICA
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
SEED, FS, W = 117173, 12000, 2048
N_PC, MIN_SAMPLES = 4, 8
BASE = [97, 105, 118, 130]
TYPES = ["Норма", "Внутр. кольцо", "Шарик", "Наруж. кольцо"]
FEATURES = ["RMS", "Пик", "Пик / RMS", "Эксцесс", "Асимметрия", "Центр", "Ширина"] + [
    f"E{i}–{i + 1}" for i in range(5)
]
MODES = ["Центрирование", "Стандартизация"]


def save(name, header, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def source(number):
    path = ROOT / "data" / f"{number}.mat"
    checks = {
        p: h
        for h, p in (
            line.split() for line in (ROOT / "data" / "SHA256SUMS").read_text().splitlines()
        )
    }
    expected = checks[f"data/{number}.mat"]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f"https://engineering.case.edu/sites/default/files/{number}.mat"
        with urllib.request.urlopen(url, timeout=120) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Не совпадает SHA-256 загруженного файла {number}")
        path.write_bytes(raw)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Проверьте контрольную сумму {path}")
    key = f"X{number:03}_DE_time"  # 99.mat содержит также X098_DE_time
    return io.loadmat(path, variable_names=[key])[key].ravel()


def features(x):
    x = x[: len(x) // W * W].reshape(-1, W)
    x = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=1))
    peak = np.abs(x).max(axis=1)
    freq, power = signal.periodogram(x, FS, window="hann", detrend=False)
    mass = power / power.sum(axis=1, keepdims=True)
    center = mass @ freq
    width = np.sqrt(np.sum(mass * (freq - center[:, None]) ** 2, axis=1))
    bands = np.column_stack(
        [mass[:, np.minimum(freq // 1000, 5) == j].sum(axis=1) for j in range(6)]
    )
    return np.column_stack(
        [
            rms,
            peak,
            peak / rms,
            stats.kurtosis(x, axis=1),
            stats.skew(x, axis=1),
            center,
            width,
            bands[:, :5],
        ]
    ), bands


def read_data():
    records, xs, bs, meta = [], [], [], []
    for label, start in enumerate(BASE):
        for hp in range(4):
            number = start + hp
            raw = source(number)
            if not np.isfinite(raw).all():
                raise ValueError(f"Пропуски в {number}.mat")
            x = signal.resample_poly(raw, 1, 4) if label == 0 else raw
            mat, bands = features(x)
            xs.append(mat)
            bs.append(bands)
            meta.extend((number, hp, label, i * W) for i in range(len(mat)))
            q1, q3 = np.percentile(mat[:, 0], [25, 75])
            flags = np.sum(np.abs(mat[:, 0] - (q1 + q3) / 2) > 2 * (q3 - q1))
            records.append(
                [
                    number,
                    TYPES[label],
                    hp,
                    len(raw),
                    len(x),
                    len(mat),
                    len(x) % W,
                    np.median(mat[:, 0]),
                    flags,
                ]
            )
    X, bands = np.vstack(xs), np.vstack(bs)
    ids, hp, labels, _ = np.array(meta).T
    train = hp < 3
    assert np.isfinite(X).all() and (np.ptp(X[train], axis=0) > 0).all()
    assert X.shape[0] <= 1200 and X.shape[1] <= 20
    assert not set(ids[train]) & set(ids[~train])
    save(
        "files",
        [
            "file",
            "state",
            "hp",
            "raw",
            "resampled",
            "windows",
            "tail",
            "median_rms",
            "rms_flags",
        ],
        records,
    )
    save(
        "windows",
        ["file", "hp", "class", "start_12k", *FEATURES, "E5–6"],
        [(*row, *v, b[-1]) for row, v, b in zip(meta, X, bands)],
    )
    return {
        "X": X,
        "bands": bands,
        "ids": ids,
        "hp": hp,
        "labels": labels,
        "train": train,
        "records": records,
    }


def decompositions(d):
    X, tr = d["X"], d["train"]
    scaler = StandardScaler().fit(X[tr])
    z = scaler.transform(X)
    spectra, errors = [], []
    for mode, data in zip(MODES, [X, z]):
        p = PCA(svd_solver="full").fit(data[tr])
        spectra.append(p.explained_variance_ratio_)
        coords = p.transform(data)
        for rank in range(1, X.shape[1] + 1):
            reduced = coords.copy()
            reduced[:, rank:] = 0
            diff = p.inverse_transform(reduced) - data
            if data is X:
                diff /= scaler.scale_
            errors.append(
                [
                    mode,
                    rank,
                    spectra[-1][rank - 1],
                    spectra[-1][:rank].sum(),
                    *[np.mean(diff[m] ** 2) ** 0.5 for m in [tr, ~tr]],
                ]
            )
        if data is X:
            centered = coords[:, :N_PC]
    save(
        "pca",
        ["mode", "rank", "variance", "cumulative", "train_rmse", "test_rmse"],
        errors,
    )
    models, scores = {}, []
    for k in [2, 3, 5]:
        fa = FactorAnalysis(
            n_components=k,
            svd_method="lapack",
            rotation="varimax",
            random_state=SEED,
            max_iter=5000,
        ).fit(z[tr])
        models[k] = fa
        scores.append([k, fa.score(z[tr]), fa.score(z[~tr]), fa.n_iter_])
        save(
            f"fa{k}",
            ["feature", *[f"F{i + 1}" for i in range(k)], "noise_variance"],
            zip(FEATURES, *fa.components_, fa.noise_variance_),
        )
    save("fa", ["rank", "train", "test", "iterations"], scores)
    save(
        "axes",
        ["feature", *[f"PC{i + 1}" for i in range(X.shape[1])]],
        zip(FEATURES, *p.components_),
    )
    d.update(
        z=z,
        spectra=np.array(spectra),
        errors=errors,
        axes=p.components_,
        pcs=coords[:, :N_PC],
        centered=centered,
        fa=models,
        scores=scores,
    )


def metrics(x, y):
    mask = y != -1
    sizes = np.unique(y[mask], return_counts=True)[1]
    sil, db = np.nan, np.nan
    if 1 < len(sizes) < mask.sum() and mask.mean() >= 0.1:
        sil = silhouette_score(x[mask], y[mask])
        db = davies_bouldin_score(x[mask], y[mask])
    return [
        len(sizes),
        "/".join(map(str, sorted(sizes, reverse=True))),
        1 - mask.mean(),
        sil,
        db,
    ]


def kmeans(k):
    return KMeans(n_clusters=k, n_init=30, random_state=SEED)


def cluster(d):
    train = d["train"]
    x, ids = d["pcs"][train], d["ids"][train]
    grid, chosen, preds = [], [], []
    for name, make in [
        ("KMeans", kmeans),
        (
            "Ward",
            lambda k: AgglomerativeClustering(
                n_clusters=k, linkage="ward", compute_distances=True
            ),
        ),
    ]:
        candidates = []
        for k in range(2, 7):
            model = make(k).fit(x)
            y = model.labels_
            stability = []
            for file in np.unique(ids):
                keep = ids != file
                stability.append(ari(y[keep], make(k).fit_predict(x[keep])))
            row = [name, k, *metrics(x, y), np.mean(stability), min(stability)]
            grid.append(row)
            candidates.append((row, model))
        # Mean of silhouette and mean leave-file-out ARI. No labels involved.
        row, model = max(candidates, key=lambda c: c[0][5] + c[0][7])
        chosen.append(row)
        preds.append(model.labels_)
        if name == "Ward":
            d["dist"] = model.distances_
        else:
            d["km"] = model
    distances = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(x).kneighbors(x)[0][:, -1]
    dbrows = []
    for q in [50, 65, 75, 85, 90, 95, 98, 99]:
        eps = np.percentile(distances, q)
        y = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(x)
        row = ["DBSCAN", eps, *metrics(x, y), np.nan, np.nan, q]
        dbrows.append((row, y))
    row, y = dbrows[4]  # заранее фиксируем 90-й процентиль
    chosen.append(row)
    preds.append(y)
    header = [
        "method",
        "parameter",
        "clusters",
        "sizes",
        "noise",
        "silhouette",
        "DB",
        "mean_ARI",
        "min_ARI",
    ]
    save("clusters", header + ["q"], [r + [""] for r in grid] + [r for r, _ in dbrows])
    save(
        "groups",
        ["file", "PC1", "PC2", "PC3", "PC4", "KMeans", "Ward", "DBSCAN"],
        zip(ids, *x.T, *preds),
    )
    d.update(
        grid=grid,
        chosen=chosen,
        preds=preds,
        knn=np.sort(distances),
        dbrows=[r for r, _ in dbrows],
    )


def validate(d):
    tr, y, z = d["train"], d["labels"], d["z"]
    km = d["km"]
    ykm = km.predict(d["pcs"])
    split = [tr, ~tr]
    d["counts"] = [
        np.array(
            [np.bincount(ykm[m & (y == i)], minlength=km.n_clusters) for i in range(4)]
        )
        for m in split
    ]
    checks = []
    for name, cols in [
        ("RMS", [0]),
        ("Форма импульса", [2, 3, 4]),
        ("Доли полос", range(7, 12)),
        ("Без RMS и пика", range(2, 12)),
        ("Все признаки", range(12)),
    ]:
        a = z[:, cols]
        # Только постпроверка: ближайший средний профиль состояния
        means = np.stack([a[tr & (y == i)].mean(axis=0) for i in range(4)])
        pred = cdist(a, means).argmin(axis=1)
        correct = [(pred[(~tr) & (y == i)] == i).mean() for i in range(4)]
        checks.append([name, len(cols), *correct, np.mean(correct)])
    save("profiles", ["features", "n", *TYPES, "balanced_accuracy"], checks)

    def ica(seed):
        model = FastICA(
            n_components=3, whiten="unit-variance", max_iter=2000, random_state=seed
        )
        return model.fit(z[tr])

    base = ica(SEED)
    sources = base.transform(z)
    corr = np.abs(
        np.corrcoef(sources[~tr].T, ica(SEED + 1).transform(z[~tr]).T)[:3, 3:]
    )
    matched = corr[linear_sum_assignment(-corr)]
    save("ica", ["feature", "IC1", "IC2", "IC3"], zip(FEATURES, *base.mixing_.T))
    comp = []
    for name, coords in [
        ("PCA без деления на σ", d["centered"]),
        ("PCA со шкалой σ", d["pcs"]),
        ("FastICA", sources),
    ]:
        model = kmeans(km.n_clusters).fit(coords[tr])
        pred = model.predict(coords)
        comp.append(
            [
                name,
                silhouette_score(coords[tr], pred[tr]),
                *[ari(y[m], pred[m]) for m in split],
            ]
        )
    save("comparison", ["method", "silhouette", "train_ARI", "test_ARI"], comp)
    d.update(
        checks=checks,
        comp=comp,
        matched=matched,
        ica=base.mixing_,
        ykm=ykm,
        ext=[ari(y[tr][a != -1], a[a != -1]) for a in d["preds"]],
    )


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    d = read_data()
    decompositions(d)
    cluster(d)
    validate(d)
    return d
