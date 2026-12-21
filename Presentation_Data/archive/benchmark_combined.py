"""Follow-up SVM grid on both acoustic representations. Reuse kernels across C values."""
import benchmark_setups as bench
from benchmark_variants import configure, combined
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
import pandas as pd
import time

GRID = [
    ("standard", 0.5, (1, 2, 3, 5)),
    ("standard", 1, (1.5, 3, 5, 10)),
    ("standard", 1.5, (0.5, 1, 2, 3)),
    ("power", 1, (0.5, 1.5, 2, 3)),
    ("prosody_x1.5", 1, (0.5, 1.5, 2, 3)),
    ("static_x1.5", 1, (0.5, 1.5, 2, 3)),
]


def main():
    path = bench.OUT / "combined_folds.csv"
    bench.OUT.mkdir(exist_ok=True, parents=True)
    tables, y, folds = bench.read_data()
    x = combined(tables)
    done = set()
    if path.exists():
        existing = pd.read_csv(path)
        done = set(zip(existing.fold, existing.setup))
    for fold in range(5):
        val = folds == fold
        for transform, factor, values in GRID:
            names = {c: f"{transform} C={c} gamma={factor}*scale" for c in values}
            remaining = [c for c in values if (fold, names[c]) not in done]
            if not remaining:
                continue
            start = time.perf_counter()
            pipeline, cols = configure(transform, x.columns)
            prep = pipeline[:-1]
            a = prep.fit_transform(x.loc[~val, cols], y[~val])
            b = prep.transform(x.loc[val, cols])
            gamma = factor / (a.shape[1] * a.var())
            kernel = rbf_kernel(a, gamma=gamma)
            query = rbf_kernel(b, a, gamma=gamma)
            prep_time = time.perf_counter() - start
            for c in remaining:
                start = time.perf_counter()
                svc = SVC(C=c, kernel="precomputed", cache_size=100)
                pred = svc.fit(kernel, y[~val]).predict(query)
                row = dict(source="both", setup=names[c], model="SVC", fold=fold, n_val=val.sum(),
                           features=a.shape[1], **bench.metrics(y[val], pred),
                           seconds=prep_time + time.perf_counter() - start, error="")
                pd.DataFrame([row]).to_csv(path, header=not path.exists(), mode="a", index=False)
            del kernel, query
        print("Finished combined SVM grid, fold", fold, flush=True)


if __name__ == "__main__":
    main()

