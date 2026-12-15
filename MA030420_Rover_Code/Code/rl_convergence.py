
import gzip, json, csv
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study import HERE, Mode, batches, fit

if __name__ == "__main__":
    with gzip.open(HERE/"Data"/"FinalCheck"/"Raw.json.gz", "rt") as f:
        rec = json.load(f)
    names = ("wait_line_rl", "wait_rl", "envelope_rl")
    methods = {n: Mode(**{**rec["methods"][n], "rl": False}) for n in names}
    with ProcessPoolExecutor(max_workers=2) as pool:
        eps = batches(pool, rec["split"]["train"], rec["counts"]["train"]//16, methods, training=True)
    fig, ax = plt.subplots(figsize=(4.5, 2.6), layout="constrained")
    for n in names:
        res = []
        fit([s for _, o in eps for s in o.get(n, [])], residuals=res)
        print(n, "last 10 residuals:", [f"{r:.2e}" for r in res[-10:]])
        ax.semilogy(res, label=n)
    ax.axhline(1e-5, ls="--", c="gray")
    ax.set(xlabel="Sweep", ylabel="Max value change"); ax.legend(fontsize=7)
    fig.savefig(HERE/"Figures"/"RL_Convergence.png", dpi=300)
    
    rows = list(csv.DictReader(open(HERE/"Data"/"Controller_Summary.csv")))
    for r in sorted(rows, key=lambda r: (r["set"], r["method"])):
        print(r["set"], f'{r["method"]:14}', r["trials"], r["contacts"], r["close_arrivals"],
            f'{float(r["mean_capped_s"]):.2f}')