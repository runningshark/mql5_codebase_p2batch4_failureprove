# -*- coding: utf-8 -*-
"""第一百三十轮：MQL5 代码库全量翻查第二阶段第 4 批（要自定义指标的 EA）。规则见 登记.md。用法：python r130.py"""
import json, sys, importlib, time
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [".", "out_40", "out_41", "out_42", "out_43"]
from eng import *

SEED = 130
MODS = ["funcs_40", "funcs_41", "funcs_42", "funcs_43"]


def one(ci):
    c = COINS[ci]; D = load(c); rows = []; log = []
    for mn in MODS:
        for f in importlib.import_module(mn).FUNCS:
            t0 = time.time()
            try:
                tr = f(D, c); rows += tr; log.append((f.__name__, len(tr), round(time.time() - t0, 1), ""))
            except Exception as e:
                log.append((f.__name__, 0, 0, repr(e)))
    rn = rand_ctrl(D, rows, np.random.default_rng(SEED + ci), EXCL)
    df = pd.DataFrame(rows); del rows
    df["rnd"] = rn
    for col in ("ea", "coin", "tf"): df[col] = df[col].astype("category")
    import tempfile, os; p = os.path.join(tempfile.gettempdir(), f"part_{c}.pkl"); df.to_pickle(p)
    return c, p, log


def main():
    parts = []; logs = {}
    with ProcessPoolExecutor(2) as ex:
        for c, p, lg in ex.map(one, range(len(COINS))):
            d = pd.read_pickle(p); parts.append(d); logs[c] = lg; print(c, len(d), [x for x in lg if x[3]], flush=True)
    json.dump(logs, open("runlog130.json", "w"), ensure_ascii=False, indent=0)
    df = pd.concat(parts, ignore_index=True); df["ea"] = df["ea"].astype(str); df["coin"] = df["coin"].astype(str); df["tf"] = df["tf"].astype(str); df.to_csv("trades130.csv.gz", index=False, compression="gzip")
    out = {ea: judge(g) for ea, g in df.groupby("ea")}
    json.dump(out, open("results130.json", "w"), ensure_ascii=False, indent=1)
    for k, v in out.items():
        print(k, v["n"], v["net_pct"], v["t"], v["vs_rand_pct"], v["t_vs_rand"], v["net_2020_22"], v["net_2023_26"], v["verdict"])


if __name__ == "__main__":
    main()
