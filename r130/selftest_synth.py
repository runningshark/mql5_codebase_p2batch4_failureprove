# 合成数据自检：python3 selftest_synth.py out_K/funcs_K.py  （不读真实数据）
import sys, importlib.util, time, traceback, numpy as np
sys.path.insert(0, "r130")
import eng
def synth(days=240, seed=0):
    rng = np.random.default_rng(seed); n = days * 1440
    r = rng.standard_t(4, n) * 0.0009 + 0.0000005
    vol = np.exp(np.cumsum(rng.normal(0, 0.002, n)) * 0.3)
    c = 100 * np.exp(np.cumsum(r * np.clip(vol, 0.3, 3)))
    o = np.r_[c[0], c[:-1]]; sp = np.abs(rng.normal(0, 0.0006, n)) * c
    h = np.maximum(o, c) + sp; l = np.minimum(o, c) - sp
    t = 1577836800000 + np.arange(n, dtype=np.int64) * 60000
    return dict(t=t, o=o, h=h, l=l, c=c)
p = sys.argv[1]; spec = importlib.util.spec_from_file_location("f", p); m = importlib.util.module_from_spec(spec)
sys.path.insert(0, p.rsplit("/", 1)[0]); spec.loader.exec_module(m)
D = synth()
for f in m.FUNCS:
    t0 = time.time()
    try:
        tr = f(D, "SYNTH"); ok = all(np.isfinite(x["net"]) for x in tr)
        print(f"{f.__name__:12s} 笔数 {len(tr):6d}  {'OK' if ok and len(tr) else '!!! 0 笔或非有限值'}  {time.time()-t0:.1f}s  ea={tr[0]['ea'] if tr else ''}")
    except Exception as e:
        print(f"{f.__name__:12s} 报错: {type(e).__name__}: {e}"); traceback.print_exc(limit=2)
