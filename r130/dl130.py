import requests, io, zipfile, concurrent.futures as cf, pandas as pd, numpy as np
B="https://data.binance.vision/data/futures/um/monthly/klines"
ms=[f"{y}-{m:02d}" for y in range(2020,2027) for m in range(1,13) if (y,m)<=(2026,11)]
def get(a):
    s,m=a
    for _ in range(4):
        try:
            r=requests.get(f"{B}/{s}/1m/{s}-1m-{m}.zip",timeout=120)
            if r.status_code==404: return None
            z=zipfile.ZipFile(io.BytesIO(r.content)); d=pd.read_csv(z.open(z.namelist()[0]),header=None)
            if not str(d.iloc[0,0]).isdigit(): d=d.iloc[1:]
            return d.iloc[:,:5].astype(float)
        except Exception: pass
    raise RuntimeError(a)
for s in ["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT","DOGEUSDT"]:
    with cf.ThreadPoolExecutor(12) as ex: parts=[p for p in ex.map(get,[(s,m) for m in ms]) if p is not None]
    d=pd.concat(parts); d.columns=["t","o","h","l","c"]; d=d.drop_duplicates("t").sort_values("t")
    np.savez_compressed(f"data/{s}.npz",t=d.t.values.astype(np.int64),o=d.o.values,h=d.h.values,l=d.l.values,c=d.c.values); print(s,len(d),len(parts),flush=True)
