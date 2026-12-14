"""So2Sat LCZ42 h5 -> Sentinel-2 float32 .npy (+ label int8)

원 h5 파일은 sen1(8밴드)·sen2(10밴드)를 float64 로 담고 있어 크다.
논문(Qiu et al. 2020)처럼 Sentinel-2 10밴드만 쓰므로 sen2 만 float32 로 옮겨
학습 때 메모리 사상(np.load mmap_mode='r')으로 빠르게 읽게 한다.

사용: python prep_s2.py --data DIR --out DIR --splits testing validation training
"""
import argparse
import os
import time

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--splits", nargs="+", default=["testing", "validation", "training"])
p.add_argument("--chunk", type=int, default=8192)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

for s in a.splits:
    t0 = time.time()
    src = os.path.join(a.data, f"{s}.h5")
    with h5py.File(src, "r") as f:
        n = f["sen2"].shape[0]
        x = np.lib.format.open_memmap(os.path.join(a.out, f"{s}_x.npy"), mode="w+",
                                      dtype=np.float32, shape=(n, 32, 32, 10))
        y = np.empty(n, dtype=np.int8)
        for i in range(0, n, a.chunk):
            j = min(i + a.chunk, n)
            x[i:j] = f["sen2"][i:j].astype(np.float32)
            y[i:j] = np.argmax(f["label"][i:j], axis=1).astype(np.int8)
        x.flush()
        del x
    np.save(os.path.join(a.out, f"{s}_y.npy"), y)
    cnt = np.bincount(y, minlength=17)
    print(f"[{s}] n={n}  {time.time() - t0:.0f}s  class counts={cnt.tolist()}", flush=True)
print("done")
