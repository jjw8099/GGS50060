"""학습 자료(prep/training_x.npy, float32 반사도)를 정수 DN(uint16, x10000)으로 바꿔 20000장씩 나눠 저장 (드라이브 업로드용).
검증과 시험도 같은 꼴로. 출력: OUT/training_x_dn_00.npy ..., training_y.npy, validation_*, testing_*"""
import sys, os, numpy as np
R, OUT, N = sys.argv[1], sys.argv[2], 20000
os.makedirs(OUT, exist_ok=True)
for s in ["training", "validation", "testing"]:
    x = np.load(f"{R}/prep/{s}_x.npy", mmap_mode="r"); y = np.load(f"{R}/prep/{s}_y.npy")
    np.save(f"{OUT}/{s}_y.npy", y)
    for k, a in enumerate(range(0, len(x), N)):
        b = np.asarray(x[a:a + N]) * 10000
        assert b.min() >= -0.5 and b.max() < 65535, (b.min(), b.max())
        d = np.round(b).astype(np.uint16)
        err = np.abs(d / 10000 - np.asarray(x[a:a + N])).max()
        np.save(f"{OUT}/{s}_x_dn_{k:02d}.npy", d)
        print(s, k, d.shape, "max", int(d.max()), "round err", float(err), flush=True)
