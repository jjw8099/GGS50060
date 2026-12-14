"""LCZ 분류 학습과 평가: Qiu et al. (2020) 저자 코드(orig_train.py, orig_evaluation.py) 재현

저자 코드와 같은 설정: Sen2LCZ-Net-MF depth 17, dim 16, dropout 0.2, Nadam, 학습률 0.002 에서
5 에포크마다 절반, 배치 32, 최대 100 에포크, val_loss 조기 종료 인내 40, val 정확도 최고 가중치 저장.
학습 = training, 검증 = validation(시험 10개 도시의 서쪽 절반), 시험 = testing(동쪽 절반).

저자 코드에서 바꾼 것(Keras 2 -> Keras 3, TF 1 -> TF 2 때문):
  - tf.Session 설정 삭제
  - fit_generator + generator -> fit + keras.utils.PyDataset
  - h5 대신 prep_s2.py 가 만든 sen2 float32 npy 를 읽음(같은 값)

--loss wce : 논문 4.D 절, 표 V 의 클래스 가중치(각 LCZ 표본 비율의 역수)

확장 실험(기본은 꺼짐, 켜지 않으면 위 논문 재현과 같음):
  --val-cities a,b,..  : 누출 없는 검증. 검증을 시험 도시 서쪽 절반 대신 이 학습 도시들로 하고, 그 도시들은 학습에서 뺌.
                         (원래 validation 은 시험 자료로만 씀: 결과 metrics_valwest.json)
  --augment            : 학습 때 장마다 무작위 뒤집기와 90도 회전 (8 방향 중 하나)
  --tta                : 시험 때 8 방향 예측의 평균
  --extra s1db,hgt     : sen2 10밴드 뒤에 추가 채널을 붙임. prep/{split}_{이름}.npy (N,32,32,k).
                         s1db = sen1 Lee VH, VV 세기(dB, prep_s1.py), hgt = GHSL 2018 건물 높이(m, get_hgt.py).
                         채널마다 training 평균과 표준편차로 표준화(값은 extra_stats.json 에 저장).

수업 개념 실험(기본은 논문 설정 그대로):
  --act relu|elu|sigmoid|relu1 : 합성곱 뒤 활성화 함수 (relu1 = min(max(0,x),1))
  --opt nadam|sgd        : 최적화 방법. sgd 는 --sgd-lr (기본 0.01), 모멘텀 --momentum (기본 0.9)
  --drop r               : dropout 비율 (기본 0.2)

정수 조각 읽기(Colab 용):
  --dn DIR : DIR/{split}_x_dn_XX.npy (uint16, 반사도 x10000) 조각과 {split}_y.npy 를 읽음. 메모리를 아끼려고
             정수로 들고 있다가 배치마다 10000 으로 나눔. --prep 대신 씀 (--extra 와 같이 쓸 수 없음).

결과: OUT/TAG/ 아래 best.weights.h5, prob_test.npy, metrics_test.json
"""
import argparse
import json
import math
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--prep", default="", help="prep_s2.py 출력 폴더")
p.add_argument("--dn", default="", help="정수 조각 폴더 (--prep 대신)")
p.add_argument("--out", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--loss", choices=["ce", "wce"], default="ce")
p.add_argument("--train-mask", default="", help="학습 칸마다 값 있음 비율 npy; 0.5 미만 칸은 학습에서 뺌 (예: prep/training_lst_valid.npy)")
p.add_argument("--no-bn", action="store_true", help="BatchNorm 빼기 (BN 효과 확인용)")
p.add_argument("--wce_pow", type=float, default=1.0, help="wce 가중치 세기: (1/비율)^pow, 1 = 논문, 0 = 가중치 없음")
p.add_argument("--val-cities", default="", help="쉼표로 구분한 학습 도시 이름 (누출 없는 검증)")
p.add_argument("--geo", default="", help="training_geo.h5 경로 (--val-cities 쓸 때)")
p.add_argument("--augment", action="store_true")
p.add_argument("--tta", action="store_true")
p.add_argument("--extra", default="", help="추가 채널 이름들, 쉼표 구분 (s1db, hgt)")
p.add_argument("--act", choices=["relu", "elu", "sigmoid", "relu1"], default="relu")
p.add_argument("--opt", choices=["nadam", "sgd"], default="nadam")
p.add_argument("--sgd-lr", type=float, default=0.01)
p.add_argument("--momentum", type=float, default=0.9)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--lr-step", type=int, default=5, help="학습률을 절반으로 줄이는 간격 (epoch), 저자 설정 5")
p.add_argument("--track", action="store_true", help="층별 가중치 고친 양과 기울기 크기 기록 (track.npz)")
p.add_argument("--seed", type=int, default=None, help="난수 시드 (반복 실험용)")
a = p.parse_args()

# 저자 코드 orig_train.py 설정
DEPTH, DIM, DROP, FUSION = 17, 16, a.drop, True
BATCH, LR, LR_STEP, EPOCHS, PATIENCE = 32, 0.002, a.lr_step, a.epochs, 40
if a.opt == "sgd":
    LR = a.sgd_lr
NC = 17

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import keras  # noqa: E402
if a.seed is not None:
    keras.utils.set_random_seed(a.seed)

from lcz_eval import lcz_metrics  # noqa: E402
from lcz_model import sen2lcz  # noqa: E402

odir = os.path.join(a.out, a.tag)
os.makedirs(odir, exist_ok=True)


EXTRA = [e for e in a.extra.split(",") if e]
STATS = {}
for e in EXTRA:  # training 으로 표준화 값 (채널별)
    t = np.load(os.path.join(a.prep, f"training_{e}.npy"), mmap_mode="r")[::20]
    STATS[e] = (t.mean((0, 1, 2)).astype(np.float32), t.std((0, 1, 2)).astype(np.float32) + 1e-6)


def load(split):
    if a.dn:
        import glob
        fs = sorted(glob.glob(os.path.join(a.dn, f"{split}_x_dn_*.npy")))
        assert fs, f"no chunks for {split} in {a.dn}"
        # 조각을 미리 잡은 배열에 하나씩 채움 (concatenate 는 메모리를 두 배로 써서 Colab 에서 죽음)
        sh = [np.load(f, mmap_mode="r").shape for f in fs]
        x = np.empty((sum(s[0] for s in sh),) + sh[0][1:], np.uint16); i = 0
        for f, s in zip(fs, sh):
            x[i:i + s[0]] = np.load(f, mmap_mode="r"); i += s[0]
            print(f"loaded {os.path.basename(f)} ({i}/{len(x)})", flush=True)
        return x,np.load(os.path.join(a.dn, f"{split}_y.npy")).astype(np.int64)
    x = np.load(os.path.join(a.prep, f"{split}_x.npy"))
    y = np.load(os.path.join(a.prep, f"{split}_y.npy")).astype(np.int64)
    if EXTRA:
        x = np.concatenate([x] + [(np.load(os.path.join(a.prep, f"{split}_{e}.npy")) - STATS[e][0]) / STATS[e][1]
                                  for e in EXTRA], -1).astype(np.float32)
    return x, y


xtr, ytr = load("training")
xva, yva = load("validation")
xte, yte = load("testing")
if a.train_mask:  # 추가 채널 값이 절반 미만인 학습 칸 빼기 (검증, 시험은 그대로)
    keep = np.load(a.train_mask).astype(np.float32) >= 0.5
    assert len(keep) == len(ytr)
    xtr, ytr = xtr[keep], ytr[keep]
    print("train-mask: dropped", int((~keep).sum()), "of", len(keep), flush=True)
xvw, yvw = None, None
if a.val_cities:
    import h5py
    city = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in h5py.File(a.geo, "r")["city"][:].ravel()])
    assert len(city) == len(ytr)
    vm = np.isin(city, a.val_cities.split(","))
    print("val cities", a.val_cities, "patches", int(vm.sum()), flush=True)
    xvw, yvw = xva, yva                      # 원래 검증(시험 도시 서쪽 절반)은 시험으로만
    xva, yva = xtr[vm], ytr[vm]
    xtr, ytr = xtr[~vm], ytr[~vm]

# 논문 표 V: 각 LCZ 가중치 = 학습 자료 전체에서 그 LCZ 표본 비율의 역수 (표본 평균 1 로 정규화)
counts = np.bincount(ytr, minlength=NC)
cw = (1.0 / np.maximum(counts / counts.sum(), 1e-12)) ** a.wce_pow
cw = cw / (cw[counts > 0] * counts[counts > 0]).sum() * counts.sum()


class Seq(keras.utils.PyDataset):
    """저자 코드 orig_dataLoader.generator 와 같은 일: 에포크마다 섞고, 배치 안에서는 번호 순으로 읽음."""

    def __init__(self, x, y, batch, train):
        super().__init__(workers=4, use_multiprocessing=False, max_queue_size=32)
        self.x, self.y, self.batch, self.train = x, y, batch, train
        self.on_epoch_end()

    def on_epoch_end(self):
        self.idx = np.random.permutation(len(self.y)) if self.train else np.arange(len(self.y))

    def __len__(self):
        return math.ceil(len(self.idx) / self.batch)

    def __getitem__(self, i):
        b = np.sort(self.idx[i * self.batch:(i + 1) * self.batch])
        xb = self.x[b]
        if xb.dtype == np.uint16:
            xb = xb.astype(np.float32) / 10000
        yb = keras.utils.to_categorical(self.y[b], NC)
        if self.train and a.augment:  # 장마다 8 방향(회전 4 x 뒤집기 2) 중 하나
            xb = xb.copy()
            for n, (k, f) in enumerate(zip(np.random.randint(4, size=len(b)), np.random.randint(2, size=len(b)))):
                t = np.rot90(xb[n], k, axes=(0, 1))
                xb[n] = t[:, ::-1] if f else t
        if self.train and a.loss == "wce":
            return xb, yb, cw[self.y[b]].astype(np.float32)
        return xb, yb


json.dump({e: [v.tolist() for v in STATS[e]] for e in EXTRA}, open(os.path.join(odir, "extra_stats.json"), "w"))
print("input shape", xtr.shape, flush=True)
model = sen2lcz(input_shape=xtr.shape[1:], depth=DEPTH, dim=DIM, drop_rate=DROP, fusion=FUSION, act=a.act, bn=not a.no_bn)
print("bn", not a.no_bn, "act", a.act, "opt", a.opt, "lr", LR, "lr_step", LR_STEP, "drop", DROP, "loss", a.loss, flush=True)
OPT = keras.optimizers.Nadam(learning_rate=LR) if a.opt == "nadam" else keras.optimizers.SGD(learning_rate=LR, momentum=a.momentum)
model.compile(optimizer=OPT,
              loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])

best = os.path.join(odir, "best.weights.h5")
cbs = [
    keras.callbacks.LearningRateScheduler(lambda e: LR * 0.5 ** (e // LR_STEP)),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE),
    keras.callbacks.ModelCheckpoint(best, monitor="val_accuracy", save_best_only=True,
                                    save_weights_only=True, mode="max"),
]
if a.track:
    import tensorflow as tf

    class Track(keras.callbacks.Callback):
        """층별 기록: 매 갱신의 |w_new - w_old| 평균(가중치 하나당)을 누적, 고정 묶음 512장의 |dL/dw| 평균."""

        def on_train_begin(self, logs=None):
            ks = [w for w in self.model.trainable_weights if getattr(w, "path", w.name).endswith("kernel")]
            self.names = [getattr(w, "path", w.name) for w in ks]
            self.vars = [w.value for w in ks]
            self.prev = [tf.Variable(tf.identity(v), trainable=False) for v in self.vars]
            self.cum = tf.Variable(tf.zeros(len(ks), tf.float64), trainable=False)
            self.w0 = np.array([float(tf.reduce_mean(tf.abs(v))) for v in self.vars])
            rs = np.random.RandomState(0)
            pb = np.sort(rs.choice(len(ytr), 512, replace=False))
            xb = xtr[pb]
            self.xb = tf.constant(xb.astype(np.float32) / 10000 if xb.dtype == np.uint16 else xb)
            self.yb = tf.constant(keras.utils.to_categorical(ytr[pb], NC))
            self.step, self.rec_s, self.rec_c, self.g_s, self.g_v, self.w_v = 0, [], [], [], [], []
            self._grad()

        @tf.function
        def _upd(self):
            d = []
            for v, p in zip(self.vars, self.prev):
                d.append(tf.cast(tf.reduce_mean(tf.abs(v - p)), tf.float64))
                p.assign(v)
            self.cum.assign_add(tf.stack(d))

        @tf.function
        def _g(self):
            with tf.GradientTape() as t:
                pr = self.model(self.xb, training=False)
                ls = keras.losses.categorical_crossentropy(self.yb, pr)
                ls = tf.reduce_mean(ls)
            gs = t.gradient(ls, self.vars)
            return tf.stack([tf.reduce_mean(tf.abs(g)) for g in gs]), tf.stack([tf.reduce_mean(tf.abs(v)) for v in self.vars])

        def _grad(self):
            g, w = self._g()
            self.g_s.append(self.step); self.g_v.append(g.numpy()); self.w_v.append(w.numpy())

        def on_train_batch_end(self, batch, logs=None):
            self._upd(); self.step += 1
            if self.step % 100 == 0:
                self.rec_s.append(self.step); self.rec_c.append(self.cum.numpy())
            if self.step % 1000 == 0:
                self._grad()

        def on_epoch_end(self, epoch, logs=None):
            self._grad()
            np.savez(os.path.join(odir, "track.npz"), names=np.array(self.names), w0=self.w0,
                     step=np.array(self.rec_s), cum=np.array(self.rec_c),
                     gstep=np.array(self.g_s), grad=np.array(self.g_v), wabs=np.array(self.w_v),
                     steps_per_epoch=len(ytr) // BATCH + (len(ytr) % BATCH > 0), epochs_done=epoch + 1)

    cbs.append(Track())
model.fit(Seq(xtr, ytr, BATCH, True),
          validation_data=Seq(xva, yva, BATCH, False),
          epochs=EPOCHS, callbacks=cbs, verbose=2)
json.dump({k: v for k, v in vars(a).items()}, open(os.path.join(odir, "args.json"), "w"), indent=1)

# 시험 (저자 코드 orig_evaluation.py)
model.load_weights(best)


def predict(x):
    if x.dtype == np.uint16:
        return np.concatenate([predict(x[i:i + 4096].astype(np.float32) / 10000) for i in range(0, len(x), 4096)])
    if not a.tta:
        return model.predict(x, batch_size=512, verbose=0)
    ps = [model.predict(np.ascontiguousarray(np.rot90(x[:, :, ::-1] if f else x, k, axes=(1, 2))), batch_size=512, verbose=0)
          for k in range(4) for f in (0, 1)]
    return np.mean(ps, 0)


for nm, x, y in [("test", xte, yte)] + ([("valwest", xvw, yvw)] if xvw is not None else []):
    prob = predict(x)
    np.save(os.path.join(odir, f"prob_{nm}.npy"), prob.astype(np.float32))
    m = lcz_metrics(y, prob.argmax(1))
    json.dump(m, open(os.path.join(odir, f"metrics_{nm}.json"), "w"), indent=1)
    print(nm.upper(), {k: round(m[k], 4) for k in ["OA", "Kappa", "AA", "OA_b", "OA_nb"]}, flush=True)
print("paper Sen2LCZ-Net-MF(f16D17): OA 0.694 Kappa 0.664 AA 0.587 OA_b 0.973 OA_nb 0.959")
