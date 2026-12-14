"""Sen2LCZ-Net(-MF): Qiu et al. (2020) 원 코드(model.py, Keras 2)를 Keras 3 로 옮긴 것.

구조는 원 코드 그대로:
- 4개 블록, 블록마다 3x3 합성곱 (depth-1)/4 개 + BN + ReLU(act 로 바꿀 수 있음, 기본 relu), 필터 dim, 2dim, 4dim, 8dim
- 블록 사이: 최대 풀링과 평균 풀링을 이어 붙임(double pooling)
- 2·3번째 블록 뒤 dropout
- fusion=1 이면 1~3번째 블록 뒤에서도 GAP+softmax 예측을 내어 네 예측의 평균을 최종 출력(multi-level fusion)
"""
import keras
from keras import layers


def _conv_block(x, dim, n_conv, bn=True, act="relu"):
    for _ in range(n_conv):
        x = layers.Conv2D(dim, 3, padding="same", kernel_initializer="he_normal")(x)
        if bn:
            x = layers.BatchNormalization(axis=-1)(x)
        if act == "relu1":
            x = layers.ReLU(max_value=1.0)(x)  # clipped ReLU: 위쪽 상한 1 (표현력 가설 확인용)
        else:
            x = layers.Activation(act)(x)
    return x


def _double_pool(x):
    return layers.Concatenate()([layers.MaxPooling2D(2)(x), layers.AveragePooling2D(2)(x)])


def _head(x, num_classes):
    x = layers.GlobalAveragePooling2D()(x)
    return layers.Dense(num_classes, activation="softmax", kernel_initializer="he_normal")(x)


def sen2lcz(input_shape=(32, 32, 10), num_classes=17, depth=17, dim=16,
            drop_rate=0.2, fusion=True, bn=True, act="relu"):
    n_conv = (depth - 1) // 4
    inp = keras.Input(shape=input_shape)
    heads = []

    x = _conv_block(inp, dim, n_conv, bn, act)            # 32x32
    x = _double_pool(x)
    if fusion:
        heads.append(_head(x, num_classes))

    x = _conv_block(x, dim * 2, n_conv, bn, act)          # 16x16
    x = layers.Dropout(drop_rate)(_double_pool(x))
    if fusion:
        heads.append(_head(x, num_classes))

    x = _conv_block(x, dim * 4, n_conv, bn, act)          # 8x8
    x = layers.Dropout(drop_rate)(_double_pool(x))
    if fusion:
        heads.append(_head(x, num_classes))

    x = _conv_block(x, dim * 8, n_conv, bn, act)          # 4x4
    out = _head(x, num_classes)
    if fusion:
        out = layers.Average()([out] + heads)
    return keras.Model(inp, out, name=f"sen2lcz_d{depth}_f{dim}{'_mf' if fusion else ''}")
