"""Student model builder.

Builds a compact EQTransformer-style model from a config dict.
Architecture is fully driven by config values, so different student
variants (for the ablation study) are produced by editing YAML only.
"""
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, UpSampling1D, BatchNormalization,
    Activation, SpatialDropout1D, Bidirectional, LSTM, Add,
    Cropping1D, ZeroPadding1D, LayerNormalization, MultiHeadAttention,
)
from tensorflow.keras.models import Model

WINDOW = 6000  # fixed input length (60 s at 100 Hz)


def _residual_block(x, filters, kernel, dropout):
    """Pre-activation residual block (BN -> ReLU -> Drop -> Conv, x2, + skip)."""
    skip = x
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = SpatialDropout1D(dropout)(x)
    x = Conv1D(filters, kernel, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = SpatialDropout1D(dropout)(x)
    x = Conv1D(filters, kernel, padding="same")(x)
    return Add()([skip, x])


def _fit_length(z, target=WINDOW):
    """Crop or zero-pad the time axis to exactly `target` samples."""
    length = z.shape[1]
    if length > target:
        z = Cropping1D((0, length - target))(z)
    elif length < target:
        z = ZeroPadding1D((0, target - length))(z)
    return z


def build_student(cfg):
    """Build the student model from the `student` section of the config.

    Same I/O contract as the teacher:
      input  (6000, 3) three-channel waveform
      output 3x (6000, 1) sigmoid curves named detector / picker_P / picker_S
    """
    s = cfg["student"]
    filters = s["encoder"]["filters"]
    kernels = s["encoder"]["kernels"]
    assert len(filters) == len(kernels), "encoder filters/kernels length mismatch"
    dropout = s.get("dropout", 0.1)

    inp = Input(shape=(WINDOW, 3), name="input")

    # ---- Encoder: one Conv + MaxPool stage per config entry -------------
    x = inp
    for f, k in zip(filters, kernels):
        x = Conv1D(f, k, padding="same", activation="relu")(x)
        x = MaxPooling1D(2)(x)

    # ---- Bottleneck: residual blocks -> BiLSTM -> self-attention --------
    res_f = s["residual_filters"]
    if x.shape[-1] != res_f:
        x = Conv1D(res_f, 1, padding="same")(x)
    for _ in range(s["residual_blocks"]):
        x = _residual_block(x, res_f, s.get("residual_kernel", 3), dropout)

    if s.get("bilstm_units", 0):
        x = Bidirectional(LSTM(s["bilstm_units"], return_sequences=True))(x)

    ch = s.get("bottleneck_channels", 16)
    x = Conv1D(ch, 1, padding="same")(x)
    x = BatchNormalization()(x)

    heads = s.get("attention_heads", 1)
    if heads:
        att = MultiHeadAttention(num_heads=heads, key_dim=ch, name="attention")(x, x)
        x = Add()([x, att])
        x = LayerNormalization()(x)

    bottleneck = x

    # ---- Three parallel decoders (mirror the encoder) --------------------
    def decoder(z, name):
        for f, k in zip(reversed(filters), reversed(kernels)):
            z = UpSampling1D(2)(z)
            z = Conv1D(f, k, padding="same", activation="relu")(z)
        z = _fit_length(z)
        return Conv1D(1, 1, activation="sigmoid", name=name)(z)

    outputs = [
        decoder(bottleneck, "detector"),
        decoder(bottleneck, "picker_P"),
        decoder(bottleneck, "picker_S"),
    ]
    return Model(inputs=inp, outputs=outputs, name="EQT_Student")
