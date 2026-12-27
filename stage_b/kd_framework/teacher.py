"""Teacher loader.

Loads the pretrained EQTransformer (the frozen teacher). The model file
uses custom Keras layers defined inside the EQTransformer repository,
so the repo must be importable; we auto-detect common locations.
"""
import os
import sys

# Optional: point EQT_REPO at a clone of github.com/smousavi05/EQTransformer.
# Without it the vendored copy of its layers (kd_framework/eqt_layers.py) is used.
_CANDIDATE_REPOS = [os.environ.get("EQT_REPO")]


def _ensure_repo_on_path(repo_path=None):
    candidates = [repo_path] if repo_path else _CANDIDATE_REPOS
    for path in candidates:
        if path and os.path.isdir(os.path.join(path, "EQTransformer")):
            if path not in sys.path:
                sys.path.insert(0, path)
            return path
    # Repo may also be pip-installed; try importing as-is.
    try:
        import EQTransformer  # noqa: F401
        return "installed package"
    except ImportError:
        raise FileNotFoundError(
            "EQTransformer repo not found. Set teacher.repo_path in the config "
            "to the folder that contains the EQTransformer package."
        )


def load_teacher(model_path, repo_path=None, reorder_channels=True,
                 deterministic=True):
    """Load the pretrained teacher model, frozen (trainable=False).

    Two corrections, both on by default (found 2026-10-07):

    reorder_channels — the framework's canonical channel order is Z,N,E
        (SeisBench's default), but EQTransformer was trained on STEAD in
        E,N,Z order (channel 0 = E). The teacher is wrapped with a channel
        reversal (Z,N,E -> E,N,Z).
    deterministic — EQTransformer hard-codes SpatialDropout1D(...,
        training=True) for Monte-Carlo uncertainty, so it is stochastic even
        at inference. Setting every dropout rate to 0 makes it deterministic,
        the standard way to run a teacher for distillation and evaluation.

    Experiments #001-#045 ran with neither correction
    (reorder_channels=False, deterministic=False reproduces them).
    """
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    try:
        _ensure_repo_on_path(repo_path)
        from EQTransformer.core.EqT_utils import (
            SeqSelfAttention, FeedForward, LayerNormalization, f1,
        )
    except (FileNotFoundError, ImportError):
        from kd_framework.eqt_layers import (
            SeqSelfAttention, FeedForward, LayerNormalization, f1,
        )

    teacher = load_model(
        model_path,
        custom_objects={
            "SeqSelfAttention": SeqSelfAttention,
            "FeedForward": FeedForward,
            "LayerNormalization": LayerNormalization,
            "f1": f1,
        },
    )
    teacher.trainable = False
    if deterministic:
        for layer in teacher.layers:
            if isinstance(layer, tf.keras.layers.Dropout):  # incl. SpatialDropout1D
                layer.rate = 0.0
    if not reorder_channels:
        return teacher

    inp = tf.keras.Input(shape=teacher.input_shape[1:], name="input_ZNE")
    enz = tf.keras.layers.Lambda(lambda t: tf.reverse(t, axis=[-1]),
                                 name="ZNE_to_ENZ")(inp)
    wrapped = tf.keras.Model(inp, teacher(enz), name="teacher_ENZ")
    wrapped.trainable = False
    return wrapped
