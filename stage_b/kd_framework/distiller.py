"""Knowledge Distillation trainer.

The teacher is frozen and produces soft probability curves; the student
is trained on a combination of:

  total = alpha * KD_loss        (MSE vs teacher curves)
        + (1-alpha) * label_loss (binary cross-entropy vs ground truth)

Each of the three outputs (detection / P / S) is weighted by
training.loss_weights, matching the original EQTransformer training.

training.alpha is either one number (same blend for every output) or a
per-branch list [det, P, S], e.g. [0.7, 0.3, 0.7] to let the P branch lean
on ground truth while detection and S follow the teacher.
"""
import json
import os
import time

import numpy as np
import tensorflow as tf


class Distiller:
    def __init__(self, teacher, student, data, cfg):
        self.teacher = teacher
        self.student = student
        self.data = data
        self.cfg = cfg
        t = cfg["training"]
        a = t["alpha"]
        self.alpha = [float(x) for x in a] if isinstance(a, (list, tuple)) \
            else [float(a)] * 3                    # per-branch [det, P, S]
        self.w_det, self.w_p, self.w_s = [float(w) for w in t["loss_weights"]]
        n = t.get("noise_labels_only", False)   # bool, or per-branch [det, P, S]
        self.noise_labels_only = [bool(x) for x in n] if isinstance(n, (list, tuple))             else [bool(n)] * 3
        self.lr0 = float(t["learning_rate"])
        self.lr_end = t.get("lr_end")          # cosine decay to this value, if set
        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=float(t["learning_rate"]))
        self.bce = tf.keras.losses.BinaryCrossentropy()
        self._step = tf.function(self._train_step)

    # ------------------------------------------------------------------
    def _weighted(self, det, p, s):
        return self.w_det * det + self.w_p * p + self.w_s * s

    def _train_step(self, waves, y_det, y_p, y_s):
        t_det, t_p, t_s = self.teacher(waves, training=False)
        with tf.GradientTape() as tape:
            s_det, s_p, s_s = self.student(waves, training=True)

            # per-sample losses, shape (B,)
            mse = lambda a, b: tf.reduce_mean(tf.square(a - b), axis=[1, 2])
            bce = lambda y, x: tf.reduce_mean(
                tf.keras.backend.binary_crossentropy(y, x), axis=[1, 2])
            kd_s = (mse(s_det, t_det), mse(s_p, t_p), mse(s_s, t_s))
            hard_s = (bce(y_det, s_det), bce(y_p, s_p), bce(y_s, s_s))
            kd = self._weighted(*[tf.reduce_mean(k) for k in kd_s])
            hard = self._weighted(*[tf.reduce_mean(h) for h in hard_s])
            # Noise traces (all-zero labels) can learn from labels only: the
            # teacher fires on about half of them.
            is_event = tf.cast(tf.reduce_max(y_det, axis=[1, 2]) > 0.5, tf.float32)
            ones = tf.ones_like(is_event)
            total = self._weighted(*[
                tf.reduce_mean(a * g * k + (1.0 - a * g) * h)
                for a, k, h, g in zip(self.alpha, kd_s, hard_s,
                                      [is_event if n else ones
                                       for n in self.noise_labels_only])])

        grads = tape.gradient(total, self.student.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.student.trainable_variables))
        return total, kd, hard

    # ------------------------------------------------------------------
    def train(self):
        t = self.cfg["training"]
        batch_size = self.cfg["data"]["batch_size"]
        epochs = t["epochs"]
        idx = self.data.train_indices()
        steps = max(len(idx) // batch_size, 1)
        history = {"loss": [], "kd": [], "hard": [], "epoch_sec": []}

        out_dir = os.path.join(self.cfg["output"]["dir"],
                               self.cfg["experiment_name"])
        os.makedirs(out_dir, exist_ok=True)

        # Per-epoch checkpoint so a lost data drive costs at most one epoch.
        ckpt = tf.train.Checkpoint(student=self.student, optimizer=self.optimizer)
        ckpt_prefix = os.path.join(out_dir, "ckpt", "last")
        hist_path = os.path.join(out_dir, "ckpt", "history.json")
        os.makedirs(os.path.dirname(ckpt_prefix), exist_ok=True)
        first = 0
        latest = ckpt_prefix if os.path.exists(ckpt_prefix + ".index") else None
        if latest and os.path.exists(hist_path):
            ckpt.restore(latest)
            history = json.load(open(hist_path))
            first = len(history["loss"])
            print(f"resumed from {latest} after epoch {first}")

        print(f"KD training: {epochs} epochs x {steps} steps "
              f"(batch {batch_size}, alpha={self.alpha})")
        for epoch in range(first, epochs):
            start = time.time()
            np.random.shuffle(idx)
            losses, kds, hards = [], [], []
            for step in range(steps):
                batch_idx = idx[step * batch_size:(step + 1) * batch_size]
                if self.lr_end is not None:
                    frac = (epoch * steps + step) / max(epochs * steps - 1, 1)
                    self.optimizer.learning_rate.assign(
                        float(self.lr_end) + 0.5 * (self.lr0 - float(self.lr_end))
                        * (1 + np.cos(np.pi * frac)))
                waves, y_det, y_p, y_s = self.data.batch(batch_idx, augment=True)
                total, kd, hard = self._step(
                    tf.constant(waves), tf.constant(y_det),
                    tf.constant(y_p), tf.constant(y_s))
                losses.append(float(total)); kds.append(float(kd))
                hards.append(float(hard))
                if (step + 1) % 50 == 0:
                    print(f"  epoch {epoch+1}/{epochs} step {step+1}/{steps} "
                          f"loss={np.mean(losses):.5f}")
            secs = time.time() - start
            history["loss"].append(float(np.mean(losses)))
            history["kd"].append(float(np.mean(kds)))
            history["hard"].append(float(np.mean(hards)))
            history["epoch_sec"].append(secs)
            print(f"epoch {epoch+1}/{epochs}  loss={np.mean(losses):.5f} "
                  f"(kd={np.mean(kds):.5f} hard={np.mean(hards):.5f}) "
                  f"[{secs:.0f}s]")
            ckpt.write(ckpt_prefix)
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)

        model_path = os.path.join(out_dir, "student_model.h5")
        self.student.save(model_path)
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"Saved student -> {model_path}")
        return history
