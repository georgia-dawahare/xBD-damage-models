"""Scene-level bootstrap helpers shared by the experiment scripts and the demo build.

Buildings in one scene are correlated, so the test set is resampled by scene.
"""
import numpy as np
import pandas as pd


def scene_weights(table, ids, B=2000, seed=2271):
    """Scene codes for ids and B bootstrap draws of how often each scene is resampled (B x S). E1, E3 and E4 all
    use the same draws, so their intervals come from the same resampled test sets."""
    scene = pd.Categorical(table.loc[ids, 'scene_id']).codes
    S = scene.max() + 1
    return scene, np.random.default_rng(seed).multinomial(S, np.ones(S) / S, size=B).astype(float)


def ci(boot):
    return dict(lo=float(np.nanpercentile(boot, 2.5)), hi=float(np.nanpercentile(boot, 97.5)))  # NaN: class absent from that draw


def scene_confusions(scene, y, p):
    """Flattened 4x4 confusion counts per scene (S x 16), rows = truth."""
    out = np.zeros((scene.max() + 1, 16))
    np.add.at(out, (scene, y * 4 + p), 1)
    return out


def f1_scores(c):
    """Per-class F1 of flattened confusions (... x 16); NaN for classes absent from the truth."""
    m = c.reshape(*c.shape[:-1], 4, 4)
    tp, sup, pred = np.diagonal(m, axis1=-2, axis2=-1), m.sum(-1), m.sum(-2)
    return np.where(sup > 0, 2 * tp / np.maximum(sup + pred, 1), np.nan)
