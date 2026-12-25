"""Gradio demo: do building-damage models still work on a disaster type they never trained on?

Reads precomputed prediction CSVs (see make_mock.py for the folder layout), the slim
table and scenes fetched by fetch_scenes.py. No model runs here.

Run:
  georgia_part_d/.venv/bin/python georgia_part_d/demo/app.py \
      --predictions georgia_part_d/data/mock --table georgia_part_d/data/buildings_slim.parquet \
      --scenes georgia_part_d/data/scenes
"""
import argparse
import base64
import io
import json
import re
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import e2_heldout as e2  # noqa: E402
import e3_selective as e3  # noqa: E402
from e2_heldout import LABELS, class_f1, eligible, load_predictions  # noqa: E402
from e4_two_class import ablation  # noqa: E402
from data.config import CROP_SIZE  # noqa: E402  (nancy_part_a, on the path via e2_heldout)
from data.crop_utils import cut_pair  # noqa: E402

MODELS = {'cnn': 'Siamese CNN', 'dinov2': 'DINOv2', 'vlm': 'VLM (zero-shot)'}
DAMAGE_COLORS = ['#e8e8e8', '#ffd400', '#ff8c00', '#ff2a2a']  # no, minor, major, destroyed (also in SCENE_CSS)
DAMAGE_NAMES = ['no damage', 'minor', 'major', 'destroyed']
SUBTYPE = {'no-damage': 0, 'minor-damage': 1, 'major-damage': 2, 'destroyed': 3}


class Data:
    def __init__(self, predictions, table, scenes):
        self.pred_dir, self.scene_dir = Path(predictions), Path(scenes)
        self.table = eligible(pd.read_parquet(table))
        self.mock = (self.pred_dir / 'MOCK').exists()
        self.models = [m for m in MODELS if (self.pred_dir / m / 'standard.csv').exists()]
        self.perils = sorted({p.stem.split('_')[1] for m in self.models
                              for p in (self.pred_dir / m).glob('heldout_*.csv') if p.stem.count('_') == 1})
        scene_ids = sorted(p.name[:-len('_post_disaster.json')] for p in self.scene_dir.glob('*_post_disaster.json'))
        all_rows = pd.read_parquet(table, columns=['scene_id', 'peril_type']).drop_duplicates('scene_id')
        peril_of = all_rows.set_index('scene_id').peril_type
        self.scenes = {p: [s for s in scene_ids if peril_of.get(s) == p] for p in self.perils}

    @lru_cache(maxsize=None)
    def pre_outlines(self, scene):
        doc = json.loads((self.scene_dir / f'{scene}_pre_disaster.json').read_text())
        return {sha256(f"{scene}:{f['properties']['uid']}".encode()).hexdigest()[:24]: f['wkt']
                for f in doc['features']['xy'] if f.get('properties', {}).get('feature_type') in (None, 'building')}

    @lru_cache(maxsize=32)
    def scene_image(self, scene, when):
        return Image.open(self.scene_dir / f'{scene}_{when}_disaster.png').convert('RGB')

    @lru_cache(maxsize=None)
    def preds(self, model, name):
        path = self.pred_dir / model / f'{name}.csv'
        return load_predictions(path, self.table) if path.exists() else None

    def setting(self, model, peril):
        """Predictions from the model that never saw `peril` (the VLM never trains, so always standard)."""
        return self.preds(model, 'standard' if model == 'vlm' else f'heldout_{peril}')


def f1_damaged(data, preds, ids):
    s, _ = ablation(data.table.loc[ids, 'y'].to_numpy(), preds.pred_label.loc[ids].to_numpy())
    return s['f1_damaged']


def overview_scores(data, peril):
    """{model: (seen, unseen)} damaged-class F1 on `peril`'s original test buildings; VLM seen = None."""
    ids = data.table.index[(data.table.peril_type == peril) & (data.table.split == 'test')]
    scores = {}
    for m in data.models:
        unseen = data.setting(m, peril)
        if unseen is None:
            continue
        seen = None if m == 'vlm' else f1_damaged(data, data.preds(m, 'standard'), ids)
        scores[m] = (seen, f1_damaged(data, unseen, ids))
    return scores


def dumbbell(scores, peril):
    fig = go.Figure()
    names = [MODELS[m] for m in scores][::-1]
    for m, (seen, unseen) in reversed(list(scores.items())):
        name = MODELS[m]
        if seen is not None:
            fig.add_trace(go.Scatter(x=[seen, unseen], y=[name, name], mode='lines',
                                     line=dict(color='#888', width=6), hoverinfo='skip', showlegend=False))
            fig.add_trace(go.Scatter(x=[seen], y=[name], mode='markers', marker=dict(size=22, color='#4da3ff'),
                                     name='trained on it', showlegend=m == 'dinov2' or len(scores) == 1,
                                     hovertemplate=f'{name}<br>trained on {peril}: %{{x:.2f}}<extra></extra>'))
            fig.add_annotation(x=(seen + unseen) / 2, y=name, yshift=24, showarrow=False,
                               text=f'<b>{unseen - seen:+.2f}</b>', font=dict(size=20, color='#ff8080'))
        fig.add_trace(go.Scatter(x=[unseen], y=[name], mode='markers',
                                 marker=dict(size=22, color='#ff5a5a', symbol='diamond' if seen is None else 'circle'),
                                 name='never saw it', showlegend=m == 'dinov2' or len(scores) == 1,
                                 hovertemplate=f'{name}<br>never trained on {peril}: %{{x:.2f}}<extra></extra>'))
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      height=380, margin=dict(l=10, r=10, t=80, b=50), font=dict(size=18),
                      title=dict(text=f'Finding damaged buildings: {peril}', font=dict(size=20), y=0.97),
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=1, xanchor='right', font=dict(size=15)),
                      xaxis=dict(range=[0, 1], title='F1 (damaged vs. undamaged)', gridcolor='#333'),
                      yaxis=dict(categoryorder='array', categoryarray=names))
    return fig


def winner_text(scores, peril):
    ranked = sorted(scores.items(), key=lambda kv: kv[1][1], reverse=True)
    if not ranked:
        return 'No held-out predictions for this disaster type yet.'
    (best, (_, top)), lines = ranked[0], []
    lines.append(f'### 🏆 Best on never-seen {peril}: **{MODELS[best]}** ({top:.2f})')
    if len(ranked) > 1:
        runner, (_, second) = ranked[1]
        lines.append(f'Ahead of {MODELS[runner]} by **{top - second:.2f}** F1.')
    drops = {m: u - s for m, (s, u) in scores.items() if s is not None}
    if drops:
        m = max(drops, key=drops.get)
        lines.append(f'Smallest drop from never seeing {peril}: {MODELS[m]} ({drops[m]:+.2f}).')
    return '\n\n'.join(lines)


@lru_cache(maxsize=16)
def image_uri(path):
    buffer = io.BytesIO()
    Image.open(path).convert('RGB').save(buffer, format='JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def scene_buildings(data, scene):
    """[(building_id, true class or None, [(x, y), ...] outer rings)] from the post-disaster label JSON."""
    doc = json.loads((data.scene_dir / f'{scene}_post_disaster.json').read_text())
    out = []
    for f in doc['features']['xy']:
        props = f.get('properties', {})
        if props.get('feature_type') not in (None, 'building'):
            continue
        bid = sha256(f"{scene}:{props['uid']}".encode()).hexdigest()[:24]
        # shortcut: outer ring of each polygon only (holes ignored); fine for building outlines.
        rings = [[tuple(map(float, xy.split())) for xy in ring.split(',')]
                 for ring in re.findall(r'\(\(([^()]+)\)', f['wkt'])]
        out.append((bid, SUBTYPE.get(props.get('subtype')), rings))
    return out


def mistake(t, c):
    """Two-class mistake type for true class t and predicted class c: 'miss', 'fa' or ''."""
    if t is None or c is None:
        return ''
    return 'miss' if t > 0 and c == 0 else 'fa' if t == 0 and c > 0 else ''


def svg(buildings, seen, unseen):
    """One <g> per building. data-a/data-b: class when trained on the peril / never saw it.
    data-t: truly damaged (1/0); data-x: centroid x for the left-to-right wave;
    data-w: mistake in the never-saw state; data-flip: right when trained on it, wrong when not."""
    groups = []
    for (_, t, rings), a, b in zip(buildings, seen, unseen):
        cls = lambda c: 'unscored' if c is None else f'c{c}'
        pts = [p for ring in rings for p in ring]
        cx, cy = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
        w = mistake(t, b)
        flip = int(w != '' and mistake(t, a) == '')
        polys = ''.join(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in ring)}"/>' for ring in rings)
        mark = {'miss': '✕', 'fa': '?'}.get(w, '')
        groups.append(f'<g class="{cls(b)}" data-a="{cls(a)}" data-b="{cls(b)}" data-t="{"" if t is None else int(t > 0)}" '
                      f'data-x="{cx:.0f}" data-w="{w}" data-flip="{flip}">{polys}'
                      + (f'<text x="{cx:.0f}" y="{cy:.0f}" class="mk">{mark}</text>' if mark else '') + '</g>')
    return f'<svg viewBox="0 0 1024 1024" preserveAspectRatio="none">{"".join(groups)}</svg>'


def panel(title, subtitle, overlay, extra=''):
    return (f'<figure class="panel {extra}"><figcaption><b>{title}</b><span>{subtitle}</span></figcaption>'
            f'<div class="view"><div class="img"></div>{overlay}<div class="scan"></div></div></figure>')


def scene_html(data, peril, scene):
    if not scene:
        return f'<p class="empty">No scene downloaded for {peril}. Run demo/fetch_scenes.py.</p>'
    buildings = scene_buildings(data, scene)
    truth = [t for _, t, _ in buildings]
    damaged = sum(t is not None and t > 0 for t in truth)
    top = panel('Ground truth', f'{len(buildings)} buildings · {damaged} damaged', svg(buildings, truth, truth), 'truth')
    rows = []
    for m in data.models:
        unseen_preds = data.setting(m, peril)
        if unseen_preds is None:
            continue
        seen_preds = unseen_preds if m == 'vlm' else data.preds(m, 'standard')
        lookup = lambda p: [int(p.pred_label[b]) if p is not None and b in p.index else None for b, _, _ in buildings]
        seen, unseen = lookup(seen_preds), lookup(unseen_preds)
        marks = [mistake(t, c) for t, c in zip(truth, unseen)]
        state = 'zero-shot, never trained' if m == 'vlm' else f'never saw {peril}'
        sub = (f'<em class="state">{state}</em> · <em class="miss">{marks.count("miss")}</em> damaged missed · '
               f'<em class="fa">{marks.count("fa")}</em> false alarms')
        rows.append(panel(MODELS[m], sub, svg(buildings, seen, unseen),
                          'fixed' if m == 'vlm' else 'model'))
    legend = ''.join(f'<span><i style="background:{c}"></i>{n}</span>' for c, n in zip(DAMAGE_COLORS, DAMAGE_NAMES))
    legend += '<span><b class="lm">✕</b>missed damage</span><span><b class="lf">?</b>false alarm</span>'
    pre, post = (image_uri(str(data.scene_dir / f'{scene}_{w}_disaster.png')) for w in ('pre', 'post'))
    return (f'<div class="scene" data-peril="{peril}" style="--pre:url({pre});--post:url({post})">'
            f'<div class="row top"><div class="side legend"><b>Predicted damage</b>{legend}</div>{top}'
            f'<div class="side"><button class="play">▶ play: trained on {peril} → never saw it</button>'
            f'<button class="toggle spotbtn">mistakes only</button>'
            f'<button class="toggle prebtn">show before image</button></div></div>'
            f'<div class="row">{"".join(rows)}</div></div>')


SCENE_CSS = """
.scene { --gap: 10px; }
.row { display: grid; grid-template-columns: repeat(3, 1fr); gap: var(--gap); margin-bottom: var(--gap); }
.side { display: flex; flex-direction: column; justify-content: center; gap: 8px; font-size: 14px; padding: 0 12px; }
.panel { margin: 0; }
figcaption { display: flex; flex-direction: column; font-size: 15px; margin-bottom: 4px; }
figcaption span { font-size: 12px; opacity: 0.8; }
figcaption em { font-style: normal; font-weight: 700; }
.view { position: relative; aspect-ratio: 1; overflow: hidden; border-radius: 8px; }
.img { position: absolute; inset: 0; background-size: cover; background-image: var(--post);
       filter: brightness(.7) saturate(.85); }
.scene.before .img { background-image: var(--pre); }
svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
polygon { stroke-width: 2; fill-opacity: 0.18; vector-effect: non-scaling-stroke;
          transition: stroke .35s, fill .35s; }
g.c0 polygon { stroke: #e8e8e8; fill: #e8e8e8; } g.c1 polygon { stroke: #ffd400; fill: #ffd400; }
g.c2 polygon { stroke: #ff8c00; fill: #ff8c00; } g.c3 polygon { stroke: #ff2a2a; fill: #ff2a2a; }
g.unscored polygon { stroke: #9aa; fill: none; stroke-dasharray: 4 3; }
g { transition: opacity .6s; }
g.flash polygon { animation: flash .8s ease-out; }
@keyframes flash { 0% { stroke: #fff; stroke-width: 9; fill-opacity: .7; } 100% { stroke-width: 2; } }
.mk { display: none; font: 700 50px sans-serif; text-anchor: middle; dominant-baseline: central;
      paint-order: stroke; stroke: #000; stroke-width: 10px; }
g[data-w="miss"] .mk { fill: #ff4d4d; } g[data-w="fa"] .mk { fill: #ffd400; }
.scene.spot .panel:not(.truth) g[data-w=""] { opacity: .12; }
.scene.spot g[data-w="miss"] .mk, .scene.spot g[data-w="fa"] .mk { display: inline; }
.scene.spot .panel:not(.truth) g[data-w="miss"] polygon,
.scene.spot .panel:not(.truth) g[data-w="fa"] polygon { stroke-width: 3.5; }
.play { padding: 10px 14px; font-size: 15px; font-weight: 700; border-radius: 6px; border: 1px solid #ff8c00;
        background: #3a2410; color: #fff; cursor: pointer; }
.toggle { padding: 6px 12px; font-size: 13px; border-radius: 6px; border: 1px solid #666; background: #222;
          color: #ddd; cursor: pointer; }
.scene.spot .spotbtn, .scene.before .prebtn { background: #555; color: #fff; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;
            vertical-align: -1px; }
.legend b.lm, .legend b.lf { display: inline-block; width: 12px; margin-right: 6px; text-align: center; }
.lm { color: #ff4d4d; } .lf { color: #ffd400; }
.scan { position: absolute; top: 0; bottom: 0; width: 3px; left: var(--edge, -10%); display: none;
        background: #ffb347; box-shadow: 0 0 14px 4px rgba(255, 140, 0, .7); }
.scene.waving .panel.model .scan { display: block; }
.empty { padding: 40px; text-align: center; opacity: .7; }
"""

# Play: every model panel starts with the predictions of the model trained on the peril, then a
# left-to-right wave switches each building to the never-saw-it model's prediction (buildings that
# become wrong flash), then correct buildings fade so the mistakes stand out. Each frame derives the
# state from elapsed time alone, so a re-render mid-animation cannot freeze it.
SCENE_JS = """
const scene = () => element.querySelector('.scene');
const WAVE_START = 700, WAVE = 2600, SPOT_AT = WAVE_START + WAVE + 700;
let t0 = null, anim = null;
const counts = () => element.querySelectorAll('.panel:not(.truth)').forEach(p => {
  let miss = 0, fa = 0;
  p.querySelectorAll('g').forEach(g => {
    const c = g.getAttribute('class').split(' ')[0];
    if (g.dataset.t === '1' && c === 'c0') miss++;
    if (g.dataset.t === '0' && /^c[123]$/.test(c)) fa++;
  });
  p.querySelector('.miss').textContent = miss; p.querySelector('.fa').textContent = fa;
});
const frame = now => {
  const s = scene(); if (!s) return;
  const t = now - t0, edge = (t - WAVE_START) / WAVE * 1024, peril = s.dataset.peril;
  s.querySelectorAll('.panel.model').forEach(p => {
    p.querySelectorAll('g').forEach(g => {
      const want = (edge > +g.dataset.x ? g.dataset.b : g.dataset.a);
      const cur = g.getAttribute('class').split(' ')[0];
      if (cur !== want) {
        g.setAttribute('class', want);
        if (want === g.dataset.b && g.dataset.flip === '1') {
          g.classList.add('flash'); setTimeout(() => g.classList.remove('flash'), 800);
        }
      }
    });
    p.querySelector('.state').textContent = edge > 1024 ? `never saw ${peril}` : `trained on ${peril}`;
  });
  counts();
  s.style.setProperty('--edge', (edge / 1024 * 100) + '%');
  s.classList.toggle('waving', edge > 0 && edge < 1024);
  s.classList.toggle('spot', t >= SPOT_AT);
  if (t < SPOT_AT) anim = requestAnimationFrame(frame);
};
element.addEventListener('click', e => {
  const s = scene(); if (!s) return;
  if (e.target.closest('.play')) { cancelAnimationFrame(anim); t0 = performance.now(); anim = requestAnimationFrame(frame); }
  else if (e.target.closest('.spotbtn')) { cancelAnimationFrame(anim); s.classList.toggle('spot'); }
  else if (e.target.closest('.prebtn')) { s.classList.toggle('before'); }
});
"""

# ---------- Metrics tab: thin views over the experiment scripts' own functions ----------
MODEL_COLORS = {'cnn': '#4da3ff', 'dinov2': '#7ee081', 'vlm': '#d38cff'}
CLASS_LABELS = ['no damage', 'minor', 'major', 'destroyed']


def dark(fig, title, height=360):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      height=height, title=dict(text=title, font=dict(size=17)), font=dict(size=14),
                      margin=dict(l=10, r=10, t=60, b=40), legend=dict(orientation='h', y=1.02, yanchor='bottom',
                                                                        x=1, xanchor='right'))
    return fig


def e1_view(data):
    """4-class per-class F1 on the standard test split (models trained on every peril)."""
    rows = []
    for m in data.models:
        p = data.preds(m, 'standard')
        macro, f1, support = class_f1(data.table.loc[p.index, 'y'].to_numpy(), p.pred_label.to_numpy())
        rows.append(dict(model=MODELS[m], macro_f1=macro, **dict(zip(CLASS_LABELS, f1)), n=len(p)))
    df = pd.DataFrame(rows)
    fig = go.Figure([go.Bar(name=r['model'], x=CLASS_LABELS, y=[r[c] for c in CLASS_LABELS],
                            marker_color=MODEL_COLORS[m]) for m, r in zip(data.models, rows)])
    fig.update_layout(barmode='group', yaxis=dict(range=[0, 1], title='F1'))
    return df.round(3), dark(fig, 'E1 · Per-class F1, standard test split (4 classes)')


def e2_view(data):
    """E2 per held-out peril: controlled drop (same buildings) and the proposal's gap. VLM: zero-shot score."""
    rows = []
    for m in data.models:
        if m == 'vlm':
            p = data.preds(m, 'standard')
            for peril in data.perils:
                ids = data.table.index[(data.table.peril_type == peril) & (data.table.split == 'test')]
                macro, _, _ = class_f1(data.table.loc[ids, 'y'].to_numpy(), p.pred_label.loc[ids].to_numpy())
                rows.append(dict(model=MODELS[m], peril=peril, n_original_test=len(ids), heldout=macro))
            continue
        held = {pl: data.pred_dir / m / f'heldout_{pl}.csv' for pl in data.perils
                if (data.pred_dir / m / f'heldout_{pl}.csv').exists()}
        summary = e2.summarize(e2.evaluate(data.table, data.pred_dir / m / 'standard.csv', held))
        rows += [dict(model=MODELS[m], **r) for r in summary.to_dict('records')]
    df = pd.DataFrame(rows)[['model', 'peril', 'n_original_test', 'standard', 'heldout', 'f1_drop',
                             'in_domain', 'heldout_all', 'f1_gap']]
    trained = df.dropna(subset=['f1_drop'])
    fig = go.Figure([go.Bar(name=MODELS[m], x=g.peril, y=-g.f1_drop, marker_color=MODEL_COLORS[m])
                     for m in data.models for _, g in [(m, trained[trained.model == MODELS[m]])] if len(g)])
    fig.update_layout(barmode='group', yaxis=dict(title='macro-F1 change'))
    return df.round(3), dark(fig, 'E2 · Cost of never seeing a disaster type (same buildings, 4 classes)')


def e3_sources(data, setting):
    """{model: (test preds, calibration preds)} for 'standard' or 'never-seen <peril>'."""
    out = {}
    for m in data.models:
        if setting == 'standard' or m == 'vlm':
            test, cal = data.preds(m, 'standard'), data.preds(m, 'validation')
        else:
            test, cal = data.preds(m, f'heldout_{setting}'), data.preds(m, f'heldout_{setting}_validation')
        if test is None or cal is None:
            continue
        if setting != 'standard':
            test = test[data.table.loc[test.index, 'peril_type'].eq(setting).to_numpy()]
        out[m] = (test, cal)
    return out


def e3_curves(data, setting, method):
    fig = go.Figure()
    fractions = np.round(np.arange(0, 0.951, 0.05), 2)
    for m, (test, _) in e3_sources(data, setting).items():
        res = e3.selective(test, data.table, fractions)
        res = res[res.method == method]
        if res.empty:
            continue
        fig.add_trace(go.Scatter(x=1 - res.review_frac, y=res.accuracy, mode='lines+markers', name=MODELS[m],
                                 line=dict(color=MODEL_COLORS[m], width=3)))
    where = 'all test buildings' if setting == 'standard' else f'never-seen {setting}'
    fig.update_layout(xaxis=dict(title='share of buildings the model keeps (rest go to review)', autorange='reversed'),
                      yaxis=dict(title='accuracy on kept buildings'))
    return dark(fig, f'E3 · Risk-coverage, {method}: {where}')


def e3_promise(data, setting, method, target):
    rows = []
    for m, (test, cal) in e3_sources(data, setting).items():
        r = e3.promise(cal, test, data.table, target_accuracy=target, delta=0.001)
        r = r[r.method == method]
        if len(r):
            rows.append(dict(model=MODELS[m], **r.iloc[0].to_dict()))
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if len(df) and 'test_accuracy_kept' in df:
        fig.add_trace(go.Bar(name='promised (target)', x=df.model, y=[target] * len(df), marker_color='#555'))
        fig.add_trace(go.Bar(name='achieved on test (95% upper bound as error bar)', x=df.model, y=df.test_accuracy_kept,
                             error_y=dict(type='data', symmetric=False, array=df.test_accuracy_upper95 - df.test_accuracy_kept,
                                          arrayminus=[0] * len(df)),
                             marker_color=['#7ee081' if h else '#ff5a5a' for h in df.promise_held],
                             text=[f'{a:.3f}' + ('' if h else ' ✗') for a, h in zip(df.test_accuracy_kept, df.promise_held)],
                             textposition='outside'))
        fig.update_layout(barmode='group', yaxis=dict(range=[0.5, 1.02], title='accuracy on kept buildings'))
    cols = ['model', 'achievable', 'threshold', 'cal_coverage', 'cal_accuracy_kept', 'test_coverage',
            'test_accuracy_kept', 'test_accuracy_upper95', 'promise_held'] + [f'flagged_{c}' for c in e2.CLASSES]
    table = df[[c for c in cols if c in df]].round(3) if len(df) else pd.DataFrame()
    title = f'Does the review promise hold? Target {target:.0%}, set on validation (SGR, δ=0.001)'
    return dark(fig, title), table


def e4_view(data):
    rows, mats = [], []
    for m in data.models:
        p = data.preds(m, 'standard')
        s, mat = ablation(data.table.loc[p.index, 'y'].to_numpy(), p.pred_label.to_numpy())
        rows.append(dict(model=MODELS[m], **s))
        mats.append((m, mat))
    df = pd.DataFrame(rows)
    n = df.n.to_numpy()
    fig = go.Figure([
        go.Bar(name='damaged vs. undamaged wrong (kept in 2-class)', x=df.model, y=df.errors_boundary / n,
               marker_color='#ff5a5a'),
        go.Bar(name='minor ↔ major', x=df.model, y=df.errors_minor_major / n, marker_color='#ffb347'),
        go.Bar(name='other wrong damage level', x=df.model, y=(df.errors_severity - df.errors_minor_major) / n,
               marker_color='#ffd400')])
    fig.update_layout(barmode='stack', yaxis=dict(title='share of all buildings', tickformat='.0%'))
    heat = make_subplots(rows=1, cols=len(mats), subplot_titles=[MODELS[m] for m, _ in mats], horizontal_spacing=0.08)
    for i, (m, mat) in enumerate(mats, 1):
        share = mat.to_numpy() / mat.to_numpy().sum(axis=1, keepdims=True)
        heat.add_trace(go.Heatmap(z=share, x=CLASS_LABELS, y=CLASS_LABELS, zmin=0, zmax=1, colorscale='Magma',
                                  showscale=i == len(mats), text=mat.to_numpy(), texttemplate='%{text}',
                                  hovertemplate='true %{y} → predicted %{x}<br>%{text} buildings<extra></extra>'),
                       row=1, col=i)
        heat.update_yaxes(autorange='reversed', title='true' if i == 1 else None, row=1, col=i)
        heat.update_xaxes(title='predicted', row=1, col=i)
    keep = ['model', 'accuracy_4', 'macro_f1_4', 'accuracy_2', 'macro_f1_2', 'f1_damaged', 'share_severity',
            'share_minor_major']
    return (df[keep].round(3), dark(fig, 'E4 · Where the 4-class errors come from (standard test split)'),
            dark(heat, 'Confusion matrices (colour = share of each true class; numbers = buildings)', 380))


# ---------- Explorer tab: building crop cards ----------
SHORT = {'cnn': 'CNN', 'dinov2': 'DINOv2', 'vlm': 'VLM'}
FILTERS = ['all', 'models disagree', 'flagged for review', 'any model wrong', 'minor ↔ major mix-up']
PAGE = 24


@lru_cache(maxsize=None)
def flag_threshold(data, model, setting):
    """SGR threshold (softmax response, 90% target, delta 0.001) from this model version's validation
    predictions; buildings below it are flagged. If no threshold meets the target, everything is flagged."""
    name = 'validation' if setting == 'standard' or model == 'vlm' else f'heldout_{setting}_validation'
    cal = data.preds(model, name)
    if cal is None:
        return None
    conf = e3.confidences(cal)['softmax_response']
    found = e3.sgr(conf, cal.pred_label.to_numpy() == data.table.loc[cal.index, 'y'].to_numpy(), 0.1, 0.001)
    return found[0] if found else np.inf


@lru_cache(maxsize=None)
def explorer_frame(data, version):
    """One row per labelled building in the downloaded scenes: truth plus each model's class, confidence, flag."""
    rows = [dict(building_id=b, scene=s, peril=p, truth=t) for p, scenes in data.scenes.items() for s in scenes
            for b, t, _ in scene_buildings(data, s) if t is not None and b in data.table.index]
    frame = pd.DataFrame(rows).set_index('building_id').sort_index()  # hash IDs: an unbiased mix of scenes
    for m in data.models:
        cls, conf, flag = (pd.Series(np.nan, index=frame.index) for _ in range(3))
        for peril, ids in frame.groupby('peril').groups.items():
            setting = 'standard' if version == 'trained on it' or m == 'vlm' else peril
            preds = data.preds(m, 'standard' if setting == 'standard' else f'heldout_{setting}')
            if preds is None:
                continue
            got = preds.reindex(ids)
            top = got[e3.PROBS].max(axis=1)
            cls[ids], conf[ids] = got.pred_label, top
            threshold = flag_threshold(data, m, setting)
            flag[ids] = np.where(top.isna(), np.nan, top < threshold) if threshold is not None else np.nan
        frame[f'cls_{m}'], frame[f'conf_{m}'], frame[f'flag_{m}'] = cls, conf, flag
    return frame


def explorer_select(frame, models, peril, which):
    f = frame if peril == 'all' else frame[frame.peril == peril]
    cls = f[[f'cls_{m}' for m in models]]
    if which == 'models disagree':
        f = f[cls.nunique(axis=1) > 1]
    elif which == 'flagged for review':
        f = f[f[[f'flag_{m}' for m in models]].eq(1).any(axis=1)]
    elif which == 'any model wrong':
        f = f[cls.ne(f.truth, axis=0).any(axis=1) & cls.notna().all(axis=1)]
    elif which == 'minor ↔ major mix-up':
        mixed = ((f.truth.to_numpy()[:, None] == 1) & (cls == 2)) | ((f.truth.to_numpy()[:, None] == 2) & (cls == 1))
        f = f[mixed.any(axis=1)]
    return f


@lru_cache(maxsize=4096)
def crop_uris(data, scene, building_id):
    """Before/after crops cut exactly as nancy_part_a cuts them (pre-disaster outline, same box both dates)."""
    images = [data.scene_image(scene, w) for w in ('pre', 'post')]
    out = []
    for im in cut_pair(*images, data.pre_outlines(scene)[building_id], CROP_SIZE):
        buffer = io.BytesIO()
        im.save(buffer, format='JPEG', quality=85)
        out.append('data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode())
    return out


def explorer_html(data, peril, version, which, page):
    f = explorer_select(explorer_frame(data, version), data.models, peril, which)
    pages = max(1, -(-len(f) // PAGE))
    page = min(max(1, int(page or 1)), pages)
    cards = []
    for bid, r in f.iloc[(page - 1) * PAGE: page * PAGE].iterrows():
        before, after = crop_uris(data, r.scene, bid)
        chips = []
        for m in data.models:
            c, conf, flag = r[f'cls_{m}'], r[f'conf_{m}'], r[f'flag_{m}']
            if pd.isna(c):
                chips.append(f'<span class="chip none">{SHORT[m]}: no prediction</span>')
                continue
            c = int(c)
            chips.append(f'<span class="chip{" flag" if flag == 1 else ""}{" wrong" if c != r.truth else ""}" '
                         f'title="{"flagged for review" if flag == 1 else "kept"}"><i style="background:{DAMAGE_COLORS[c]}"></i>'
                         f'{SHORT[m]}: {DAMAGE_NAMES[c]} <small>{conf:.0%}</small>{" ✗" if c != r.truth else ""}</span>')
        cards.append(f'<div class="card"><div class="pair"><img src="{before}" alt="before"><img src="{after}" alt="after"></div>'
                     f'<div class="truth" style="border-color:{DAMAGE_COLORS[int(r.truth)]}">true: <b>{DAMAGE_NAMES[int(r.truth)]}</b>'
                     f' · {r.peril}</div><div class="chips">{"".join(chips)}</div></div>')
    head = (f'<div class="ehead"><b>{len(f)}</b> buildings match · page {page} of {pages} · '
            f'<span class="flagkey">dashed</span> = flagged for review (threshold set on validation for 90% '
            f'accuracy, SGR) · ✗ = wrong damage level · % = model confidence (softmax response)</div>')
    return head + (f'<div class="cards">{"".join(cards)}</div>' if cards else '<p class="empty">No buildings match.</p>')


EXPLORER_CSS = """
.ehead { font-size: 14px; margin: 4px 0 10px; opacity: .9; }
.flagkey { border: 1px dashed #ffb347; padding: 0 4px; border-radius: 4px; }
.cards { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
.card { background: #1d1d1f; border-radius: 8px; padding: 6px; font-size: 12px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 3px; }
.pair img { width: 100%; aspect-ratio: 1; border-radius: 4px; display: block; }
.truth { margin: 5px 0; padding-left: 6px; border-left: 4px solid; }
.chips { display: flex; flex-direction: column; gap: 3px; }
.chip { border: 1px solid #444; border-radius: 5px; padding: 1px 6px; }
.chip i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; }
.chip.flag { border: 1px dashed #ffb347; }
.chip.wrong { color: #ff8a8a; }
.chip.none { opacity: .5; }
.chip small { opacity: .7; }
.empty { padding: 40px; text-align: center; opacity: .7; }
"""


PAGE_CSS = """
.mock-banner { background: #b00020; color: #fff; text-align: center; font-weight: 700; padding: 3px;
               border-radius: 6px; letter-spacing: .08em; }
.question h1 { font-size: 28px !important; margin: 0 !important; }
"""


def build(data):
    first = 'wildfire' if 'wildfire' in data.perils else (data.perils[0] if data.perils else None)

    def on_peril(peril):
        scenes = data.scenes.get(peril, [])
        scene = scenes[0] if scenes else None
        scores = overview_scores(data, peril)
        return (gr.update(choices=scenes, value=scene), scene_html(data, peril, scene),
                dumbbell(scores, peril), winner_text(scores, peril))

    with gr.Blocks(title='Building damage on unseen disasters') as demo:
        if data.mock:
            gr.HTML('<div class="mock-banner">MOCK DATA — invented predictions, not results</div>')
        with gr.Tab('Overview'):
            gr.Markdown('# Do damage models still work on a disaster they never trained on?',
                        elem_classes='question')
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    view = gr.HTML(css_template=SCENE_CSS, js_on_load=SCENE_JS, padding=False)
                with gr.Column(scale=2):
                    with gr.Row():
                        peril = gr.Dropdown(data.perils, value=first, label='Disaster type held out of training')
                        scene = gr.Dropdown(data.scenes.get(first, []), label='Scene')
                    plot = gr.Plot(show_label=False)
                    winner = gr.Markdown()
        with gr.Tab('Explorer'):
            with gr.Row():
                x_peril = gr.Dropdown(['all'] + data.perils, value=first or 'all', label='Disaster type')
                x_version = gr.Radio(['never saw it', 'trained on it'], value='never saw it',
                                     label='Model version', info='the VLM never trains, so it is the same in both')
                x_filter = gr.Radio(FILTERS, value='all', label='Show')
                x_page = gr.Number(1, label='Page', precision=0, minimum=1)
            x_cards = gr.HTML(css_template=EXPLORER_CSS, padding=False)
        x_inputs = [x_peril, x_version, x_filter, x_page]
        x_show = lambda *a: explorer_html(data, *a)
        for c in (x_peril, x_version, x_filter):
            c.change(lambda *a: (1, explorer_html(data, *a[:3], 1)), x_inputs, [x_page, x_cards])
        x_page.change(x_show, x_inputs, x_cards)
        demo.load(x_show, x_inputs, x_cards)
        with gr.Tab('Metrics'):
            gr.Markdown('All numbers here are **4-class** unless marked; the Overview uses damaged vs. '
                        'undamaged F1. Tables come from the same functions as the experiment scripts.')
            e1_df, e1_fig = e1_view(data)
            gr.Markdown('## E1 · Architecture comparison')
            with gr.Row():
                gr.Plot(e1_fig, show_label=False)
                gr.Dataframe(e1_df, show_label=False, interactive=False)
            e2_df, e2_fig = e2_view(data)
            gr.Markdown('## E2 · Leave one disaster type out\n`f1_drop` compares the same buildings (the held-out '
                        'type\'s original test split) scored by the standard model and by the model that never saw '
                        'that type. `f1_gap` is the proposal\'s in-domain minus held-out version, which also '
                        'reflects how hard the type is. Check `n_original_test`: some types have very few damaged '
                        'buildings.')
            with gr.Row():
                gr.Plot(e2_fig, show_label=False)
                gr.Dataframe(e2_df, show_label=False, interactive=False)
            gr.Markdown('## E3 · Selective prediction')
            with gr.Row():
                e3_setting = gr.Dropdown(['standard'] + data.perils, value='standard', label='Evaluate on',
                                         info='standard = all test buildings; a disaster type = models that never saw it')
                e3_method = gr.Radio(['softmax_response', 'margin', 'mc_variance'], value='softmax_response',
                                     label='Confidence score', info='softmax response: Geifman & El-Yaniv 2017')
                e3_target = gr.Slider(0.5, 0.99, value=0.9, step=0.01, label='Target accuracy on kept buildings')
            with gr.Row():
                e3_curve = gr.Plot(show_label=False)
                e3_bars = gr.Plot(show_label=False)
            e3_table = gr.Dataframe(show_label=False, interactive=False)
            e4_df, e4_fig, e4_heat = e4_view(data)
            gr.Markdown('## E4 · Two-class ablation')
            with gr.Row():
                gr.Plot(e4_fig, show_label=False)
                gr.Dataframe(e4_df, show_label=False, interactive=False)
            gr.Plot(e4_heat, show_label=False)

        def on_e3(setting, method, target):
            return (e3_curves(data, setting, method), *e3_promise(data, setting, method, target))
        for c in (e3_setting, e3_method):
            c.change(on_e3, [e3_setting, e3_method, e3_target], [e3_curve, e3_bars, e3_table])
        e3_target.release(on_e3, [e3_setting, e3_method, e3_target], [e3_curve, e3_bars, e3_table])
        demo.load(on_e3, [e3_setting, e3_method, e3_target], [e3_curve, e3_bars, e3_table])

        peril.change(on_peril, peril, [scene, view, plot, winner])
        scene.change(lambda p, s: scene_html(data, p, s), [peril, scene], view)
        demo.load(on_peril, peril, [scene, view, plot, winner])
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--table', required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--port', type=int, default=7860)
    args = ap.parse_args(argv)
    data = Data(args.predictions, args.table, args.scenes)
    for p in data.perils:  # read every CSV and image now, so nothing loads mid-recording
        overview_scores(data, p)
        for s in data.scenes[p]:
            scene_html(data, p, s)
    for setting in ['standard'] + data.perils:
        e3_sources(data, setting)
    for version in ('never saw it', 'trained on it'):
        explorer_frame(data, version)
    build(data).launch(
        server_port=args.port, css=PAGE_CSS, js="() => document.body.classList.add('dark')")


if __name__ == '__main__':
    main()
