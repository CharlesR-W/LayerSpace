"""Verify the built site: serve docs/ on loopback, open every page in headless Chrome (playwright-cli), draw every figure,
screenshot each page (desktop) and the overview (phone width), fail on console errors, blank plots, draw errors or
literal TeX; then re-derive a handful of the quoted numbers independently from results/*.json.

    uv run python site/verify_site.py [--out /data/tmp/layerspace-site-shots] [--port 8123]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS, RES = ROOT / 'docs', ROOT / 'results'
PAGES = [('overview', 'index.html'), ('method', 'method.html'), ('experiments', 'experiments/index.html'),
         ('stage1', 'experiments/stage1.html'), ('stage2', 'experiments/stage2.html'), ('embedding', 'experiments/embedding.html')]
SESSION = 'ls-check'

SETTLE = r'''async page => {
  await page.waitForLoadState('load');
  const hasFigs = await page.evaluate(() => typeof window.__drawAll === 'function');
  let figs = [0, 0];
  if (hasFigs) {
    await page.evaluate(() => window.__drawAll());
    await page.waitForFunction(() => window.__drawnCount() === window.__figCount(), null, {timeout: 60000});
    figs = await page.evaluate(() => [window.__figCount(), window.__drawnCount()]);
  }
  await page.waitForFunction(() => window.MathJax && MathJax.startup && MathJax.startup.promise, null, {timeout: 30000});
  await page.evaluate(() => MathJax.startup.promise);
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(1200);
  return await page.evaluate((figs) => {
    const plots = Array.from(document.querySelectorAll('.fig[data-fig] .plot'));
    const blank = plots.filter(p => !p.querySelector('.main-svg')).map(p => p.closest('.fig').dataset.fig);
    const errs = Array.from(document.querySelectorAll('.plot')).filter(p => /draw error/.test(p.textContent)).map(p => p.closest('.fig').dataset.fig);
    const clone = document.querySelector('main').cloneNode(true);
    clone.querySelectorAll('mjx-container, script, code').forEach(n => n.remove());
    const tex = (clone.textContent.match(/\\\(|\\\)|\$\$|\\frac|\\sqrt|\\theta/g) || []).length;
    const wide = document.documentElement.scrollWidth > window.innerWidth + 1;
    return JSON.stringify({figs, blank, errs, tex, wide, w: window.innerWidth});
  }, figs);
}'''


EXERCISE = r'''async page => {
  // the layer map: every roster x layout x view x colour draws without error, and a selected layer lists its 10 true nearest layers
  const out = await page.evaluate(async () => {
    const fig = document.querySelector('#fig-embed'), el = fig.querySelector('.plot'), st = figState(fig), bad = [];
    const D = DATA.embed;
    for (const R of D.rosters) for (const layout of ['mds', 'umap', 'pca', 'dmap']) for (const dims of ['3', '2']) {
      Object.assign(st, {roster: R.key, layout, dims, colour: ['arch', 'signal', 'family', 'depth', 'trust'][(R.n + layout.length + +dims) % 5]});
      if (layout === 'pca') Object.assign(st, {pcx: '2', pcy: '4', pcz: '7'});
      syncControls(fig); draw(fig);
      if (/draw error/.test(el.textContent)) bad.push(R.key + ' ' + layout + dims);
    }
    Object.assign(st, {roster: 's2-inval', layout: 'mds', dims: '3', colour: 'trust'}); syncControls(fig); draw(fig);
    el.emit('plotly_click', {points: [{data: {customdata: [7]}, pointNumber: 0}]});
    await new Promise(r => setTimeout(r, 1500));
    const rows = fig.querySelectorAll('.embsel tbody tr').length;
    const per = (() => { const R = D.rosters[1]; const X = R.pca.coords.map(p => [p[0], p[1]]); let s = 0;
      X.forEach((_, i) => { const t = new Set(R.nb[i]); s += embKnn(X, i, 10).near.filter(j => t.has(j)).length / 10; }); return s / X.length; })();
    return {bad, rows, per, stored: D.rosters[1].pca.subsets['0,1'][1]};
  });
  return JSON.stringify(out);
}'''


def cli(*args, check=True):
    p = subprocess.run(['playwright-cli', f'-s={SESSION}', *args], cwd='/tmp', capture_output=True, text=True, timeout=180)
    if check and p.returncode:
        raise RuntimeError(f'playwright-cli {args[0]} failed: {p.stdout}\n{p.stderr}')
    return p.stdout


def result_of(out):
    m = re.search(r'### Result\s*\n(.*?)(?:\n###|\Z)', out, flags=re.S)
    txt = (m.group(1) if m else out).strip()
    try:
        v = json.loads(txt)
        return json.loads(v) if isinstance(v, str) else v
    except json.JSONDecodeError:
        return txt


def browser_checks(out_dir, port):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS))
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}/'
    failures, shots = [], []
    try:
        cli('open', base + 'index.html', '--browser=chrome')
        for width, height, pages, suffix in ((1440, 900, PAGES, ''), (390, 844, PAGES[:1] + PAGES[3:], '-phone')):
            cli('resize', str(width), str(height))
            for name, path in pages:
                cli('console', '--clear', check=False)
                cli('goto', base + path)
                st = result_of(cli('run-code', SETTLE))
                shot = out_dir / f'{name}{suffix}.png'
                cli('screenshot', f'--filename={shot}', '--full-page')
                shots.append(shot)
                cons = cli('console', 'warning', check=False)
                m = re.search(r'Errors: (\d+)', cons)
                n_err = int(m.group(1)) if m else len([ln for ln in cons.splitlines() if '[error]' in ln.lower()])
                errors = [ln for ln in cons.splitlines() if '[error]' in ln.lower()] or (['(see console)'] * n_err)
                print(f'{name}{suffix:7s} figures drawn {st["figs"][1]}/{st["figs"][0]}  blank {st["blank"]}  draw errors {st["errs"]}  '
                      f'literal TeX {st["tex"]}  horizontal scroll {st["wide"]}  console errors {len(errors)}')
                if st['blank'] or st['errs'] or st['tex'] or errors or st['figs'][0] != st['figs'][1]:
                    failures.append((name + suffix, st, errors[:5]))
                if st['wide'] and suffix:
                    failures.append((name + suffix, 'horizontal scroll at phone width', []))
                if name == 'embedding' and not suffix:
                    ex = result_of(cli('run-code', EXERCISE))
                    cons = cli('console', 'error', check=False)
                    m = re.search(r'Errors: (\d+)', cons)
                    print(f'embedding      exercised 32 views: draw errors {ex["bad"]}  neighbour rows {ex["rows"]}  '
                          f'PCA 1-2 neighbours kept, in browser {ex["per"]:.3f} vs stored {ex["stored"]:.3f}  console errors {m.group(1) if m else "?"}')
                    if ex['bad'] or ex['rows'] != 10 or abs(ex['per'] - ex['stored']) > 0.01 or (m and int(m.group(1))):
                        failures.append(('embedding interactions', ex, []))
        for name, path in (('overview-dark', 'index.html'), ('stage1-dark', 'experiments/stage1.html')):
            cli('resize', '1440', '900')
            cli('set-color-scheme', 'dark')
            cli('goto', base + path)
            st = result_of(cli('run-code', SETTLE))
            shot = out_dir / f'{name}.png'
            cli('screenshot', f'--filename={shot}')
            shots.append(shot)
            print(f'{name:14s} figures drawn {st["figs"][1]}/{st["figs"][0]} (dark scheme, viewport only)')
        cli('clear-color-scheme', check=False)
    finally:
        cli('close', check=False)
        srv.shutdown()
    return failures, shots


def text_of(path):
    t = (DOCS / path).read_text()
    t = re.sub(r'<script type="application/json".*?</script>', '', t, flags=re.S)
    return re.sub(r'<[^>]+>', ' ', t)


def number_checks():
    """Re-derive a handful of quoted numbers straight from the result files and look for them in the pages."""
    s1 = json.loads((RES / 'c10-23.json').read_text())
    s2 = json.loads((RES / 's2-inval.json').read_text())
    ch = json.loads((RES / 's2-checks.json').read_text())
    sp = s1['spearman']
    i = sp['names'].index('primary')
    M = np.array(sp['strata']['all'])
    tw = s1['variants']['primary']['summary']['trained twin']
    pv = s2['variants']['primary']
    P = np.array(pv['matrices']['path'], float)
    nets = pv['matrix_nets']
    init_rows = [nets.index('r50-init'), nets.index('vitb-init')]
    init_min = min(np.nanmin(np.delete(P[k], k)) for k in init_rows)
    spend = re.search(r'gives \$(\d+\.\d\d)', (ROOT / 'SPEC.md').read_text()).group(1)
    E = json.loads((RES / 'embed.json').read_text())
    em = next(R for R in E['rosters'] if R['key'] == 's2-inval')
    em_arch = em['readings']['same_arch']['observed']
    checks = [
        ('index.html', f"{100 * tw['depth_exact']:.0f}%", 'Stage 1 twin depth identification'),
        ('experiments/stage1.html', f"{100 * s1['variants']['primary']['recipe_id']['rate']:.0f}%", 'Stage 1 recipe identification'),
        ('index.html', f"{M[i, sp['names'].index('baseline: CKA')]:.3f}", 'Stage 1 Spearman primary vs CKA'),
        ('index.html', f"{M[i, sp['names'].index('baseline: Procrustes')]:.3f}", 'Stage 1 Spearman primary vs exact Procrustes'),
        ('experiments/stage1.html', f"{100 * s1['primary']['mds']['retained_2d']:.0f}%", 'Stage 1 MDS share of squared distance'),
        ('experiments/stage1.html', f"{min(tw['ratio_median'][1:10]):.2f}", 'Stage 1 twin ratio, trunk minimum'),
        ('index.html', f"{s2['variants']['baseline: Procrustes']['spearman_vs_primary']['all']:.3f}", 'Stage 2 Spearman primary vs Procrustes'),
        ('experiments/stage2.html', f"{ch['rule_check']['path_spearman']:.2f}", 'Stage 2 site-rule Spearman (23 x 23)'),
        ('experiments/stage2.html', f"{ch['probe_check']['path_spearman']:.2f}", 'Stage 2 probe Spearman (23 x 23)'),
        ('index.html', f'{init_min:.2f}', 'Stage 2 nearest distance of an untrained network'),
        ('experiments/stage1.html', spend, 'Modal spend from SPEC.md'),
        ('experiments/embedding.html', f"{em['layouts']['mds3']['spearman']:.2f}", 'Layer map: stress MDS 3-D Spearman (Stage 2 ImageNet)'),
        ('experiments/embedding.html', f"{100 * em['layouts']['umap3']['nn_overlap']:.0f}%", 'Layer map: UMAP 3-D neighbours kept'),
        ('experiments/embedding.html', f"{100 * em_arch:.0f}%", 'Layer map: same-architecture share among nearest other-network layers'),
    ]
    numbers = json.loads((ROOT / 'site' / 'numbers.json').read_text())
    fails = []
    for page, s, what in checks:
        ok = re.search(r'(?<![\d.])' + re.escape(s) + r'(?![\d])', text_of(page)) is not None
        print(f'  {"ok  " if ok else "MISS"} {what}: {s} on {page}')
        if not ok:
            fails.append(what)
    alltext = ''.join(text_of(p) for _, p in PAGES)
    unused = [k for k, v in numbers.items() if v not in alltext]
    if unused:
        print(f'  note: {len(unused)} recorded numbers not found verbatim in page text: {unused[:8]}')
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('/data/tmp/layerspace-site-shots'))
    ap.add_argument('--port', type=int, default=8123)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sizes = {p: (DOCS / p).stat().st_size / 1e6 for _, p in PAGES}
    print('page sizes (MB):', {k: round(v, 2) for k, v in sizes.items()})
    failures = [('size', p) for p, v in sizes.items() if v > 8]
    print('number checks:')
    failures += [('number', f) for f in number_checks()]
    if not a.no_browser:
        bf, shots = browser_checks(a.out, a.port)
        failures += bf
        print('screenshots:', *[str(s) for s in shots], sep='\n  ')
    if failures:
        print('FAILED:', *failures, sep='\n  ')
        sys.exit(1)
    print('all checks passed')


if __name__ == '__main__':
    main()
