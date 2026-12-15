"""Verify the built site: serve docs/ on loopback, open every page in headless Chrome (playwright-cli), draw every figure,
screenshot each page (desktop) and the overview (phone width), fail on console errors, blank plots, draw errors or
literal TeX; then re-derive a handful of the quoted numbers independently from results/*.json.

    uv run python site/verify_site.py [--out /data/tmp/layerspace-site-shots] [--port 8123]
"""
from __future__ import annotations

import tempfile
import argparse
import functools
import http.server
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS, RES = ROOT / 'docs', ROOT / 'results'
if os.environ.get('LAYERSPACE_DOCS'):   # check a scratch build (see build_site.py)
    DOCS = Path(os.environ['LAYERSPACE_DOCS'])
NUMBERS = DOCS.parent / 'numbers.json' if os.environ.get('LAYERSPACE_DOCS') else ROOT / 'site' / 'numbers.json'
PAGES = [('overview', 'index.html'), ('method', 'method.html'), ('experiments', 'experiments/index.html'),
         ('stage1', 'experiments/stage1.html'), ('stage2', 'experiments/stage2.html'), ('embedding', 'experiments/embedding.html'),
         ('lm', 'experiments/lm.html'),
         ('pointwise', 'experiments/pointwise.html')]
SESSION = f'ls-check-{os.getpid()}'   # per run: two agents verifying at once must not close each other's browser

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
    await el.__ready;
    const first = D.rosters.find(x => x.key === st.roster);
    const cells = [...fig.querySelectorAll('.embstrip button')].sort((a, b) => +a.dataset.i - b.dataset.i);
    const pin = first.nb[el.__sel][0];
    cells[pin].click();
    // Compare actual cell colours with the stored neighbours' angles, allowing half a byte and JSON rounding.
    const ramp = seq(), picked = embGeom(first, st.geom);
    const close = (cell, theta) => [-1, 0, 1].some(offset => {
      const b = Math.round(theta / EMB_RAD) + offset;
      return Math.abs(b * EMB_RAD - theta) <= EMB_RAD / 2 + 0.0006 &&
        embRgb(getComputedStyle(cell).backgroundColor).join() === embRgb(embSample(ramp, 1 - b / 255)).join();
    });
    const strip = {pin: el.__sel === pin && cells[pin].classList.contains('pinned') && close(cells[pin], 0),
      nearest: picked.nb[pin].every((j, rank) => close(cells[j], picked.nbt[pin][rank])),
      dots: first.nets.every((net, k) => {
        const row = cells.filter((_, i) => first.ni[i] === k), dots = row.filter(x => x.classList.contains('dot'));
        if (k === first.ni[pin]) return !dots.length;
        return dots.length === 1 && row.every(x => embByte(picked, pin, +dots[0].dataset.i) <= embByte(picked, pin, +x.dataset.i));
      })};
    const preview = first.nb[pin][1];
    cells[preview].dispatchEvent(new PointerEvent('pointerenter'));
    await new Promise(requestAnimationFrame);
    strip.preview = close(cells[preview], 0) && el.__sel === pin;
    cells[preview].parentElement.dispatchEvent(new PointerEvent('pointerleave'));
    await new Promise(requestAnimationFrame);
    strip.restore = close(cells[pin], 0) && close(cells[preview], picked.nbt[pin][1]);
    fig.querySelector('.embchecks').open = true;
    await new Promise(r => setTimeout(r, 100));
    for (const R of D.rosters) for (const layout of ['mds', 'umap', 'pca', 'dmap']) for (const dims of ['3', '2']) {
      Object.assign(st, {roster: R.key, layout, dims, colour: ['arch', 'signal', 'family', 'depth', 'trust'][(R.n + layout.length + +dims) % 5]});
      if (layout === 'pca') Object.assign(st, {pcx: '2', pcy: '4', pcz: '7'});
      syncControls(fig); draw(fig); await el.__ready;
      if (/draw error/.test(el.textContent)) bad.push(R.key + ' ' + layout + dims);
    }
    Object.assign(st, {roster: 's2-inval', layout: 'mds', dims: '3', colour: 'trust'}); syncControls(fig); draw(fig);
    el.emit('plotly_click', {points: [{data: {customdata: [7]}, pointNumber: 0}]});
    await new Promise(r => setTimeout(r, 1500));
    const rows = fig.querySelectorAll('.embsel tbody tr').length;
    const per = (() => { const R = D.rosters[1]; const X = R.pca.coords.map(p => [p[0], p[1]]); let s = 0;
      X.forEach((_, i) => { const t = new Set(R.nb[i]); s += embKnn(X, i, 10).near.filter(j => t.has(j)).length / 10; }); return s / X.length; })();
    // the hovered count, the trust colour, the side panel and the red links agree for the selected layer, also mid-animation
    const sel = el.__sel, red = getComputedStyle(document.documentElement).getPropertyValue('--s8').trim();
    const agree = () => {
      const m = (fig.querySelector('.embsel .selsum') || {textContent: ''}).textContent.match(/keeps (\d+) of 10/);
      const hov = el.data.flatMap(t => (t.customdata || []).map((ci, k) => [ci, t.text && t.text[k], t])).find(([ci, tx]) => ci === sel && tx);
      const hm = hov && String(hov[1]).match(/keeps <b>(\d+) of 10/);
      const tc = hov && hov[2].marker && Array.isArray(hov[2].marker.color) ? hov[2].marker.color[hov[2].customdata.indexOf(sel)] : null;
      const links = el.data.filter(t => t.mode === 'lines' && t.line && t.line.color === red).reduce((a, t) => a + t.x.filter(v => v != null).length / 2, 0);
      const missRows = fig.querySelectorAll('.embsel tbody td.miss').length;
      return {panel: m && +m[1], hover: hm && +hm[1], trust: typeof tc === 'number' ? Math.round(10 * tc) : null, links, missRows};
    };
    const a0 = agree();
    st.layout = 'umap'; syncControls(fig); draw(fig);   // trust colouring switches without animating
    await new Promise(r => setTimeout(r, 250)); const aMid = agree();
    await new Promise(r => setTimeout(r, 1200)); const aEnd = agree();
    const ok = a => a.panel != null && a.panel === a.hover && a.panel === a.trust && a.links === a.missRows && a.links === 10 - a.panel;
    // with a categorical colouring the switch animates; while it does, no hover, link or ring is drawn for the in-between picture
    st.colour = 'arch'; st.layout = 'mds'; syncControls(fig); draw(fig); await new Promise(r => setTimeout(r, 1200));
    st.layout = 'dmap'; syncControls(fig); draw(fig); await new Promise(r => setTimeout(r, 250));
    const moving = {links: agree().links, hover: el.data.some(t => t.mode === 'markers' && t.hoverinfo !== 'skip' && (t.customdata || []).length),
      panel: fig.querySelectorAll('.embsel tbody tr').length};
    await new Promise(r => setTimeout(r, 1200)); const settledArch = agree();
    const morphOk = moving.links === 0 && !moving.hover && moving.panel === 0 && settledArch.panel === settledArch.hover && settledArch.links === settledArch.missRows;
    st.colour = 'trust'; st.layout = 'umap'; syncControls(fig); draw(fig); await new Promise(r => setTimeout(r, 300));
    // view-only options (hide untrained, walk through depth) change neither the scores nor the per-layer counts
    const R = D.rosters.find(x => x.key === 's2-inval'), V = el.__view, big = () => Array.from(fig.querySelectorAll('.embfid .big b')).map(b => b.textContent).join(' ');
    el.__sel = null; draw(fig); await new Promise(r => setTimeout(r, 900));
    const f0 = big(), per0 = embFidelity(R, st, 3, [0, 1, 2], R.layouts.umap3.xyz).per.slice();
    const drawnIdx = () => el.data.flatMap(t => (t.mode === 'markers' && t.customdata) ? t.customdata : []);
    const un = new Set(R.ni.map((ni, i) => [ni, i]).filter(([ni]) => R.nets[ni].signal === 'none').map(([, i]) => i));
    V.hideUn = true; draw(fig);
    const hide = {fid: big() === f0, none: drawnIdx().every(i => !un.has(i)), note: /untrained networks are hidden/.test(fig.querySelector('.viewnote').textContent),
      count: fig.querySelector('.viewnote').textContent.includes(`of ${R.nets.filter(x => x.signal === 'none').length} untrained`)};
    V.hideUn = false; V.depth = 0.3; draw(fig);
    const depth = {fid: big() === f0, shallow: drawnIdx().every(i => R.depth[i] <= 0.3 + 1e-9), note: !!fig.querySelector('.viewnote')};
    V.depth = 1; draw(fig);
    const per1 = embFidelity(R, st, 3, [0, 1, 2], R.layouts.umap3.xyz).per;
    const view = {hide, depth, per: per0.every((v, i) => v === per1[i]), restored: big() === f0 && !fig.querySelector('.viewnote')};
    const viewOk = Object.values(hide).every(Boolean) && Object.values(depth).every(Boolean) && view.per && view.restored;
    // geometries: every roster x geometry draws, alone and side by side; the browser's shared-neighbour counts equal the stored ones
    const gm = {bad: [], drawn: 0, sharedErr: 0};
    for (const R of D.rosters) for (const g of R.geoms) for (const panels of ['one', 'two']) {
      Object.assign(st, {roster: R.key, geom: g.key, cmp: 'cka', panels, layout: panels === 'two' ? 'umap' : 'pca', dims: panels === 'two' ? '2' : '3', colour: 'shared'});
      syncControls(fig); draw(fig); await el.__ready; await new Promise(r => setTimeout(r, 30));
      const maps = [...fig.querySelectorAll('.embpane:not([hidden]) .embplot')];
      if (/draw error|Could not load angles/.test(fig.textContent) || maps.length !== (panels === 'two' ? 2 : 1) ||
          maps.some(p => !p.querySelector('.main-svg') || Math.abs(p._fullLayout.width - p.clientWidth) > 1)) {
        gm.bad.push(R.key + ' ' + g.key + ' ' + panels);
      } else gm.drawn++;
    }
    for (const R of D.rosters) for (const k of Object.keys(R.cmp.per)) {
      const sh = embShared(embGeom(R, R.cmp.primary), embGeom(R, k)); gm.sharedErr = Math.max(gm.sharedErr, ...sh.map((v, i) => Math.abs(v - R.cmp.per[k][i]))); }
    // side by side, a selected layer: in each map the red links are its 10 nearest that the other geometry does not share, and hover rings it in the other map
    Object.assign(st, {roster: 's2-c10up', geom: 'ea100', cmp: 'cka_raw', panels: 'two', layout: 'mds', dims: '2', colour: 'arch'}); syncControls(fig); draw(fig);
    await new Promise(r => setTimeout(r, 1300));
    const Rc = D.rosters.find(x => x.key === 's2-c10up'), si = Rc.cmp.per.cka_raw.findIndex(v => v <= 0.6);   // a layer the two geometries disagree on
    const el2 = fig.querySelector('.embplot2'); el.emit('plotly_click', {points: [{data: {customdata: [si]}, pointNumber: 0}]}); await new Promise(r => setTimeout(r, 400));
    const reds = P => P.data.filter(t => t.mode === 'lines' && t.line && t.line.color === red).reduce((a, t) => a + t.x.filter(v => v != null).length / 2, 0);
    const A = embGeom(Rc, 'ea100').nb[si], B = embGeom(Rc, 'cka_raw').nb[si], nBoth = A.filter(j => B.includes(j)).length;
    const pm = fig.querySelector('.embsel').textContent.match(/(\d+) of 10 are also among/);
    el.emit('plotly_hover', {points: [{data: {customdata: [5]}, pointNumber: 0}]}); await new Promise(r => setTimeout(r, 200));
    const ring = (el2.data.find(t => t.name === 'peer-ring') || {x: []}).x.length;
    const two = {layer: si, left: reds(el), right: reds(el2), want: 10 - nBoth, panel: pm && +pm[1], nBoth, ring, inBoth: fig.querySelectorAll('.embsel td.nob').length,
      scatter: !!fig.querySelector('.embcmp .cellplot .main-svg')};
    const twoOk = two.left === two.want && two.right === two.want && two.panel === nBoth && two.inBoth === two.want && two.ring === 1 && two.scatter && si >= 0 && nBoth < 10;
    Object.assign(st, {panels: 'one', geom: 'ea100'}); el.__sel = null; syncControls(fig); draw(fig);
    const geomOk = !gm.bad.length && gm.sharedErr < 1e-9;
    return {strip, bad, rows, per, stored: D.rosters[1].pca.subsets['0,1'][1], agree: [a0, aMid, aEnd, moving, settledArch], agreeOk: ok(a0) && ok(aMid) && ok(aEnd) && morphOk, view, viewOk,
      gm, geomOk, two, twoOk};
  });
  return JSON.stringify(out);
}'''


def cli(*args, check=True):
    # a full-page screenshot of a long page of WebGL plots can exceed playwright's 5 s limit on a busy machine: try it three times
    for _ in range(3 if args[0] == 'screenshot' else 1):
        p = subprocess.run(['playwright-cli', f'-s={SESSION}', *args], cwd='/tmp', capture_output=True, text=True, timeout=180)
        if not p.returncode:
            break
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
                    print(f'embedding      strip shading and stored neighbours {ex["strip"]}')
                    print(f'embedding      exercised 32 views: draw errors {ex["bad"]}  neighbour rows {ex["rows"]}  '
                          f'PCA 1-2 neighbours kept, in browser {ex["per"]:.3f} vs stored {ex["stored"]:.3f}  console errors {m.group(1) if m else "?"}')
                    print(f'embedding      selected layer: hover, trust colour, panel and red links agree; none drawn mid-animation '
                          f'{ex["agreeOk"]} {ex["agree"]}')
                    print(f'embedding      view-only options leave scores and per-layer counts unchanged {ex["viewOk"]} {ex["view"]}')
                    print(f'embedding      geometries: {ex["gm"]["drawn"]} roster x geometry x panel views drawn, failures {ex["gm"]["bad"]}, '
                          f'shared-neighbour counts vs stored max error {ex["gm"]["sharedErr"]:.2g}  {ex["geomOk"]}')
                    print(f'embedding      side by side, selected layer: red links, panel count, "in both" column and hover ring agree {ex["twoOk"]} {ex["two"]}')
                    if (not all(ex['strip'].values()) or ex['bad'] or ex['rows'] != 10 or abs(ex['per'] - ex['stored']) > 0.01 or (m and int(m.group(1)))
                            or not ex['agreeOk'] or not ex['viewOk'] or not ex['geomOk'] or not ex['twoOk']):
                        failures.append(('embedding interactions', ex, []))
        for name, path in (('overview-dark', 'index.html'), ('stage1-dark', 'experiments/stage1.html'), ('embedding-dark', 'experiments/embedding.html')):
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
    cka = [(R['compare']['geoms'][k]['spearman'][0], R['compare']['geoms'][k]['nn_overlap']) for R in E['rosters'] for k in ('cka', 'cka_raw')]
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
        ('experiments/embedding.html', f"{min(x[0] for x in cka):.2f}", 'Layer map: lowest Spearman of CKA against the walk'),
        ('experiments/embedding.html', f"{100 * (1 - max(x[1] for x in cka)):.0f}%", 'Layer map: fewest of 10 nearest layers CKA replaces'),
        ('experiments/embedding.html', f"{100 * (1 - min(x[1] for x in cka)):.0f}%", 'Layer map: most of 10 nearest layers CKA replaces'),
    ]
    numbers = json.loads(NUMBERS.read_text())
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
    ap.add_argument('--out', type=Path, default=Path('/data/tmp' if Path('/data/tmp').is_dir() else tempfile.gettempdir()) / 'layerspace-site-shots')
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
