#!/usr/bin/env python
"""Regenerate the two closed-loop figures of the deck with the low-residual configuration.

Configuration: config/ANDES/andes_pl_piston_pyr_iir.yml (ANDES SCAO controller, 161 nm AO
residual against 213 nm with the single integrator the earlier figures were made with).

Runs, on the GPU when SPECULA_CPU=0:
  * timeline: 300 ms, a -1600 nm step on petal 0 at 160 ms, one run with the atmosphere
    (0.8") and one without (0.0", post-AO);
  * history: 222 ms, a new random ejection in +-8 lambda every 30 ms after 104 ms, with
    one, two and five petals driven.
Then plots both figures into the deck's figures/slides and prints the numbers the slide
bullets quote (Strehl levels, recovery time, piston error).

    SPECULA_CPU=0 python tools/andes/make_closedloop_figures.py [--plot-only]
"""
import argparse
import copy
import glob
import os
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import specula
specula.init(0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piston_gate

CPU = os.environ.get('SPECULA_CPU', '1') == '1'
CFG = 'config/ANDES/andes_pl_piston_pyr_iir.yml'
FIGDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                      'PLREC', 'Presentation', 'Slides', 'figures', 'slides'))
STEPS_TL = 150                      # 300 ms at 2 ms
TL_EJECT_MS = 160.0
TL_AMP = -1600.0                    # nm on petal 0 (1.33 lambda at 1200 nm)
PH_STEPS = 111                      # 222 ms
PH_FIRST = 52                       # 104 ms: after the piston loop opens
PH_SPACING = 15                     # 30 ms
GATE = 50                           # 100 ms
from iteras.data_objects.time_history import TimeHistory


def run(cfg, store, steps, extra):
    p = copy.deepcopy(cfg)
    p['main']['total_time'] = steps * cfg['main']['time_step']
    p['data_store']['store_dir'] = store
    p.update(extra)
    p = piston_gate.maybe_apply(p, steps)
    yaml.safe_dump(p, open('ptmp_figs.yml', 'w'))
    specula.main_simul(['ptmp_figs.yml'], cpu=CPU, no_speed_report=True, log_level='ERROR')
    os.remove('ptmp_figs.yml')
    d = sorted(glob.glob(store + '/*'))[-1]
    from astropy.io import fits

    def rd(name):
        h = fits.open(os.path.join(d, name))
        return np.asarray(h[0].data, float), np.asarray(h[1].data, float)

    return rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CFG))
    step_ms = cfg['main']['time_step'] * 1e3

    if not args.plot_only:
        # ---- timeline: a step on petal 0 at 160 ms, with and without the atmosphere
        hist = np.zeros((STEPS_TL, 10), float)
        hist[int(TL_EJECT_MS / step_ms):, 0] = TL_AMP
        TimeHistory(hist, target_device_idx=-1).save('calib/time_hist/tl_figs.fits')
        dist = {'disturbance_hist': {'class': 'TimeHistory', 'tag': 'tl_figs'},
                'disturbance_petals': {'class': 'TimeHistoryGenerator',
                                       'time_hist_ref': 'disturbance_hist'}}
        print('timeline: atmosphere 0.8"')
        rd_a = run(cfg, './output/fig_tl_atmo', STEPS_TL,
                   dict(dist, seeing={'class': 'WaveGenerator', 'constant': 0.8}))
        print('timeline: post-AO 0.0"')
        rd_p = run(cfg, './output/fig_tl_postao', STEPS_TL,
                   dict(dist, seeing={'class': 'WaveGenerator', 'constant': 0.0}))

        # ---- history: one, two and five petals driven
        sched = {}
        rng = np.random.default_rng(3)
        for n in (1, 2, 5):
            h = np.zeros((PH_STEPS, 10), float)
            cur = np.zeros(5)
            for s in range(PH_STEPS):
                if s >= PH_FIRST and (s - PH_FIRST) % PH_SPACING == 0:
                    cur = np.zeros(5)
                    cur[:n] = np.random.default_rng(s + n).uniform(-9600, 9600, n)
                h[s, :5] = cur
            tag = f'tl_hist{n}'
            TimeHistory(h, target_device_idx=-1).save(f'calib/time_hist/{tag}.fits')
            d = {'disturbance_hist': {'class': 'TimeHistory', 'tag': tag},
                 'disturbance_petals': {'class': 'TimeHistoryGenerator',
                                        'time_hist_ref': 'disturbance_hist'}}
            print(f'history: {n} piston(s)')
            sched[n] = run(cfg, f'./output/fig_hist{n}', PH_STEPS,
                           dict(d, seeing={'class': 'WaveGenerator', 'constant': 0.8}))

    else:
        rd_a = None

    # ---------------------------------------------------------------- plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def backup(name):
        dst = os.path.join(FIGDIR, name)
        if os.path.exists(dst):
            shutil.copy2(dst, dst + '.bak')

    def rd_dir(store, name):
        from astropy.io import fits
        d = sorted(glob.glob(store + '/*'))[-1]
        h = fits.open(os.path.join(d, name))
        return np.asarray(h[0].data, float), np.asarray(h[1].data, float)

    sr_a, t_a = rd_dir('./output/fig_tl_atmo', 'srRes.fits')
    sr_p, t_p = rd_dir('./output/fig_tl_postao', 'srRes.fits')
    mod_p, _ = rd_dir('./output/fig_tl_postao', 'resMod.fits')
    meas_p, _ = rd_dir('./output/fig_tl_postao', 'measPist.fits')
    step_ms = 2.0
    t_ms = np.arange(len(sr_a)) * step_ms

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 3.2), dpi=200)
    a1.axvspan(0, GATE * step_ms, color='0.5', alpha=0.12)
    a1.axvline(GATE * step_ms, ls='--', c='0.3', lw=1)
    a1.plot(t_ms, sr_a, lw=2, label='0.8", standard atmosphere')
    a1.plot(t_ms, sr_p, lw=2, c='C3', label='0.0", no residual (post-AO)')
    a1.text(0.5 * GATE * step_ms, 0.97, 'high orders\nconverging', ha='center', va='top',
            fontsize=9, color='0.25')
    a1.set_xlabel('time [ms]'); a1.set_ylabel('Strehl @ 1200 nm')
    a1.set_title('Strehl, piston loop closed')
    a1.legend(loc='lower right', fontsize=8, frameon=False)
    a1.set_xlim(0, t_ms.max())

    a2.axvspan(0, GATE * step_ms, color='0.5', alpha=0.12)
    a2.axvline(GATE * step_ms, ls='--', c='0.3', lw=1)
    a2.axhline(TL_AMP, ls=':', c='0.3', lw=1.6,
               label=f'injected ({abs(TL_AMP):.0f} nm at {TL_EJECT_MS:.0f} ms)')
    a2.plot(t_ms, mod_p[:, 0], lw=2, c='C3', label='true residual')
    a2.plot(t_ms, meas_p[:, 0], 'o', ms=3, c='C0', label='measured by the lantern')
    a2.set_xlabel('time [ms]'); a2.set_ylabel('petal 0 piston [nm]')
    a2.set_title('post-AO: the ejection arrives with the AO converged')
    a2.legend(loc='center right', fontsize=8, frameon=False)
    a2.set_ylim(1.15 * TL_AMP, 250)
    a2.set_xlim(0, t_ms.max())
    backup('andes_pl_timeline.png')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'andes_pl_timeline.png'))
    print('wrote andes_pl_timeline.png')

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.4), dpi=200, sharey=True)
    for ax, n in zip(axes, (1, 2, 5)):
        mod, _ = rd_dir(f'./output/fig_hist{n}', 'resMod.fits')
        meas, _ = rd_dir(f'./output/fig_hist{n}', 'measPist.fits')
        t = np.arange(mod.shape[0]) * step_ms
        ax.axvspan(0, GATE * step_ms, color='0.5', alpha=0.12)
        ax.axvline(GATE * step_ms, ls='--', c='0.3', lw=1)
        for e in range(PH_FIRST, PH_STEPS, PH_SPACING):
            ax.axvline(e * step_ms, ls=':', c='0.6', lw=0.8)
        for j in range(5):
            ax.plot(t, mod[:, j], lw=1.6, c=f'C{j}')
            ax.plot(t, meas[:, j], 'o', ms=2.4, c=f'C{j}', mfc='none')
        peak = np.abs(mod[GATE:]).max() / 1200.0
        ax.set_title(f'{n} piston(s) driven, up to {peak:.1f} $\\lambda$', fontsize=9)
        ax.set_xlabel('time [ms]')
    axes[0].set_ylabel('petal piston [nm]')
    backup('andes_pl_history.png')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'andes_pl_history.png'))
    print('wrote andes_pl_history.png')
    print('FIGDIR', FIGDIR)


if __name__ == '__main__':
    main()
