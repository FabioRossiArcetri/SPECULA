"""Restore the history figure from the stores the deck version was built from, and put the
new timeline numbers on its slide.

The regeneration of the history figure with the new high-order controller diverged, so the
figure keeps the `_pyr` stores (the ones behind the version in the deck) and its bullets stay
valid. Only the timeline slide gains the new numbers.
"""
import glob
import os

import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
FIG = os.path.join('..', 'PLREC', 'Presentation', 'Slides', 'figures', 'slides')
TEX = os.path.join('..', 'PLREC', 'Presentation', 'Slides', 'section_andes_specula.tex')
STEP = 2.0
GATE = 50


def rd(store, name):
    d = sorted(glob.glob(store + '/*'))[-1]
    h = fits.open(os.path.join(d, name))
    return np.asarray(h[0].data, float)


fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.4), dpi=200, sharey=True)
for ax, (n, seed) in zip(axes, ((1, 1), (2, 2), (5, 3))):
    store = f'output/history_{n}_seed{seed}_pyr'
    mod = rd(store, 'resMod.fits')
    meas = rd(store, 'measPist.fits')
    t = np.arange(mod.shape[0]) * STEP
    ax.axvspan(0, GATE * STEP, color='0.5', alpha=0.12)
    ax.axvline(GATE * STEP, ls='--', c='0.3', lw=1)
    for j in range(5):
        ax.plot(t, mod[:, j], lw=1.6, c=f'C{j}')
        ax.plot(t, meas[:, j], 'o', ms=2.4, mfc='none', c=f'C{j}')
    peak = np.abs(mod[GATE:, :5]).max() / 1200.0
    ax.set_title(f'{n} piston(s) driven, up to {peak:.1f} $\\lambda$', fontsize=9)
    ax.set_xlabel('time [ms]')
axes[0].set_ylabel('petal piston [nm]')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'andes_pl_history.png'))
print('history figure re-plotted from the _pyr stores')

s = open(TEX, encoding='utf-8').read()
OLD = (r"""    \item With the atmosphere: Strehl 0.60 $\to$ 0.34 $\to$ \textbf{0.60} in \textbf{7} steps, petal 0 at
          \textbf{$-$8\nm}.
    \item Post-AO: captured in 14 steps, Strehl back to 0.99. On this clean wavefront the model, fitted at
          120\nm, slips one fringe twice (164, 276\hspace{0.15em}ms); the loop removes each in $\sim$10 steps.
    \item Gain \textbf{0.5}, no extra integrator delay.""")
NEW = (r"""    \item With the atmosphere: Strehl 0.61 $\to$ 0.27 $\to$ \textbf{0.61} in \textbf{8} steps, petal 0 at
          \textbf{$-$2\nm}.
    \item Post-AO: captured in \textbf{15} steps, Strehl back to 0.99; the lantern's measurement stays
          within \textbf{4\nm} of the truth.
    \item Gain \textbf{0.2}, no extra integrator delay; the high orders are closed by the ANDES
          controller (six-group leaky filter).""")
if NEW in s:
    print('timeline bullets already updated')
elif OLD in s:
    open(TEX, 'w', encoding='utf-8', newline='\n').write(s.replace(OLD, NEW, 1))
    print('timeline bullets updated')
else:
    print('timeline bullet block NOT found - left unchanged')
