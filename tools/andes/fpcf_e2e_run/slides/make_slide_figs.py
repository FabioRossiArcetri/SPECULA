"""Slide versions (larger fonts, fewer words) of four figures of the co-author deck. No recomputation: the didactic
figures re-use the set-up part of optdiv/didactic/didfigs.py (closed-form fields, a few ms), the paper figures the
stored Step 2 results.  Output: sl_*.pdf/png in this folder (the report figures are not touched).
usage:  python make_slide_figs.py didactic    (env plrec: twin, two petals, what the diversity does)
        python make_slide_figs.py paper       (env torchcuda, DEV=cpu: validation, plates)
        python make_slide_figs.py halves      (env plrec: two-halves pupil, from the stored Monte Carlo)
        python make_slide_figs.py hex         (env plrec: hexagonal-segment pupils, from the stored results)"""
import math
import os
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FPCF = os.path.normpath(os.path.join(HERE, '..', '..'))
OPT = os.path.join(FPCF, 'optdiv')
RC = {'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'legend.fontsize': 6.5, 'xtick.labelsize': 6.5,
      'ytick.labelsize': 6.5, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02}


def save(fig, name, png_only=False):
    fig.savefig(os.path.join(HERE, name + '.png'), dpi=300)
    if not png_only:
        fig.savefig(os.path.join(HERE, name + '.pdf'))
    plt.close(fig)
    print('wrote', name)


def didactic():
    src_file = os.path.join(OPT, 'didactic', 'didfigs.py')
    src = open(src_file, encoding='utf8').read()
    head = src.split('# ---------------------------------------------------------------- Fig 1: pupil')[0]
    # slides: the ANDES petal-camera sampling, as in the end-to-end runs: 4 mas pixels (0.66 lambda/D at 1150 nm, 39 m),
    # 40 x 40 window, each pixel integrated over 3 x 3 fine samples, optical axis on the corner of the 4 central pixels
    head = head.replace('def fields(CHI, psi, nwin=27, q=2):', 'def fields_nyq(CHI, psi, nwin=27, q=2):')
    A0 = "a0, af, ao = fields(CHI, 0 * Z4), fields(CHI, psi_f), fields(CHI, psi_o)"
    assert head.count(A0) == 1
    head = head.replace(A0, r"""

PIX_MAS, NWIN_SL, BIN_SL, D_SL = 4.0, 40, 3, 39.0


def fields(CHI, psi, nwin=NWIN_SL, q=None):
    N, npix = CHI.shape[0], CHI.shape[1]
    lod_mas = 1150e-9 / D_SL / (np.pi / 180 / 3600 / 1000)
    n = int(round(lod_mas / PIX_MAS * BIN_SL * npix))
    t = np.exp(-1j * np.pi * np.arange(npix) / n)
    f = np.zeros((N, n, n), complex)
    f[:, :npix, :npix] = CHI * np.exp(1j * psi) * np.outer(t, t)
    F = np.fft.fftshift(np.fft.fft2(f), axes=(-2, -1))
    ns = nwin * BIN_SL
    c = n // 2
    F = F[:, c - ns // 2:c - ns // 2 + ns, c - ns // 2:c - ns // 2 + ns]
    return F / math.sqrt(n * n * CHI.sum())        # fine samples: bin products (intensities, W) with binp()


def binp(x):
    return x.reshape(*x.shape[:-2], NWIN_SL, BIN_SL, NWIN_SL, BIN_SL).sum((-3, -1))


_image_fine, _model_fine = image, model


def image(a, p):
    return binp(_image_fine(a, p))


def model(a):
    b_, W_ = _model_fine(a)
    return binp(b_), binp(W_)


""" + A0)
    g = {'__file__': src_file, '__name__': 'slidefigs'}
    exec(head, g)
    plt.rcParams.update(RC)
    N, image, a0, af, ao, model, p_ex, opp = (g[k] for k in ('N', 'image', 'a0', 'af', 'ao', 'model', 'p_ex', 'opp'))
    K = N * (N - 1) // 2

    # ---- twin: rows no diversity / defocus; columns image of p, image of the twin, difference
    p_tw = -np.array([p_ex[opp(j)] for j in range(N)])
    crt = slice(None)                                                          # full 40 x 40 window
    fig, ax = plt.subplots(2, 3, figsize=(3.0, 1.95), layout='constrained')
    for r, (a, lab) in enumerate([(a0, 'no diversity'), (af, 'defocus')]):
        I1, I2 = image(a, p_ex), image(a, p_tw)
        v = I1.max()
        ax[r, 0].imshow(I1[crt, crt], cmap='magma', vmin=0, vmax=v, origin='lower')
        ax[r, 1].imshow(I2[crt, crt], cmap='magma', vmin=0, vmax=v, origin='lower')
        im = ax[r, 2].imshow((I1 - I2)[crt, crt] / v, cmap='RdBu_r', vmin=-0.5, vmax=0.5, origin='lower')
        d = np.abs(I1 - I2).max() / v
        ax[r, 2].text(0.5, 0.95, 'zero' if d < 1e-6 else f'up to {d:.0%}', ha='center', va='top',
                      transform=ax[r, 2].transAxes, fontsize=7)
        ax[r, 0].set_ylabel(lab, fontsize=7.5)
    ax[0, 0].set_title('image of $\\mathbf{p}$'); ax[0, 1].set_title("image of twin $\\mathbf{p}'$")
    ax[0, 2].set_title('difference')
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    cb = fig.colorbar(im, ax=ax[:, 2], shrink=0.8, label='/ peak of image')
    cb.ax.tick_params(labelsize=6)
    save(fig, 'sl_twin', png_only=True)

    # ---- what the diversity does
    fig, ax = plt.subplots(3, 5, figsize=(5.6, 3.05), layout='constrained',
                           gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.5]})
    for r, (a, nm) in enumerate([(a0, 'no diversity'), (af, 'defocus 0.6 rad'), (ao, 'smooth plate')]):
        bb, WW = model(a)
        for k, j in enumerate([0, 1, 3]):
            ax[r, k].imshow(N * g['binp'](np.abs(a[j]) ** 2) / bb.max(), cmap='magma', vmin=0, vmax=1.5, origin='lower')
            if r == 0:
                ax[r, k].set_title(f'light of petal {j}')
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
        ax[r, 0].set_ylabel(nm, fontsize=7.5)
        share = N * g['binp'](np.abs(a) ** 2) / np.maximum(bb, 1e-12)
        wgt = bb / bb.sum()
        spread = np.sqrt((wgt * ((share - 1) ** 2).mean(0)).sum())
        ax[r, 3].imshow(share.std(0), cmap='viridis', vmin=0, vmax=2, origin='lower')
        ax[r, 3].text(0.5, 0.04, f'rms {spread:.2f}', color='w', ha='center', va='bottom',
                      transform=ax[r, 3].transAxes, fontsize=7)
        if r == 0:
            ax[r, 3].set_title('unevenness of\npetal shares (ideal 0)')
        ax[r, 3].set_xticks([]); ax[r, 3].set_yticks([])
        Wm = WW.reshape(2 * K, -1).T
        M = Wm.T @ (Wm / bb.ravel()[:, None])
        s = np.sort(np.linalg.eigvalsh(M))[::-1]
        ax[r, 4].semilogy(np.arange(1, 2 * K + 1), np.maximum(s / s.max(), 1e-6), 'o-', ms=2, lw=0.8)
        ax[r, 4].set_ylim(1e-6, 2); ax[r, 4].set_yticks([1e-6, 1e-3, 1])
        if r == 0:
            ax[r, 4].set_title('eigenvalues of $M$')
        if r == 2:
            ax[r, 4].set_xlabel('index (30 pair features)')
        else:
            ax[r, 4].set_xticklabels([])
    save(fig, 'sl_what_diversity_does', png_only=True)

    # ---- two petals: Young's fringes. Top: the three fixed patterns; bottom: images for three piston differences
    a2 = af[:2]
    binp = g['binp']
    b2 = binp((np.abs(a2) ** 2).sum(0))
    Wc2, Ws2 = binp(2 * np.real(a2[0] * a2[1].conj())), binp(-2 * np.imag(a2[0] * a2[1].conj()))
    crt = slice(None)                                                          # full 40 x 40 window
    vi = (b2 + np.abs(Wc2) + np.abs(Ws2)).max()
    vw = max(np.abs(Wc2).max(), np.abs(Ws2).max())
    fig, ax = plt.subplots(2, 3, figsize=(3.0, 2.15), layout='constrained')
    ax[0, 0].imshow(b2[crt, crt], cmap='magma', vmin=0, vmax=vi, origin='lower')
    ax[0, 1].imshow(Wc2[crt, crt], cmap='RdBu_r', vmin=-vw, vmax=vw, origin='lower')
    ax[0, 2].imshow(Ws2[crt, crt], cmap='RdBu_r', vmin=-vw, vmax=vw, origin='lower')
    ax[0, 0].set_title('$b$'); ax[0, 1].set_title('$W^{\\cos}$'); ax[0, 2].set_title('$W^{\\sin}$')
    for k, (D, lab) in enumerate([(0, '$D=0$:  $b+W^{\\cos}$'), (np.pi / 2, '$D=\\pi/2$:  $b+W^{\\sin}$'),
                                  (np.pi, '$D=\\pi$:  $b-W^{\\cos}$')]):
        img = binp(np.abs(a2[0] * np.exp(1j * D) + a2[1]) ** 2)
        assert np.allclose(img, b2 + np.cos(D) * Wc2 + np.sin(D) * Ws2)
        ax[1, k].imshow(img[crt, crt], cmap='magma', vmin=0, vmax=vi, origin='lower')
        ax[1, k].set_title(lab, fontsize=6.5)
    ax[0, 0].set_ylabel('fixed patterns', fontsize=7.5); ax[1, 0].set_ylabel('images', fontsize=7.5)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    save(fig, 'sl_two_petals', png_only=True)

    # ---- six petals: every contribution to one image (defocus, example pistons p_ex), ANDES camera sampling
    binp = g['binp']
    PR = g['pairs'](N)
    a = af
    p = p_ex
    light = [binp(np.abs(a[j]) ** 2) for j in range(N)]
    bb = sum(light)
    terms = {}
    for j, l in PR:
        D = p[j] - p[l]
        wc, ws = binp(2 * np.real(a[j] * a[l].conj())), binp(-2 * np.imag(a[j] * a[l].conj()))
        terms[(j, l)] = wc * np.cos(D) + ws * np.sin(D)
    img = image(a, p)
    assert np.allclose(img, bb + sum(terms.values()))
    sq = lambda x: np.sign(x) * np.sqrt(np.abs(x))                              # noqa: E731
    vi = np.sqrt(img.max())
    vt = max(np.abs(sq(t)).max() for t in terms.values())
    # the image as a 6 x 6 table: diagonal |a_j|^2 (sum b), upper triangle the pair terms (sum W z); the free
    # lower triangle holds the pupil with the example pistons; right column: b + W z = I
    CHI = g['CHI']
    fig = plt.figure(figsize=(4.3, 3.55))
    L, R, B, T = 0.045, 0.995, 0.005, 0.945
    gs = fig.add_gridspec(N, N + 2, left=L, right=R, bottom=B, top=T, wspace=0.07, hspace=0.07,
                          width_ratios=[1] * N + [0.35, 1])
    cell = lambda r, c: fig.add_subplot(gs[r, c])                                # noqa: E731
    lab = lambda x, t, col='k': x.text(0.04, 0.96, t, color=col, fontsize=5, ha='left', va='top',  # noqa: E731
                                       transform=x.transAxes,
                                       bbox=None if col == 'w' else dict(fc='w', ec='none', alpha=0.75, pad=0.5))
    for j in range(N):
        x = cell(j, j)
        x.imshow(np.sqrt(light[j]), cmap='magma', vmin=0, vmax=vi, origin='lower')
        lab(x, f'$|a_{j + 1}|^2$', 'w')
        x.set_xticks([]); x.set_yticks([])
    for (j, l) in PR:
        x = cell(j, l)
        x.imshow(sq(terms[(j, l)]), cmap='RdBu_r', vmin=-vt, vmax=vt, origin='lower')
        lab(x, f'{j + 1}{l + 1}')
        x.set_xticks([]); x.set_yticks([])
    for c in range(N):
        bb_ = gs[0, c].get_position(fig)
        fig.text((bb_.x0 + bb_.x1) / 2, T + 0.008, f'petal {c + 1}', ha='center', va='bottom', fontsize=5.5)
    for r in range(N):
        bb_ = gs[r, 0].get_position(fig)
        fig.text(L - 0.008, (bb_.y0 + bb_.y1) / 2, f'petal {r + 1}', ha='right', va='center', fontsize=5.5,
                 rotation=90)
    # legend of the table (lower triangle, row 2, columns 1-2)
    x = fig.add_subplot(gs[2, 0:2]); x.axis('off')
    x.text(0.0, 0.5, 'diagonal: one petal alone, $|a_j|^2$\nabove: pair term of petals $j,l$\n'
                     '$W^{\\cos}_{jl}\\cos D_{jl}+W^{\\sin}_{jl}\\sin D_{jl}$\nbelow: example pistons (rad)',
           fontsize=4.8, va='center', ha='left', transform=x.transAxes, linespacing=1.5)
    # pupil with the example pistons (lower triangle, 3 x 3 cells)
    x = fig.add_subplot(gs[3:6, 0:3])
    pm = np.full(CHI.shape[1:], np.nan)
    for j in range(N):
        pm[CHI[j] > 0] = p[j]
    x.imshow(pm, cmap='coolwarm', vmin=-np.pi, vmax=np.pi, origin='lower')
    for j in range(N):
        yy, xx = np.nonzero(CHI[j] > 0)
        x.text(xx.mean(), yy.mean(), f'{j + 1}\n{p[j]:+.1f}', ha='center', va='center', fontsize=5.5)
    x.axis('off')
    # the sum, right column: b + W z = I
    C = N + 1
    for r, (xx_, t, kind) in zip((0, 2, 4), ((bb, '$b$: sum of\nthe diagonal', 'mag'),
                                           (img - bb, '$W\\mathbf{z}$: sum of\nthe pair terms', 'div'),
                                           (img, 'image $I$', 'mag'))):
        x = cell(r, C)
        if kind == 'div':
            x.imshow(sq(xx_), cmap='RdBu_r', vmin=-vt, vmax=vt, origin='lower')
        else:
            x.imshow(np.sqrt(np.clip(xx_, 0, None)), cmap='magma', vmin=0, vmax=vi, origin='lower')
        lab(x, t, 'w' if kind == 'mag' else 'k')
        x.set_xticks([]); x.set_yticks([])
    for r, op in ((1, '+'), (3, '=')):
        x = cell(r, C)
        x.axis('off')
        x.text(0.5, 0.5, op, ha='center', va='center', fontsize=11, transform=x.transAxes)
    save(fig, 'sl_six_petals', png_only=True)


def pupimg():
    """Slide 2: ELT pupil with flat pistons (top) and one petal ejected by 0.5 um (bottom); images with the
    ANDES petal-camera sampling of the end-to-end runs (4 mas pixels, 40 x 40 window, pixels integrated over
    3 x 3 fine samples), 1150 nm, mean images without AO residual, for no diversity, defocus, the plate and the plate scaled by 0.4 in OPD; one
    log scale for all, normalised to the peak of the flat-piston image without diversity."""
    sys.path.insert(0, os.path.join(OPT, 'step2'))
    os.chdir(OPT)
    from common import build, main_plates                     # noqa: E402
    import mc2                                                 # noqa: E402
    plt.rcParams.update(RC)
    CHI, X, Y, ch = build('andes_m16')
    c = ch[0]
    Pa = CHI.sum(0) > 0
    pl = main_plates('andes_m16')
    JE, EJ = 1, 500.0                                          # ejected petal, ejection (nm)
    fig, ax = plt.subplots(2, 5, figsize=(6.4, 2.75), layout='constrained')
    yy, xx = np.nonzero(CHI[JE] > 0)
    for r, (ej, t) in enumerate([(False, '(a) flat pistons'), (True, 'one petal ejected')]):
        pm = np.where(Pa, np.where((CHI[JE] > 0) & ej, 1.0, 0.25), np.nan)
        ax[r, 0].imshow(pm, cmap='Reds', vmin=0, vmax=1.1, origin='lower')
        if ej:
            ax[r, 0].text(xx.mean(), yy.mean(), f'+{EJ / 1000:.1f} $\\mu$m', ha='center', va='center', fontsize=7,
                          color='w')
        ax[r, 0].set_title(t)
    p = np.zeros(CHI.shape[0]); p[JE] = 2 * np.pi * EJ / c.lam
    zero = [np.zeros((c.npix, c.npix))]
    Iref = mc2.images(c, np.zeros(Pa.shape), 0 * p, zero).max()     # common scale: peak without diversity
    LMIN, lo = -4.5, 0.0
    for k, (o, t) in enumerate([(np.zeros(Pa.shape), '(b) no diversity'),
                                (pl['LIFT focus 330 nm'], '(c) defocus (330 nm)'),
                                (pl['smooth free-form'], '(d) optimised plate'),
                                (0.4 * pl['smooth free-form'], '(e) plate $\\times$ 0.4')]):
        I0 = mc2.images(c, o, 0 * p, zero).reshape(c.nwin, c.nwin)
        I = mc2.images(c, o, p, zero).reshape(c.nwin, c.nwin)
        for r, J in enumerate([I0, I]):
            im = ax[r, 1 + k].imshow(np.log10(np.clip(J / Iref, 10 ** LMIN, None)), cmap='magma', vmin=LMIN, vmax=0,
                                     origin='lower')
            lo = min(lo, float(np.log10(J.min() / Iref)))
        ax[0, 1 + k].set_title(t)
        print(t, 'plate rms', round(float(np.sqrt((np.asarray(o)[Pa] ** 2).mean() - np.asarray(o)[Pa].mean() ** 2)), 1),
              'peak / flat-pupil peak', round(float(I0.max() / Iref), 3), 'L1 change (ejection)', round(float(np.abs(I - I0).sum() / I0.sum()), 3))
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    cb = fig.colorbar(im, ax=ax[:, 1:], shrink=0.85, pad=0.01, aspect=25)
    cb.set_ticks(np.arange(LMIN + 0.5, 0.01, 1)); cb.set_ticklabels([f'$10^{{{t:.0f}}}$' for t in np.arange(LMIN + 0.5, 0.01, 1)])
    cb.ax.tick_params(labelsize=6)
    cb.set_label('intensity / peak without diversity', fontsize=6)
    print('lowest pixel (log10 of / ref)', round(lo, 2))
    print('window', c.nwin, 'pixel', round(c.pix_true, 3), 'mas, binning', c.bin)
    save(fig, 'sl_pupils_images')


def divinfo():
    """Slide after the pair-feature slide: what the diversity buys. The 5 piston patterns that span every
    combination of 6 petals except the (invisible) global piston: the azimuthal harmonics cos/sin(m theta_j) of
    the petal angles, m = 1 (odd), 2 (even), 3 (odd), each at 30 nm rms. For the symmetric pupil they are the
    natural patterns of no diversity and of the defocus (eigenvectors of their Fisher matrices). Rows: image
    change / (photon + read noise) per pixel at magnitude 16 (ANDES camera sampling, 1150 nm), one colour scale
    per column; number: S/N = sqrt(sum over pixels). Right: the same S/N as bars, and the weakest S/N of any
    pattern (smallest Fisher eigenvalue) for each diversity."""
    sys.path.insert(0, os.path.join(OPT, 'step2'))
    os.chdir(OPT)
    from common import build, main_plates                     # noqa: E402
    import mc2                                                 # noqa: E402
    plt.rcParams.update(RC)
    CHI, X, Y, ch = build('andes_m16')
    c = ch[0]
    N = CHI.shape[0]
    Pa = CHI.sum(0) > 0
    pl = main_plates('andes_m16')
    RMS = 30.0
    zero = [np.zeros((c.npix, c.npix))]
    divs = [(np.zeros(Pa.shape), 'no diversity', 'C7'), (pl['LIFT focus 330 nm'], 'defocus (330 nm)', 'C1'),
            (pl['smooth free-form'], 'optimised plate', 'C0')]
    Pz = np.eye(N) - 1.0 / N

    def scale(v):                                              # zero mean, RMS nm rms over the petals
        v = Pz @ v
        return v * RMS / np.sqrt((v ** 2).mean())

    th = np.array([np.arctan2(*(np.array(np.nonzero(CHI[j] > 0)).mean(1) - (np.array(Pa.shape) - 1) / 2))
                   for j in range(N)])
    th = np.round(th / (2 * np.pi / N)) * (2 * np.pi / N)     # petal centre angles on the exact 60 deg grid
    pats = [('odd\n1 cycle (a)', scale(np.cos(th))), ('odd\n1 cycle (b)', scale(np.sin(th))),
            ('even\n2 cycles (a)', scale(np.cos(2 * th))), ('even\n2 cycles (b)', scale(np.sin(2 * th))),
            ('odd\n3 cycles', scale(np.cos(3 * th)))]
    for t, q in pats:
        assert np.allclose(q, q[(np.arange(N) + N // 2) % N] * (1 if 'even' in t else -1), atol=1e-6), t

    I0s, sigs, Fs = [], [], []
    h = 1e-3
    for o, _, _ in divs:
        I0 = mc2.images(c, o, np.zeros(N), zero)
        sig = np.sqrt(c.nph * I0 + c.ron2)
        J = np.stack([(mc2.images(c, o, h * np.eye(N)[j], zero) - I0) / h for j in range(N)], 1)
        Jn = c.nph * J / sig[:, None]
        I0s.append(I0); sigs.append(sig); Fs.append(Jn.T @ Jn)

    def snr_map(k, q_nm):
        J = mc2.images(c, divs[k][0], 2 * np.pi * q_nm / c.lam, zero)
        return (c.nph * (J - I0s[k]) / sigs[k]).reshape(c.nwin, c.nwin)

    fig = plt.figure(figsize=(6.3, 2.75), layout='constrained')
    sf = fig.subfigures(1, 2, width_ratios=[1.35, 1], wspace=0.02)
    ax = sf[0].subplots(4, len(pats))
    sn = np.zeros((3, len(pats)))
    for col, (t, q) in enumerate(pats):
        pm = np.full(Pa.shape, np.nan)
        for j in range(N):
            pm[CHI[j] > 0] = q[j]
        ax[0, col].imshow(pm, cmap='RdBu_r', vmin=-1.9 * RMS, vmax=1.9 * RMS, origin='lower')
        ax[0, col].set_title(t, fontsize=5.5)
        maps = [snr_map(k, q) for k in range(3)]
        v = max(np.abs(m).max() for m in maps)
        for k, m in enumerate(maps):
            sn[k, col] = np.sqrt((m ** 2).sum())
            ax[1 + k, col].imshow(m, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
            ax[1 + k, col].text(0.5, 0.02, f'{sn[k, col]:.0f}', ha='center', va='bottom', fontsize=5.5,
                                transform=ax[1 + k, col].transAxes, bbox=dict(fc='w', ec='none', alpha=0.8, pad=0.6))
        print(t.replace('\n', ' '), 'pistons (nm)', np.round(q, 0), 'S/N', np.round(sn[:, col], 1))
    for r, t in enumerate(['pistons', 'no\ndiversity', 'defocus\n(330 nm)', 'optimised\nplate']):
        ax[r, 0].set_ylabel(t, fontsize=5.5, rotation=0, ha='right', va='center', labelpad=2)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.4)
    bx = sf[1].subplots()
    for k, (o, t, col) in enumerate(divs):
        w = np.linalg.eigvalsh(Pz @ Fs[k] @ Pz)[1:]
        weak = np.sqrt(w[0] * (2 * np.pi / c.lam) ** 2 * RMS ** 2 * N)      # linear S/N of the weakest pattern
        bx.bar(np.arange(len(pats)) + (k - 1) * 0.27, sn[k], 0.27, color=col,
               label=t)
        print(t, 'S/N', np.round(sn[k], 1), '| weakest of any pattern (linear)', round(float(weak), 1))
    bx.set_ylim(0, 92)
    bx.set_xticks(range(len(pats)))
    bx.set_xticklabels([t.replace('\n', '\n').replace(' (', '\n(') for t, _ in pats], fontsize=5.5)
    bx.set_ylabel('S/N of a 30 nm rms pattern')
    bx.legend(fontsize=5.5, loc='upper left')
    save(fig, 'sl_diversity_info')


def ciaofig():
    """Appendix: the CiaoCiao WFS (rotational shearing interferometer) in the pair model. Uses optdiv/ciao/ciao.py
    (ELT pupil stop, full resolution, camera 100 x 100, carrier 4 pixels, 1150 nm), no noise, no AO residual."""
    sys.path.insert(0, os.path.join(OPT, 'ciao'))
    import ciao as cc                                          # noqa: E402
    from matplotlib.colors import ListedColormap
    plt.rcParams.update(RC)
    N = 6
    p_ex = np.array([0.9, -1.7, 2.4, 0.3, -0.6, 1.5]); p_ex -= p_ex.mean()

    def regmap(c):
        m = np.full((c.m, c.m), np.nan)
        keys = sorted(c.region)
        for k, jl in enumerate(keys):
            m[c.region[jl]] = k
        return m, keys

    # ---- principle (60 deg)
    c = cc.Ciao(60, nph=1, ron=0, sigma_nm=0)
    c.constants(); c.ciao_setup()
    pet = np.full(c.CHI.shape[1:], np.nan)
    petr = np.full(c.CHI.shape[1:], np.nan)
    for j in range(N):
        pet[c.CHI[j] > 0.5] = j
        petr[c.CHIR[j] > 0.5] = j
    cm6 = ListedColormap(plt.cm.tab10.colors[:N])
    I = c.image(p_ex, [np.zeros((c.n, c.n))])
    yp = I[:c.m * c.m].reshape(c.m, c.m)
    ph = cc.wrap(c.sign * (c.fringe_phase(I) - c.phref))
    rm, keys = regmap(c)
    mask = np.isnan(rm)
    fig, ax = plt.subplots(1, 5, figsize=(6.4, 1.62), layout='constrained')
    ax[0].imshow(pet, cmap=cm6, vmin=-0.5, vmax=N - 0.5, origin='lower'); ax[0].set_title('(a) pupil, 6 petals')
    ax[1].imshow(petr, cmap=cm6, vmin=-0.5, vmax=N - 0.5, origin='lower'); ax[1].set_title('(b) copy rotated by 60$^\\circ$')
    for a, P_ in ((ax[0], c.CHI), (ax[1], c.CHIR)):
        for j in range(N):
            yy, xx = np.nonzero(P_[j] > 0.5)
            a.text(xx.mean(), yy.mean(), str(j + 1), ha='center', va='center', fontsize=7, color='w', fontweight='bold')
    ax[2].imshow(rm, cmap='tab20', origin='lower', vmin=0, vmax=19)
    for k, jl in enumerate(keys):
        yy, xx = np.nonzero(c.region[jl])
        ax[2].text(xx.mean(), yy.mean(), f'{jl[0] + 1}{jl[1] + 1}', ha='center', va='center', fontsize=6)
    ax[2].set_title('(c) overlap: petal $j$ meets $l$')
    ax[3].imshow(yp, cmap='gray', origin='lower'); ax[3].set_title('(d) one output port')
    ax[4].imshow(np.where(mask, np.nan, ph), cmap='twilight', vmin=-np.pi, vmax=np.pi, origin='lower')
    ax[4].set_title('(e) fringe phase $\\approx p_j-p_l$')
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    save(fig, 'sl_ciao_principle')

    # ---- which pairs each shear angle measures
    fig, ax = plt.subplots(2, 4, figsize=(6.0, 2.9), layout='constrained', gridspec_kw={'height_ratios': [1, 0.8]})
    for k, dth in enumerate([20, 60, 90, 120]):
        c = cc.Ciao(dth, nph=1, ron=0, sigma_nm=0)
        c.constants()
        rm, keys = regmap(c)
        ax[0, k].imshow(rm, cmap='tab20', origin='lower', vmin=0, vmax=19)
        frac = (~np.isnan(rm)).sum() / (c.bin(c.CHI.sum(0)) > 0.999 * c.B ** 2).sum()
        ax[0, k].set_title(f'$\\Delta\\theta$ = {dth}$^\\circ$: {100 * frac:.0f}% of pupil', fontsize=6.5)
        ax[0, k].set_xticks([]); ax[0, k].set_yticks([])
        # graph of measured pairs
        g = ax[1, k]
        th = np.pi / 2 - 2 * np.pi * np.arange(N) / N
        xy = np.c_[np.cos(th), np.sin(th)]
        for (j, l) in c.vis_pairs:
            g.plot(*xy[[j, l]].T, '-', color='C0', lw=1.2)
        g.plot(*xy.T, 'o', color='k', ms=7)
        for j in range(N):
            g.text(*xy[j], str(j + 1), color='w', ha='center', va='center', fontsize=5.5)
        g.set_xlim(-1.4, 1.4); g.set_ylim(-1.3, 1.3); g.set_aspect('equal'); g.axis('off')
        g.set_title(f'{len(c.vis_pairs)} pairs' + ('' if c.connected else ': NOT connected'), fontsize=6.5,
                    color='k' if c.connected else 'C3')
    save(fig, 'sl_ciao_pairs')


def ciaores():
    """Appendix: CiaoCiao Monte Carlo results (optdiv/ciao/out): per-piston rms error at 1150 nm (no failures in any
    connected case) vs shear angle (photon-limited; magnitude 16 with AO residual) and vs magnitude at 60 deg."""
    import glob
    plt.rcParams.update(RC)
    O = os.path.join(OPT, 'ciao', 'out')
    ref = pickle.load(open(os.path.join(O, 'ref.pkl'), 'rb'))
    D = [15, 20, 30, 45, 60, 90]
    R = {d: pickle.load(open(os.path.join(O, f'ciao_{d}.pkl'), 'rb')) for d in D}
    T = {}
    for f in glob.glob(os.path.join(O, 'ciao_*_t_*.pkl')):
        d, reg = os.path.basename(f)[5:-4].split('_t_')
        T[(int(float(d)), reg)] = pickle.load(open(f, 'rb'))[reg]['cf_t']['rms_ok']
    st = [('ciao', 'published pipeline', 'C3', 'o-'), ('ciao_ring', 'its jumps, joint fit', 'C1', 's-'),
          ('cf', 'closed form', 'C0', '^-')]
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.2), layout='constrained')
    for a, reg, t in ((ax[0], 'photon', '(a) photon noise, no AO residual'), (ax[1], 'm16', '(b) magnitude 16, AO residual')):
        for k, lab, col, m in st:
            a.plot(D, [R[d][reg][k]['rms_ok'] for d in D], m, color=col, ms=3, label=lab)
        dt = [d for d in D if (d, reg) in T]
        if dt:
            a.plot(dt, [T[(d, reg)] for d in dt], 'v--', color='C2', ms=3, label='closed form, turbulence weights')
        if reg == 'photon':
            # CRB per piston (trace / (N-1)) in the Monte Carlo convention (mean over the N pistons, global removed)
            a.plot(D, [math.sqrt(R[d][reg]['crb_nm2'] * 5 / 6) for d in D], 'k:', lw=1, label='CRB')
        a.axhline(ref[reg]['rms_ok'], color='0.4', ls='--', lw=0.8)
        a.text(D[0], ref[reg]['rms_ok'] * 0.93, 'focal plane, smooth plate', fontsize=5.5, ha='left', va='top', color='0.3')
        a.set_xlabel('shear angle $\\Delta\\theta$ (deg)'); a.set_ylabel('error per piston (nm rms)')
        a.set_title(t); a.set_ylim(0, None); a.set_xticks([15, 30, 45, 60, 90])
    ax[0].legend(fontsize=5.5, loc='upper right')
    mags = ['m8', 'm14', 'm16', 'm17']
    x = [8, 14, 16, 17]
    for k, lab, col, m in st:
        ax[2].plot(x, [R[60][r][k]['rms_ok'] for r in mags], m, color=col, ms=3, label=lab)
    if all((60, r) in T for r in mags):
        ax[2].plot(x, [T[(60, r)] for r in mags], 'v--', color='C2', ms=3)
    ax[2].plot(x, [ref[r]['rms_ok'] for r in mags], 'x--', color='0.4', ms=3, lw=0.8, label='focal plane, smooth plate')
    ax[2].legend(fontsize=5.5, loc='upper left', handles=ax[2].get_lines()[-1:])
    ax[2].set_xlabel('magnitude'); ax[2].set_ylabel('error per piston (nm rms)'); ax[2].set_ylim(0, None)
    ax[2].set_title('(c) $\\Delta\\theta=60^\\circ$, AO residual')
    save(fig, 'sl_ciao_results')


def ciaoscheme():
    """Appendix: optical scheme of the CiaoCiao WFS (Mach-Zehnder, Dove prisms, two output ports)."""
    from matplotlib.patches import Polygon, Rectangle, Wedge, Circle
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(4.3, 2.35))
    ax.set_xlim(-1.3, 6.4); ax.set_ylim(-0.95, 3.35); ax.set_aspect('equal'); ax.axis('off')
    beam = dict(color='C3', lw=1.3, alpha=0.85)
    # beams
    ax.annotate('', xy=(0, 0), xytext=(-1.2, 0), arrowprops=dict(arrowstyle='->', color='C3', lw=1.3))
    ax.plot([0, 4], [0, 0], **beam); ax.plot([4, 4], [0, 2.4], **beam)
    ax.plot([0, 0], [0, 2.4], **beam); ax.plot([0, 4], [2.4, 2.4], **beam)
    ax.annotate('', xy=(5.35, 2.4), xytext=(4, 2.4), arrowprops=dict(arrowstyle='->', color='C3', lw=1.3))
    ax.annotate('', xy=(4, 3.05), xytext=(4, 2.4), arrowprops=dict(arrowstyle='->', color='C3', lw=1.3))

    def cube(x, y, lab, dx=0.0):
        ax.add_patch(Rectangle((x - 0.22, y - 0.22), 0.44, 0.44, fc='lightsteelblue', ec='k', lw=0.6))
        ax.plot([x - 0.22, x + 0.22], [y - 0.22, y + 0.22], 'k-', lw=0.6)
        ax.text(x + dx, y - 0.32, lab, ha='center', va='top', fontsize=5.5)

    def mirror(x, y, lab):
        ax.plot([x - 0.2, x + 0.2], [y - 0.2, y + 0.2], '-', color='0.2', lw=2.2)
        ax.text(x, y + 0.27 if y > 1 else y - 0.3, lab, ha='center', va='bottom' if y > 1 else 'top', fontsize=5.5)

    def dove(xc, y, lab, col):
        w, h = 0.85, 0.32
        ax.add_patch(Polygon([(xc - w / 2, y - h / 2), (xc + w / 2, y - h / 2), (xc + w / 2 - h, y + h / 2),
                              (xc - w / 2 + h, y + h / 2)], closed=True, fc=col, ec='k', lw=0.6, alpha=0.9))
        ax.text(xc, y - 0.25, lab, ha='center', va='top', fontsize=5.5)

    cube(0, 0, '')
    ax.text(0.3, 0.3, 'beam splitter', ha='left', va='bottom', fontsize=5.5)
    mirror(4, 0, 'mirror')
    mirror(0, 2.4, 'mirror')
    cube(4, 2.4, '', dx=0)
    ax.text(4.32, 2.05, 'beam splitter,\nslightly tilted\n(carrier fringes)', ha='left', va='top', fontsize=5.5)
    dove(1.6, 0, 'Dove prism, fixed\n(equal path)', 'lightgrey')
    dove(1.6, 2.4, 'Dove prism turned by $\\Delta\\theta/2$\n(rotates the pupil by $\\Delta\\theta$)', 'khaki')
    # cameras (pupil plane), both ports
    ax.add_patch(Rectangle((5.38, 2.15), 0.12, 0.5, fc='0.25', ec='k'))
    ax.text(5.55, 2.4, 'camera\nport +', ha='left', va='center', fontsize=5.5)
    ax.add_patch(Rectangle((3.75, 3.08), 0.5, 0.12, fc='0.25', ec='k'))
    ax.text(4.35, 3.14, 'camera, port $-$', ha='left', va='center', fontsize=5.5)

    # pupil icons: 6 petals, petal 1 marked; rotated after the turned prism
    def pupil(x, y, rot_deg, r=0.27):
        for k in range(6):
            a0 = 60 * k + rot_deg
            ax.add_patch(Wedge((x, y), r, a0 + 2, a0 + 58, width=r * 0.62,
                               fc='C1' if k == 0 else 'wheat', ec='0.3', lw=0.3))
    pupil(-0.75, 0.42, 0); ax.text(-0.75, 0.78, 'pupil', ha='center', fontsize=5.5)
    pupil(2.95, 0.42, 0)
    pupil(2.95, 2.82, 60)
    ax.text(2.6, 2.82, 'rotated\ncopy', ha='right', va='center', fontsize=5.5)
    ax.text(-1.25, -0.3, 'from the telescope\n(pupil re-imaged)', ha='left', va='top', fontsize=5.5)
    save(fig, 'sl_ciao_scheme')


def paper():
    sys.path.insert(0, os.path.join(OPT, 'step2'))
    os.chdir(OPT)
    from common import build, main_plates, OUT                 # noqa: E402
    plt.rcParams.update(RC)

    # ---- validation (as make_figs.py, slide size, compact legend)
    from scipy.stats import spearmanr
    from matplotlib.lines import Line2D
    v = pickle.load(open(f'{OUT}/validation.pkl', 'rb'))
    fig, ax = plt.subplots(1, 3, figsize=(5.4, 1.9), layout='constrained', gridspec_kw={'width_ratios': [1.2, 1, 1]})
    for (cfg, nph), sym in [(('gen6_photon', 1000), 'o'), (('gen6_faint', 200), 's')]:
        rows = v[(cfg, nph)]
        a = lambda k: np.array([x[k] for x in rows])  # noqa: E731
        ok = a('fail') < 0.02
        ax[0].loglog(a('lin_dec')[ok], a('var1')[ok], sym, mfc='none', ms=2.5, color='0.5')
        ax[0].loglog(a('lin_cpl')[ok], a('var1')[ok], sym, mfc='none', ms=2.5, color='C0')
        ax[0].loglog(a('lin_rw')[ok], a('var2')[ok], sym, ms=2.5, color='C3')
    lim = np.array([60, 6000])
    ax[0].plot(lim, lim, 'k--', lw=0.6)
    ax[0].set_xlabel('first-order prediction (nm$^2$)'); ax[0].set_ylabel('Monte Carlo variance (nm$^2$)')
    hl = [Line2D([], [], ls='', marker='o', color='0.5', mfc='none', ms=3, label='1 pass vs decoupled'),
          Line2D([], [], ls='', marker='o', color='C0', mfc='none', ms=3, label='1 pass vs exact'),
          Line2D([], [], ls='', marker='o', color='C3', ms=3, label='2 pass vs exact'),
          Line2D([], [], ls='', marker='o', color='k', mfc='none', ms=3, label='photon'),
          Line2D([], [], ls='', marker='s', color='k', mfc='none', ms=3, label='faint')]
    ax[0].set_ylim(50, 3e4)
    ax[0].legend(handles=hl, loc='upper left', ncol=2, columnspacing=0.6, fontsize=5.5, handletextpad=0.1, borderpad=0.3, labelspacing=0.2,
                 frameon=False)
    ax[0].set_title('(a) linear step')
    for k, key, t in [(1, 'lin_rw', '(b) failures vs two-pass variance'), (2, 'crb', '(c) failures vs CRB')]:
        for nph, col in [(200, 'C2'), (100, 'C0'), (50, 'C1')]:
            rows = v[('gen6_faint', nph)]
            a = lambda q: np.array([x[q] for x in rows])  # noqa: E731
            rho = spearmanr(a(key), a('fail')).correlation
            ax[k].semilogx(a(key), 100 * a('fail'), 'o', ms=2, color=col, label=f'{nph} ph ($\\rho$ = {rho:.2f})')
        ax[k].set_xlabel(('$\\sigma^2_{\\rm lin}$' if key == 'lin_rw' else 'CRB') + ' (nm$^2$ per piston)')
        ax[k].set_ylabel('failed images (%)'); ax[k].set_ylim(-3, 120)
        ax[k].legend(loc='upper left', fontsize=6, handletextpad=0.1, borderpad=0.3, labelspacing=0.15)
        ax[k].set_title(t)
    save(fig, 'sl_validation')

    # ---- plates (as make_figs.py, slide size, titles only on the edges)
    cols = [('gen6_photon', 'photon\nnoise'), ('gen6_faint', 'faint\nstars'), ('gen6_ao', 'AO\nresidual'),
            ('andes_m16', 'ANDES\nmag 16')]
    rows = [('best single mode', 'best single mode'), ('smooth free-form', 'smooth plate'),
            ('minimal (Z5 + petal TT)', 'minimal plate')]
    fig, ax = plt.subplots(len(rows), 4, figsize=(3.6, 2.95), layout='constrained')
    vm = 600
    for j, (cfg, t) in enumerate(cols):
        CHI, X, Y, ch = build(cfg)
        P = CHI.any(0) if CHI.dtype == bool else CHI.sum(0) > 0
        pet = CHI.argmax(0)
        pl = main_plates(cfg)
        for i, (k, rt) in enumerate(rows):
            o = pl[k].copy()
            if k.startswith('minimal'):                         # the minimal plate as built: petal piston steps removed
                for q in range(CHI.shape[0]):
                    w = P & (pet == q)
                    o[w] -= o[w].mean()
            m = np.where(P, o - o[P].mean(), np.nan)
            im = ax[i, j].imshow(m, cmap='RdBu_r', vmin=-vm, vmax=vm, origin='lower')
            if i == 0:
                ax[i, j].set_title(t)
            if j == 0:
                ax[i, j].set_ylabel(rt, fontsize=7)
            ax[i, j].set_xlabel(f'{np.nanstd(m):.0f} nm rms', fontsize=6.5, labelpad=1)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for s in ax[i, j].spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, label='plate OPD (nm)')
    cb.ax.tick_params(labelsize=6)
    save(fig, 'sl_plates')



def halves():
    """Two-halves pupil (N = 2), no diversity: model figure and Monte Carlo figure, from optdiv/step2/out/halves_0.pkl
    (computed on the cluster by step2/halves.py 1000 400 0)."""
    plt.rcParams.update(RC)
    d = pickle.load(open(os.path.join(OPT, 'step2', 'out', 'halves_0.pkl'), 'rb'))
    lam = d['lam']
    k = lam / (2 * np.pi)
    # ---- model: pupil, b, W_cos, W_sin / images at four D
    fig, ax = plt.subplots(2, 4, figsize=(6.2, 3.3), layout='constrained')
    chi = d['CHI']
    pup = np.where(chi.any(0), np.where(chi[0], 0.3, 0.8), np.nan)
    ax[0, 0].imshow(pup, cmap='coolwarm', vmin=0, vmax=1, origin='lower')
    ax[0, 0].text(48, 70, '$p_0$', ha='center', fontsize=9); ax[0, 0].text(48, 22, '$p_1$', ha='center', fontsize=9)
    ax[0, 0].set_title('pupil: two halves\n$D=p_0-p_1$')
    vb = d['b'].max()
    cr = (slice(None), slice(None))                                             # full 40 x 40 window
    for j, (img, t) in enumerate([(d['b'], '$b$'), (d['Wc'], '$W^{\\cos}$'), (d['Ws'], '$W^{\\sin}$')], 1):
        if j == 1:
            ax[0, j].imshow(np.clip(img[cr], 0, None) ** 0.5, cmap='magma', origin='lower')
            t += ' (sqrt)'
        else:
            v = np.abs(img).max()
            ax[0, j].imshow(img[cr], cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
        ax[0, j].set_title(t)
    labs = {0.0: '$D=0$', np.pi / 2: '$D=\\pi/2$', np.pi: '$D=\\pi$', -np.pi / 2: '$D=-\\pi/2$'}
    for j, (D, img) in enumerate(d['imgs'].items()):
        ax[1, j].imshow(np.clip(img[cr], 0, None) ** 0.5, cmap='magma', origin='lower', vmin=0, vmax=vb ** 0.5)
        ax[1, j].set_title('image, ' + labs[min(labs, key=lambda x: abs(x - D))])
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    save(fig, 'sl_halves_model')
    # ---- Monte Carlo: features on the circle, estimate vs truth, error vs D
    mc = d['mc']
    Ds = np.array(sorted(mc))
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.1), layout='constrained')
    th = np.linspace(0, 2 * np.pi, 200)
    ax[0].plot(np.cos(th), np.sin(th), color='0.6', lw=0.8)
    for D, col in zip(Ds[[2, 8, 14, 20]], ['C0', 'C1', 'C2', 'C3']):
        z = mc[D]['z_lin']
        ax[0].plot(z[:, 0], z[:, 1], '.', ms=1.2, color=col, alpha=0.5)
        ax[0].plot(np.cos(D), np.sin(D), 'k+', ms=6)
    ax[0].set_aspect('equal'); ax[0].set_xlabel('$\\hat z_{\\cos}$'); ax[0].set_ylabel('$\\hat z_{\\sin}$')
    ax[0].set_title('linear step: $(\\hat z_{\\cos},\\hat z_{\\sin})$, 400 images per $D$')
    fail = lambda e: np.abs(e * k) > lam / 4                                   # noqa: E731
    est = np.array([np.median(mc[D]['err']['full']) + D for D in Ds])
    lo = np.array([np.percentile(mc[D]['err']['full'], 16) + D for D in Ds])
    hi = np.array([np.percentile(mc[D]['err']['full'], 84) + D for D in Ds])
    ax[1].plot([-np.pi, np.pi], [-np.pi, np.pi], color='0.6', lw=0.8)
    ax[1].errorbar(Ds, est, yerr=[est - lo, hi - est], fmt='o', ms=2, color='C3', elinewidth=0.8)
    ax[1].set_xlabel('true $D$ (rad)'); ax[1].set_ylabel('estimated $D$ (rad)')
    ax[1].set_title('closed form: estimate vs truth')
    out = lambda e: np.abs(e * k) > 50                                          # noqa: E731
    for key, col, lab in (('pass1', '0.5', 'pass 1'), ('pass2', 'C0', 'pass 2 (reweighted)'),
                          ('full', 'C3', '+ polish (closed form)')):
        r = [np.sqrt(np.mean((mc[D]['err'][key][~out(mc[D]['err'][key])] * k) ** 2)) for D in Ds]
        ax[2].plot(Ds, r, 'o-', ms=2, color=col, label=lab)
    pred = np.sqrt(4 * d['merits']['lin_rw'])
    crb = np.sqrt(4 * d['merits']['crb'])
    ax[2].axhline(pred, color='C3', ls='--', lw=0.8, label=f'pass-2 prediction {pred:.1f} nm')
    ax[2].axhline(crb, color='k', ls=':', lw=0.8, label=f'CRB {crb:.1f} nm')
    allf = np.concatenate([mc[D]['err']['full'] for D in Ds])
    ax[2].set_ylim(0, 13); ax[2].set_xlabel('true $D$ (rad)'); ax[2].set_ylabel('rms error of $D$ (nm)')
    ax[2].set_title(f"rms error, {int(d['nph'])} photons per image")
    print("outliers > 50 nm:", out(allf).sum(), "of", allf.size)
    for key in ('pass1', 'pass2', 'full'):
        e = np.concatenate([mc[D]['err'][key] for D in Ds]); e = e[~out(e)]
        print(f"{key}: rms {np.sqrt(np.mean((e * k) ** 2)):.2f} nm (outliers excluded); prediction {pred:.2f}, CRB {crb:.2f}")
    ax[2].legend(fontsize=5, loc='lower center')
    save(fig, 'sl_halves_sim')


HEXCFG = (('jwst_photon', 'JWST, photon noise'), ('keck_photon', 'Keck, photon noise'), ('keck_ao', 'Keck, AO residual'))


def hexfig():
    """Hexagonal-segment pupils (appendix): segments, best single Zernike mode and smooth free-form plate per regime
    (one figure per pupil), and the single-mode scan; from optdiv/step2/out/hex_*.pkl (step2/hexpupil.py, cluster)."""
    plt.rcParams.update(RC)
    D = {k: pickle.load(open(f, 'rb')) for k, _ in HEXCFG
         for f in [os.path.join(OPT, 'step2', 'out', f'hex_{k}.pkl')] if os.path.exists(f)}
    for pup in ('jwst', 'keck'):
        rows = [(k, t) for k, t in HEXCFG if k.startswith(pup) and k in D and 'smooth' in D[k]]
        if not rows:
            continue
        fig, ax = plt.subplots(len(rows), 3, figsize=(4.6, 1.6 * len(rows)), layout='constrained', squeeze=False)
        for r, (k, t) in enumerate(rows):
            d = D[k]
            chi, P = d['CHI'], d['P']
            seg = np.where(P, np.argmax(chi, 0) % 7, np.nan)
            ax[r, 0].imshow(seg, cmap='tab10', origin='lower', interpolation='nearest')
            ax[r, 0].set_ylabel(t.split(', ')[1])
            ax[r, 0].set_title(f"{d['N']} segments, {d['K']} pairs", fontsize=6)
            for c, (key, lab) in enumerate((('single', f"best single mode Z{d['best_j']}"),
                                             ('smooth', 'smooth free-form')), 1):
                o = np.where(P, d[key] - d[key][P].mean(), np.nan)
                v = np.nanmax(np.abs(o))
                ax[r, c].imshow(o, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
                rms = np.sqrt(np.nanmean(o ** 2))
                ax[r, c].set_title(f'{lab}\n{rms:.0f} nm rms, PV {np.nanmax(o) - np.nanmin(o):.0f} nm', fontsize=6)
            for a in ax[r]:
                a.set_xticks([]); a.set_yticks([])
        save(fig, f'sl_hex_plates_{pup}')
    # ---- scan of the single modes: two-pass linear-step variance against the Noll index; singular ones on top
    fig, a = plt.subplots(figsize=(3.3, 1.9), layout='constrained')
    top = 3e8
    for (k, t), col in zip(HEXCFG, ('C0', 'C3', 'C1')):
        if k not in D:
            continue
        sc = D[k]['scan']
        j = np.array(sorted(sc)); v = np.array([sc[i][0] for i in j])
        sing = ~(v < 1e10)
        a.semilogy(j[~sing], v[~sing], 'o', ms=2.5, color=col, label=t)
        a.semilogy(j[sing], np.full(sing.sum(), top), 'x', ms=3, color=col)  # Z7-Z10 etc.
        if 'merits' in D[k]:
            a.axhline(D[k]['merits']['smooth free-form']['lin_rw'], color=col, ls='--', lw=0.8)
    a.axhspan(top / 3, top * 3, color='0.9', zorder=0)
    a.text(13, top, 'singular', ha='center', va='center', fontsize=5.5, color='0.3')
    a.set_ylim(None, top * 3)
    a.set_xlabel('Noll index $j$ of the single mode'); a.set_ylabel('$\\sigma^2_{\\rm lin}$ (nm$^2$ per segment)')
    a.set_title('single modes (dots), smooth free-form (dashed)')
    a.legend(fontsize=5, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False)
    save(fig, 'sl_hex_scan')

if __name__ == '__main__':
    {'didactic': didactic, 'paper': paper, 'halves': halves, 'hex': hexfig, 'pupimg': pupimg, 'divinfo': divinfo, 'ciao': ciaofig, 'ciaores': ciaores, 'ciaoscheme': ciaoscheme}[sys.argv[1]]()
