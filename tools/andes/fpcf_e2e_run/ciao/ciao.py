"""CiaoCiao WFS (rotational shearing interferometer) vs the closed form: image-model Monte Carlo on the ELT pupil.

Sensor model (pupil plane, one wavelength):
  the pupil field E(x) = sum_j CHI_j(x) e^{i (s(x) + p_j)} (s: AO residual screen) and its copy rotated by dtheta,
  E_R(x) = E(R^-1 x), are recombined with a tilt carrier c(x) = exp(i 2 pi f x) in a Mach-Zehnder; both output ports
  U+- = (E +- c E_R) / 2 are recorded (all the light is used). Camera: the fine pupil grid binned B x B.
  Per photon: sum over both ports of the mean intensity = 1 (normalised by the pupil area).
  Each pixel is |sum_j u_j e^{i p_j}|^2 with u_j = (CHI_j e^{is} +- c CHI_R,j e^{is_R}) / 2: the same pair model
  I = b + W z(p) as the focal-plane sensor, with W nonzero only for the petal pairs that the rotation overlaps.

Estimators (pistons modulo lambda, global piston removed; error per piston at lam, failure: any piston > lam/4 off):
  ciao       the published pipeline: Fourier-transform fringe analysis (Takeda) of the port difference, atan2,
             phase referenced to a zero-piston calibration frame, phase averaged over each overlap region (circular
             mean; one jump per region), pistons by summing jumps along a spanning tree from petal 6 (cumulative sum).
  ciao_ring  the same jumps, all of them fitted jointly (phase synchronisation, weights = region size).
  cf         the closed form on the calibrated b, W (mean over residual screens): photon + read-noise weighted
             linear step on the visible pair features, leading eigenvector, 5 Gauss-Newton steps.
  cf_t       the same, with the AO residual's image variance per pixel (measured over the calibration screens at
             random pistons, divided by the n_real realisations per exposure) added to the weights.
Reference: the focal-plane closed form with the smooth plate (ANDES camera, 1150 nm channel), same photons/screens.

usage: python ciao.py DTHETA_DEG [regimes, default photon,m8,m14,m16,m17] [ntrial, default 400]
output: out/ciao_<dtheta>.pkl and a log on stdout.
"""
import math
import os
import pickle
import sys
import time
import numpy as np
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(HERE)
sys.path.insert(0, OPT)
sys.path.insert(0, os.path.join(OPT, 'step2'))
os.chdir(OPT)
from optlib2 import residual_psd, ELT_PUPIL  # noqa: E402

REG = dict(clean=dict(nph=1e12, ron=0., sigma_nm=0.), photon=dict(nph=1e4, ron=0., sigma_nm=0.),
           bright=dict(nph=1e8, ron=0., sigma_nm=0.), m8=dict(nph=6.6e7, ron=1., sigma_nm=120.),
           m14=dict(nph=2.6e5, ron=1., sigma_nm=120.), m16=dict(nph=6.6e4, ron=1., sigma_nm=120.),
           m17=dict(nph=6.6e4 * 10 ** -0.4, ron=1., sigma_nm=120.))


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def elt_petals():
    """ELT pupil stop at full resolution (400 px, 0.0963 m): 6 binary petal masks ordered by angle, D."""
    from astropy.io import fits
    from scipy import ndimage
    h = fits.open(ELT_PUPIL)
    pup = np.asarray(h[1].data, float)
    pp = float(h[3].data[0])
    n = pup.shape[0]
    lab, k = ndimage.label(pup > 0.5)
    assert k == 6, k
    yy, xx = np.indices(pup.shape) - (n - 1) / 2
    ang = [np.arctan2(yy[lab == i].mean(), xx[lab == i].mean()) for i in range(1, 7)]
    order = np.argsort(ang) + 1
    return np.array([(lab == i).astype(float) for i in order]), n * pp


class Ciao:
    def __init__(self, dtheta_deg, lam=1150., B=4, fringe_px=4.0, sigma_nm=120., fc=30., n_real=10, nph=1e4,
                 ron=1., seed=0):
        self.CHI, self.D = elt_petals()
        self.N, self.n = self.CHI.shape[0], self.CHI.shape[1]
        n = self.n
        self.lam, self.B, self.nph, self.ron2, self.n_real = lam, B, nph, ron ** 2, n_real
        self.m = n // B
        c = (n - 1) / 2
        yy, xx = np.indices((n, n)) - c
        t = math.radians(dtheta_deg)
        # source coordinates of the rotated copy: E_R(x) = E(R^-1 x)
        self.src = np.array([c + (-math.sin(t)) * xx + math.cos(t) * yy, c + math.cos(t) * xx + math.sin(t) * yy])
        self.CHIR = np.array([self.rot(ch) for ch in self.CHI])
        f = 1.0 / (fringe_px * B)                                   # carrier, cycles per fine pixel (along x)
        self.carrier = np.exp(2j * math.pi * f * (xx + c))
        self.fcar = 1.0 / fringe_px                                 # cycles per camera pixel
        self.P = self.CHI.sum()
        self.sigma_rad = 2 * math.pi * sigma_nm / lam
        self.rng = np.random.default_rng(seed)
        if sigma_nm > 0:
            ng = 2 * n
            psd = residual_psd(ng, self.D / n, self.D, fc)
            self.amp = np.sqrt(psd / psd.sum() * self.sigma_rad ** 2) * ng * ng
        self.pairs = [(j, l) for j in range(self.N) for l in range(j + 1, self.N)]
        # overlap regions at camera resolution: pixel fully inside petal j (direct) and petal l (rotated copy)
        cb, cr = self.bin(self.CHI), self.bin(self.CHIR)
        full = self.B * self.B
        self.region = {}
        for j in range(self.N):
            for l in range(self.N):
                if j != l:
                    msk = (cb[j] > 0.999 * full) & (cr[l] > 0.999 * full)
                    if msk.sum() >= 4:
                        self.region[(j, l)] = msk

    # ------------------------------------------------------------ optics
    def rot(self, a):
        return map_coordinates(a, self.src, order=1, mode='constant', cval=0.0)

    def bin(self, x):
        B, m = self.B, self.m
        return x[..., :m * B, :m * B].reshape(*x.shape[:-2], m, B, m, B).sum((-3, -1))

    def screen(self):
        if self.sigma_rad == 0:
            return np.zeros((self.n, self.n))
        ng = 2 * self.n
        g = self.rng.standard_normal((ng, ng)) + 1j * self.rng.standard_normal((ng, ng))
        return np.real(np.fft.ifft2(self.amp * g))[:self.n, :self.n]

    def petal_fields(self, s):
        """u_j for both ports, shape (2, N, n, n)."""
        e = self.CHI * np.exp(1j * s)
        er = self.CHIR * np.exp(1j * self.rot(s)) * self.carrier
        return np.array([(e + er) / 2, (e - er) / 2])

    def image(self, p, screens):
        """mean image over the screens, both ports stacked, per photon (camera pixels, length 2 m^2)."""
        acc = 0
        ph = np.exp(1j * p)[None, :, None, None]
        for s in screens:
            u = self.petal_fields(s)
            acc = acc + self.bin(np.abs((u * ph).sum(1)) ** 2)
        return (acc / len(screens) / self.P).ravel()

    def constants(self, nscr=100):
        """b, W (mean over residual screens), per photon; visible pairs."""
        b, Wc, Ws = 0, 0, 0
        scr = [self.screen() for _ in range(nscr)] if self.sigma_rad > 0 else [np.zeros((self.n, self.n))]
        rv = np.random.default_rng(7)
        I1, I2 = 0, 0                                  # image moments over screens at random pistons (turbulence)
        for s in scr:
            u = self.petal_fields(s)
            ph = np.exp(1j * rv.uniform(-np.pi, np.pi, self.N))[None, :, None, None]
            Ii = self.bin(np.abs((u * ph).sum(1)) ** 2) / self.P
            I1, I2 = I1 + Ii, I2 + Ii ** 2
            b = b + self.bin((np.abs(u) ** 2).sum(1))
            cr = np.array([u[:, j] * u[:, l].conj() for j, l in self.pairs])        # (K, 2, n, n)
            Wc = Wc + self.bin(2 * cr.real)
            Ws = Ws + self.bin(-2 * cr.imag)
        k = len(scr) * self.P
        b = (b / k).ravel()
        ns = len(scr)
        self.vt = np.clip((I2 / ns - (I1 / ns) ** 2).ravel(), 0, None) if ns > 1 else np.zeros_like(b)
        Wc, Ws = (Wc / k).reshape(len(self.pairs), -1), (Ws / k).reshape(len(self.pairs), -1)
        norm = np.sqrt((Wc ** 2).sum(1) + (Ws ** 2).sum(1))
        vis = norm > 1e-3 * norm.max()
        self.vis_pairs = [pr for pr, v in zip(self.pairs, vis) if v]
        self.b = b
        self.W = np.vstack([Wc[vis], Ws[vis]]).T
        K = len(self.vis_pairs)
        E = np.zeros((K, self.N))
        for i, (j, l) in enumerate(self.vis_pairs):
            E[i, j], E[i, l] = 1, -1
        self.E = E
        # connectivity of the measured pairs (graph Laplacian rank N - 1 <=> all relative pistons measurable)
        Lg = E.T @ E
        self.connected = np.linalg.matrix_rank(Lg) == self.N - 1

    # ------------------------------------------------------------ closed form
    def cf(self, y, turb=False):
        N, K, E = self.N, len(self.vis_pairs), self.E
        nph, b, W = self.nph, self.b, self.W
        vt = nph ** 2 * self.vt / self.n_real if turb else 0.0     # turbulence (image variance per exposure)
        w = 1 / (nph * b + self.ron2 + vt + 1e-12)
        Wn = nph * W
        f = np.linalg.lstsq(Wn * np.sqrt(w)[:, None], (y - nph * b) * np.sqrt(w), rcond=None)[0]
        Zm = np.eye(N, dtype=complex)
        for i, (j, l) in enumerate(self.vis_pairs):
            Zm[j, l] = f[i] + 1j * f[K + i]; Zm[l, j] = np.conj(Zm[j, l])
        th = np.angle(np.linalg.eigh(Zm)[1][:, -1])
        for _ in range(5):
            D = E @ th
            z = np.r_[np.cos(D), np.sin(D)]
            J = np.r_[-np.sin(D), np.cos(D)][:, None] * np.vstack([E, E])
            mod = nph * (b + W @ z)
            G = Wn @ J
            wt = 1 / (np.maximum(mod, 1e-9) + self.ron2 + vt)
            A = G.T @ (G * wt[:, None])
            A = A + np.ones((N, N)) / N * np.trace(A) / N
            th = th + np.linalg.lstsq(A, G.T @ ((y - mod) * wt), rcond=None)[0]
        return th

    def crb(self, nsamp=32):
        """photon + read-noise CRB (nm^2 per piston, global piston removed), mean over random pistons."""
        N, E, W, b, nph = self.N, self.E, self.W, self.b, self.nph
        u = np.ones(N) / math.sqrt(N)
        out = []
        for p in np.random.default_rng(5).uniform(-np.pi, np.pi, (nsamp, N)):
            D = E @ p
            z = np.r_[np.cos(D), np.sin(D)]
            J = np.r_[-np.sin(D), np.cos(D)][:, None] * np.vstack([E, E])
            G = nph * W @ J
            v = nph * (b + W @ z)
            F = G.T @ (G / (np.maximum(v, 1e-9) + self.ron2)[:, None])
            sc = np.trace(F) / N
            out.append((np.trace(np.linalg.inv(F + np.outer(u, u) * sc)) - 1 / sc) / (N - 1))
        return float(np.mean(out)) * (self.lam / (2 * math.pi)) ** 2

    # ------------------------------------------------------------ CiaoCiao pipeline (Fourier-transform fringes)
    def fringe_phase(self, y):
        m = self.m
        d = (y[:m * m] - y[m * m:]).reshape(m, m)                  # port difference: the fringe term only
        F = np.fft.fft2(d)
        fx = np.fft.fftfreq(m)
        FX, FY = np.meshgrid(fx, fx)
        g = np.exp(-((FX + self.fcar) ** 2 + FY ** 2) / (2 * (self.fcar / 2) ** 2))   # sideband e^{-i 2 pi f x}
        a = np.fft.ifft2(F * g) * np.exp(2j * math.pi * self.fcar * np.arange(m))[None, :]
        return np.angle(a)

    def ciao_setup(self):
        self.phref = self.fringe_phase(self.image(np.zeros(self.N), [np.zeros((self.n, self.n))]))
        # sign: jump of region (j, l) must read p_j - p_l; check with a small test piston
        p = np.zeros(self.N); p[0] = 0.3
        d = wrap(self.fringe_phase(self.image(p, [np.zeros((self.n, self.n))])) - self.phref)
        r = [(jl, d[msk].mean()) for jl, msk in self.region.items() if 0 in jl]
        s = np.mean([v / (0.3 if jl[0] == 0 else -0.3) for jl, v in r])
        self.sign = 1.0 if s > 0 else -1.0
        # spanning tree from the reference petal (index N-1) by breadth-first search over the regions
        adj = {}
        for (j, l) in self.region:
            adj.setdefault(j, set()).add(l); adj.setdefault(l, set()).add(j)
        ref = self.N - 1
        self.tree, seen, front = [], {ref}, [ref]
        while front:
            nxt = []
            for a in front:
                for c in sorted(adj.get(a, ())):
                    if c not in seen:
                        seen.add(c); nxt.append(c); self.tree.append((a, c))
            front = nxt
        self.ciao_ok = len(seen) == self.N

    def jumps(self, y):
        d = wrap(self.sign * (self.fringe_phase(y) - self.phref))
        # circular mean of the phase over each overlap region (a plain mean of wrapped phases fails for jumps near
        # +-pi: the published OPD average, made robust so that the baseline is the best version of the pipeline)
        return {jl: (float(np.angle(np.exp(1j * d[msk]).mean())), int(msk.sum())) for jl, msk in self.region.items()}

    def ciao(self, y):
        J = self.jumps(y)
        p = np.zeros(self.N)
        for a, c in self.tree:                                      # p_c = p_a - (p_a - p_c)
            if (a, c) in J:
                p[c] = p[a] - J[(a, c)][0]
            else:
                p[c] = p[a] + J[(c, a)][0]
        return p

    def ciao_ring(self, y):
        J = self.jumps(y)
        Z = np.eye(self.N, dtype=complex) * 1e-9
        for (j, l), (v, w) in J.items():                            # e^{i(p_j - p_l)}
            Z[j, l] += w * np.exp(1j * v); Z[l, j] += w * np.exp(-1j * v)
        return np.angle(np.linalg.eigh(Z)[1][:, -1])


def score(errs, lam):
    errs = np.array(errs) * lam / (2 * math.pi)
    ok = np.abs(errs).max(1) <= lam / 4
    return dict(rms_ok=float(np.sqrt((errs[ok] ** 2).mean())) if ok.any() else np.nan, fail=float(1 - ok.mean()))


def run(dtheta, reg, ntrial=400, seed=1):
    r = REG[reg]
    t0 = time.time()
    c = Ciao(dtheta, nph=r['nph'], ron=r['ron'], sigma_nm=r['sigma_nm'], seed=seed + 100)
    c.constants()
    c.ciao_setup()
    out = dict(dtheta=dtheta, reg=reg, vis_pairs=c.vis_pairs, connected=bool(c.connected), ciao_ok=c.ciao_ok,
               regions={k: int(v.sum()) for k, v in c.region.items()}, crb_nm2=c.crb() if c.connected else np.nan)
    rng = np.random.default_rng(seed)
    errs = {k: [] for k in ('ciao', 'ciao_ring', 'cf', 'cf_t')}
    for _ in range(ntrial):
        p = rng.uniform(-np.pi, np.pi, c.N)
        scr = [c.screen() for _ in range(c.n_real)] if c.sigma_rad > 0 else [np.zeros((c.n, c.n))]
        # truth: commanded pistons + the screens' petal pistons, averaged over the exposure (as the focal-plane MC)
        chi = c.CHI.astype(bool)
        p_true = p + np.angle(np.mean([[np.exp(1j * s[m]).mean() for m in chi] for s in scr], 0))
        I = c.image(p, scr)
        y = rng.poisson(c.nph * I).astype(float)
        if c.ron2:
            y = y + rng.normal(0, math.sqrt(c.ron2), y.shape)
        for k, est in (('ciao', c.ciao), ('ciao_ring', c.ciao_ring), ('cf', c.cf), ('cf_t', lambda y: c.cf(y, True))):
            e = wrap(est(y) - p_true)
            errs[k].append(wrap(e - np.angle(np.exp(1j * e).mean())))
    for k in errs:
        out[k] = score(errs[k], c.lam)
    out['time_s'] = time.time() - t0
    print(f"dtheta {dtheta:5.1f}  {reg:6s}  pairs {len(c.vis_pairs):2d} connected {c.connected!s:5s} "
          f"| CRB {math.sqrt(out['crb_nm2']) if c.connected else float('nan'):6.2f} nm "
          + ' | '.join(f"{k} {out[k]['rms_ok']:7.2f} nm {100 * out[k]['fail']:5.1f}%" for k in ('ciao', 'ciao_ring', 'cf', 'cf_t'))
          + f"  ({out['time_s']:.0f}s)", flush=True)
    return out


def reference(reg, ntrial=400, seed=1, plate='smooth free-form'):
    """focal-plane closed form, one plate of the main tables (default: smooth plate), ANDES camera, 1150 nm channel,
    same photons and screen statistics."""
    import torch
    import mc2
    from common import build, main_plates
    _, _, _, ch = build('andes_' + reg) if reg != 'photon' else build('andes_m16', nph=1e4, ron=0., sigma_nm=0.)
    opd = torch.tensor(main_plates('andes_m16')[plate])
    o = mc2.run(ch[0], opd, ntrial=ntrial, seed=seed)
    print(f"reference focal plane {plate} 1150 nm  {reg:6s} rms {o['rms_ok']:7.2f} nm fail {100 * o['fail']:5.1f}%",
          flush=True)
    return o


if __name__ == '__main__':
    what = sys.argv[1]
    regs = (sys.argv[2] if len(sys.argv) > 2 else 'photon,m8,m14,m16,m17').split(',')
    ntrial = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    if what == 'ref':
        plate = os.environ.get('PLATE', 'smooth free-form')
        res = {reg: reference(reg, ntrial, plate=plate) for reg in regs}
        fn = 'ref.pkl' if plate == 'smooth free-form' else 'ref_' + plate.split()[0].split('(')[0] + '.pkl'
    else:
        dth = float(what)
        res = {reg: run(dth, reg, ntrial) for reg in regs}
        fn = f'ciao_{dth:g}' + os.environ.get('SUFFIX', '') + '.pkl'
    pickle.dump(res, open(os.path.join(HERE, 'out', fn), 'wb'))
    print('done', flush=True)
