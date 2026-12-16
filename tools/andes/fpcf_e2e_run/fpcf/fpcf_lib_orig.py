"""Focal Plane Closed Form (FPCF) reconstructor: model fitting and inversion (numpy).

Model of one image (photons), for N petals with phases theta (petal `ref` has theta = 0) and M nuisance
modes with coefficients c (nm):
    s / alpha = b(c) + W(c) z(theta)
    b(c) = b + G c + 1/2 c^T H c,      W(c) = W + sum_m c_m V_m + 1/2 sum_mm' c_m c_m' U_mm'
exact in theta (pair features z = cos/sin of the petal phase differences), second order in c.
No temporal information: one image per wavelength channel.
"""
import numpy as np


def pair_list(N):
    return [(j, l) for j in range(N) for l in range(j + 1, N)]


def features(theta, P):
    d = np.array([theta[..., j] - theta[..., l] for j, l in P])
    return np.concatenate([np.cos(d), np.sin(d)], 0).T


def dfeatures(theta, P, N):
    d = np.array([theta[j] - theta[l] for j, l in P])
    g = np.r_[-np.sin(d), np.cos(d)]
    J = np.zeros((2 * len(P), N))
    npair = len(P)
    for i, (j, l) in enumerate(P):
        for o in (0, npair):
            J[o + i, j] += g[o + i]
            J[o + i, l] -= g[o + i]
    return J


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _fit_on_z(Z, D):
    X = np.hstack([np.ones((Z.shape[0], 1)), Z])
    coef, *_ = np.linalg.lstsq(X, D, rcond=None)
    return coef[0], coef[1:].T, np.linalg.norm(X @ coef - D) / max(np.linalg.norm(D), 1e-300)


class FPCFModel:
    """Constants of one wavelength channel. b (n,), W (n,2P), G (n,M), V (M,n,2P), H (n,M,M), U (M,M,n,2P)."""

    def __init__(self, lam, N, ref, b, W):
        self.lam, self.N, self.ref = lam, N, ref
        self.P = pair_list(N)
        self.b, self.W = b, W
        self.M = 0
        if b is not None:
            self.G = np.zeros((len(b), 0)); self.V = np.zeros((0,) + W.shape)
        self.H = None; self.U = None

    # ------------------------------------------------------------------ calibration (linear fits)
    def th(self, pist_nm):
        return 2 * np.pi * pist_nm / self.lam

    @classmethod
    def fit(cls, lam, ref, S, pist_nm):
        """S (K, n) noise-free images, pist_nm (K, N) petal pistons (nm)."""
        N = pist_nm.shape[1]
        m = cls(lam, N, ref, None, None)
        b, W, res = _fit_on_z(features(m.th(pist_nm), m.P), S)
        m.b, m.W, m.fit_residual = b, W, res
        m.G = np.zeros((len(b), 0)); m.V = np.zeros((0,) + W.shape)
        return m

    def fit_first(self, Splus, Sminus, pist_nm, eps):
        """Splus/Sminus: lists over modes of (K, n) images at +-eps; pist_nm: list of (K, N)."""
        G, V = [], []
        for Sp, Sm, p in zip(Splus, Sminus, pist_nm):
            g, v, _ = _fit_on_z(features(self.th(p), self.P), (Sp - Sm) / (2 * eps))
            G.append(g); V.append(v)
        self.G, self.V, self.M = np.array(G).T, np.array(V), len(G)
        self.H = np.zeros((len(self.b), self.M, self.M))
        self.U = np.zeros((self.M, self.M) + self.W.shape)

    def fit_second_diag(self, Splus, Sminus, pist_nm, eps):
        for m, (Sp, Sm, p) in enumerate(zip(Splus, Sminus, pist_nm)):
            Z = features(self.th(p), self.P)
            S0 = self.b + Z @ self.W.T
            h, u, _ = _fit_on_z(Z, (Sp + Sm - 2 * S0) / eps ** 2)
            self.H[:, m, m] = h; self.U[m, m] = u

    def fit_second_mixed(self, m, m2, Spp, Spm, Smp, Smm, pist_nm, eps):
        h, u, _ = _fit_on_z(features(self.th(pist_nm), self.P), (Spp - Spm - Smp + Smm) / (4 * eps ** 2))
        self.H[:, m, m2] = self.H[:, m2, m] = h
        self.U[m, m2] = self.U[m2, m] = u

    def crop(self, idx):
        new = FPCFModel(self.lam, self.N, self.ref, self.b[idx], self.W[idx])
        new.M = self.M
        new.G = self.G[idx]; new.V = self.V[:, idx]
        if self.H is not None:
            new.H = self.H[idx]; new.U = self.U[:, :, idx]
        return new

    def drop_second(self):
        self.H = np.zeros_like(self.H) if self.H is not None else None
        self.U = np.zeros_like(self.U) if self.U is not None else None

    # ------------------------------------------------------------------ forward model and derivatives
    def bW(self, c):
        if self.M == 0 or c is None:
            return self.b, self.W
        b = self.b + self.G @ c
        W = self.W + np.tensordot(c, self.V, 1)
        if self.H is not None:
            b = b + 0.5 * np.einsum('nab,a,b->n', self.H, c, c)
            W = W + 0.5 * np.einsum('abnk,a,b->nk', self.U, c, c)
        return b, W

    def dmodes(self, c, z):
        """(n, M): derivative of b(c) + W(c) z with respect to c."""
        D = self.G + np.einsum('mnk,k->nm', self.V, z)
        if self.H is not None:
            D = D + np.einsum('nab,b->na', self.H, c) + np.einsum('abnk,b,k->na', self.U, c, z)
        return D

    def image(self, theta, c=None, alpha=1.0):
        b, W = self.bW(c)
        return alpha * (b + W @ features(theta, self.P))


# ---------------------------------------------------------------------- the reconstructor
def _wls(A, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]


def lifted_pistons(model, s, w, c=None, Lw=None):
    """Steps 1-2: lifted weighted LS for (alpha, alpha z) with the constants at c, then leading eigenvector.
    Lw: optional whitening matrix (inverse Cholesky factor of the noise covariance), replaces the weights w."""
    b, W = model.bW(c)
    A = np.hstack([b[:, None], W])
    y = np.linalg.lstsq(Lw @ A, Lw @ s, rcond=None)[0] if Lw is not None else _wls(A, s, w)
    alpha, z = y[0], y[1:] / y[0]
    N, P, npair = model.N, model.P, len(model.P)
    Zm = np.eye(N, dtype=complex)
    for i, (j, l) in enumerate(P):
        Zm[j, l] = z[i] + 1j * z[npair + i]
        Zm[l, j] = np.conj(Zm[j, l])
    v = np.linalg.eigh(Zm)[1][:, -1]
    th = np.angle(v * np.conj(v[model.ref]))
    return th, abs(alpha)


def _cost(model, s, th, c, alpha, ron2, prior_c, Lw=None):
    b, W = model.bW(c)
    mdl = alpha * (b + W @ features(th, model.P))
    var = np.maximum(mdl, 1e-6 * max(mdl.max(), 1e-30)) + ron2
    chi2 = np.sum((Lw @ (s - mdl)) ** 2) if Lw is not None else np.sum((s - mdl) ** 2 / var)
    if prior_c is not None and c is not None:
        chi2 += np.sum(prior_c * c ** 2)
    return chi2, mdl, var


def refine(model, s, th, c, alpha, ron2, steps=8, fit_modes=True, prior_c=None, mu0=1e-3, Lw=None):
    """Levenberg-Marquardt on (pistons, [c], alpha), Poisson + read-noise weights from the model."""
    N, P = model.N, model.P
    free = [j for j in range(N) if j != model.ref]
    use_c = fit_modes and model.M > 0
    th = th.copy(); c = np.zeros(model.M) if c is None else np.asarray(c, float).copy()
    cc = c if use_c else None
    chi2, mdl, var = _cost(model, s, th, cc, alpha, ron2, prior_c if use_c else None, Lw)
    mu = mu0
    for _ in range(steps):
        b, W = model.bW(cc)
        z = features(th, P)
        cols = [alpha * (W @ dfeatures(th, P, N))[:, free]]
        if use_c:
            cols.append(alpha * model.dmodes(c, z))
        cols.append((b + W @ z)[:, None])
        if Lw is not None:
            J = Lw @ np.hstack(cols); r = Lw @ (s - mdl)
        else:
            J = np.hstack(cols) / np.sqrt(var)[:, None]
            r = (s - mdl) / np.sqrt(var)
        A = J.T @ J; g = J.T @ r
        if use_c and prior_c is not None:
            sl = slice(len(free), len(free) + model.M)
            A[sl, sl] += np.diag(prior_c); g[sl] -= prior_c * c
        for _try in range(6):
            st = np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-12), g)
            th2 = th.copy(); th2[free] += st[:len(free)]
            c2 = c + st[len(free):len(free) + model.M] if use_c else c
            a2 = alpha + st[-1]
            chi2n, mdln, varn = _cost(model, s, th2, c2 if use_c else None, a2, ron2,
                                      prior_c if use_c else None, Lw)
            if chi2n < chi2:
                th, c, alpha, chi2, mdl, var = th2, c2, a2, chi2n, mdln, varn
                cc = c if use_c else None
                mu = max(mu / 3, 1e-7)
                break
            mu *= 10
        else:
            break
    return wrap(th - th[model.ref]), (c if use_c else None), alpha, chi2 / len(s)


def whitener(s, ron2, cov_rel):
    """noise covariance = speckle (cov_rel scaled by the image flux squared) + photon + read noise."""
    C = cov_rel * s.sum() ** 2 + np.diag(np.maximum(s, 0) + ron2 + 1.0)
    return np.linalg.inv(np.linalg.cholesky(C))


def fpcf(model, s, ron2=0.0, modes=False, n_outer=3, steps=8, prior_c=None, cov_rel=None):
    """FPCF on one image. Returns phases (N,) wrapped, nuisance coefficients (nm) or None, flux, reduced chi2.
    modes=False: pistons only (closed form + LM on pistons).
    modes=True : outer loop: closed-form pistons at the current c -> LM on (pistons, c, flux); the closed form
                 re-captures the pistons globally at each outer iteration; the lowest chi2 is kept."""
    w = 1.0 / (np.maximum(s, 0) + ron2 + 1.0)
    Lw = whitener(s, ron2, cov_rel) if cov_rel is not None else None
    if not modes or model.M == 0:
        th, alpha = lifted_pistons(model, s, w, None, Lw)
        return refine(model, s, th, None, alpha, ron2, steps, fit_modes=False, Lw=Lw)
    c = np.zeros(model.M)
    best = None
    th_prev = None
    for it in range(n_outer):
        th, alpha = lifted_pistons(model, s, w, c, Lw)
        cands = [th] if th_prev is None else [th, th_prev]
        for t0 in cands:
            r = refine(model, s, t0, c, alpha, ron2, steps, True, prior_c, Lw=Lw)
            if best is None or r[3] < best[3]:
                best = r
        th_prev, c = best[0], best[1]
        alpha = best[2]
    return best


def unwrap2(g1, g2, l1, l2, span):
    """two-channel unwrap of one wrapped OPD pair (nm): pick integers so the channels agree."""
    best = None
    for k1 in range(-int(span / l1) - 1, int(span / l1) + 2):
        p1 = g1 + k1 * l1
        p2 = g2 + np.round((p1 - g2) / l2) * l2
        if abs(p1) <= span and (best is None or abs(p1 - p2) < best[0]):
            best = (abs(p1 - p2), (p1 / l1 ** 2 + p2 / l2 ** 2) / (1 / l1 ** 2 + 1 / l2 ** 2))
    return best[1]


# ---------------------------------------------------------------------- exact global tip-tilt
def _lagrange4(x, axis):
    """indices and cubic Lagrange weights of the 4 grid nodes around x (uniform axis, clamped)."""
    h = axis[1] - axis[0]
    u = (np.clip(x, axis[0], axis[-1]) - axis[0]) / h
    i0 = int(np.clip(np.floor(u) - 1, 0, len(axis) - 4))
    nodes = np.arange(i0, i0 + 4)
    t = u - nodes
    w = np.array([np.prod([(u - nodes[k]) / (nodes[j] - nodes[k]) for k in range(4) if k != j]) for j in range(4)])
    return nodes, w


class TTGridModel:
    """Pair-model constants on a grid of global tip-tilt (nm), interpolated with cubic Lagrange weights.
    A global tip-tilt only translates the image, so the model stays exact in the pistons at any tip-tilt;
    the tip-tilt itself is read from the centroid of the full frame, which the pistons do not move."""

    def __init__(self, lam, ref, axis, B, Wg, cen_A):
        self.lam, self.ref, self.axis, self.B, self.Wg, self.cen_A = lam, ref, axis, B, Wg, cen_A

    def at(self, tip, tilt):
        i, wi = _lagrange4(tip, self.axis)
        j, wj = _lagrange4(tilt, self.axis)
        w = np.outer(wi, wj)
        b = np.tensordot(w, self.B[np.ix_(i, j)], 2)
        W = np.tensordot(w, self.Wg[np.ix_(i, j)], 2)
        return FPCFModel(self.lam, 6, self.ref, b, W)

    def tt_from_frame(self, frame):
        yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
        t = frame.sum()
        cx, cy = (frame * xx).sum() / t, (frame * yy).sum() / t
        return self.cen_A @ np.array([cx, cy, 1.0])


def fpcf_tt(grid, frame, s, ron2=0.0, steps=8):
    """FPCF with exact global tip-tilt: centroid -> constants at that tip-tilt -> closed form + LM on pistons."""
    tip, tilt = grid.tt_from_frame(frame)
    m = grid.at(tip, tilt)
    th, _, alpha, chi2 = fpcf(m, s, ron2, steps=steps)
    return th, np.array([tip, tilt]), alpha, chi2


def fpcf_tt_fit(grid, s, ron2=0.0, tt0=(0.0, 0.0), tt_sigma=(25.0, 50.0), n_outer=3, steps=8, dtt=2.0):
    """FPCF with global tip-tilt fitted on the exact (translation) grid model: closed-form pistons at the
    current tip-tilt, then LM on (pistons, tip, tilt, flux) with a Gaussian prior on tip-tilt; repeated, the
    closed form re-capturing the pistons globally at each outer iteration; lowest cost kept."""
    N, ref = 6, grid.ref
    free = [j for j in range(N) if j != ref]
    P = pair_list(N)
    prior = 1.0 / np.asarray(tt_sigma, float) ** 2
    w0 = 1.0 / (np.maximum(s, 0) + ron2 + 1.0)

    def cost(th, tt, a):
        m = grid.at(*tt)
        mdl = a * (m.b + m.W @ features(th, P))
        var = np.maximum(mdl, 1e-6 * max(mdl.max(), 1e-30)) + ron2
        return np.sum((s - mdl) ** 2 / var) + np.sum(prior * tt ** 2), mdl, var, m

    tt = np.asarray(tt0, float).copy()
    best = None
    for _ in range(n_outer):
        m = grid.at(*tt)
        th, a = lifted_pistons(m, s, w0)
        c, mdl, var, m = cost(th, tt, a)
        mu = 1e-3
        for _it in range(steps):
            z = features(th, P)
            cols = [a * (m.W @ dfeatures(th, P, N))[:, free]]
            for k in range(2):
                e = np.zeros(2); e[k] = dtt
                mp, mm = grid.at(*(tt + e)), grid.at(*(tt - e))
                cols.append((a * ((mp.b - mm.b) + (mp.W - mm.W) @ z) / (2 * dtt))[:, None])
            cols.append((m.b + m.W @ z)[:, None])
            J = np.hstack(cols) / np.sqrt(var)[:, None]
            r = (s - mdl) / np.sqrt(var)
            A = J.T @ J; g = J.T @ r
            A[5:7, 5:7] += np.diag(prior); g[5:7] -= prior * tt
            for _t in range(6):
                st = np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-12), g)
                th2 = th.copy(); th2[free] += st[:5]
                tt2 = tt + st[5:7]; a2 = a + st[7]
                c2, mdl2, var2, m2 = cost(th2, tt2, a2)
                if c2 < c:
                    th, tt, a, c, mdl, var, m = th2, tt2, a2, c2, mdl2, var2, m2
                    mu = max(mu / 3, 1e-7)
                    break
                mu *= 10
            else:
                break
        if best is None or c < best[3]:
            best = (wrap(th - th[ref]), tt.copy(), a, c)
        tt = best[1].copy()
    return best[0], best[1], best[2], best[3] / len(s)
