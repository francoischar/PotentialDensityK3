#!/usr/bin/env python3
"""Computations of Appendix A of "Potential density of rational points on K3 surfaces of
Picard number one" (F. Charles).

  Part 1 (Appendix A.2, Proposition 3.7): the point o of the parameter scheme over F_29.
  Part 2 (Appendix A.3, Lemma 3.8): the formal branch through o along a = 9 + s, the
          Gauss-Manin derivatives v_j of the holomorphic two-form in the residue basis,
          and the rank and determinant of their values at s = 0.
  Part 3: the same procedure on two families with isomorphic fibres.

Requires Python >= 3.8 and numpy; runs in a few seconds.  The expected output is
indicated in comments.  Notation: (x, y) are affine coordinates on C and E_a, with
x = X/Z, y = Y/Z on C; a monomial X^i Y^j Z^k is stored as the tuple (i, j, k).
"""
import numpy as np

p = 29
A0, B0 = 9, (4, 3)                                       # a and b at o
E0 = [1, 19, 23, 11, 14, 1]                              # h in the basis 1, x, mu, xi, nu, y/x
Q0 = [[4, 3, 4, 11, 4, 17], [7, 15, 27, 1, 2, 12], [5, 20, 26, 25, 9, 6]]
EXPQ = [(0, 0, 2), (1, 0, 1), (0, 1, 1), (2, 0, 0), (1, 1, 0), (0, 2, 0)]   # Z2 XZ YZ X2 XY Y2


def inv(z):
    return pow(z % p, -1, p)


def rank_mod(rows):
    """Rank over F_29 of a list of integer rows."""
    M = [[int(v) % p for v in r] for r in rows]
    rk = 0
    for c in range(len(M[0]) if M else 0):
        piv = next((r for r in range(rk, len(M)) if M[r][c]), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        iv = inv(M[rk][c])
        M[rk] = [v * iv % p for v in M[rk]]
        for r in range(len(M)):
            if r != rk and M[r][c]:
                f = M[r][c]
                M[r] = [(v - f * w) % p for v, w in zip(M[r], M[rk])]
        rk += 1
    return rk


def det_mod(rows):
    M = [[int(v) % p for v in r] for r in rows]
    n, d = len(M), 1
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c]), None)
        if piv is None:
            return 0
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            d = -d
        d = d * M[c][c] % p
        iv = inv(M[c][c])
        for r in range(c + 1, n):
            if M[r][c]:
                f = M[r][c] * iv % p
                M[r] = [(v - f * w) % p for v, w in zip(M[r], M[c])]
    return d % p


def monos(D):
    """Monomials of degree D in X, Y, Z, in decreasing lexicographic order (X^D first)."""
    return [(i, j, D - i - j) for i in range(D, -1, -1) for j in range(D - i, -1, -1)]


# ============================================================ Part 1: the point o (A.2)

def ec_add(P, R, a):
    if P is None:
        return R
    if R is None:
        return P
    (x1, y1), (x2, y2) = P, R
    if (x1 - x2) % p == 0 and (y1 + y2) % p == 0:
        return None
    if (x1 - x2) % p == 0:
        lam = (3 * x1 * x1 + 2 * a * x1 + 1) * inv(2 * y1) % p
    else:
        lam = (y2 - y1) * inv(x2 - x1) % p
    x3 = (lam * lam - a - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def on_curve(P, a):
    return (P[1] ** 2 - (P[0] ** 3 + a * P[0] ** 2 + P[0])) % p == 0


def hbasis(u):
    """The basis (A.4) of H^0(C, L_b) at u, and t = u - b = (xi, nu)."""
    x, y = u
    mu = (y + B0[1]) * inv(x - B0[0]) % p
    xi = (mu * mu - A0 - x - B0[0]) % p
    nu = (mu * (x - xi) - y) % p
    return [1, x, mu, xi, nu, y * inv(x) % p], (xi, nu)


def lines(xi, nu):
    """Coefficients (on U, V, W) of the linear forms A_t and L_t of Appendix A.1."""
    m = (3 * xi * xi + 2 * A0 * xi + 1) % p
    return [-m % p, 2 * nu % p, (xi ** 3 - xi) % p], [-4 * nu * nu % p, 0, (xi * xi - 1) ** 2 % p]


def q_at(u):
    x, y = u
    return [sum(c * x ** i * y ** j for c, (i, j, k) in zip(r, EXPQ)) % p for r in Q0]


def pmul_int(f, g):
    h = {}
    for (i, j, k), c in f.items():
        for (l, m, n), d in g.items():
            key = (i + l, j + m, k + n)
            h[key] = (h.get(key, 0) + c * d) % p
    return {m: c for m, c in h.items() if c}


def padd_int(f, g, sc=1):
    h = dict(f)
    for m, c in g.items():
        h[m] = (h.get(m, 0) + sc * c) % p
    return {m: c for m, c in h.items() if c}


def pderiv_int(f, v):
    h = {}
    for m, c in f.items():
        if m[v]:
            mm = list(m)
            mm[v] -= 1
            h[tuple(mm)] = (h.get(tuple(mm), 0) + c * m[v]) % p
    return h


def part1():
    print("Part 1: the point o")
    pts = [(x, y) for x in range(p) for y in range(p) if on_curve((x, y), A0)]
    P, n = B0, 1
    while P is not None:
        P, n = ec_add(P, B0, A0), n + 1
    print("  #E_9(F_29) =", len(pts) + 1, "  order of b =", n)                     # 32  8

    # conditions (A.2) at all affine points of C other than T and +-b (sanity check)
    fails = 0
    for u in pts:
        if u[0] in (0, B0[0]):
            continue
        vals, (xi, nu) = hbasis(u)
        h = sum(c * v for c, v in zip(E0, vals)) % p
        A, L = lines(xi, nu)
        qu = q_at(u)
        fails += bool(sum(c * v for c, v in zip(A, qu)) % p)
        fails += bool((sum(c * v for c, v in zip(L, qu)) - u[0] * h * h) % p)
    print("  conditions (A.2) at the affine points of C off T, +-b: failures =", fails)  # 0

    # smoothness of the branch sextic, independent check: (S_8)^3 -> S_13, (C_v) -> sum C_v F_v,
    # is onto.  (The paper uses instead that J vanishes in degree 18, checked in Part 2.)
    U, V, W = ({m: c for m, c in zip(EXPQ, r) if c} for r in Q0)
    F = pmul_int(pmul_int(V, V), W)
    F = padd_int(F, pmul_int(pmul_int(U, U), U), -1)
    F = padd_int(F, pmul_int(pmul_int(U, U), W), -A0)
    F = padd_int(F, pmul_int(U, pmul_int(W, W)), -1)
    tgt = {m: i for i, m in enumerate(monos(13))}
    rows = []
    for v in range(3):
        Fv = pderiv_int(F, v)
        for m in monos(8):
            row = [0] * len(tgt)
            for mm, c in pmul_int({m: 1}, Fv).items():
                row[tgt[mm]] = c
            rows.append(row)
    print("  rank of (S_8)^3 -> S_13:", rank_mod(rows), "of", len(tgt))           # 105 of 105

    # Lemma 3.6: F|_C = (lambda^* sigma . h)^2, i.e. x ((q_0 - xi q_2) h / 2 nu)^2 in the chart of A.1
    fails = 0
    for u in pts:
        if u[0] in (0, B0[0]):
            continue
        vals, (xi, nu) = hbasis(u)
        if nu == 0:
            continue
        h = sum(c * v for c, v in zip(E0, vals)) % p
        qu = q_at(u)
        Fu = (qu[1] ** 2 * qu[2] - qu[0] ** 3 - A0 * qu[0] ** 2 * qu[2] - qu[0] * qu[2] ** 2) % p
        r = (qu[0] - xi * qu[2]) * h * inv(2 * nu) % p
        fails += bool((Fu - u[0] * r * r) % p)
    print("  F|_C = x ((q_0 - xi q_2) h / 2 nu)^2 at the affine points of C off T, +-b: failures =", fails)   # 0

    # condition (O3) at u0 = (16, 6)
    u0 = (16, 6)
    vals, t = hbasis(u0)
    x0, y0 = u0
    dy = (3 * x0 * x0 + 2 * A0 * x0 + 1) * inv(2 * y0) % p
    mu, (xi, nu) = vals[2], t
    dmu = (dy * (x0 - B0[0]) - (y0 + B0[1])) * inv((x0 - B0[0]) ** 2) % p
    dxi = (2 * mu * dmu - 1) % p
    dnu = (dmu * (x0 - xi) + mu * (1 - dxi) - dy) % p
    ders = [0, 1, dmu, dxi, dnu, (dy * x0 - y0) * inv(x0 * x0) % p]
    print("  basis (A.4) at u0:", vals, " d/dx:", ders)       # [1,16,8,6,16,4] [0,1,25,22,6,19]
    print("  h(u0) =", sum(c * v for c, v in zip(E0, vals)) % p,
          " dh/dx(u0) =", sum(c * d for c, d in zip(E0, ders)) % p,
          "  t =", t, " 2t =", ec_add(t, t, A0))                                    # 0 11 (6,16) (4,3)
    A, L = lines(xi, nu)
    i2 = inv(2)

    def sym(k):          # symmetric matrix of a conic, coefficients in the order EXPQ
        return [[k[3], k[4] * i2 % p, k[1] * i2 % p],
                [k[4] * i2 % p, k[5], k[2] * i2 % p],
                [k[1] * i2 % p, k[2] * i2 % p, k[0]]]

    def comb3(l):
        return [sum(l[i] * Q0[i][j] for i in range(3)) % p for j in range(6)]

    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) % p

    MA, ML = sym(comb3(A)), sym(comb3(L))
    v4 = [det3([[(l * MA[r][c] + ML[r][c]) % p for c in range(3)] for r in range(3)]) for l in range(4)]
    c3 = (v4[3] - 3 * v4[2] + 3 * v4[1] - v4[0]) * inv(6) % p
    c2 = ((v4[2] - 2 * v4[1] + v4[0]) * i2 - 3 * c3) % p
    c1 = (v4[1] - v4[0] - c3 - c2) % p
    c0 = v4[0] % p
    disc = (c2 * c2 * c1 * c1 - 4 * c3 * c1 ** 3 - 4 * c2 ** 3 * c0 - 27 * c3 * c3 * c0 * c0
            + 18 * c3 * c2 * c1 * c0) % p
    print("  pencil cubic (lambda^3, ..., lambda'^3):", (c3, c2, c1, c0), " discriminant:", disc)  # (9,27,24,20) 12


# ============================================================ power series modulo (29, s^N)

class PS:
    """Truncated power series in s over F_29, modulo s^N."""
    N = 22
    __slots__ = ('c',)

    def __init__(self, c):
        self.c = np.asarray(c, dtype=np.int64) % p

    @classmethod
    def const(cls, a0, a1=0):
        c = np.zeros(cls.N, dtype=np.int64)
        c[0] = a0 % p
        if cls.N > 1:
            c[1] = a1 % p
        return cls(c)

    def __add__(self, o):
        return PS(self.c + ps(o).c)
    __radd__ = __add__

    def __neg__(self):
        return PS(-self.c)

    def __sub__(self, o):
        return self + (-ps(o))

    def __rsub__(self, o):
        return ps(o) - self

    def __mul__(self, o):
        if isinstance(o, RR):
            return NotImplemented
        return PS(np.convolve(self.c, ps(o).c)[:PS.N])
    __rmul__ = __mul__

    def inv(self):
        N = PS.N
        i0 = inv(int(self.c[0]))
        r = np.zeros(N, dtype=np.int64)
        r[0] = i0
        for n in range(1, N):
            r[n] = (-int(np.dot(self.c[1:n + 1], r[n - 1::-1][:n])) * i0) % p
        return PS(r)

    def deriv(self):
        """d/ds; the top coefficient is lost (set to zero)."""
        c = np.zeros(PS.N, dtype=np.int64)
        c[:-1] = self.c[1:] * np.arange(1, PS.N)
        return PS(c)


def ps(o):
    return o if isinstance(o, PS) else PS.const(int(o))


class RR:
    """al + be*y with y^2 = f, coefficients in PS (functions on a fibre x = c of C)."""

    def __init__(self, al, be, f):
        self.al, self.be, self.f = ps(al), ps(be), f

    def _c(self, o):
        return o if isinstance(o, RR) else RR(o, 0, self.f)

    def __add__(self, o):
        o = self._c(o)
        return RR(self.al + o.al, self.be + o.be, self.f)
    __radd__ = __add__

    def __neg__(self):
        return RR(-self.al, -self.be, self.f)

    def __sub__(self, o):
        return self + (-self._c(o))

    def __rsub__(self, o):
        return self._c(o) - self

    def __mul__(self, o):
        o = self._c(o)
        return RR(self.al * o.al + self.be * o.be * self.f, self.al * o.be + self.be * o.al, self.f)
    __rmul__ = __mul__


# ============================================================ Part 2: the formal branch (A.1, A.3)

def equations(z, a):
    """The 25 local equations (A.2) of Appendix A.1.  Unknowns z: b_x, b_y, the 18 coefficients
    of q (rows q_0, q_1, q_2 in the basis Z^2, XZ, YZ, X^2, XY, Y^2) and e_1, ..., e_5."""
    bx, by = z[0], z[1]
    q = [z[2 + 6 * i: 8 + 6 * i] for i in range(3)]
    e = [PS.const(1)] + list(z[20:25])
    eqs, E1, E2 = [by * by - (bx * bx * bx + a * bx * bx + bx)], [], []
    for c in (1, 2, 3, 5, 6, 7):
        cc = PS.const(c)
        f = cc * cc * cc + a * cc * cc + cc
        y, x = RR(0, 1, f), RR(cc, 0, f)
        mu = (y + by) * RR((cc - bx).inv(), 0, f)
        xi = mu * mu - a - cc - bx
        nu = mu * (x - xi) - y
        At = [-(3 * xi * xi + 2 * a * xi + 1), 2 * nu, xi * xi * xi - xi]
        Lt = [-4 * nu * nu, (xi * xi - 1) * (xi * xi - 1)]
        mon = [RR(1, 0, f), x, y, x * x, x * y, y * y]
        qu = []
        for qi in q:
            acc = RR(0, 0, f)
            for j in range(6):
                acc = acc + mon[j] * RR(qi[j], 0, f)
            qu.append(acc)
        hb = [RR(1, 0, f), x, mu, xi, nu, y * RR(cc.inv(), 0, f)]
        h = RR(0, 0, f)
        for k in range(6):
            h = h + hb[k] * RR(e[k], 0, f)
        r1 = At[0] * qu[0] + At[1] * qu[1] + At[2] * qu[2]
        r2 = Lt[0] * qu[0] + Lt[1] * qu[2] - x * h * h
        E1 += [r1.al, r1.be]
        E2 += [r2.al, r2.be]
    return eqs + E1 + E2


def solve_mod(A, b):
    """Solve A x = b over F_29, A square invertible."""
    M = [[int(v) % p for v in r] + [int(w) % p] for r, w in zip(A, b)]
    n = len(M)
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c])
        M[c], M[piv] = M[piv], M[c]
        iv = inv(M[c][c])
        M[c] = [v * iv % p for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [(v - f * w) % p for v, w in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def formal_branch():
    """The point of the parameter scheme over F_29[[s]]/(s^N) above a = 9 + s through o."""
    N = PS.N
    z0 = [B0[0], B0[1]] + sum(Q0, []) + E0[1:]
    n = len(z0)
    base = equations([PS.const(v) for v in z0], PS.const(A0))
    assert all(int(r.c[0]) == 0 for r in base), "o is not a point of the parameter scheme"
    J0 = np.zeros((n, n), dtype=np.int64)            # Jacobian at o, with a fixed
    for k in range(n):
        z = [PS.const(v) for v in z0]
        z[k] = PS.const(z0[k], 1)
        J0[:, k] = [int(r.c[1]) for r in equations(z, PS.const(A0))]
    a = PS.const(A0, 1)
    coeffs = np.zeros((n, N), dtype=np.int64)
    coeffs[:, 0] = z0
    for m in range(1, N):                            # Newton's method, one order at a time
        res = equations([PS(coeffs[i]) for i in range(n)], a)
        assert all(not r.c[:m].any() for r in res)
        coeffs[:, m] = solve_mod(J0, [-int(r.c[m]) for r in res])
    z = [PS(coeffs[i]) for i in range(n)]
    assert all(not r.c.any() for r in equations(z, a)), "the branch does not solve the equations"
    return z, a, J0


# ============================================================ Part 2: residues and derivatives (A.3)

def pmul(P1, P2):
    out = {}
    for m1, c1 in P1.items():
        for m2, c2 in P2.items():
            m = (m1[0] + m2[0], m1[1] + m2[1], m1[2] + m2[2])
            out[m] = out[m] + c1 * c2 if m in out else c1 * c2
    return out


def padd(P1, P2, sc=1):
    out = dict(P1)
    for m, c in P2.items():
        out[m] = out[m] + c * sc if m in out else c * sc
    return out


def pderiv(P, v):
    out = {}
    for m, c in P.items():
        if m[v]:
            mm = list(m)
            mm[v] -= 1
            out[tuple(mm)] = c * m[v]
    return out


def sextic(z, a):
    """F = G(q_0, q_1, q_2), G = V^2 W - U^3 - a U^2 W - U W^2, with PS coefficients."""
    U, V, W = ({EXPQ[j]: z[2 + 6 * i + j] for j in range(6)} for i in range(3))
    UU = pmul(U, U)
    F = pmul(pmul(V, V), W)
    F = padd(F, pmul(UU, U), -1)
    F = padd(F, {m: c * a for m, c in pmul(UU, W).items()}, -1)
    return padd(F, pmul(U, pmul(W, W)), -1)


def to_vec(P, D):
    idx = {m: i for i, m in enumerate(monos(D))}
    vec = np.zeros((len(idx), PS.N), dtype=np.int64)
    for m, c in P.items():
        vec[idx[m]] = (vec[idx[m]] + c.c) % p
    return vec


def independent(cols):
    """Greedy choice of linearly independent vectors over F_29 (indices)."""
    basis, chosen = [], []
    for j, v in enumerate(cols):
        w = np.array(v, dtype=np.int64) % p
        for piv, b in basis:
            if w[piv]:
                w = (w - w[piv] * b) % p
        nz = np.nonzero(w)[0]
        if len(nz):
            w = w * inv(int(w[nz[0]])) % p
            basis.append((nz[0], w))
            chosen.append(j)
    return chosen


def inv_matrix(A):
    n = A.shape[0]
    M = np.concatenate([A % p, np.eye(n, dtype=np.int64)], axis=1)
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r, c] % p)
        M[[c, piv]] = M[[piv, c]]
        M[c] = M[c] * inv(int(M[c, c])) % p
        for r in range(n):
            if r != c and M[r, c]:
                M[r] = (M[r] - M[r, c] * M[c]) % p
    return M[:, n:]


class Degree:
    """Forms of degree D written as (basis monomials) + C_X F_X + C_Y F_Y + C_Z F_Z over
    F_29[[s]]/(s^N), with a matrix invertible modulo (29, s)."""

    def __init__(self, D, Fv):
        N = PS.N
        mD = monos(D)
        self.n = len(mD)
        cands, cols = [], []
        if D >= 5:
            for v in range(3):
                for m in monos(D - 5):
                    cands.append((m, v))
                    cols.append(to_vec(pmul({m: PS.const(1)}, Fv[v]), D))
        cols0 = [c[:, 0] for c in cols]
        chosen = independent(cols0)
        self.prod = [cands[j] for j in chosen]
        units = list(np.eye(self.n, dtype=np.int64))
        sel = independent([cols0[j] for j in chosen] + units)
        assert sel[:len(chosen)] == list(range(len(chosen)))
        self.basis = [mD[i - len(chosen)] for i in sel[len(chosen):]]
        self.nb = len(self.basis)
        assert len(chosen) + self.nb == self.n
        Mcols = []
        for m in self.basis:
            u = np.zeros((self.n, N), dtype=np.int64)
            u[mD.index(m), 0] = 1
            Mcols.append(u)
        Mcols += [cols[j] for j in chosen]
        self.M = np.stack(Mcols, axis=1)                     # (n, n, N)
        self.M0inv = inv_matrix(self.M[:, :, 0])
        if D >= 6:                                          # (m, v) -> d(m)/dX_v, in degree D - 6
            idx = {m: i for i, m in enumerate(monos(D - 6))}
            self.div = np.zeros((len(idx), len(self.prod)), dtype=np.int64)
            for j, (m, v) in enumerate(self.prod):
                if m[v]:
                    mm = list(m)
                    mm[v] -= 1
                    self.div[idx[tuple(mm)], j] = m[v]

    def solve(self, rhs):
        x = np.zeros_like(rhs)
        for k in range(PS.N):
            r = rhs[:, k].copy()
            for i in range(1, k + 1):
                r -= self.M[:, :, i] @ x[:, k - i]
            x[:, k] = self.M0inv @ (r % p) % p
        return x


class Residues:
    """Residue basis Res(A Omega/(w^2 - F)^k), A in monomial bases of the Jacobian ring in
    degrees 0, 6, 12 (k = 1, 2, 3), and the Gauss-Manin connection in this basis."""

    def __init__(self, F):
        self.F = F
        Fv = [pderiv(F, v) for v in range(3)]
        self.deg = {D: Degree(D, Fv) for D in (6, 12, 18)}
        self.basis = ([(1, (0, 0, 0))] + [(2, m) for m in self.deg[6].basis]
                      + [(3, m) for m in self.deg[12].basis])
        self.index = {b: i for i, b in enumerate(self.basis)}

    def reduce(self, vec, pole):
        """Coordinates of Res(A Omega/(w^2 - F)^pole), A of degree 6(pole - 1) given by vec.
        Uses (sum C_v F_v) Omega/(w^2-F)^(k+1) = -(1/k) (sum dC_v/dX_v) Omega/(w^2-F)^k."""
        out = np.zeros((21, PS.N), dtype=np.int64)
        D = 6 * (pole - 1)
        if D == 0:
            out[0] = vec[0]
            return out
        S = self.deg[D]
        x = S.solve(vec % p)
        for t, m in enumerate(S.basis):
            out[self.index[(pole, m)]] += x[t]
        lower = self.reduce(S.div @ x[S.nb:] % p, pole - 1)
        return (out + (-inv(pole - 1)) * lower) % p

    def connection(self):
        """Gam[:, b] = coordinates of nabla_{d/ds} of the b-th basis class, using
        nabla Res(A Omega/(w^2-F)^k) = Res(k A F_s Omega/(w^2-F)^(k+1))."""
        Fs = {m: c.deriv() for m, c in self.F.items()}
        Gam = np.zeros((21, 21, PS.N), dtype=np.int64)
        for b, (k, A) in enumerate(self.basis):
            num = {m: c * k for m, c in pmul({A: PS.const(1)}, Fs).items()}
            Gam[:, b, :] = self.reduce(to_vec(num, 6 * k), k + 1)
        return Gam

    def derivative_rows(self, jmax=21):
        """Values at s = 0 of the coordinates of v_j = nabla^j omega / j!, j = 0..jmax."""
        Gam = self.connection()
        N = PS.N
        V = np.zeros((21, N), dtype=np.int64)
        V[0, 0] = 1                                          # omega = Res(Omega/(w^2 - F))
        rows = [V[:, 0].copy()]
        for j in range(jmax):
            dV = np.zeros_like(V)
            dV[:, :N - 1] = V[:, 1:] * np.arange(1, N) % p
            GV = np.zeros_like(V)
            for r in range(21):
                for b in range(21):
                    if V[b].any() and Gam[r, b].any():
                        GV[r] = (GV[r] + np.convolve(Gam[r, b], V[b])[:N]) % p
            V = (dV + GV) * inv(j + 1) % p
            rows.append(V[:, 0].copy())
        return np.array(rows)


def part2(N):
    PS.N = N
    z, a, J0 = formal_branch()
    F = sextic(z, a)
    res = Residues(F)
    return J0, F, res, res.derivative_rows()


# ============================================================ main

if __name__ == '__main__':
    part1()

    print("Part 2: the period computation")
    J0, F, res, R = part2(22)
    print("  Jacobian of the 25 equations at o, a fixed: rank", rank_mod(J0))         # 25
    excluded = [(1, 2, 3), (1, 1, 4), (1, 0, 5)] + [(0, j, 6 - j) for j in range(6)]
    assert res.deg[6].basis == [m for m in monos(6) if m not in excluded]
    assert res.deg[12].basis == [(12, 0, 0)] and res.deg[18].nb == 0
    print("  Jacobian ring: dimensions 1, %d, %d, %d in degrees 0, 6, 12, 18"
          % (res.deg[6].nb, res.deg[12].nb, res.deg[18].nb))                          # 19, 1, 0
    # monomial bases (X^i Y^j Z^k as (i, j, k)): all degree-6 monomials except X Y^2 Z^3,
    # X Y Z^4, X Z^5 and Y^j Z^(6-j) (0 <= j <= 5), and X^12; order: by degree, then
    # lexicographically from X^6 to Y^6.  The determinant below refers to this basis.
    print("  basis in degree 6:", res.deg[6].basis, "  in degree 12:", res.deg[12].basis)
    print("  ranks of v_0..v_j at s = 0, j = 0..21:", [rank_mod(R[:j + 1]) for j in range(22)])
    # [1, 2, ..., 20, 20, 21]
    M = np.vstack([R[:20], R[21:22]])
    print("  rank of v_0..v_20:", rank_mod(R[:21]), "  rank of v_0..v_19, v_21:", rank_mod(M))  # 20 21
    print("  det(v_0, ..., v_19, v_21) mod 29:", det_mod(M))                               # 19
    J0b, Fb, resb, Rb = part2(26)
    print("  same values at s = 0 with precision s^26:", np.array_equal(R, Rb))           # True

    print("Part 3: control families")
    PS.N = 22
    Fo = {m: PS.const(int(c.c[0])) for m, c in F.items()}         # the sextic at o
    s = PS.const(0, 1)
    X = {(1, 0, 0): PS.const(1), (0, 1, 0): s, (0, 0, 1): s * s}   # X + sY + s^2 Z
    Y = {(0, 1, 0): PS.const(1), (0, 0, 1): 3 * s}                # Y + 3sZ
    Z = {(0, 0, 1): PS.const(1)}

    def power(P, e):
        out = {(0, 0, 0): PS.const(1)}
        for _ in range(e):
            out = pmul(out, P)
        return out

    F1 = {}
    for (i, j, k), c in Fo.items():
        F1 = padd(F1, {m: v * c for m, v in pmul(pmul(power(X, i), power(Y, j)), power(Z, k)).items()})
    R1 = Residues(F1).derivative_rows()
    print("  F_o(X + sY + s^2 Z, Y + 3sZ, Z): v_j = 0 for 1 <= j <= 21:", not R1[1:].any())      # True
    one_s = PS.const(1, 1)
    F2 = {}
    for (i, j, k), c in Fo.items():
        t = c
        for _ in range(i):
            t = t * one_s
        F2[(i, j, k)] = t
    R2 = Residues(F2).derivative_rows()
    print("  F_o((1+s)X, Y, Z): v_j = (-1)^j v_0 for 1 <= j <= 21:",
          all(np.array_equal(R2[j] % p, ((-1) ** j * R2[0]) % p) for j in range(22)))        # True
