"""Numerical checks and figures for the disputed-vortex transit-time analysis.
Run from the project root:  python3 analysis.py
Writes Figures/Structure.pdf, Figures/Decision.pdf and Supplementary/analysis_results.json."""
from pathlib import Path
for folder in ('Figures','Supplementary'):
    Path(folder).mkdir(exist_ok=True)
import json, numpy as np
from scipy import integrate, stats, optimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, INK, GREY = "#006E71", "#AC421D", "#193348", "#879EAD"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
GX, GW = np.polynomial.legendre.leggauss(600)
res = {}

def branch(b, s, al, x):
    """Height y of the streamline psi_s = b at abscissa x (bisection; psi is increasing in y)."""
    lo = np.full_like(x, -1.5); hi = np.full_like(x, 1.5)
    for _ in range(70):
        y = (lo + hi) / 2
        z = y + s * al * np.maximum(1 - x * x - y * y, 0) ** 4 - b
        lo = np.where(z < 0, y, lo); hi = np.where(z >= 0, y, hi)
    return (lo + hi) / 2

def T(b, s, al):
    """Transit time across the unit disk, Eq. (time); x = d sin(theta) removes the endpoint slope."""
    d = np.sqrt(1 - b * b); th = GX * np.pi / 2; w = GW * np.pi / 2
    x = d * np.sin(th); y = branch(b, s, al, x)
    u = 1 - 8 * s * al * y * np.maximum(1 - x * x - y * y, 0) ** 3
    assert u.min() > 0
    return float(np.sum(w * d * np.cos(th) / u))

def delta(b, al):
    return T(b, 1, al) - T(b, -1, al)

# 1. values quoted for Fig. 1
res["fig1"] = {"T(0)": T(0, 1, .25), "T+(0.4)": T(.4, 1, .25), "T-(0.4)": T(.4, -1, .25)}

# 2. exact identities: reflection, area sum rule, angular-momentum moment
gb, gw = np.polynomial.legendre.leggauss(240)
ident = []
for al in (.05, .25, .4):
    for s in (1, -1):
        Ts = np.array([T(b, s, al) for b in gb])
        ident.append({"alpha": al, "s": s,
                      "max|T_s(b)-T_-s(-b)|": max(abs(T(b, s, al) - T(-b, -s, al)) for b in (.15, .4, .8)),
                      "int T db - pi": float(np.sum(gw * Ts) - np.pi),
                      "int b T db": float(np.sum(gw * gb * Ts)), "s*alpha*pi/5": s * al * np.pi / 5})
res["identities"] = ident

# 3. exact optimum of the contrast
opt = []
for al in (.01, .05, .25, .4):
    r = optimize.minimize_scalar(lambda b: -delta(b, al), bounds=(.05, .9), method="bounded",
                                 options={"xatol": 1e-10})
    opt.append({"alpha": al, "b_opt": r.x, "contrast_opt": -r.fun,
                "first_order_at_1/sqrt8": 512 / 35 * al * 8 ** -.5 * (7 / 8) ** 3.5})
res["optimum"] = opt

# 4. Abel inversion of exterior delays
PH, PW = np.polynomial.legendre.leggauss(120)
def recon(r, al, mirror=True, s=1):
    ph = (PH + 1) * np.pi / 4; w = PW * np.pi / 4; m = 1 - r * r
    b = np.sqrt(r * r + m * np.sin(ph) ** 2)
    if mirror: tau = np.array([(T(x, s, al) - T(-x, s, al)) / 2 for x in b])
    else:      tau = np.array([T(x, s, al) - 2 * np.sqrt(1 - x * x) for x in b])
    return float(np.sum(w * tau * np.sqrt(m) * np.cos(ph) / b) / np.pi)
rs = np.array([1e-4, .2, .4, .6, .8])
res["abel"] = [{"alpha": al,
                "max_rel_err_mirror": max(abs(recon(r, al) - al * (1 - r * r) ** 4) for r in rs) / al,
                "max_rel_err_single": max(abs(recon(r, al, False) - al * (1 - r * r) ** 4) for r in rs) / al}
               for al in (.0125, .025, .05, .1, .25)]

# 5. design efficiencies per track (uniform passive seeding versus targeted release)
def eff(al):
    D = np.array([delta(b, al) for b in gb]); m = np.sum(gw * D * D) / 2
    Dmax = max(o["contrast_opt"] for o in opt if o["alpha"] == al) if any(o["alpha"] == al for o in opt) else None
    mom = (np.sum(gw * gb * D) / 2) ** 2 / (1 / 3)
    return m, mom, Dmax
weak = lambda f: integrate.quad(f, 0, 1)[0]
c = 1.0
m2 = weak(lambda b: (b * (1 - b * b) ** 3.5) ** 2); m1 = weak(lambda b: b * b * (1 - b * b) ** 3.5)
pk = (8 ** -.5 * (7 / 8) ** 3.5) ** 2
res["efficiency_weak_swirl"] = {"matched_passive/targeted": m2 / pk, "moment_passive/targeted": m1 ** 2 * 3 / pk}
e = {}
for al in (.05, .25):
    m, mom, Dmax = eff(al); e[str(al)] = {"matched_passive/targeted": m / Dmax ** 2, "moment_passive/targeted": mom / Dmax ** 2}
res["efficiency_finite"] = e

# 6. Monte Carlo of the model-free angular-momentum estimator
rng = np.random.default_rng(7); al = .25; N = 4000; sig = .2
bb = rng.uniform(-1, 1, N)
tt = np.array([T(b, 1, al) for b in bb]) + sig * rng.standard_normal(N)
est = 4 * (bb * (tt - 2 * np.sqrt(1 - bb * bb)))
res["moment_estimator"] = {"alpha": al, "N": N, "sigma_T": sig, "L_true": 2 * al * np.pi / 5,
                           "L_hat": float(est.mean()), "std_err": float(est.std(ddof=1) / np.sqrt(N))}

# 7. decision value and information for one Gaussian timing record
Phi = stats.norm.cdf
def dR(dp, cA):
    lam = np.log((1 - cA) / cA); dp = np.maximum(dp, 1e-12)
    return cA * Phi(dp / 2 - lam / dp) - (1 - cA) * Phi(-dp / 2 - lam / dp)
def MI(dp):
    if dp == 0: return 0.0
    f = lambda z: np.logaddexp(0, -(dp * dp / 2 + dp * z)) * stats.norm.pdf(z)
    return np.log(2) - integrate.quad(f, -12, 12)[0]
z = rng.standard_normal(2_000_000); chk = []
for dp, cA in ((1., .1), (3., .1), (2., .25)):
    L = dp * dp / 2 + dp * z; p = 1 / (1 + np.exp(L))          # posterior of the wrong sign
    chk.append({"dprime": dp, "cA": cA, "closed_form": float(dR(dp, cA)),
                "monte_carlo": float(cA - np.mean(np.minimum(cA, np.minimum(p, 1 - p)))), "MI_nats": MI(dp)})
res["decision_value"] = chk
res["rank_reversal_cA_0.1"] = {"value_ratio_d3_over_d1": float(dR(3., .1) / dR(1., .1)), "info_ratio_d3_over_d1": MI(3.) / MI(1.)}

# 8. frame-index channel with repeated releases
fr = []
for ratio in (.2, .5, .8):
    ph = rng.uniform(0, 1, (400000, 6)); hit = ph < ratio          # a frame falls between the two exits
    first = np.where(hit.any(1), hit.argmax(1) + 1, np.nan)
    fr.append({"delta/h": ratio, "P(resolved by n=1,2,4) MC": [float(hit[:, :n].any(1).mean()) for n in (1, 2, 4)],
               "theory": [1 - (1 - ratio) ** n for n in (1, 2, 4)]})
ph = rng.uniform(0, 1, (200000, 200)) < .2
res["frames"] = fr; res["mean_tracks_to_resolve_delta/h=0.2"] = float((ph.argmax(1) + 1).mean())

json.dump(res, open("Supplementary/analysis_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# ---------------- figures ----------------
bs = np.linspace(-.985, .985, 161)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))
a = ax[0]
for al, ls in ((.05, "-"), (.25, "--"), (.4, ":")):
    a.plot(bs, [delta(b, al) / al for b in bs], ls, color=TEAL, lw=1.4, label=fr"$\alpha={al}$")
a.plot(bs, 512 / 35 * bs * (1 - bs * bs) ** 3.5, color=ORANGE, lw=.9, label="first order")
for o in opt[1:]: a.plot(o["b_opt"], o["contrast_opt"] / o["alpha"], "o", ms=3, color=INK)
a.axhline(0, color=GREY, lw=.5); a.set_xlabel("entry height $b$"); a.set_ylabel(r"$(T_+-T_-)/\alpha$")
a.legend(frameon=False, fontsize=6.5, loc="upper left"); a.set_title("A  Timing contrast", loc="left", fontweight="bold", fontsize=8)
a = ax[1]
a.plot(bs, 2 * np.sqrt(1 - bs * bs), color=GREY, lw=.9, label="no core")
a.plot(bs, [T(b, 1, .25) for b in bs], color=TEAL, lw=1.4, label="CCW")
a.plot(bs, [T(b, -1, .25) for b in bs], "--", color=ORANGE, lw=1.4, label="CW")
a.set_xlabel("entry height $b$"); a.set_ylabel("transit time $T_s(b)$")
a.legend(frameon=False, fontsize=6.5); a.set_title("B  Equal areas, opposite moments", loc="left", fontweight="bold", fontsize=8)
a = ax[2]
rr = np.linspace(1e-3, .97, 25)
a.plot(rr, (1 - rr * rr) ** 4, color=INK, lw=1, label="true profile")
a.plot(rr, [recon(r, .05) / .05 for r in rr], "o", ms=2.6, color=TEAL, label=r"mirror pairs, $\alpha=0.05$")
a.plot(rr, [recon(r, .25) / .25 for r in rr], "s", ms=2.4, mfc="none", color=ORANGE, label=r"mirror pairs, $\alpha=0.25$")
a.plot(rr, [recon(r, .05, False) / .05 for r in rr], "x", ms=2.6, color=GREY, label=r"single side, $\alpha=0.05$")
a.set_xlabel("radius $r$"); a.set_ylabel(r"recovered $\psi'/(s\alpha)$")
a.legend(frameon=False, fontsize=6); a.set_title("C  Abel inversion of delays", loc="left", fontweight="bold", fontsize=8)
fig.tight_layout(w_pad=1.2); fig.savefig("Figures/Structure.pdf"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
a = ax[0]; dps = np.linspace(0, 6, 241)
a.plot(dps, [MI(d) / np.log(2) for d in dps], color=INK, lw=1, label="information gain / ln 2")
for cA, ls in ((.25, "-"), (.1, "--"), (.02, ":")):
    a.plot(dps, dR(dps, cA) / cA, ls, color=TEAL, lw=1.4, label=fr"decision value / $c_A$,  $c_A={cA}$")
a.set_xlabel(r"timing separation $d'=\delta/\sigma_T$"); a.set_ylabel("fraction of maximum")
a.legend(frameon=False, fontsize=6.5, loc="lower right"); a.set_title("A  One Gaussian timing record", loc="left", fontweight="bold", fontsize=8)
a = ax[1]; x = np.linspace(0, 1.5, 151)
for n, ls in ((1, "-"), (2, "--"), (4, ":")):
    a.plot(x, 1 - (1 - np.minimum(1, x)) ** n, ls, color=ORANGE, lw=1.4, label=f"{n} track" + ("s" if n > 1 else ""))
for f in fr:
    a.plot([f["delta/h"]] * 3, f["P(resolved by n=1,2,4) MC"], "o", ms=3, color=INK)
a.set_xlabel(r"timing difference in frame periods, $\delta/h$"); a.set_ylabel("probability sign is resolved")
a.legend(frameon=False, fontsize=6.5, loc="lower right"); a.set_title("B  First-frame index, repeated tracks", loc="left", fontweight="bold", fontsize=8)
fig.tight_layout(w_pad=1.5); fig.savefig("Figures/Decision.pdf"); plt.close(fig)
