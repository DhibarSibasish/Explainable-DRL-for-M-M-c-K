"""Exp 8 (second revision, AE comments 1.3 and 1.5).

(a) Evaluates every DQN seed on all ten common replications (reps 5-9 are added to the
    reps 0-4 of exp4), so that the DQN and the classical controllers share the same
    sample paths in Table 7.
(b) Paired differences DQN - controller on common random numbers (Table 7, Panel B),
    with a 95% interval from the two-way crossed (seed x replication) random-effects
    variance estimator and Satterthwaite degrees of freedom.
(c) Sensitivity to the rate statistic: certainty-equivalent DP and the plug-in regime
    controller evaluated with the unbiased statistic (M-1)/S_M = (M-1)/M * lam_hat
    on the same replications.

Run after exp4_eval.py:  python exp8_round2.py   -> results/exp8_round2.json
"""
import json
import pickle
from multiprocessing import Pool
import numpy as np
from scipy import stats
from extended import Sim
from policies import load_agent

D = pickle.load(open("results/exp3_dqn.pkl", "rb"))
P0, HP = D["p"], D["hp"]
CTRL = pickle.load(open("results/controllers.pkl", "rb"))
AGENTS = {r["seed"]: load_agent(P0, HP, r["final"], seed=r["seed"]) for r in D["runs"]}
E4 = json.load(open("results/exp4.json"))
SCEN = ["S0_train", "S1_fast_switch", "S2_demand_shock", "S3_service_degr", "S4_server_fail"]
REPS, T_END = 10, 10000.0
FAC = (P0["M"] - 1) / P0["M"]          # (M-1)/S_M = FAC * (M/S_M)


def scen(name):                        # identical to exp4_eval.scen
    p = dict(P0); fail = None
    if name == "S1_fast_switch":
        p["gam"] = (0.2, 0.2)
    elif name == "S2_demand_shock":
        p["lams"] = (4.0, 12.0)
    elif name == "S3_service_degr":
        p["mu"] = 0.8
    elif name == "S4_server_fail":
        fail = (0.02, 0.1, 3)
    return p, fail


def ce_dp_unb(s, j, lh, z):
    return CTRL.ce_dp(s, j, FAC * lh, z)


def plugin_unb(s, j, lh, z):
    return CTRL.plugin(s, j, FAC * lh, z)


POL = {"ce_dp_unb": ce_dp_unb, "plugin_unb": plugin_unb}


def job(args):
    sc, pol, rep = args
    p, fail = scen(sc)
    f = AGENTS[int(pol[3:])].act_greedy if pol.startswith("dqn") else POL[pol]
    r = Sim(p, seed=10_000 + rep, fail=fail).run(f, T_END)
    return dict(scen=sc, policy=pol, rep=rep, g=r["g"], PB=r["PB"], L=r["L"])


def crossed_ci(Dm, level=0.95):
    """Mean and half-width for the grand mean of a K x R table of paired differences
    with crossed random seed and replication effects (ANOVA estimator, Satterthwaite df)."""
    K, R = Dm.shape
    m = Dm.mean(); a = Dm.mean(1); b = Dm.mean(0)
    msa = R * ((a - m) ** 2).sum() / (K - 1)
    msb = K * ((b - m) ** 2).sum() / (R - 1)
    res = Dm - a[:, None] - b[None, :] + m
    mse = (res ** 2).sum() / ((K - 1) * (R - 1))
    comb = msa + msb - mse
    if comb <= 0:                      # guard; does not occur in these data
        comb = max(msa, msb)
    df = comb ** 2 / (msa ** 2 / (K - 1) + msb ** 2 / (R - 1) + mse ** 2 / ((K - 1) * (R - 1)))
    hw = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(comb / (K * R))
    seed_hw = stats.t.ppf(0.5 + level / 2, K - 1) * a.std(ddof=1) / np.sqrt(K)
    return dict(m=float(m), hw=float(hw), df=float(df), seed_hw=float(seed_hw))


if __name__ == "__main__":
    jobs = [(sc, f"dqn{sd}", rep) for sc in SCEN for sd in sorted(AGENTS) for rep in range(5, REPS)]
    jobs += [(sc, pol, rep) for sc in SCEN for pol in POL for rep in range(REPS)]
    with Pool(2) as pl:
        new = pl.map(job, jobs, chunksize=4)
    sim = E4["sim"] + new
    G = {(r["scen"], r["policy"], r["rep"]): r["g"] for r in sim}
    seeds = sorted(AGENTS)
    out = dict(new_runs=new, scen={})
    for sc in SCEN:
        row = {}
        Gd = np.array([[G[(sc, f"dqn{k}", r)] for r in range(REPS)] for k in seeds])    # K x 10
        for nrep in (5, 10):
            sm = Gd[:, :nrep].mean(1)
            row[f"dqn_{nrep}reps"] = dict(m=float(sm.mean()),
                                          hw=float(stats.t.ppf(.975, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm))),
                                          seeds=sm.tolist())
        for pol in ["fcfs", "blind", "cls", "robust_pol", "ce_dp", "plugin", "oracle", "ce_dp_unb", "plugin_unb"]:
            v = np.array([G[(sc, pol, r)] for r in range(REPS)])
            row[pol] = dict(m=float(v.mean()), hw=float(stats.t.ppf(.975, REPS - 1) * v.std(ddof=1) / np.sqrt(REPS)))
        for pol in ["cls", "ce_dp", "plugin", "ce_dp_unb"]:
            x = np.array([G[(sc, pol, r)] for r in range(REPS)])
            for nrep in (5, 10):
                row[f"dqn_minus_{pol}_{nrep}reps"] = crossed_ci(Gd[:, :nrep] - x[None, :nrep])
        for pol in ["ce_dp", "plugin"]:
            d = np.array([G[(sc, f"{pol}_unb", r)] - G[(sc, pol, r)] for r in range(REPS)])
            row[f"{pol}_unb_minus_orig"] = dict(m=float(d.mean()),
                                                hw=float(stats.t.ppf(.975, REPS - 1) * d.std(ddof=1) / np.sqrt(REPS)))
        out["scen"][sc] = row
    json.dump(out, open("results/exp8_round2.json", "w"), indent=1, default=float)
    fmt = lambda d: f"{d['m']:+.2f}±{d['hw']:.2f}"
    for sc in SCEN:
        r = out["scen"][sc]
        print(sc)
        print("  DQN 5 reps %.2f±%.2f | 10 reps %.2f±%.2f" % (r["dqn_5reps"]["m"], r["dqn_5reps"]["hw"],
                                                            r["dqn_10reps"]["m"], r["dqn_10reps"]["hw"]))
        for pol in ["cls", "ce_dp", "plugin", "ce_dp_unb"]:
            a, b = r[f"dqn_minus_{pol}_5reps"], r[f"dqn_minus_{pol}_10reps"]
            print(f"  DQN-{pol:10s} 5reps {fmt(a)} (seed-only ±{a['seed_hw']:.2f}) | 10reps {fmt(b)} "
                  f"(seed-only ±{b['seed_hw']:.2f}, df={b['df']:.1f})")
        print("  CE-DP orig %.2f, unbiased %.2f, diff %s | plug-in orig %.2f, unbiased %.2f, diff %s" % (
            r["ce_dp"]["m"], r["ce_dp_unb"]["m"], fmt(r["ce_dp_unb_minus_orig"]),
            r["plugin"]["m"], r["plugin_unb"]["m"], fmt(r["plugin_unb_minus_orig"])))
