#!/usr/bin/env python
"""Run every experiment; write results/ (CSV, JSON), reports/figures/ and reports/RESULTS.md.

Usage: python scripts/run_all.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from mms.calibration import fit_fill_intensity, simulate_fill_data
from mms.metrics import ce_standard_error, summarize
from mms.model import (AvellanedaStoikov, GLFTAsymptotic, GLFTExact, MarketParams, Shifted, Symmetric,
                       as_reservation_price)
from mms.plots import AQUA, BLUE, GRAY, INK, MUTED, ORANGE, VIOLET, plt, save
from mms.simulate import simulate

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "reports" / "figures"
PAPER = {  # Avellaneda & Stoikov (2008), Tables 1-3 (1000 simulations each)
    0.1: {"Inventory": (1.29, 62.94, 5.89, 0.10, 2.80), "Symmetric": (1.29, 67.21, 13.43, -0.018, 8.66)},
    0.01: {"Inventory": (1.33, 66.78, 8.76, -0.02, 4.70), "Symmetric": (1.33, 67.36, 13.40, -0.31, 8.65)},
    0.5: {"Inventory": (1.15, 33.92, 4.72, -0.02, 1.88), "Symmetric": (1.15, 66.20, 14.53, 0.25, 9.06)},
}


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.get(c, "{:.2f}").format(v) if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def sym_spread(g, p):
    return 2 / g * np.log1p(g / p.k)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer paths (for a fast smoke run)")
    args = ap.parse_args(argv)
    N = 2000 if args.quick else 10000
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    P = MarketParams()                      # paper's parameters, dt = 0.005
    PC = P.with_(dt=0.001)                  # finer grid, closer to the continuous-time model
    out, md = {}, []

    # ---- E1: replication of the paper's Tables 1-3 ---------------------------------
    rep = []
    for g in (0.01, 0.1, 0.5):
        strategies = {"Inventory (time-varying spread)": AvellanedaStoikov(g, P, True),
                      "Inventory (constant spread)": AvellanedaStoikov(g, P, False),
                      "Symmetric": Symmetric(sym_spread(g, P))}
        for name, st in strategies.items():
            s = summarize(simulate(st, P, 1000, seed=2008), g)
            paper = PAPER[g]["Symmetric" if name == "Symmetric" else "Inventory"]
            rep.append({"gamma": g, "strategy": name, "avg_spread": s["avg_spread"],
                        "profit": s["mean_pnl"], "paper_profit": paper[1], "std_profit": s["std_pnl"],
                        "paper_std_profit": paper[2], "std_final_q": s["std_final_q"], "paper_std_final_q": paper[4],
                        "se_profit": s["se_mean_pnl"], "crossed_frac": s["crossed_frac"]})
    write_csv(rep, RES / "e1_replication.csv")
    out["replication"] = rep

    # Theoretical expected profit of the symmetric strategy: 2 * n * p(delta) * delta.
    out["symmetric_theory"] = {g: float(2 * P.n_steps * P.A * np.exp(-P.k * sym_spread(g, P) / 2) * P.dt * sym_spread(g, P) / 2)
                               for g in (0.01, 0.1, 0.5)}

    # ---- E2: exact optimum vs approximations across risk aversion -----------------
    gammas = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    e2 = []
    for g in gammas:
        exact = GLFTExact(g, PC, Q=30)
        strategies = {"GLFT exact": exact, "Avellaneda-Stoikov": AvellanedaStoikov(g, PC),
                      "GLFT closed-form": GLFTAsymptotic(g, PC), "Symmetric": Symmetric(sym_spread(g, PC))}
        for name, st in strategies.items():
            r = simulate(st, PC, N, seed=11, mid="gaussian")
            s = summarize(r, g)
            e2.append({"gamma": g, "strategy": name, "ce_mean_var": s["ce_mean_var"], "certainty_equiv": s["certainty_equiv"],
                       "ce_se": ce_standard_error(r.pnl, g, n_boot=200), "mean_pnl": s["mean_pnl"],
                       "std_pnl": s["std_pnl"], "std_final_q": s["std_final_q"], "avg_spread": s["avg_spread"],
                       "crossed_frac": s["crossed_frac"], "analytic_optimum_ce": exact.certainty_equivalent()})
    write_csv(e2, RES / "e2_exact_vs_approx.csv")
    out["exact_vs_approx"] = e2

    # ---- E3: risk/return frontier -----------------------------------------------
    e3 = []
    for g in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        for name, st in {"GLFT exact": GLFTExact(g, PC, Q=30), "Avellaneda-Stoikov": AvellanedaStoikov(g, PC)}.items():
            s = summarize(simulate(st, PC, N // 2, seed=13, mid="gaussian"), g)
            e3.append({"strategy": name, "param": g, "mean_pnl": s["mean_pnl"], "std_pnl": s["std_pnl"]})
    for spread in np.linspace(0.8, 3.0, 9):
        s = summarize(simulate(Symmetric(spread), PC, N // 2, seed=13, mid="gaussian"), 0.1)
        e3.append({"strategy": "Symmetric", "param": float(spread), "mean_pnl": s["mean_pnl"], "std_pnl": s["std_pnl"]})
    write_csv(e3, RES / "e3_frontier.csv")

    # ---- E4: adverse selection ----------------------------------------------------
    g = 0.1
    e4 = []
    for eta in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]:
        base = GLFTExact(g, PC, Q=30)
        for name, st in {"GLFT exact (ignores adverse selection)": base,
                         "GLFT exact, quotes widened by eta": Shifted(base, eta),
                         "Symmetric": Symmetric(sym_spread(g, PC))}.items():
            r = simulate(st, PC, N // 2, seed=17, mid="gaussian", adverse=eta)
            s = summarize(r, g)
            e4.append({"eta": eta, "strategy": name, "certainty_equiv": s["certainty_equiv"],
                       "mean_pnl": s["mean_pnl"], "std_pnl": s["std_pnl"], "trades": s["mean_trades"]})
    write_csv(e4, RES / "e4_adverse_selection.csv")

    # ---- E5: calibration and the cost of estimation error -------------------------
    e5 = []
    true_exact = GLFTExact(g, P, Q=30)
    ce_true = summarize(simulate(true_exact, P, 4000, seed=19), g)["certainty_equiv"]
    for n_obs in [1_000, 3_000, 10_000, 30_000, 100_000, 300_000]:
        ks, As, ces = [], [], []
        for rep_i in range(10 if args.quick else 30):
            fit = fit_fill_intensity(*simulate_fill_data(n_obs, P.A, P.k, P.dt, seed=1000 + rep_i), P.dt)
            ks.append(fit.k)
            As.append(fit.A)
            if rep_i < (5 if args.quick else 15):
                est = GLFTExact(g, P.with_(A=fit.A, k=fit.k), Q=30)
                ces.append(summarize(simulate(est, P, 4000, seed=19, true_A=P.A, true_k=P.k), g)["certainty_equiv"])
        e5.append({"n_obs": n_obs, "k_rmse": float(np.sqrt(np.mean((np.array(ks) - P.k) ** 2))),
                   "A_rel_rmse": float(np.sqrt(np.mean((np.array(As) / P.A - 1) ** 2))),
                   "mean_ce": float(np.mean(ces)), "ce_loss_vs_true_params": float(ce_true - np.mean(ces)),
                   "worst_ce_loss": float(ce_true - np.min(ces))})
    write_csv(e5, RES / "e5_calibration.csv")
    out["calibration_ce_true_params"] = ce_true

    # ---- E6: misspecified volatility ----------------------------------------------
    e6 = []
    for sig_hat in [1.0, 1.5, 2.0, 3.0, 4.0]:
        st = GLFTExact(g, PC.with_(sigma=sig_hat), Q=30)
        s = summarize(simulate(st, PC, N // 2, seed=23, mid="gaussian", true_sigma=PC.sigma), g)
        e6.append({"assumed_sigma": sig_hat, "true_sigma": PC.sigma, "certainty_equiv": s["certainty_equiv"],
                   "mean_pnl": s["mean_pnl"], "std_pnl": s["std_pnl"], "std_final_q": s["std_final_q"]})
    write_csv(e6, RES / "e6_sigma_misspecification.csv")

    # ---- E7: time-step convergence to the analytic value ----------------------------
    e7 = []
    for dt in [0.01, 0.005, 0.002, 0.001, 0.0005]:
        pp = P.with_(dt=dt)
        st = GLFTExact(g, pp, Q=30)
        r = simulate(st, pp, N // 2, seed=29, mid="gaussian")
        e7.append({"dt": dt, "simulated_ce": summarize(r, g)["certainty_equiv"], "ce_se": ce_standard_error(r.pnl, g, 200),
                   "analytic_ce": st.certainty_equivalent()})
    write_csv(e7, RES / "e7_dt_convergence.csv")

    # ---------------------------- figures ----------------------------
    # f1: one path, AS gamma = 0.1
    st = AvellanedaStoikov(0.1, P)
    r = simulate(st, P, 1, seed=5, record=True)
    rp = r.paths
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    ax.plot(rp["t"], rp["mid"], color=INK, lw=1.2, label="Mid price")
    ax.plot(rp["t"], rp["ask"], color=ORANGE, lw=1, label="Ask")
    ax.plot(rp["t"], rp["bid"], color=BLUE, lw=1, label="Bid")
    ax.plot(rp["t"], as_reservation_price(rp["mid"], rp["q"], rp["t"], 0.1, P.sigma, P.T), color=GRAY, lw=1, ls="--",
            label="Reservation price")
    ax.set_ylabel("Price")
    ax.set_title("One simulated day, Avellaneda-Stoikov quotes (γ = 0.1)")
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    ax2.step(rp["t"], rp["q"], where="post", color=VIOLET)
    ax2.axhline(0, color=INK, lw=0.6)
    ax2.set_ylabel("Inventory")
    ax2.set_xlabel("Time (fraction of day)")
    save(fig, FIG / "fig1_sample_path.png")

    # f2: P&L distributions gamma = 0.1
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(20, 110, 70)
    for st, col in [(Symmetric(sym_spread(0.1, P)), GRAY), (AvellanedaStoikov(0.1, P), BLUE), (GLFTExact(0.1, P), ORANGE)]:
        pnl = simulate(st, P, N, seed=31).pnl
        ax.hist(pnl, bins=bins, histtype="step", lw=1.8, color=col,
                label=f"{st.name}: mean {pnl.mean():.1f}, sd {pnl.std():.1f}")
    ax.set_xlabel("Terminal P&L")
    ax.set_ylabel("Paths")
    ax.set_title(f"P&L distribution over {N:,} simulated days (γ = 0.1)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, FIG / "fig2_pnl_distribution.png")

    # f3: certainty equivalent vs gamma
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, col, ls, lw in [("GLFT exact", ORANGE, "-", 3.0), ("GLFT closed-form", AQUA, "--", 1.4),
                              ("Avellaneda-Stoikov", BLUE, "-", 1.6), ("Symmetric", GRAY, "-", 1.4)]:
        rows = [x for x in e2 if x["strategy"] == name]
        label = name + (" (below 0 at γ = 1; axis clipped)" if name == "Symmetric" else "")
        ax.plot([x["gamma"] for x in rows], [x["ce_mean_var"] for x in rows], color=col, ls=ls, lw=lw, marker="o", ms=5, label=label)
    rows = [x for x in e2 if x["strategy"] == "GLFT exact"]
    ax.plot([x["gamma"] for x in rows], [x["analytic_optimum_ce"] for x in rows], color=INK, ls=":", lw=1.2,
            label="Analytic optimum (theory)")
    ax.set_xscale("log")
    ax.set_ylim(0, 72)
    ax.set_xlabel("Risk aversion γ (log scale)")
    ax.set_ylabel("Mean − (γ/2)·Var of P&L")
    ax.set_title("Risk-adjusted P&L: the paper's approximation falls behind as γ rises")
    ax.legend(fontsize=8)
    save(fig, FIG / "fig3_certainty_equivalent.png")

    # f4: frontier
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for name, col in [("GLFT exact", ORANGE), ("Avellaneda-Stoikov", BLUE), ("Symmetric", GRAY)]:
        rows = [x for x in e3 if x["strategy"] == name]
        ax.plot([x["std_pnl"] for x in rows], [x["mean_pnl"] for x in rows], marker="o", ms=5, color=col, label=name)
    ax.set_xlabel("Std of terminal P&L")
    ax.set_ylabel("Mean terminal P&L")
    ax.set_title("Risk/return trade-off (each point = one γ or spread)")
    ax.legend()
    save(fig, FIG / "fig4_frontier.png")

    # f5: quotes vs inventory at t = 0
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    qs = np.arange(-6, 7)
    for ax, g in zip(axes, (0.1, 0.5)):
        b, a = AvellanedaStoikov(g, P).quotes(np.full(len(qs), 100.0), qs, 0.0)
        ax.plot(qs, a - 100, color=BLUE, marker="o", ms=4, label="A-S ask depth")
        ax.plot(qs, 100 - b, color=BLUE, marker="s", ms=4, ls="--", label="A-S bid depth")
        db, da = GLFTExact(g, P, Q=30).deltas(qs, 0.0)
        ax.plot(qs, da, color=ORANGE, marker="o", ms=4, label="Exact ask depth")
        ax.plot(qs, db, color=ORANGE, marker="s", ms=4, ls="--", label="Exact bid depth")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f"γ = {g}: quote distance from mid at t = 0")
        ax.set_xlabel("Inventory q")
    axes[0].set_ylabel("Depth (negative = quote crosses the mid)")
    axes[0].legend(fontsize=8)
    save(fig, FIG / "fig5_quotes_vs_inventory.png")

    # f6: adverse selection
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, col in [("GLFT exact (ignores adverse selection)", ORANGE), ("GLFT exact, quotes widened by eta", AQUA), ("Symmetric", GRAY)]:
        rows = [x for x in e4 if x["strategy"] == name]
        ax.plot([x["eta"] for x in rows], [x["certainty_equiv"] for x in rows], marker="o", ms=5, color=col, label=name)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Adverse price move after each fill (η)")
    ax.set_ylabel("Certainty equivalent (γ = 0.1)")
    ax.set_title("Adverse selection: informed order flow erodes the edge")
    ax.legend(fontsize=8)
    save(fig, FIG / "fig6_adverse_selection.png")

    # f7: calibration
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax.loglog([x["n_obs"] for x in e5], [x["k_rmse"] for x in e5], marker="o", color=BLUE)
    ax.set_xlabel("Quote observations used to estimate λ(δ)")
    ax.set_ylabel("RMSE of estimated k")
    ax.set_title("Estimating the fill curve (MLE)")
    ax2.semilogx([x["n_obs"] for x in e5], [x["ce_loss_vs_true_params"] for x in e5], marker="o", color=ORANGE, label="Mean loss")
    ax2.semilogx([x["n_obs"] for x in e5], [x["worst_ce_loss"] for x in e5], marker="o", color=GRAY, label="Worst case")
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.set_xlabel("Quote observations")
    ax2.set_ylabel("CE lost vs knowing true A, k")
    ax2.set_title("Cost of estimation error")
    ax2.legend()
    save(fig, FIG / "fig7_calibration.png")

    # f8: dt convergence
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.errorbar([x["dt"] for x in e7], [x["simulated_ce"] for x in e7], yerr=[1.96 * x["ce_se"] for x in e7],
                marker="o", color=ORANGE, capsize=3, label="Simulated (95% CI)")
    ax.axhline(e7[0]["analytic_ce"], color=INK, ls=":", label=f"Analytic value {e7[0]['analytic_ce']:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Simulation time step dt (log scale)")
    ax.set_ylabel("Certainty equivalent")
    ax.set_title("Simulator converges to the analytic optimum as dt → 0 (γ = 0.1)")
    ax.legend()
    save(fig, FIG / "fig8_dt_convergence.png")

    # ---------------------------- report ----------------------------
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["n_paths_main"] = N
    (RES / "summary.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    md += ["# Results (auto-generated by `scripts/run_all.py`; do not edit by hand)", "",
           f"Parameters: s0={P.s0}, T={P.T}, σ={P.sigma}, A={P.A}, k={P.k}. Paper grid dt={P.dt}; "
           f"'continuous' experiments use dt={PC.dt} and Gaussian mid moves. Main experiments use {N:,} paths.", "",
           "## E1. Replication of Avellaneda & Stoikov (2008), Tables 1-3 (1,000 paths, dt = 0.005, binomial mid)", "",
           md_table(rep, ["gamma", "strategy", "avg_spread", "profit", "paper_profit", "se_profit", "std_profit",
                          "paper_std_profit", "std_final_q", "paper_std_final_q", "crossed_frac"],
                    {"gamma": "{:g}", "crossed_frac": "{:.1%}"}), "",
           "Theoretical expected profit of the symmetric strategy (2·n·λ(δ)dt·δ): " +
           ", ".join(f"γ={g}: {v:.2f}" for g, v in out["symmetric_theory"].items()), "",
           "## E2. Exact optimum vs approximations", "",
           "`ce_mean_var` = mean − (γ/2)·variance; `certainty_equiv` = empirical −(1/γ)·ln mean(exp(−γ·P&L)), which is "
           "biased upward in finite samples when γ·std(P&L) ≫ 1 (γ ≥ 0.5 here).", "",
           md_table(e2, ["gamma", "strategy", "ce_mean_var", "certainty_equiv", "ce_se", "analytic_optimum_ce", "mean_pnl", "std_pnl",
                         "std_final_q", "avg_spread", "crossed_frac"], {"gamma": "{:g}", "crossed_frac": "{:.1%}"}), "",
           "## E3. Frontier", "", md_table(e3, ["strategy", "param", "mean_pnl", "std_pnl"], {"param": "{:g}"}), "",
           "## E4. Adverse selection (γ = 0.1)", "",
           md_table(e4, ["eta", "strategy", "certainty_equiv", "mean_pnl", "std_pnl", "trades"], {"eta": "{:g}", "trades": "{:.0f}"}), "",
           f"## E5. Calibration (γ = 0.1; CE with true parameters = {ce_true:.2f})", "",
           md_table(e5, ["n_obs", "k_rmse", "A_rel_rmse", "mean_ce", "ce_loss_vs_true_params", "worst_ce_loss"],
                    {"k_rmse": "{:.3f}", "A_rel_rmse": "{:.1%}"}), "",
           "## E6. Misspecified volatility (true σ = 2, γ = 0.1)", "",
           md_table(e6, ["assumed_sigma", "certainty_equiv", "mean_pnl", "std_pnl", "std_final_q"], {"assumed_sigma": "{:g}"}), "",
           "## E7. Time-step convergence (γ = 0.1)", "",
           md_table(e7, ["dt", "simulated_ce", "ce_se", "analytic_ce"], {"dt": "{:g}"}), "",
           f"_Runtime: {out['runtime_seconds']} s._"]
    (ROOT / "reports" / "RESULTS.md").write_text("\n".join(md) + "\n")
    print((ROOT / "reports" / "RESULTS.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
