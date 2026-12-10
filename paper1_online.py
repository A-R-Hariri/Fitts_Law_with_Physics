import os
from os.path import join, isdir
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import PoissonBayesMixedGLM, BinomialBayesMixedGLM
import libemg

import fitts_analysis as fa
from fitts_analysis import _paired_contrast, _apply_holm, _model_group
from parse_within_results import parse_results
from utils import SEQ, INC, TOTAL_REPS, CHECKPOINT_PATH, remap_labels


# ======== CONFIG ========

OUT_DIR = "paper1"
SGT_ROOT = "user_sgt"
SGT_CSV = join(fa.OUT_DIR, "per_subject_model_sgt.csv")
CONDITIONS = {"ring300_w60": "easy", "ring375_w42": "medium", "ring450_w24": "hard"}
RUNNORM = "cross_mhcnn_raw_base-rn"
MU = {"cross": 1.2, "calibrated": 1.0}
GESTURES = {1: "HC", 2: "FX", 3: "EX", 4: "HO"}
VC = {"subject": "0 + C(subject)", "model": "0 + C(model)"}
COLS = ["contrast", "mean_model", "mean_reference", "mean_diff", "rank_biserial", "cohens_dz", "p_holm"]
CF = [m for m in fa.MODEL_ORDER if _model_group(m) == "cross"]
CAL = [m for m in fa.MODEL_ORDER if _model_group(m) == "calibrated"]
NAME = fa.DISPLAY_NAMES


def w(s):
    print(s)
    REPORT.write(s + "\n")
    REPORT.flush()


def tab(title, df):
    w(title)
    w(df.to_csv(index=False, float_format="%.4g"))


def wide(df, met):
    return df.pivot_table(index="subject", columns="model", values=met)


def pooled(wd):
    return pd.DataFrame({"cf": wd[CF].mean(axis=1), "cal": wd[CAL].mean(axis=1)})


def holm_tab(title, rows):
    _apply_holm(rows)
    tab(title, pd.DataFrame(rows)[COLS])
    return pd.DataFrame(rows)


def all_pairs(title, wd):
    wd = wd[fa.MODEL_ORDER]
    chi2, p = stats.friedmanchisquare(*[c for _, c in wd.dropna().items()])
    w("%s,friedman_chi2,%.4g,p,%.4g" % (title, chi2, p))
    return holm_tab(title, [_paired_contrast(wd, a, b, title, "%s vs %s" % (NAME[a], NAME[b]), "")
                            for a, b in combinations(wd.columns, 2)])


def logs():
    for subj, fname, path in fa.discover_logs(fa.FITTS_ROOT):
        df = fa.load_log(path)
        m = df["model"].iloc[0] if pd.notna(df["model"].iloc[0]) else fa._model_from_filename(fname)
        yield str(subj), str(m).strip(), df


# ======== OFFLINE ========

def offline():
    sgt = pd.read_csv(SGT_CSV)
    rows = [{"subject": s, "model": m, "bacc_raw": 100 * v[1]} for s in sgt["subject"].unique()
            for m, v in parse_results(join(SGT_ROOT, str(s), "results.txt")).items()]
    sgt = pd.concat([sgt[sgt["model"].isin(CF)], pd.DataFrame(rows)], ignore_index=True)
    off = wide(sgt, "bacc_raw")[fa.MODEL_ORDER]
    tab("offline_bacc", off.agg(["mean", "std"]).T.rename(index=NAME).reset_index())
    all_pairs("offline_bacc", off)
    return sgt, off.mean()


# ======== ONLINE ========

def online(psm, psmc):
    for met in ["completion_rate", "movement_time", "movement_time_penalized", "throughput_nominal",
                "throughput_nominal_penalized"]:
        all_pairs(met, wide(psm, met))
    cr = psmc.pivot_table(index="model", columns="condition", values="completion_rate")
    tab("completion_rate_by_difficulty", cr.loc[fa.MODEL_ORDER, list(CONDITIONS)].rename(index=NAME, columns=CONDITIONS).reset_index())
    rows = []
    for c, lab in CONDITIONS.items():
        wd = wide(psmc[psmc["condition"] == c], "completion_rate")
        all_pairs("completion_rate_" + lab, wd)
        rows.append(_paired_contrast(pooled(wd), "cf", "cal", lab, "cf vs cal " + lab, ""))
    holm_tab("completion_rate_by_difficulty_cf_vs_cal", rows)
    for met in fa.QUALITY_COMPONENTS:
        r = all_pairs(met, wide(psm, met))
        r = r[r["model"].map(_model_group) != r["reference"].map(_model_group)]
        w("%s,cf_vs_cal_significant,%d,of,%d" % (met, (r["p_holm"] < 0.05).sum(), len(r)))
    holm_tab("family_b_cf_vs_cal", [_paired_contrast(pooled(wide(psm, m)), "cf", "cal", m, m, "")
                                    for m in fa.PLANNED_CONTRAST_METRICS])


def runnorm(trials):
    t = trials[trials["model"].isin(CF)]
    t = t.assign(bin=t["trial_global"] // 6)
    t = t[t["bin"] < 6]
    rows = []
    for met, col, k in [("completion_rate", "success", 100), ("mt_penalized", "mt_penalized", 1),
                        ("path_efficiency", "path_efficiency", 1)]:
        c = t.groupby(["subject", "bin", "model"])[col].mean().unstack() * k
        d = (c[RUNNORM] - c.drop(columns=RUNNORM).mean(axis=1)).unstack()
        el = pd.DataFrame({"early": d[[0, 1, 2]].mean(axis=1), "late": d[[3, 4, 5]].mean(axis=1)}).dropna()
        rows.append({"metric": met, "early": el["early"].mean(), "late": el["late"].mean(),
                     "p": stats.wilcoxon(el["late"], el["early"]).pvalue})
    tab("runnorm_minus_other_cf", pd.DataFrame(rows))


def family_c(psm, offm):
    cal = offm[CAL].idxmax()
    for cf in offm[CF].sort_values(ascending=False).index[:2]:
        holm_tab("family_c_%s_vs_%s" % (NAME[cf], NAME[cal]),
                 [_paired_contrast(wide(psm, m), cf, cal, m, m, "") for m in fa.PLANNED_CONTRAST_METRICS])
    return cal


# ======== OFFLINE VS ONLINE ========

def correspondence(psm, sgt):
    d = psm.merge(sgt[["subject", "model", "bacc_raw"]], on=["subject", "model"])
    m = d.groupby("model")[["bacc_raw", "completion_rate"]].mean()
    for lab, ms in [("all9", CF + CAL), ("cf6", CF)]:
        r = stats.spearmanr(m.loc[ms, "bacc_raw"], m.loc[ms, "completion_rate"])
        w("controller_means_%s,rho,%.4g,p,%.4g" % (lab, r[0], r[1]))
    rows = []
    for out in ["completion_rate", "quality_composite", "stopping_distance"]:
        for lab, ms in [("all9", CF + CAL), ("cf6", CF)]:
            rho = d[d["model"].isin(ms)].groupby("subject").apply(lambda g: stats.spearmanr(g["bacc_raw"], g[out])[0])
            rows.append({"outcome": out, "set": lab, "median_rho": rho.median(), "n_pos": (rho > 0).sum(),
                         "n_neg": (rho < 0).sum(), "p": stats.wilcoxon(rho).pvalue})
    tab("within_participant_rho", pd.DataFrame(rows))
    g = d.groupby("subject")[["bacc_raw", "completion_rate"]].mean()
    r = stats.spearmanr(g["bacc_raw"], g["completion_rate"])
    w("participant_means,rho,%.4g,p,%.4g" % (r[0], r[1]))
    rho = d.groupby("model").apply(lambda x: stats.spearmanr(x["bacc_raw"], x["completion_rate"])[0])
    tab("across_participants_rho", rho.rename(index=NAME).rename("rho").reset_index())
    d["b"] = d["bacc_raw"] / 10
    d["B"] = d.groupby("subject")["b"].transform("mean")
    d["W"] = d["b"] - d["B"]
    d["cal"] = d["model"].isin(CAL).astype(int)
    for f in ["quality_composite ~ W + B", "quality_composite ~ W + B + cal"]:
        r = smf.mixedlm(f, d, groups="subject").fit()
        tab(f, pd.DataFrame({"term": r.params.index, "est": r.params, "p": r.pvalues}).iloc[1:-1])


# ======== SPEED MAPPING ========

def velocity(psm, cal):
    cf = psm[psm["model"].isin(CF)].groupby("model")["completion_rate"].mean().idxmax()
    fr = []
    for subj, m, df in logs():
        if m in (cf, cal):
            p = df.filter(like="probs_").to_numpy(float).argmax(axis=1)
            s = pd.to_numeric(df["velocity"], errors="coerce").to_numpy(float)
            k = (p != 0) & np.isfinite(s)
            fr.append(pd.DataFrame({"subject": subj, "model": m, "s": s[k], "s_mu": s[k] * MU[_model_group(m)]}))
    per = pd.concat(fr).groupby(["subject", "model"]).agg(
        s=("s", "mean"), s_mu=("s_mu", "mean"),
        full=("s", lambda v: (v >= 0.99).mean()), zero=("s", lambda v: (v <= 0.01).mean())).reset_index()
    holm_tab("speed_command_%s_vs_%s" % (NAME[cf], NAME[cal]),
             [_paired_contrast(wide(per, c), cf, cal, c, c, "") for c in ["s", "s_mu", "full", "zero"]])


def ramp():
    lo, hi = [np.load(join(CHECKPOINT_PATH, f), allow_pickle=True).item() for f in ("th_min_dic.npy", "th_max_dic.npy")]
    filters = [libemg.data_handler.RegexFilter(left_bound="C_", right_bound="_R", values=["0", "1", "2", "3", "4"],
                                               description="classes"),
               libemg.data_handler.RegexFilter(left_bound="R_", right_bound="_emg.csv",
                                               values=[str(r) for r in range(TOTAL_REPS)], description="reps")]
    th, sub = [], []
    for s in sorted(os.listdir(SGT_ROOT)):
        if not isdir(join(SGT_ROOT, s)) or "test" in s.lower():
            continue
        dh = libemg.data_handler.OfflineDataHandler()
        dh.get_data(folder_location=join(SGT_ROOT, s), regex_filters=filters, delimiter=",")
        x, meta = dh.isolate_data("reps", list(range(TOTAL_REPS - 1)), fast=True).parse_windows(SEQ, INC)
        y = np.asarray(remap_labels(meta["classes"])).reshape(-1)
        clf = libemg.emg_predictor.EMGClassifier(None)
        clf.add_velocity(x, y)
        mav = np.abs(np.asarray(x, dtype=np.float64)).mean(axis=2).sum(axis=1)
        own, pop = [], []
        for c in GESTURES:
            ol, oh = clf.th_min_dic[c], clf.th_max_dic[c]
            th.append({"gesture": GESTURES[c], "ratio": hi[c] / oh})
            own.append(np.clip((mav[y == c] - ol) / (oh - ol), 0, 1))
            pop.append(np.clip((mav[y == c] - lo[c]) / (hi[c] - lo[c]), 0, 1))
        own, pop = np.concatenate(own), np.concatenate(pop)
        sub.append({"s_own": own.mean(), "s_pop": pop.mean(), "full_own": (own >= 0.99).mean(),
                    "full_pop": (pop >= 0.99).mean(), "mu_eq": own.mean() / pop.mean()})
    th, sub = pd.DataFrame(th), pd.DataFrame(sub)
    tab("theta_hi_pop_over_own", th.groupby("gesture")["ratio"].mean().reset_index())
    w("theta_hi_pop_over_own,all,%.4g" % th["ratio"].mean())
    tab("ramp_own_vs_pop", sub.drop(columns="mu_eq").mean().rename("mean").reset_index())
    q = sub["mu_eq"]
    w("mu_eq,median,%.4g,q25,%.4g,q75,%.4g,above_%.1f,%d,of,%d"
      % (q.median(), q.quantile(0.25), q.quantile(0.75), MU["cross"], (q > MU["cross"]).sum(), len(q)))


# ======== SPEED CONFOUND ========

def lmm(d, f, term):
    r = smf.mixedlm(f, d, groups="_g", re_formula="0", vc_formula=VC).fit(reml=True, method=["lbfgs", "powell"])
    ci = r.conf_int()
    return r.fe_params[term], ci.loc[term, 0], ci.loc[term, 1]


def bayes(cls, d, f, term, vc):
    r = cls.from_formula(f, vc, d).fit_vb()
    i = r.model.exog_names.index(term)
    return r.fe_mean[i], r.fe_mean[i] - 1.96 * r.fe_sd[i], r.fe_mean[i] + 1.96 * r.fe_sd[i]


def speed_trials():
    parts = []
    k = int(round(0.15 * fa.FRAME_RATE))
    for subj, m, df in logs():
        rows = []
        blk = np.concatenate([[0], np.cumsum((np.diff(df["target_x"]) != 0) | (np.diff(df["target_y"]) != 0))])
        for bi, b in df.groupby(blk):
            if len(b) < fa.MIN_TRIAL_FRAMES:
                continue
            acq = np.where(b["hold_count"].to_numpy() >= fa.HOLD_FRAMES)[0]
            e = acq[-1] + 1 if acq.size else len(b)
            st = np.hypot(np.diff(b["cursor_x"].to_numpy(float)[:e]), np.diff(b["cursor_y"].to_numpy(float)[:e]))
            v = st * fa.FRAME_RATE
            ins = b["inside"].to_numpy(int)[:e]
            i = int(np.argmax(ins == 1))
            rows.append({"trial_global": bi, "speed": v[st > 1e-6].mean() if (st > 1e-6).any() else np.nan,
                         "v_e": v[max(0, i - k):i].mean() if ins.any() and i >= 1 else np.nan})
        parts.append(fa.segment_trials(df, subject=subj, model=m).merge(pd.DataFrame(rows), on="trial_global", how="left"))
    t = pd.concat(parts, ignore_index=True)
    t = t[t["model"].map(_model_group) != "other"].reset_index(drop=True)
    ok = t["success"] == 1
    t["paradigm_cross"] = (t["model"].map(_model_group) == "cross").astype(int)
    t.loc[~ok, "v_e"] = np.nan
    t["overshoot_any"] = (t["overshoots"] > 0).astype(float).where(ok)
    t["tau"] = (t["stopping_distance"] / t["v_e"]).where(t["v_e"] > 1e-9)
    t["speed_c"] = (t["speed"] - t["speed"].mean()) / 100
    return t


def speed_models(t):
    w("cf_minus_cal_trial_level,metric,model,est,ci_lo,ci_hi")
    for met in ["path_efficiency", "direction_change_ratio", "stopping_distance", "overshoots"]:
        d = t[t["success"] == 1] if met in ("stopping_distance", "overshoots") else t
        d = d.dropna(subset=[met, "speed"]).reset_index(drop=True).assign(_g=1)
        for lab, f, term in [("no_speed", "%s ~ paradigm_cross + C(condition)", "paradigm_cross"),
                             ("speed", "%s ~ paradigm_cross + speed_c + C(condition)", "paradigm_cross"),
                             ("x_speed", "%s ~ paradigm_cross * speed_c + C(condition)", "paradigm_cross:speed_c")]:
            r = bayes(PoissonBayesMixedGLM, d, f % met, term, VC) if met == "overshoots" else lmm(d, f % met, term)
            w("%s,%s,%.4g,%.4g,%.4g" % ((met, lab) + tuple(r)))
    ok = t[t["success"] == 1]
    p = ok.groupby(["subject", "model", "paradigm_cross"])["tau"].mean().groupby(["subject", "paradigm_cross"]).mean().unstack().dropna()
    w("tau_s,cf,%.4g,cal,%.4g,p,%.4g" % (p[1].mean(), p[0].mean(), stats.wilcoxon(p[1], p[0]).pvalue))
    d = ok.dropna(subset=["stopping_distance", "v_e", "overshoot_any"]).reset_index(drop=True)
    d["v_e_c"] = (d["v_e"] - d["v_e"].mean()) / 100
    r = bayes(BinomialBayesMixedGLM, d, "overshoot_any ~ paradigm_cross + v_e_c + C(condition)", "paradigm_cross",
              {"subject": "0 + C(subject)"})
    w("overshoot_odds_ratio,%.4g,ci,%.4g,%.4g" % tuple(np.exp(r)))


# ======== MAIN ========

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    REPORT = open(join(OUT_DIR, "paper1_online_report.txt"), "w")
    psm = pd.read_csv(join(fa.OUT_DIR, "per_subject_model.csv"))
    psmc = pd.read_csv(join(fa.OUT_DIR, "per_subject_model_condition_metrics.csv"))
    trials = pd.read_csv(join(fa.OUT_DIR, "trials_long.csv"))
    sgt, offm = offline()
    online(psm, psmc)
    runnorm(trials)
    cal = family_c(psm, offm)
    correspondence(psm, sgt)
    velocity(psm, cal)
    ramp()
    speed_models(speed_trials())
