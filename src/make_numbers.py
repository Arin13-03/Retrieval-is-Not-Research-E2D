"""Generate LaTeX macros, table rows and plot coordinates from study.json and insert.json.

Usage: python3 -I make_numbers.py <out_dir_with_json> <paper_dir>
"""
import json
import math
import sys
from pathlib import Path

res_dir, paper_dir = Path(sys.argv[1]), Path(sys.argv[2])
S = json.loads((res_dir / "study.json").read_text())
I = json.loads((res_dir / "insert.json").read_text())
RS = json.loads((res_dir / "refsup.json").read_text())
CF, HV = S["CLIMATE-FEVER"], S["HealthVer"]
lines = []


def mac(name, val):
    lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def n_fmt(x):
    return f"{x:,}".replace(",", "{,}")


def pct(x):
    return f"{100 * x:.1f}"


def sg(x):
    if round(x, 1) == 0:
        return "0.0"
    t = f"{x:+.1f}"
    return f"$-${t[1:]}" if t[0] == "-" else f"$+${t[1:]}"


def sg3(x):
    if round(x, 3) == 0:
        return "0.000"
    t = f"{x:+.3f}"
    return f"$-${t[1:]}" if t[0] == "-" else f"$+${t[1:]}"


def ci_pp(v):  # paired difference in points
    return f"{sg(100 * v[0])} [{sg(100 * v[1])}, {sg(100 * v[2])}]"


def ci_abs(v):
    return f"{pct(v[0])}\\% [{pct(v[1])}, {pct(v[2])}]"


def best(ds):
    return max(ds["runs"], key=lambda r: ds["runs"][r]["10"]["ndcg_all"][0])


for tag, ds in (("CF", CF), ("HV", HV)):
    mac(f"NDocs{tag}", n_fmt(ds["n_docs"]))
    mac(f"NClaims{tag}", n_fmt(ds["n_claims"]))
    mac(f"NEvid{tag}", n_fmt(ds["n_evidence_claims"]))
    mac(f"NDisp{tag}", n_fmt(ds["n_disputed"]))
    b = best(ds)
    r10, r50, r100 = ds["runs"][b]["10"], ds["runs"][b]["50"], ds["runs"][b]["100"]
    mac(f"Best{tag}", b)
    mac(f"BestNdcg{tag}", f"{r10['ndcg_all'][0]:.3f}")
    mac(f"BestBoth{tag}", pct(r10["disp_both"][0]))
    mac(f"BestBothCI{tag}", f"[{pct(r10['disp_both'][1])}, {pct(r10['disp_both'][2])}]")
    mac(f"BestBothHalf{tag}", f"{100 * (r10['disp_both'][2] - r10['disp_both'][1]) / 2:.1f}")
    mac(f"BestOne{tag}", pct(r10["disp_one"][0]))
    mac(f"BestNeither{tag}", pct(r10["disp_neither"][0]))
    mac(f"BestBothFifty{tag}", pct(r50["disp_both"][0]))
    inst = ds["instance"][b]
    mac(f"InstN{tag}", str(inst["n_hi"]))
    mac(f"InstK{tag}", str(inst["k_not_both_hi"]))
    mac(f"InstPct{tag}", pct(inst["k_not_both_hi"] / inst["n_hi"]))
    shares = [v["k_not_both_hi"] / v["n_hi"] for v in ds["instance"].values() if v["n_hi"]]
    mac(f"InstMin{tag}", pct(min(shares)))
    mac(f"InstMax{tag}", pct(max(shares)))
    sp_ = [v["spearman"] for v in ds["instance"].values()]
    mac(f"SpMin{tag}", f"{min(sp_):.2f}")
    mac(f"SpMax{tag}", f"{max(sp_):.2f}")
    om10 = [v["10"]["disp_omega"][0] for v in ds["runs"].values()]
    om50 = [v["50"]["disp_omega"][0] for v in ds["runs"].values()]
    mac(f"OmTenMin{tag}", f"{min(om10):.2f}"); mac(f"OmTenMax{tag}", f"{max(om10):.2f}")
    mac(f"OmFiftyMin{tag}", f"{min(om50):.2f}"); mac(f"OmFiftyMax{tag}", f"{max(om50):.2f}")
    both10 = [v["10"]["disp_both"][0] for v in ds["runs"].values()]
    mac(f"BothTenMin{tag}", pct(min(both10))); mac(f"BothTenMax{tag}", pct(max(both10)))
    base = ds["base"]
    mac(f"Base{tag}", base)
    P = ds["paired"]
    mac(f"MmrFive{tag}", ci_pp(P[f"MMR-{base}/both"]))
    mac(f"MmrSeven{tag}", ci_pp(P[f"MMR0.7-{base}/both"]))
    mac(f"MmrNine{tag}", ci_pp(P[f"MMR0.9-{base}/both"]))
    mac(f"RefSup{tag}", ci_pp(P["refrec-suprec"]))
    D = ds["depth"]
    mac(f"DepthNot{tag}", pct(D["share_not_within_100"]))
    q = D["finite_quartiles"]
    mac(f"DepthMed{tag}", f"{q[1]:g}")
    mac(f"DepthIQR{tag}", f"{round(q[0])}--{round(q[2])}")
    O = ds["oracle"]
    mac(f"BaseBoth{tag}", pct(ds["runs"][base]["10"]["disp_both"][0]))
    mac(f"OrBothAbs{tag}", pct(O["both_abs"][0]))
    mac(f"OrBoth{tag}", ci_pp(O["both"]))
    mac(f"OrNdcgAll{tag}", sg3(O["ndcg_all"][0]))
    L = ds["learned"]
    mac(f"StAcc{tag}", pct(L["stance_acc"]))
    mac(f"StFone{tag}", f"{L['stance_macro_f1']:.2f}")
    mac(f"LgBoth{tag}", ci_pp(L["both"]))
    mac(f"LgNdcgAll{tag}", sg3(L["ndcg_all"][0]))
    mac(f"LgNEval{tag}", str(L["n_eval_disputed"]))
    mac(f"LgBaseBoth{tag}", pct(L["base_both"][0]))
    J = I["CLIMATE-FEVER" if tag == "CF" else "HealthVer"]
    mac(f"InBoth{tag}", ci_pp(J["both"]))
    mac(f"InNdcgAll{tag}", sg3(J["ndcg_all"][0]))
    mac(f"PickSup{tag}", pct(J["pick_prec_sup"]))
    mac(f"PickRef{tag}", pct(J["pick_prec_ref"]))
    G = ds["learned_diag"]
    mac(f"Believed{tag}", pct(G["believed_both_all"]))
    mac(f"TrueBoth{tag}", pct(G["true_both_all"]))
    mac(f"FalseCert{tag}", pct(G["false_cert"]))
    mac(f"NNotBoth{tag}", str(G["n_not_both"]))
    mac(f"Changed{tag}", pct(G["changed_share"]))
    mac(f"RefFone{tag}", f"{G['per_class_f1']['REFUTES']:.2f}")
    mac(f"SupFone{tag}", f"{G['per_class_f1']['SUPPORTS']:.2f}")
    mac(f"WlBoth{tag}", ci_pp(P[f"WordLlama-{base}/both"]))
    mac(f"RrfBoth{tag}", ci_pp(P[f"RRF-{base}/both"]))
    allboth = {r: v["10"]["disp_both"][0] for r, v in ds["runs"].items()}
    top = max(allboth, key=allboth.get)
    mac(f"MaxBoth{tag}", pct(allboth[top])); mac(f"MaxBothRun{tag}", top)
    mac(f"MaxBothCI{tag}", f"[{pct(ds['runs'][top]['10']['disp_both'][1])}, {pct(ds['runs'][top]['10']['disp_both'][2])}]")
    mac(f"BaseBothHundred{tag}", pct(ds["runs"][base]["100"]["disp_both"][0]))
    mac(f"BestBothHundred{tag}", pct(r100["disp_both"][0]))
    mac(f"BothFiftyMax{tag}", pct(max(v["50"]["disp_both"][0] for v in ds["runs"].values())))
    om50 = {r: v["50"]["disp_omega"][0] for r, v in ds["runs"].items()}
    mac(f"OmFiftyMinRun{tag}", min(om50, key=om50.get))
    mac(f"MmrNdcgAll{tag}", sg3(ds["runs"]["MMR"]["10"]["ndcg_all"][0] - ds["runs"][base]["10"]["ndcg_all"][0]))

# Table rows: retrievers x datasets (K=10); "--" where a retriever does not apply.
ORDER = [("BM25", "BM25"), ("BM25+T", "BM25+T"), ("TF-IDF", "TF-IDF"), ("LSA-256", "LSA-256"),
         ("WordVec", "WordVec"), ("WordLlama", "WordLlama"), ("RRF", "RRF$^{\\dagger}$"), ("MMR", "MMR$_{0.5}^{\\dagger}$")]
rows = []
def colbest(ds):
    v = {r: ds["runs"][r]["10"] for r in ds["runs"]}
    return (max(v, key=lambda r: round(v[r]["ndcg_all"][0], 3)), max(v, key=lambda r: round(v[r]["disp_both"][0], 3)),
            min(v, key=lambda r: round(v[r]["disp_omega"][0], 2)))
for key, label in ORDER:
    cells = [label]
    for ds in (CF, HV):
        if key not in ds["runs"]:
            cells += ["\\multicolumn{3}{c}{n/a (no titles)}"]
            continue
        r = ds["runs"][key]["10"]
        c = [f"{r['ndcg_all'][0]:.3f}", pct(r["disp_both"][0]), f"{r['disp_omega'][0]:.2f}"]
        c = [f"\\textbf{{{x}}}" if key == w else x for x, w in zip(c, colbest(ds))]
        cells += c
    rows.append(" & ".join(cells) + r" \\")
(paper_dir / "table_main.tex").write_text("\\newcommand{\\TableMainRows}{%\n" + "\n".join(rows) + "}\n")

# Engineering table rows: change vs. the base list (points of Both@10; nDCG@10 over claims with evidence)
eng = []
def dshort(v):
    return f"{sg(100 * v[0])}"
mmr_cf = CF["runs"]["MMR"]["10"]["ndcg_all"][0] - CF["runs"][CF["base"]]["10"]["ndcg_all"][0]
mmr_hv = HV["runs"]["MMR"]["10"]["ndcg_all"][0] - HV["runs"][HV["base"]]["10"]["ndcg_all"][0]
rowsE = [
    ("Topical diversity (MMR$_{0.5}$)", dshort(CF["paired"][f"MMR-{CF['base']}/both"]), sg3(mmr_cf),
     dshort(HV["paired"][f"MMR-{HV['base']}/both"]), sg3(mmr_hv)),
    ("Gold-role quota (oracle)", dshort(CF["oracle"]["both"]), sg3(CF["oracle"]["ndcg_all"][0]),
     dshort(HV["oracle"]["both"]), sg3(HV["oracle"]["ndcg_all"][0])),
    ("Learned-role quota", dshort(CF["learned"]["both"]), sg3(CF["learned"]["ndcg_all"][0]),
     dshort(HV["learned"]["both"]) + "$^{\\ast}$", sg3(HV["learned"]["ndcg_all"][0]) + "$^{\\ast}$"),
    ("Learned-role insertion", dshort(I["CLIMATE-FEVER"]["both"]), sg3(I["CLIMATE-FEVER"]["ndcg_all"][0]),
     dshort(I["HealthVer"]["both"]) + "$^{\\ast}$", sg3(I["HealthVer"]["ndcg_all"][0]) + "$^{\\ast}$"),
]
for r in rowsE:
    eng.append(" & ".join(r) + r" \\")
(paper_dir / "table_eng.tex").write_text("\\newcommand{\\TableEngRows}{%\n" + "\n".join(eng) + "}\n")

# Appendix tables: Both@K for every retriever, and paired differences against the base list
app1, app2 = [], []
for key, label in ORDER:
    cells = [label]
    for ds in (CF, HV):
        if key not in ds["runs"]:
            cells += ["\\multicolumn{5}{c}{n/a (\\hv has no titles)}"]
            continue
        cells += [pct(ds["runs"][key][str(k)]["disp_both"][0]) for k in (5, 10, 20, 50, 100)]
    app1.append(" & ".join(cells) + r" \\")
    cells = [label]
    for ds in (CF, HV):
        b = ds["base"]
        if key not in ds["runs"]:
            cells += ["--"] * 2
            continue
        if key == b:
            cells += ["(base)", "(base)"]
            continue
        nd = ds["paired"][f"{key}-{b}/ndcg"]
        bo = ds["paired"][f"{key}-{b}/both"]
        cells += [f"{sg3(nd[0])} [{sg3(nd[1])}, {sg3(nd[2])}]", ci_pp(bo)]
    app2.append(" & ".join(cells) + r" \\")
(paper_dir / "table_app.tex").write_text("\\newcommand{\\TableAppBothRows}{%\n" + "\n".join(app1) + "}\n"
                                         + "\\newcommand{\\TableAppPairedRows}{%\n" + "\n".join(app2) + "}\n")

# Coverage-vs-K coordinates
cov = []
for tag, ds in (("CF", CF), ("HV", HV)):
    for key in ds["runs"]:
        pts = " ".join(f"({k},{100 * ds['runs'][key][str(k)]['disp_both'][0]:.1f})" for k in (5, 10, 20, 50, 100))
        name = "".join(ch for ch in key if ch.isalpha())
        cov.append(f"\\def\\Cov{tag}{name}{{{pts}}}")
    cov.append(f"\\def\\Orc{tag}{{(10,{100 * ds['oracle']['both_abs'][0]:.1f})}}")
(paper_dir / "coverage_coords.tex").write_text("\n".join(cov) + "\n")

# Cost-model thresholds (Fig. 2 parameters) and annotation budget
m, tv, tc, eta, Dl = 30, 2.0, 4.0, 0.5, 80.0
def eps_star(r, om):
    e = eta - om
    a, b, c = m * r * tc, m * tv - e * r * tc - r * Dl, -e * tv
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
def eps_max(r, om):
    return (eta - om) / (m * (1 - r))
mac("EpsStarExpZero", f"{eps_star(0.95, 0):.3f}")
mac("EpsStarExpTwo", f"{eps_star(0.95, 0.2):.3f}")
mac("EpsMaxExpTwo", f"{eps_max(0.95, 0.2):.3f}")
mac("EpsMaxExpFour", f"{eps_max(0.95, 0.4):.3f}")
mac("EpsMaxExpZero", f"{eps_max(0.95, 0):.3f}")
mac("EpsMaxNovZero", f"{eps_max(0.8, 0):.3f}")
mac("LiuEps", f"{1 - 0.515:.3f}")
mac("LiuFloor", f"{m * (1 - 0.515) * 0.05:.2f}")
z = 1.959964
mac("BudgetFive", str(math.ceil(z * z * 0.25 * 0.75 / 0.05 ** 2)))
mac("BudgetTen", str(math.ceil(z * z * 0.25 * 0.75 / 0.10 ** 2)))
mac("NRuns", str(len(CF["runs"])))
times = dict(line.split()[:2] for line in (res_dir / "times.txt").read_text().splitlines() if " " in line)
mac("RunStudy", times["study"]); mac("RunInsert", times["insert"]); mac("RunRefsup", times["refsup"])
mac("NCores", times["cores"])
# Refuting-minus-supporting recall@10 for every retriever
for tag, key in (("CF", "CLIMATE-FEVER"), ("HV", "HealthVer")):
    rs = RS[key]["refsup"]
    pts = [100 * v[0] for v in rs.values()]
    mac(f"RsLo{tag}", f"{min(abs(x) for x in pts):.1f}")
    mac(f"RsHi{tag}", f"{max(abs(x) for x in pts):.1f}")
    mac(f"RsBase{tag}", ci_pp(rs[RS[key]["base"]]))
    mac(f"RsN{tag}", str(len(rs)))
    if tag == "HV":
        assert all(v[2] < 0 for v in rs.values()), "HV: some interval reaches zero"
        assert all(v[0] < 0 for v in rs.values())
    else:
        assert all(v[1] < 0 < v[2] for v in rs.values()), "CF: some interval excludes zero"
        assert all(v[0] < 0 for v in rs.values())
(paper_dir / "numbers.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(open(paper_dir / "table_main.tex").read())
print(open(paper_dir / "table_eng.tex").read())
print(open(paper_dir / "coverage_coords.tex").read())
