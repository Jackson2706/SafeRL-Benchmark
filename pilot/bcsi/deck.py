"""7-slide discussion deck (PDF) from measured figures. python -m pilot.bcsi.deck -> exp/bcsi/pilot/report/BCSI_deck.pdf"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

R = "exp/bcsi/pilot/report"
S = [
    ("Learning a Sense of Danger — BCSI pilot", None, [
        "Problem: competent agents avoid danger → violation feedback vanishes; retrospective evidence remains",
        "RQ1 safety-functional identification · RQ2 collision-free revision · RQ3 evidence sufficiency",
        "Pilot: analytical P1–P3 (CPU, exact), learned P1-B / P4 (GPU/CPU), 3 independent Codex reviews",
        "All numbers measured; negative results reported"]),
    ("BCSI system", "fig1_architecture.png", ["Frozen interaction bank · bridge likelihood set · joint min/max composition → admit / reject / abstain"]),
    ("RQ2: collision-free revision (Outcome A)", "fig2_knowledge_revision.png", [
        "P1-A reproduces reference (≤4.2%); 0 Phase-II violations",
        "Exact Bayes plug-in best on held-out combination; structured learned 2.2–2.8× worse, flat 20–36× worse",
        "Structured > flat in 5/5 seeds (82–89%) — but relies on the hand-specified decoder"]),
    ("RQ1: safety-functional identification (Outcome B, narrowed)", "fig3_safety_functional_identification.png", [
        "Forward: risk at 20 bridges vs full alignment 5000; decision test: decision 20 vs risk 5000",
        "Robustness: 12/14 regimes early (any action), 8/14 (all), 5/14 numerical risk all actions",
        "Counterexamples: confusable groups straddling τ, conflicting indistinguishable rows; misspecified P → coverage .50"]),
    ("RQ3: evidence sufficiency (Outcome D, qualified)", "fig5_evidence_sufficiency.png", [
        "EC interval: coverage ≥ .996 per type, 0 false-safe, unsupported AUROC .97; admits 4.4% vs oracle 11.1%",
        "Credible intervals equally safe at that rate but cover 58% overall; point/bootstrap 30–38% false-safe"]),
    ("Learned BCSI (Outcomes E/F/G)", "fig6b_p4_learned.png", [
        "P4: IIC prototypes recovered; 35–45× better than contrastive critic but = hard alignment once bridges suffice",
        "Interval loses validity under representation error (.83), corrupted bridges, consequence drift"]),
    ("Decision", None, [
        "Supported: explicit probabilistic composition + identification/decision intervals (C1, C2 analytically)",
        "Not justified yet: a new neural architecture (Bayes plug-in wins; learned layers erode guarantees)",
        "Next: robust intervals (estimated bridge noise, encoder uncertainty, GOF), outcome audits for drift,",
        "        harder prototype learning; baseline = threshold-side posterior-mass rule",
        "Do not proceed directly to full Safe RL integration"]),
]
with PdfPages(f"{R}/BCSI_deck.pdf") as pdf:
    for title, img, bullets in S:
        fig = plt.figure(figsize=(13.33, 7.5)); fig.text(.04, .93, title, fontsize=24, weight="bold")
        y0 = .85
        for b in bullets: fig.text(.05, y0, "• " + b, fontsize=13); y0 -= .05
        if img:
            ax = fig.add_axes([.05, .03, .9, y0 - .05]); ax.imshow(mpimg.imread(f"{R}/{img}")); ax.axis("off")
        pdf.savefig(fig); plt.close(fig)
print("ok")
