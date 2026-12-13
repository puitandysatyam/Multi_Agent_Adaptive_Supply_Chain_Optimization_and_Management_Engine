"""
Generates PROCUREMENT_AGENT_LITERATURE_MAPPING_WHO_WHAT_WHY_HOW.docx
Structured WHO / WHAT / WHY / HOW literature mapping for the Procurement Agent
(Supplier Delay Prediction + Multi-Supplier Cost Optimization).
"""

import os
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def build_document(out_path=None):
    if out_path is None:
        out_path = os.path.join(PROJECT_ROOT, "PROCUREMENT_AGENT_LITERATURE_MAPPING_WHO_WHAT_WHY_HOW.docx")
    doc = docx.Document()

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Title Banner
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("PROCUREMENT AGENT LITERATURE MAPPING\n(WHO • WHAT • WHY • HOW)")
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = sub.add_run(
        "Project: Adaptive Multi-Agent Supply Chain Optimization under Demand and Supply Uncertainty\n"
        "Author: Reetam Shyamal (Procurement Agent Lead) | Mentor: Prof. Shreosee Bhattacharya"
    )
    r_sub.font.size = Pt(10.5)
    r_sub.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    # Executive Context
    h1 = doc.add_heading("1. Mapping Scope & Alignment", level=1)
    h1.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    p = doc.add_paragraph(
        "This document maps foundational and state-of-the-art academic literature in Supplier Delay Prediction, "
        "Multi-Supplier Order Allocation (MILP), Predict-then-Optimize frameworks, and Multi-Agent Procurement "
        "Coordination onto our Procurement Agent implementation using the structured WHO / WHAT / WHY / HOW framework."
    )
    p.paragraph_format.space_after = Pt(10)

    # Literature Mapping Table
    h2 = doc.add_heading("2. Structured Literature Matrix (WHO / WHAT / WHY / HOW)", level=1)
    h2.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    papers = [
        (
            "Brintrup et al. (2020)\nInt. J. Production Research",
            "Predicted first-tier supplier delivery delays in complex manufacturing supply chains using Random Forests and Gradient Boosting.",
            "Static lead-time assumptions fail under operational variability; ML captures nonlinear supplier backlog and order-size interactions.",
            "Adopted lag/rolling supplier history features and tree-based ensembles (HistGradientBoosting) in src/train_classifiers.py; extended binary labels to 3-class delay regimes."
        ),
        (
            "Baryannis et al. (2019)\nInt. J. Production Research",
            "Surveyed AI and Machine Learning techniques for Supply Chain Risk Management (SCRM) and disruption prediction.",
            "Highlighted the gap between predictive risk analytics and prescriptive mitigation decisions in autonomous supply chains.",
            "Closed the prediction-to-prescription gap by feeding predicted delay probabilities directly into our Multi-Supplier MILP optimizer (src/cost_optimizer.py)."
        ),
        (
            "Sawik (2011, 2014)\nOmega / Computers & OR",
            "Formulated Mixed-Integer Programming (MIP) models for multi-supplier selection and order allocation under disruption risk using CVaR.",
            "Cheapest single-sourcing causes severe stockouts during regional disruptions; dual/multi-sourcing hedges tail risk.",
            "Implemented binary supplier selection y_i, MOQ/capacity linking constraints, and max single-supplier diversification caps in scipy.optimize.milp."
        ),
        (
            "Ghodsypour & O'Brien (2001)\nInt. J. Production Economics",
            "Developed a mixed-integer nonlinear/linear programming model for multi-supplier sourcing with capacity, cost, and quality constraints.",
            "Established the canonical mathematical constraints (demand fulfillment, capacity, MOQ, fixed ordering cost) for multi-sourcing.",
            "Used as the structural foundation for MultiSupplierCostOptimizer.optimize_allocation(), augmented with dynamic ML-predicted delay penalties."
        ),
        (
            "Elmachtoub & Grigas (2022)\nManagement Science",
            "Introduced the Smart Predict-then-Optimize (SPO) paradigm linking ML forecasting errors to downstream optimization cost.",
            "Optimizing pure MSE/accuracy without aligning predictions to optimization objectives leads to suboptimal procurement plans.",
            "Coupled 3-class delay regime probabilities into P10/P50/P90 quantile lead-time regression and embedded both E[Delay] and P(Severe) into MILP cost coefficients."
        ),
        (
            "Koenker & Hallock (2001)\nJ. Economic Perspectives",
            "Formalized Quantile Regression using asymmetric Pinball Loss for conditional distribution estimation.",
            "Point forecasts ignore asymmetric upside delay risk (shipments rarely arrive 5 days early, but often arrive 8 days late).",
            "Implemented P10, P50, and P90 Pinball-loss quantile heads in both HistGradientBoosting and PyTorch DeepProcurementNet (src/deep_multitask_agent.py)."
        ),
        (
            "Ivanov & Dolgui (2021)\nAnnals of Operations Research",
            "Proposed Digital Supply Chain Twins and viable multi-agent architectures for dynamic disruption recovery.",
            "Supply chains must detect shocks in real time and re-route/re-allocate orders autonomously to preserve equilibrium.",
            "Aligned ProcurementAgent.generate_procurement_proposal() with DemandAgent outputs and the system equilibrium framework."
        ),
        (
            "Frias-Blanco et al. (2015)\nIEEE TKDE",
            "Proposed Hoeffding-bound statistical drift detection (HDDM) for online data streams.",
            "Supplier reliability shifts over time due to geopolitical or seasonal regime changes, degrading static ML models.",
            "Integrated online Hoeffding-bound concept drift monitoring in ProcurementAgent.check_concept_drift()."
        ),
    ]

    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["WHO (Author / Venue)", "WHAT (Core Study)", "WHY (Motivation / Gap)", "HOW (Mapped to Our Procurement Agent)"]
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        set_cell_shading(hdr_cells[i], "1B365D")
        set_cell_margins(hdr_cells[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells[i].paragraphs[0]
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for idx, row_data in enumerate(papers):
        row = table.add_row().cells
        bg = "F4F7FA" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row_data):
            set_cell_shading(row[i], bg)
            set_cell_margins(row[i], top=80, bottom=80, left=100, right=100)
            p = row[i].paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9)
            if i == 0:
                r.bold = True
                r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    # Summary Synthesis
    h3 = doc.add_heading("3. Key Empirical Validation Summary", level=1)
    h3.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    bullets = [
        "3-Class Delay Regime Detection: HistGradientBoosting achieves 0.8476 Macro F1 and 0.9740 Severe Disruption AP on the 90-day out-of-time test set.",
        "Coupled Multi-Task Lead-Time Forecasting: Conditioning P10/P50/P90 quantiles on out-of-fold delay regime probabilities reduces MAE from 0.5310 to 0.5185 days, while PyTorch DeepProcurementNet achieves 0.5080 days MAE and 73.24% uncertainty coverage.",
        "Multi-Supplier MILP Optimization: During Severe Port Disruptions, dynamic re-allocation away from offshore Supplier_Gamma to Supplier_Beta and Supplier_Delta cuts risk-adjusted cost by 14.77% ($1,804.75) and reduces expected lead time by 8.95 days (16.10d -> 7.15d)."
    ]
    for b in bullets:
        bp = doc.add_paragraph(b, style="List Bullet")
        bp.runs[0].font.size = Pt(10)

    doc.save(out_path)
    print(f"Saved Word literature mapping -> {out_path}")


if __name__ == "__main__":
    build_document()
