"""
Generates INVENTORY_AGENT_LITERATURE_MAPPING_WHO_WHAT_WHY_HOW.docx
Structured WHO / WHAT / WHY / HOW literature mapping for the Inventory Agent.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_PATH = os.path.join(PROJECT_ROOT, "INVENTORY_AGENT_LITERATURE_MAPPING_WHO_WHAT_WHY_HOW.docx")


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


def build_document(out_path=DEFAULT_OUT_PATH):
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    doc = docx.Document()
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("INVENTORY AGENT LITERATURE MAPPING\n(WHO • WHAT • WHY • HOW)")
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = sub.add_run(
        "Project: Adaptive Multi-Agent Supply Chain Optimization under Demand and Supply Uncertainty\n"
        "Module: Inventory Agent | Mentor: Prof. Shreosee Bhattacharya"
    )
    r_sub.font.size = Pt(10.5)
    r_sub.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    h1 = doc.add_heading("1. Mapping Scope & Alignment", level=1)
    h1.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    doc.add_paragraph(
        "This document maps foundational and modern literature in Stochastic Inventory Control, Dynamic Safety Stock "
        "Quantile Estimation, Multi-Warehouse Lateral Transshipment MILP, and Online Drift Detection onto our "
        "Inventory Agent implementation using the structured WHO / WHAT / WHY / HOW framework."
    )

    h2 = doc.add_heading("2. Structured Literature Matrix (WHO / WHAT / WHY / HOW)", level=1)
    h2.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    papers = [
        (
            "Silver, Pyke & Thomas (2017)\nInventory & Production Mgmt",
            "Formalized classical (s, Q) and (R, S) stochastic inventory policies and safety-stock sizing under uncertain demand and lead time.",
            "Provides the canonical baseline for reorder-point and safety-stock modeling, though static parameters fail during disruption surges.",
            "Used as the structural baseline in MultiWarehouseInventoryOptimizer.baseline_static_reorder_policy() and augmented with ML safety-stock quantiles."
        ),
        (
            "Paterson et al. (2011)\nEuropean J. Operational Research",
            "Comprehensive review of inventory models with lateral transshipments across multi-location warehouse networks.",
            "Demonstrated that pooling stock across regional warehouses cuts stockout penalties faster than waiting for external supplier lead times.",
            "Implemented directed lateral transshipment variables t_{i->j} with surplus retention caps in src/inventory_optimizer.py."
        ),
        (
            "Ban & Rudin (2019)\nManagement Science",
            "Introduced the Big Data Newsvendor framework mapping exogenous features directly to optimal quantile order decisions.",
            "Standard estimate-then-optimize pipelines underestimate asymmetric stockout vs. holding cost trade-offs.",
            "Implemented P10, P50, and P90 Pinball-loss safety stock quantile heads in both HistGradientBoosting and PyTorch DeepInventoryNet."
        ),
        (
            "Gijsbrechts et al. (2022)\nManagement Science",
            "Applied Deep Learning to multi-echelon and dual-sourcing inventory control under non-stationary demand.",
            "Showed neural architectures capture complex nonlinear interactions between pipeline inventory, volatility, and lead times.",
            "Built PyTorch DeepInventoryNet (src/deep_multitask_agent.py) achieving 4.48 units MAE, 88.83% Critical Recall, and 85.19% uncertainty band coverage."
        ),
        (
            "Koenker & Hallock (2001) &\nRomano et al. (2019)",
            "Formalized Quantile Regression (Pinball Loss) and Conformalized Quantile Regression (CQR) for calibrated prediction intervals.",
            "Uncalibrated tree quantiles under-cover tail demand surges (68.5% empirical coverage at nominal 80% level).",
            "Applied chronological OOF normalized CQR calibration (81.23% coverage) and blended P50/P90 dynamically by Critical Stockout probability in the MILP."
        ),
        (
            "Frias-Blanco et al. (2015)\nIEEE TKDE",
            "Proposed Hoeffding-bound statistical drift detection (HDDM) for online data streams.",
            "Demand volatility and warehouse depletion patterns drift seasonally, degrading static ML models.",
            "Integrated per-(warehouse, SKU) online Hoeffding-bound concept drift monitoring in InventoryAgent.check_concept_drift()."
        ),
    ]

    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["WHO (Author / Venue)", "WHAT (Core Study)", "WHY (Motivation / Gap)", "HOW (Mapped to Our Inventory Agent)"]
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        set_cell_shading(hdr_cells[i], "1B365D")
        set_cell_margins(hdr_cells[i], top=100, bottom=100, left=100, right=100)
        r = hdr_cells[i].paragraphs[0].add_run(text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for idx, row_data in enumerate(papers):
        row = table.add_row().cells
        bg = "F4F7FA" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row_data):
            set_cell_shading(row[i], bg)
            set_cell_margins(row[i], top=80, bottom=80, left=100, right=100)
            r = row[i].paragraphs[0].add_run(val)
            r.font.size = Pt(9)
            if i == 0:
                r.bold = True
                r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    doc.save(out_path)
    print(f"Saved Word literature mapping -> {out_path}")


if __name__ == "__main__":
    build_document()
