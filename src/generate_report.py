"""Generate the 2-page A4 (11pt) PDF report in report/report.pdf."""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_report(out_path: Path, roc_img_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=15,
        spaceAfter=3,
    )
    meta_style = ParagraphStyle(
        "MetaCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=13.5,
        spaceAfter=1,
    )
    h_style = ParagraphStyle(
        "HeadingCustom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        spaceBefore=7,
        spaceAfter=3,
        textColor=colors.HexColor("#1a365d"),
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=13.8,
        spaceAfter=4,
    )
    step_style = ParagraphStyle(
        "StepCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=13.5,
        leftIndent=10,
        spaceAfter=2.5,
    )
    caption_style = ParagraphStyle(
        "CaptionCustom",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=12,
        alignment=1,
        spaceBefore=2,
        spaceAfter=4,
    )

    story = []

    # Header (each item on its own line)
    story.append(Paragraph("Cancer Metastasis Detection in Histology Patches", title_style))
    story.append(
        Paragraph(
            "Student: Mohammed Abdulkhaliq Atiyah Rashid (Al-Farabi University, Computer Engineering, 4th Year)",
            meta_style,
        )
    )
    story.append(Paragraph("Study Type: Morning Study", meta_style))
    story.append(
        Paragraph(
            "Project Code: CV-036 | Course: COM404 Computer Vision (Medical Imaging, L7 &amp; L13)",
            meta_style,
        )
    )
    story.append(
        Paragraph(
            "GitHub: https://github.com/wwweng66-hash/COM404-CV036-Mohammed-Abdulkhaliq",
            meta_style,
        )
    )
    story.append(Spacer(1, 3 * mm))

    # 1. Problem
    story.append(Paragraph("1. Problem", h_style))
    story.append(
        Paragraph(
            "This project addresses automated binary classification of 96x96 pixel H&amp;E-stained lymph node "
            "histology patches to detect metastatic breast cancer tissue. It is designed to assist pathologists "
            "in screening whole-slide lymph node sections by flagging tumor regions and reducing missed micrometastases. "
            "Model performance is measured using ROC-AUC (primary ranking metric) and Classification Accuracy at a 0.5 threshold.",
            body_style,
        )
    )

    # 2. Data
    story.append(Paragraph("2. Data", h_style))
    story.append(
        Paragraph(
            "We use the PatchCamelyon (PCam) benchmark (https://github.com/basveeling/pcam), consisting of 96x96 RGB "
            "histopathology patches with binary labels (0 = normal, 1 = metastatic tumor in the central 32x32 region). "
            "Following project specifications, we sample 20,000 training patches (10,016 positive, 50.08%; split 18,000 train / "
            "2,000 validation with seed=42) and evaluate on the full 32,768-patch official test set (16,377 positive, 49.98%). "
            "CNN inputs are scaled to [-1, 1] with random horizontal/vertical flips and 90-degree rotations during training.",
            body_style,
        )
    )

    # 3. Method
    story.append(Paragraph("3. Method", h_style))
    steps = [
        "<b>1. Reproducibility &amp; Split:</b> Fixed random seed=42 across Python, NumPy, PyTorch, and scikit-learn; stratified 18,000/2,000 train/validation split from the 20,000 training patches.",
        "<b>2. Handcrafted Features (Baseline):</b> Extracted 76-dim L1-normalized vectors per patch: uniform LBP (P=8, R=1: 10 bins; P=16, R=2: 18 bins) plus 16-bin RGB colour histograms (48 bins).",
        "<b>3. Random Forest Baseline:</b> Trained RandomForestClassifier (n_estimators=200, max_depth=20, min_samples_leaf=2, random_state=42) on the 20,000x76 feature matrix.",
        "<b>4. Small CNN Architecture:</b> 4-block CNN (3-&gt;32-&gt;64-&gt;128-&gt;128 channels, 3x3 kernels, BatchNorm, ReLU, MaxPool2d(2) x3, AdaptiveAvgPool2d(1)), Dropout(0.3/0.15), Linear(128-&gt;64-&gt;1); 249,505 parameters.",
        "<b>5. CNN Optimization:</b> Trained for 12 epochs (batch size 128) with BCEWithLogitsLoss, AdamW (lr=1e-3, weight_decay=1e-4), and CosineAnnealingLR; best checkpoint chosen by validation AUC.",
        "<b>6. Test-Time Augmentation (TTA):</b> Averaged sigmoid probabilities across 4 flip views (original, horizontal flip, vertical flip, horizontal+vertical flip) on all 32,768 test patches.",
    ]
    for s in steps:
        story.append(Paragraph(s, step_style))

    # 4. Results
    story.append(Paragraph("4. Results", h_style))
    table_data = [
        ["Model", "ROC-AUC", "Accuracy", "TN", "FP", "FN", "TP"],
        ["Random Forest (LBP + Colour Hist)", "0.8933", "80.92%", "14,218", "2,173", "4,078", "12,299"],
        ["Small CNN", "0.9188", "83.02%", "14,441", "1,950", "3,613", "12,764"],
        ["Small CNN + TTA (Flips)", "0.9198", "83.13%", "14,466", "1,925", "3,602", "12,775"],
    ]
    tbl = Table(table_data, colWidths=[66 * mm, 21 * mm, 21 * mm, 17 * mm, 17 * mm, 17 * mm, 17 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 3 * mm))

    roc_img = Image(str(roc_img_path), width=128 * mm, height=98 * mm)
    roc_img.hAlign = "CENTER"
    story.append(roc_img)
    story.append(
        Paragraph(
            "Figure 1: Test set ROC curves comparing Random Forest baseline, Small CNN, and Small CNN + TTA (n = 32,768).",
            caption_style,
        )
    )

    # 5. Analysis
    story.append(Paragraph("5. Analysis", h_style))
    story.append(
        Paragraph(
            "The Small CNN outperformed the LBP + colour histogram Random Forest by +0.0255 AUC (0.9188 vs 0.8933) and "
            "+2.10% accuracy (83.02% vs 80.92%), cutting False Negatives from 4,078 to 3,613 because convolutional filters "
            "learn spatial nuclear morphology that global histograms discard. Adding 4-view flip TTA yielded a consistent "
            "gain to 0.9198 AUC and 83.13% accuracy (FN = 3,602, FP = 1,925). Inspecting False Negatives shows misses occur "
            "primarily on pale, sparsely cellular adipose/stromal patches (e.g., Test #16121, p=0.003; Test #8844, p=0.004) "
            "or when isolated tumor clusters lie near patch borders (Test #12152, p=0.001).",
            body_style,
        )
    )

    # 6. Limits & next step
    story.append(Paragraph("6. Limits &amp; Next Step", h_style))
    story.append(
        Paragraph(
            "<b>Limitation:</b> Training on a 20,000-patch subset (7.6% of PCam) with a lightweight 4-layer CNN leaves "
            "3,602 False Negatives on low-cellularity patches. <b>Next step:</b> Train a ResNet-18 backbone on the full "
            "262,144 PCam training patches with Macenko stain normalization and center-weighted loss.",
            body_style,
        )
    )

    # AI Tools Disclosure
    story.append(Spacer(1, 2 * mm))
    story.append(
        Paragraph(
            "<i>AI Tools Disclosure:</i> AI coding assistance was used to structure the Python pipeline, draft README "
            "documentation, and format this report; all training runs, test metrics, and figures were generated and verified "
            "directly from the repository scripts.",
            ParagraphStyle(
                "Disclosure",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=12,
                textColor=colors.HexColor("#4a5568"),
            ),
        )
    )

    doc.build(story)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_report(root / "report" / "report.pdf", root / "results" / "roc_curves.png")
    print("Generated report/report.pdf")
