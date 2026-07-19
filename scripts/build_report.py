"""Build docs/report.pdf in the style and structure of the original report."""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "report.pdf"
RED = colors.HexColor("#9B0000")
GOLD = colors.HexColor("#C58A00")
TEXT = colors.HexColor("#111827")
GRAY = colors.HexColor("#F3F4F6")


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=27, leading=33, textColor=RED, spaceAfter=12),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName="Helvetica",
                                   fontSize=11, leading=15, textColor=colors.HexColor("#4B5563")),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold",
                             fontSize=15, leading=18, textColor=TEXT, spaceBefore=5, spaceAfter=7),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=11.5, leading=14, textColor=TEXT, spaceBefore=7, spaceAfter=5),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Times-Roman",
                               fontSize=9.3, leading=13.3, textColor=TEXT, spaceAfter=6),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName="Times-Roman",
                                fontSize=8.4, leading=11.5, textColor=TEXT, leftIndent=10,
                                firstLineIndent=-7, spaceAfter=4),
    }


def page_decor(canvas, document):
    canvas.saveState(); width, height = A4
    if document.page > 1:
        canvas.setFont("Times-Italic", 8.5); canvas.setFillColor(colors.HexColor("#374151"))
        canvas.drawCentredString(width / 2, height - 13 * mm,
                                 "Traffic Sign Classification Using a Lightweight CNN with Data Augmentation")
    canvas.setStrokeColor(colors.HexColor("#6B7280")); canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 18 * mm, width - 20 * mm, 18 * mm)
    canvas.setFont("Times-Roman", 8); canvas.setFillColor(TEXT)
    canvas.drawRightString(width - 20 * mm, 12 * mm, f"Page {document.page} of 4")
    canvas.restoreState()


def table(rows, widths, align_right_last=False):
    t = Table(rows, colWidths=widths, repeatRows=1)
    commands = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("LEADING", (0, 0), (-1, -1), 10.5),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for row in range(2, len(rows), 2): commands.append(("BACKGROUND", (0, row), (-1, row), GRAY))
    if align_right_last: commands.append(("ALIGN", (-1, 1), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(commands)); return t


def p(text, style): return Paragraph(text, style)


def story():
    s = make_styles(); items = []
    items += [Spacer(1, 20 * mm)]
    # Gold rules and large red title mirror the original report's visual hierarchy.
    rule = Table([[""]], colWidths=[165 * mm], rowHeights=[1])
    rule.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, -1), 1.0, GOLD)]))
    items += [rule, Spacer(1, 9 * mm),
              p("Traffic Sign Classification Using a<br/>Lightweight CNN with Data Augmentation", s["title"]),
              Spacer(1, 2 * mm), p("Public technical report | GTSRB 43-class classification", s["subtitle"]),
              Spacer(1, 9 * mm), rule, Spacer(1, 18 * mm), p("1 Introduction", s["h1"])]
    items.append(p("Traffic sign recognition is an important component of autonomous driving and driver-assistance systems. Images captured in real environments vary because of illumination, viewing angle, scale, and motion. This work develops a compact convolutional neural network for classification on the German Traffic Sign Recognition Benchmark (GTSRB). The objective is to retain a small computational footprint while achieving reliable performance through appropriate preprocessing, training-only data augmentation, and careful evaluation.", s["body"]))
    items.append(p("The system pipeline consists of dataset loading, preprocessing, augmentation, model training, validation, checkpoint selection, and evaluation on the official independent test set. Brightness and contrast perturbations are applied only to training images to simulate illumination changes. Validation and test preprocessing remain deterministic.", s["body"]))
    items.append(p("Five included checkpoints achieve a mean Top-1 accuracy of <b>95.22%</b> on all 12,630 official test images, with a standard deviation of 0.68 percentage points. This value is the mean of five separate checkpoint evaluations and is not a prediction ensemble.", s["body"]))

    items += [PageBreak(), p("2 Methods", s["h1"]), p("2.1 Model Architecture", s["h2"])]
    items.append(p("The CNN contains three convolutional blocks. Each block includes a 3 x 3 convolution with bias disabled, batch normalization, ReLU activation, and 2 x 2 max pooling. Channel counts increase from 16 to 32 and 64 while spatial resolution decreases from 48 x 48 to 6 x 6. Global average pooling converts the final feature map into 64 values, followed by dropout and two fully connected layers that output 43 class logits.", s["body"]))
    items.append(table([["Stage", "Output shape"], ["RGB input", "3 x 48 x 48"], ["Block 1", "16 x 24 x 24"], ["Block 2", "32 x 12 x 12"], ["Block 3", "64 x 6 x 6"], ["Global average pooling", "64 x 1 x 1"], ["Classifier", "43 logits"]], [95 * mm, 70 * mm]))
    items += [Spacer(1, 3 * mm), p("The model contains 37,563 trainable parameters. Convolutional biases are omitted because the following batch-normalization layers already include learnable offsets.", s["body"]), p("2.2 Data Augmentation and Preprocessing", s["h2"])]
    items.append(p("Brightness and contrast jitter with strength 0.4 are applied only to training images. All splits are resized to 48 x 48 and converted with ToTensor, which maps 8-bit pixels into the [0, 1] interval.", s["body"]))
    items.append(table([["Split", "Processing"], ["Training", "Brightness/contrast jitter, resize, ToTensor"], ["Validation", "Resize, ToTensor"], ["Test", "Resize, ToTensor"]], [45 * mm, 120 * mm]))
    items.append(Spacer(1, 3 * mm)); items.append(p("No input Normalize transform is used for the included checkpoints. An earlier test pipeline applied Normalize(0.5, 0.5) only to test images, changing their range to [-1, 1] despite training on [0, 1]. Removing that test-only operation restored preprocessing consistency. Any future normalization must be applied identically to all splits and followed by retraining.", s["body"]))
    items += [p("2.3 Training Strategy", s["h2"]), p("Training uses AdamW, cross-entropy loss, a learning rate of 0.002, weight decay of 0.0001, a default batch size of 64, and 25 epochs per fold. The best checkpoint is saved whenever validation accuracy improves. The current public code uses StratifiedGroupKFold: class labels provide stratification, while class and track numbers identify one physical sign. This prevents neighboring frames of the same sign from leaking across a fold.", s["body"]), p("3 Experimental Setup", s["h1"])]
    items.append(p("The local dataset contains 39,209 official training images and 12,630 official test images from 43 classes. Testing uses model.eval() and torch.inference_mode(). Metrics include Top-1 accuracy, dynamically calculated per-class accuracy, and standard deviation across independently evaluated checkpoints.", s["body"]))

    items += [PageBreak(), p("4 Results and Discussion", s["h1"]), p("4.1 Independent Test Results", s["h2"])]
    items.append(table([["Checkpoint", "Accuracy"], ["Checkpoint 01", "96.37%"], ["Checkpoint 02", "94.45%"], ["Checkpoint 03", "94.67%"], ["Checkpoint 04", "95.51%"], ["Checkpoint 05", "95.11%"], ["Mean", "95.22%"], ["Standard deviation", "0.68 percentage points"]], [95 * mm, 70 * mm], True))
    items += [Spacer(1, 4 * mm), p("The five checkpoints were evaluated separately on the independent official test set. The compact spread indicates similar generalization across the saved models. Their mean is a summary statistic, not a prediction ensemble.", s["body"]), p("4.2 Preprocessing Consistency", s["h2"])]
    items.append(p("With the test-only Normalize operation, the same checkpoints averaged approximately 76% in a controlled re-evaluation. Restoring the [0, 1] representation used during training increased the mean to 95.22%. The comparison shows that preprocessing is part of the learned system: fixed weights and batch-normalization statistics expect the distribution used during training.", s["body"]))
    items += [p("4.3 Validation Protocol", s["h2"]), p("The checkpoints were created by an earlier image-level fold workflow. GTSRB filenames show that neighboring frames can originate from one physical sign, so the former split could place highly similar frames in both training and validation. The old validation score is therefore omitted. New experiments should use the public track-aware grouped split, which asserts zero track overlap.", s["body"]), p("Future Work", s["h2"])]
    items.append(p("Future experiments can train new checkpoints with the track-aware folds, add fixed robustness suites for blur and adverse weather, compare the compact model with MobileNet or ResNet-18, and evaluate a clearly labeled checkpoint ensemble separately from single-model results.", s["body"]))
    items += [p("5 Conclusion", s["h1"]), p("This work presents a lightweight CNN for 43-class traffic-sign classification. Global average pooling limits the model to 37,563 parameters, while brightness and contrast augmentation expose it to illumination variation. After correcting the train/test preprocessing mismatch, five checkpoints achieved a mean accuracy of 95.22% on the official independent test set. The public training pipeline also replaces image-level folds with track-aware grouped folds, improving the reliability of future validation experiments.", s["body"])]

    items += [PageBreak(), p("References", s["h1"])]
    refs = [
        "1. Stallkamp, J., Schlipsing, M., Salmen, J., and Igel, C. (2011). The German Traffic Sign Recognition Benchmark: A multi-class classification competition. IJCNN. DOI: 10.1109/IJCNN.2011.6033395.",
        "2. Ioffe, S., and Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML. arXiv:1502.03167.",
        "3. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. arXiv:1711.05101.",
    ]
    for ref in refs: items.append(p(ref, s["small"]))
    items += [Spacer(1, 8 * mm), p("Notes on reproducibility", s["h2"]),
              p("The repository includes version-pinned dependencies, five checkpoint files, automated tests, grouped-fold overlap checks, dynamic evaluation metrics, and editable report sources. Dataset images and annotations are not redistributed.", s["body"]),
              p("Code license: MIT. GTSRB data remain subject to their original terms.", s["body"])]
    return items


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=22 * mm, bottomMargin=22 * mm,
                            title="Traffic Sign Classification Using a Lightweight CNN with Data Augmentation",
                            author="", subject="Public technical report")
    doc.build(story(), onFirstPage=page_decor, onLaterPages=page_decor)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__": main()

