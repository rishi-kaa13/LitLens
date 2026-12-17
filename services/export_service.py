"""Document export service for Markdown, DOCX, and PDF research drafts."""

from __future__ import annotations

import io
from xml.sax.saxutils import escape as xml_escape

from docx import Document
from docx.shared import Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from database.models import DRAFT_SECTION_ORDER, ResearchDraft


class ExportService:
    """Exports edited LitLens research drafts to Markdown, DOCX, and PDF."""

    @staticmethod
    def export_markdown(draft: ResearchDraft) -> str:
        """Render a ResearchDraft into clean GitHub-flavored Markdown."""
        lines = [
            f"# {draft.title}",
            "",
            f"**Topic:** {draft.topic or 'General Academic Research'}  ",
            f"**Version:** v{draft.version}  ",
            f"**Generation Mode:** {draft.generation_mode}  ",
            "",
            f"> **Academic Integrity Notice:** {draft.disclaimer}",
            "",
        ]
        for section_name in DRAFT_SECTION_ORDER:
            content = (draft.sections.get(section_name) or "").strip()
            lines.append(f"## {section_name}")
            lines.append("")
            lines.append(content if content else "_Section not yet generated._")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def export_docx(draft: ResearchDraft) -> bytes:
        """Generate a formatted Microsoft Word (.docx) document in memory."""
        doc = Document()

        title_para = doc.add_heading(draft.title, level=0)
        for run in title_para.runs:
            run.font.color.rgb = RGBColor(0x4B, 0x43, 0x54)

        meta = doc.add_paragraph()
        meta_run = meta.add_run(
            f"Topic: {draft.topic or 'General'}  |  Version: v{draft.version}  |  Mode: {draft.generation_mode}"
        )
        meta_run.font.size = Pt(10)
        meta_run.font.color.rgb = RGBColor(0x76, 0x6D, 0x7C)

        notice = doc.add_paragraph()
        notice_run = notice.add_run(f"Academic Integrity Notice: {draft.disclaimer}")
        notice_run.italic = True
        notice_run.font.size = Pt(9.5)
        notice_run.font.color.rgb = RGBColor(0x6D, 0x5B, 0x82)

        for section_name in DRAFT_SECTION_ORDER:
            heading = doc.add_heading(section_name, level=1)
            for run in heading.runs:
                run.font.color.rgb = RGBColor(0x6D, 0x5B, 0x82)

            content = (draft.sections.get(section_name) or "").strip()
            if not content:
                p = doc.add_paragraph("Section not yet generated.")
                p.runs[0].italic = True
            else:
                for block in content.split("\n\n"):
                    cleaned = block.strip()
                    if cleaned:
                        p = doc.add_paragraph(cleaned)
                        for run in p.runs:
                            run.font.size = Pt(11)

        buffer = io.BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    @staticmethod
    def export_pdf(draft: ResearchDraft) -> bytes:
        """Generate a cleanly formatted PDF document using ReportLab."""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            rightMargin=0.85 * inch,
            leftMargin=0.85 * inch,
            topMargin=0.85 * inch,
            bottomMargin=0.85 * inch,
            title=draft.title,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "LitLensTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#4B4354"),
            fontSize=20,
            leading=24,
            spaceAfter=8,
        )
        meta_style = ParagraphStyle(
            "LitLensMeta",
            parent=styles["Normal"],
            textColor=colors.HexColor("#766D7C"),
            fontSize=9.5,
            leading=13,
            spaceAfter=8,
        )
        notice_style = ParagraphStyle(
            "LitLensNotice",
            parent=styles["Italic"],
            textColor=colors.HexColor("#5D4B70"),
            backColor=colors.HexColor("#F7F5F8"),
            borderPadding=6,
            fontSize=9,
            leading=12,
            spaceAfter=14,
        )
        heading_style = ParagraphStyle(
            "LitLensHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#6A5880"),
            fontSize=13,
            leading=17,
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "LitLensBody",
            parent=styles["Normal"],
            textColor=colors.HexColor("#3A3342"),
            fontSize=10.5,
            leading=15,
            spaceAfter=6,
        )

        story = [
            Paragraph(xml_escape(draft.title), title_style),
            Paragraph(
                xml_escape(
                    f"Topic: {draft.topic or 'General'} | Version: v{draft.version} | Mode: {draft.generation_mode}"
                ),
                meta_style,
            ),
            Paragraph(
                xml_escape(f"Academic Integrity Notice: {draft.disclaimer}"),
                notice_style,
            ),
        ]

        for section_name in DRAFT_SECTION_ORDER:
            story.append(Paragraph(xml_escape(section_name), heading_style))
            content = (draft.sections.get(section_name) or "").strip()
            if not content:
                story.append(Paragraph("<i>Section not yet generated.</i>", body_style))
            else:
                for block in content.split("\n\n"):
                    cleaned = block.strip()
                    if cleaned:
                        safe_html = xml_escape(cleaned).replace("\n", "<br/>")
                        story.append(Paragraph(safe_html, body_style))
            story.append(Spacer(1, 4))

        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
