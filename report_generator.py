"""
PDF Report Generator for CBPM Anomaly Detection System.
Generates comprehensive PDF reports with predictions, charts, and analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime
import io

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, Image
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


class ReportGenerator:
    """
    Generates PDF reports for CBPM predictions.
    """
    
    def __init__(self, output_dir: Path = None):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save reports
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError(
                "reportlab not installed. Install with: pip install reportlab"
            )
        
        from config import PROJECT_ROOT
        
        if output_dir is None:
            output_dir = PROJECT_ROOT / "reports"
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup styles
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        # Section header
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading1'],
            fontSize=16,
            textColor=colors.HexColor('#2ca02c'),
            spaceAfter=12,
            spaceBefore=12
        ))
        
        # Subsection header
        self.styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#d62728'),
            spaceAfter=10
        ))
        
        # Decision box style
        self.styles.add(ParagraphStyle(
            name='DecisionBox',
            parent=self.styles['Normal'],
            fontSize=18,
            textColor=colors.white,
            alignment=TA_CENTER,
            spaceAfter=20
        ))
    
    def generate_prediction_report(
        self,
        result: Dict[str, Any],
        file_name: str,
        dataset_name: str = "Unknown",
        include_charts: bool = False
    ) -> Path:
        """
        Generate PDF report for a single prediction.
        
        Args:
            result: Prediction result dictionary
            file_name: Name of the analyzed file
            dataset_name: Dataset identifier
            include_charts: Whether to include charts (requires matplotlib)
        
        Returns:
            Path to generated PDF report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"prediction_report_{timestamp}.pdf"
        report_path = self.output_dir / report_name
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(report_path),
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        
        # Build content
        story = []
        
        # Title
        story.append(Paragraph(
            "CBPM Bearing Anomaly Detection Report",
            self.styles['CustomTitle']
        ))
        story.append(Spacer(1, 12))
        
        # Report metadata
        metadata = [
            ["Report Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ["File Analyzed:", file_name],
            ["Dataset:", dataset_name],
        ]
        
        metadata_table = Table(metadata, colWidths=[2*inch, 4*inch])
        metadata_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        story.append(metadata_table)
        story.append(Spacer(1, 20))
        
        # Decision section
        story.append(Paragraph("Prediction Result", self.styles['SectionHeader']))
        
        decision = result["decision"]
        decision_color = colors.red if decision == "FAULTY" else colors.green
        
        decision_data = [[decision]]
        decision_table = Table(decision_data, colWidths=[6*inch])
        decision_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 24),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
            ('BACKGROUND', (0, 0), (-1, -1), decision_color),
            ('PADDING', (0, 0), (-1, -1), 20),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        
        story.append(decision_table)
        story.append(Spacer(1, 20))
        
        # Key metrics
        story.append(Paragraph("Key Metrics", self.styles['SectionHeader']))
        
        metrics_data = [
            ["Metric", "Value"],
            ["Anomalous Fraction", f"{result['anomalous_fraction']:.2%}"],
            ["Windows Analyzed", str(result['n_windows'])],
            ["Total Data Points", str(result['n_rows'])],
            ["Threshold Used", f"{result['threshold']:.5f}"],
        ]
        
        metrics_table = Table(metrics_data, colWidths=[3*inch, 3*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        
        story.append(metrics_table)
        story.append(Spacer(1, 20))
        
        # Adaptive override section
        if result.get('decision_override', False):
            story.append(Paragraph("Adaptive Override", self.styles['SectionHeader']))
            
            override_text = (
                f"<b>Standard prediction was overridden by adaptive logic.</b><br/><br/>"
                f"Reason: {result.get('override_reason', 'Unknown')}<br/><br/>"
                f"This file would have been classified as NORMAL by standard "
                f"anomaly detection alone, but the fault classifier detected a "
                f"high-confidence fault."
            )
            
            story.append(Paragraph(override_text, self.styles['Normal']))
            story.append(Spacer(1, 20))
        
        # Fault classification section
        if 'fault_prediction' in result and result['fault_prediction']:
            fault_pred = result['fault_prediction']
            
            if 'error' not in fault_pred:
                story.append(Paragraph("Fault Classification", self.styles['SectionHeader']))
                
                predicted_fault = fault_pred.get('predicted_fault', 'Unknown')
                confidence = fault_pred.get('confidence', 0.0)
                
                fault_info = [
                    ["Predicted Fault Type:", predicted_fault],
                    ["Confidence:", f"{confidence:.1%}"],
                ]
                
                fault_table = Table(fault_info, colWidths=[2.5*inch, 3.5*inch])
                fault_table.setStyle(TableStyle([
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('BACKGROUND', (0, 0), (-1, -1), colors.lightblue),
                ]))
                
                story.append(fault_table)
                story.append(Spacer(1, 12))
                
                # Top predictions
                if 'top_predictions' in fault_pred and fault_pred['top_predictions']:
                    story.append(Paragraph("Top 3 Predictions:", self.styles['SubsectionHeader']))
                    
                    top_pred_data = [["Rank", "Fault Type", "Probability"]]
                    
                    for i, pred in enumerate(fault_pred['top_predictions'][:3], 1):
                        if isinstance(pred, tuple):
                            fault_name, prob = pred
                        else:
                            fault_name = pred.get('fault', 'Unknown')
                            prob = pred.get('probability', 0.0)
                        
                        top_pred_data.append([str(i), fault_name, f"{prob:.1%}"])
                    
                    top_pred_table = Table(top_pred_data, colWidths=[1*inch, 3.5*inch, 1.5*inch])
                    top_pred_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, 0), 11),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ]))
                    
                    story.append(top_pred_table)
                    story.append(Spacer(1, 20))
        
        # Uncertainty section
        if 'anomaly_uncertainty' in result and 'error' not in str(result['anomaly_uncertainty']):
            story.append(Paragraph("Uncertainty Analysis", self.styles['SectionHeader']))
            
            anom_unc = result['anomaly_uncertainty']
            
            unc_data = [
                ["Metric", "Value"],
                ["Uncertainty Level", anom_unc.get('uncertainty_level', 'Unknown')],
                ["Decision Stability", f"{anom_unc.get('decision_stability', 0):.1%}"],
                ["Distance from Threshold", f"{anom_unc.get('threshold_distance_sigma', 0):.1f}σ"],
            ]
            
            if result.get('fault_uncertainty'):
                fault_unc = result['fault_uncertainty']
                unc_data.append(["Fault Uncertainty", fault_unc.get('uncertainty_level', 'Unknown')])
                unc_data.append(["Classification Margin", f"{fault_unc.get('margin', 0):.1%}"])
            
            unc_table = Table(unc_data, colWidths=[3*inch, 3*inch])
            unc_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightyellow),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            
            story.append(unc_table)
            story.append(Spacer(1, 12))
            
            # Recommendation
            recommendation = result.get('uncertainty_recommendation', 'No recommendation available')
            story.append(Paragraph(f"<b>Recommendation:</b> {recommendation}", self.styles['Normal']))
            story.append(Spacer(1, 20))
        
        # Explanation section
        if 'explanation' in result and 'error' not in str(result['explanation']):
            story.append(Paragraph("Explainability", self.styles['SectionHeader']))
            
            explanation = result['explanation']
            
            if 'explanation_text' in explanation:
                story.append(Paragraph(explanation['explanation_text'], self.styles['Normal']))
                story.append(Spacer(1, 12))
            
            # Top deviating features
            if 'top_deviations' in explanation:
                story.append(Paragraph("Top Deviating Features:", self.styles['SubsectionHeader']))
                
                dev_data = [["Feature", "Z-Score", "% Change", "Severity"]]
                
                for dev in explanation['top_deviations'][:5]:
                    dev_data.append([
                        dev['feature'],
                        f"{dev['z_score']:.2f}",
                        f"{dev['pct_change']:.1f}%",
                        dev['severity']
                    ])
                
                dev_table = Table(dev_data, colWidths=[2.5*inch, 1.2*inch, 1.3*inch, 1*inch])
                dev_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightcyan),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('FONTSIZE', (0, 1), (-1, -1), 9),
                ]))
                
                story.append(dev_table)
                story.append(Spacer(1, 20))
        
        # Footer
        story.append(Spacer(1, 30))
        footer_text = (
            "<i>This report was automatically generated by the CBPM Bearing "
            "Anomaly Detection System. For questions or support, contact your "
            "system administrator.</i>"
        )
        story.append(Paragraph(footer_text, self.styles['Normal']))
        
        # Build PDF
        doc.build(story)
        
        return report_path
    
    def generate_batch_report(
        self,
        results: List[Dict[str, Any]],
        dataset_name: str = "Unknown"
    ) -> Path:
        """
        Generate PDF report for multiple predictions.
        
        Args:
            results: List of prediction result dictionaries
            dataset_name: Dataset identifier
        
        Returns:
            Path to generated PDF report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"batch_report_{timestamp}.pdf"
        report_path = self.output_dir / report_name
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(report_path),
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        
        story = []
        
        # Title
        story.append(Paragraph(
            "CBPM Batch Analysis Report",
            self.styles['CustomTitle']
        ))
        story.append(Spacer(1, 12))
        
        # Summary statistics
        total_files = len(results)
        faulty_count = sum(1 for r in results if r['decision'] == 'FAULTY')
        normal_count = total_files - faulty_count
        
        summary_data = [
            ["Total Files Analyzed:", str(total_files)],
            ["Faulty Files:", str(faulty_count)],
            ["Normal Files:", str(normal_count)],
            ["Detection Rate:", f"{faulty_count/total_files:.1%}" if total_files > 0 else "N/A"],
            ["Dataset:", dataset_name],
            ["Report Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ]
        
        summary_table = Table(summary_data, colWidths=[2.5*inch, 3.5*inch])
        summary_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('BACKGROUND', (0, 0), (-1, -1), colors.lightblue),
        ]))
        
        story.append(summary_table)
        story.append(Spacer(1, 30))
        
        # Individual results
        story.append(Paragraph("Individual Results", self.styles['SectionHeader']))
        story.append(Spacer(1, 12))
        
        results_data = [["File", "Decision", "Anomalous %", "Fault Type"]]
        
        for r in results:
            file_name = r.get('file_name', 'Unknown')
            decision = r['decision']
            anom_frac = f"{r['anomalous_fraction']:.1%}"
            
            fault_type = "N/A"
            if 'fault_prediction' in r and r['fault_prediction']:
                fault_type = r['fault_prediction'].get('predicted_fault', 'N/A')
            
            results_data.append([file_name, decision, anom_frac, fault_type])
        
        results_table = Table(results_data, colWidths=[2.2*inch, 1.2*inch, 1.2*inch, 1.4*inch])
        results_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))
        
        story.append(results_table)
        
        # Build PDF
        doc.build(story)
        
        return report_path


def generate_report_for_prediction(
    result: Dict[str, Any],
    file_name: str,
    dataset_name: str = "Unknown"
) -> Path:
    """
    Convenience function to generate a PDF report.
    
    Args:
        result: Prediction result dictionary
        file_name: Name of analyzed file
        dataset_name: Dataset identifier
    
    Returns:
        Path to generated PDF report
    """
    generator = ReportGenerator()
    return generator.generate_prediction_report(result, file_name, dataset_name)
