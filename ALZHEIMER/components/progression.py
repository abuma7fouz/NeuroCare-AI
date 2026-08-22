"""
Longitudinal Progression and Research Structural Change Dashboard (TAB 4).
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import PatientAnalysis


def _get_deterioration_badge_color(score: float, review_required: bool = False) -> Tuple[str, str]:
    """Return background and text color for a given structural change score."""
    if review_required:
        return "#3f1414", "#f87171"  # Review required - warning red/coral
    if score <= 20.0:
        return "#1e293b", "#38bdf8"  # Minimal - cyan
    elif score <= 40.0:
        return "#1e293b", "#22c55e"  # Mild - green
    elif score <= 60.0:
        return "#2a2215", "#f59e0b"  # Moderate - yellow/amber
    elif score <= 80.0:
        return "#381717", "#f97316"  # High - orange
    else:
        return "#3f1414", "#ef4444"  # Very High - red


def render_progression_tab(analysis: Optional[PatientAnalysis]):
    """
    Render TAB 4: 📈 Longitudinal Structural Progression & Research Structural Change Score.
    """
    st.markdown("## 📈 Longitudinal Structural Progression")
    st.caption("Morphometric trajectory modeling, Longitudinal QC, and Research Structural Change Score.")

    # Medical & Non-Diagnostic Regulatory Disclaimer
    st.markdown(
        """
        <div style="background:#1e293b; border-left:4px solid #f59e0b; padding:12px 16px; border-radius:4px; margin-bottom:20px; font-size:0.85rem; color:#fde68a;">
            <strong>⚠️ Medical & Research Disclaimer:</strong> These measurements describe longitudinal structural brain changes derived from MRI segmentation. 
            They are not, by themselves, a diagnosis of Alzheimer's disease or any other condition. 
            Clinical interpretation requires correlation with clinical history, cognitive assessments, and other diagnostic modalities.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analysis is None or not analysis.visit_results:
        st.info("💡 Run pipeline analysis on a multi-visit patient cohort to compute longitudinal changes.")
        return

    if len(analysis.visit_results) < 2:
        st.warning("⚠️ Longitudinal comparison requires at least two visits. Current patient has 1 visit.")
        st.markdown(
            """
            <div style="background:#1e293b; border:1px solid #334155; padding:16px; border-radius:8px;">
                <strong>Research Structural Change:</strong> <span style="color:#94a3b8; font-weight:600;">N/A</span><br>
                <span style="font-size:0.85rem; color:#94a3b8;">Reason: Longitudinal progression analysis requires at least two sequential MRI visits.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if analysis.progression is None or not analysis.progression.consecutive_pairs:
        st.warning("No progression pairs could be analyzed.")
        return

    prog = analysis.progression

    # Trajectory stability notice if intermediate visits have reversals or suspicious shifts
    if prog.trajectory_has_unstable_visits:
        st.markdown(
            """
            <div style="background:#2c1515; border:1px solid #dc2626; padding:12px 16px; border-radius:6px; margin-bottom:20px; color:#fca5a5; font-size:0.88rem;">
                <strong>⚠️ Longitudinal Instability Notice:</strong> Intermediate visit measurements contain suspicious volume shifts or consecutive reversals. 
                Intermediate pairs are flagged for review and should not automatically be interpreted as disease progression.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 1. Consecutive Progression Cards
    st.markdown("### 🔄 Consecutive Visit-to-Visit Comparisons")

    for pair in prog.consecutive_pairs:
        bg_col, txt_col = _get_deterioration_badge_color(
            pair.structural_deterioration_percent,
            review_required=pair.review_required,
        )

        with st.container(border=True):
            col_header, col_score = st.columns([2, 1])

            with col_header:
                st.markdown(f"### `{pair.from_visit}` ➔ `{pair.to_visit}`")
                qc_col = "#22c55e" if pair.qc_status == "PASS" else "#f59e0b" if pair.qc_status == "WARNING" else "#ef4444"
                st.markdown(
                    f"""
                    <div style="display:inline-block; background:#0f172a; border:1px solid {qc_col}; color:{qc_col}; font-weight:700; font-size:0.8rem; padding:3px 10px; border-radius:4px; margin-bottom:8px;">
                        QC STATUS: {pair.qc_status}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_score:
                if pair.review_required:
                    score_display = f"{pair.structural_deterioration_percent:.1f}%"
                    level_display = "Review Required"
                else:
                    score_display = f"{pair.structural_deterioration_percent:.1f}%"
                    level_display = pair.structural_deterioration_level

                st.markdown(
                    f"""
                    <div style="background:{bg_col}; border:1px solid {txt_col}; padding:10px 14px; border-radius:8px; text-align:center;">
                        <div style="font-size:0.72rem; color:#94a3b8; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;">Research Structural Change</div>
                        <div style="font-size:1.6rem; font-weight:800; color:{txt_col};">{score_display}</div>
                        <div style="font-size:0.8rem; font-weight:600; color:{txt_col};">{level_display}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Longitudinal Interpretation / Warnings Box
            if pair.review_required:
                st.markdown(
                    f"""
                    <div style="background:#2c1515; border-left:4px solid #ef4444; padding:10px 14px; border-radius:4px; margin-top:10px; margin-bottom:12px; font-size:0.85rem; color:#fca5a5;">
                        <strong>⚠️ Longitudinal Interpretation: REVIEW REQUIRED</strong><br>
                        {'<br>'.join('• ' + r for r in pair.review_reasons)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Section A: Observed Regional Volume Changes
            st.markdown("#### A. Observed Regional Volume Changes")
            c1, c2, c3 = st.columns(3)

            # Hippocampus
            with c1:
                h_chg = pair.hippocampus.percentage_change
                h_col = "#ef4444" if h_chg < 0 else "#38bdf8"
                h_arr = "↓" if h_chg < 0 else "↑"
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #334155; border-left:4px solid {h_col}; padding:12px; border-radius:6px;">
                        <div style="font-size:0.75rem; color:#94a3b8; font-weight:600;">HIPPOCAMPUS</div>
                        <div style="font-size:1.3rem; font-weight:700; color:{h_col};">{h_arr} {h_chg:+.2f}%</div>
                        <div style="font-size:0.75rem; color:#94a3b8;">Observed change</div>
                        <div style="font-size:0.8rem; color:#cbd5e1; margin-top:2px;">
                            {pair.hippocampus.old_volume_ml:.2f} mL ➔ {pair.hippocampus.new_volume_ml:.2f} mL ({pair.hippocampus.absolute_change_ml:+.2f} mL)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Whole Brain
            with c2:
                b_chg = pair.whole_brain.percentage_change
                b_col = "#ef4444" if b_chg < 0 else "#38bdf8"
                b_arr = "↓" if b_chg < 0 else "↑"
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #334155; border-left:4px solid {b_col}; padding:12px; border-radius:6px;">
                        <div style="font-size:0.75rem; color:#94a3b8; font-weight:600;">WHOLE BRAIN</div>
                        <div style="font-size:1.3rem; font-weight:700; color:{b_col};">{b_arr} {b_chg:+.2f}%</div>
                        <div style="font-size:0.75rem; color:#94a3b8;">Observed change</div>
                        <div style="font-size:0.8rem; color:#cbd5e1; margin-top:2px;">
                            {pair.whole_brain.old_volume_ml:.1f} mL ➔ {pair.whole_brain.new_volume_ml:.1f} mL ({pair.whole_brain.absolute_change_ml:+.1f} mL)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Ventricles
            with c3:
                v_chg = pair.ventricles.percentage_change
                v_col = "#f59e0b" if v_chg > 0 else "#22c55e"
                v_arr = "↑" if v_chg > 0 else "↓"
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #334155; border-left:4px solid {v_col}; padding:12px; border-radius:6px;">
                        <div style="font-size:0.75rem; color:#94a3b8; font-weight:600;">VENTRICLES</div>
                        <div style="font-size:1.3rem; font-weight:700; color:{v_col};">{v_arr} {v_chg:+.2f}%</div>
                        <div style="font-size:0.75rem; color:#94a3b8;">Observed change</div>
                        <div style="font-size:0.8rem; color:#cbd5e1; margin-top:2px;">
                            {pair.ventricles.old_volume_ml:.2f} mL ➔ {pair.ventricles.new_volume_ml:.2f} mL ({pair.ventricles.absolute_change_ml:+.2f} mL)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Section B: Expandable QC Details
            with st.expander("🔍 View QC Details"):
                st.markdown("##### Registration & Alignment Quality")
                reg_qc = pair.registration_qc
                sim = reg_qc.get("similarity") if isinstance(reg_qc.get("similarity"), dict) else {}
                ncc_val = sim.get("ncc") if isinstance(sim, dict) else None
                ncc_str = f"{ncc_val:.4f} ({sim.get('quality', 'Available')})" if ncc_val is not None else "QC metric unavailable"

                st.markdown(
                    f"""
                    - **Registration Backend:** `{reg_qc.get('backend', 'QC metric unavailable')}`
                    - **Alignment Stages:** `{', '.join(reg_qc.get('stages', ['Rigid', 'Affine']))}`
                    - **Image Similarity (NCC):** `{ncc_str}`
                    - **Elapsed Registration Time:** `{reg_qc.get('elapsed_seconds', 'N/A')} s`
                    """
                )

                st.markdown("##### Suspicious ROIs & Consistency Checks")
                if pair.suspicious_rois:
                    susp_rows = []
                    for sr in pair.suspicious_rois:
                        susp_rows.append({
                            "ROI": sr.get("roi_name"),
                            "Old (mL)": sr.get("old_volume_ml"),
                            "New (mL)": sr.get("new_volume_ml"),
                            "Change (%)": f"{sr.get('percentage_change'):+.2f}%",
                            "QC Flag": sr.get("qc_status"),
                            "Reason": sr.get("reason"),
                        })
                    st.dataframe(pd.DataFrame(susp_rows), use_container_width=True, hide_index=True)
                else:
                    st.success("✓ All primary ROIs within expected longitudinal consistency thresholds.")

            # Section C: Expandable Mathematical Structural Change Details
            with st.expander("📊 View Mathematical Structural Change Details"):
                st.markdown(
                    f"""
                    | Structure | Raw Observed Change | Directional Signal ($f_i$) | Normalized Contribution ($z_i$) | Weight ($w_i$) |
                    |---|---|---|---|---|
                    | **Hippocampus** | `{pair.hippocampus.percentage_change:+.2f}%` | `{pair.directional_signals.get('hippocampus', 0):.2f}%` (atrophy) | `{pair.normalized_signals.get('hippocampus', 0):.1f}%` | `{pair.weights.get('hippocampus', 0.33):.2f}` |
                    | **Whole Brain** | `{pair.whole_brain.percentage_change:+.2f}%` | `{pair.directional_signals.get('whole_brain', 0):.2f}%` (parenchyma loss) | `{pair.normalized_signals.get('whole_brain', 0):.1f}%` | `{pair.weights.get('whole_brain', 0.33):.2f}` |
                    | **Ventricles** | `{pair.ventricles.percentage_change:+.2f}%` | `{pair.directional_signals.get('ventricles', 0):.2f}%` (expansion) | `{pair.normalized_signals.get('ventricles', 0):.1f}%` | `{pair.weights.get('ventricles', 0.33):.2f}` |
                    
                    **Weighted Combined Score:** `{pair.structural_deterioration_percent:.1f}%` ({pair.structural_deterioration_level})
                    """
                )

            # Annualized rates
            if pair.interval_years is not None and pair.interval_years > 0:
                st.markdown(
                    f"⏱️ **Elapsed Interval:** `{pair.interval_years:.2f} years` | "
                    f"**Hippocampus Annualized:** `{pair.hippocampus.annualized_rate_percent:+.2f}% / year` | "
                    f"**Whole Brain Annualized:** `{pair.whole_brain.annualized_rate_percent:+.2f}% / year`"
                )
            else:
                st.caption("⏱️ *Annualized Rate: Not available — visit acquisition dates required for annual calibration.*")

    # 2. Overall First-to-Last Comparison (if >=3 visits)
    if prog.first_to_last and len(analysis.visit_results) > 2:
        f2l = prog.first_to_last
        bg_col, txt_col = _get_deterioration_badge_color(
            f2l.structural_deterioration_percent,
            review_required=f2l.review_required,
        )

        st.markdown("---")
        with st.container(border=True):
            col_f_h, col_f_s = st.columns([2, 1])
            with col_f_h:
                st.markdown(f"### 🏁 FIRST-TO-LAST OBSERVED CHANGE: `{f2l.from_visit}` ➔ `{f2l.to_visit}`")
                st.caption("Cumulative observed anatomical change across the complete longitudinal span")
                st.markdown(
                    f"- **Hippocampus Cumulative Change:** `{f2l.hippocampus.percentage_change:+.2f}%` ({f2l.hippocampus.absolute_change_ml:+.2f} mL)\n"
                    f"- **Whole Brain Cumulative Change:** `{f2l.whole_brain.percentage_change:+.2f}%` ({f2l.whole_brain.absolute_change_ml:+.1f} mL)\n"
                    f"- **Ventricles Cumulative Change:** `{f2l.ventricles.percentage_change:+.2f}%` ({f2l.ventricles.absolute_change_ml:+.2f} mL)"
                )
            with col_f_s:
                st.markdown(
                    f"""
                    <div style="background:{bg_col}; border:1px solid {txt_col}; padding:12px; border-radius:8px; text-align:center;">
                        <div style="font-size:0.72rem; color:#94a3b8; font-weight:700; text-transform:uppercase;">First-to-Last Structural Score</div>
                        <div style="font-size:1.8rem; font-weight:800; color:{txt_col};">{f2l.structural_deterioration_percent:.1f}%</div>
                        <div style="font-size:0.82rem; font-weight:600; color:{txt_col};">{f2l.structural_deterioration_level}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # 3. Interactive Trajectory Charts
    st.markdown("### 📊 Longitudinal Trajectory Curves")

    pair_labels = [f"{p.from_visit}→{p.to_visit}" for p in prog.consecutive_pairs]
    det_scores = [p.structural_deterioration_percent for p in prog.consecutive_pairs]

    col_t1, col_t2 = st.columns(2)

    with col_t1:
        fig_det = go.Figure()
        fig_det.add_trace(go.Bar(
            x=pair_labels,
            y=det_scores,
            text=[f"{s:.1f}%" for s in det_scores],
            textposition="auto",
            marker=dict(
                color=["#38bdf8" if s <= 20 else "#22c55e" if s <= 40 else "#f59e0b" if s <= 60 else "#f97316" if s <= 80 else "#ef4444" for s in det_scores],
            ),
            name="Research Structural Score %",
        ))
        fig_det.update_layout(
            title="Research Structural Score per Transition",
            xaxis_title="Interval Transition",
            yaxis_title="Structural Score (0–100%)",
            yaxis=dict(range=[0, 100]),
            template="plotly_dark",
            height=340,
        )
        st.plotly_chart(fig_det, use_container_width=True)

    with col_t2:
        visit_names = [vr.visit_id for vr in analysis.visit_results]
        hipp_vols = [vr.volumes.hippocampus.volume_ml for vr in analysis.visit_results if vr.volumes]
        vent_vols = [vr.volumes.ventricles.volume_ml for vr in analysis.visit_results if vr.volumes]

        fig_vols = go.Figure()
        fig_vols.add_trace(go.Scatter(
            x=visit_names,
            y=hipp_vols,
            mode="lines+markers",
            name="Hippocampus (mL)",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=8),
        ))
        fig_vols.add_trace(go.Scatter(
            x=visit_names,
            y=vent_vols,
            mode="lines+markers",
            name="Ventricles (mL)",
            line=dict(color="#f59e0b", width=3),
            marker=dict(size=8, symbol="diamond"),
        ))
        fig_vols.update_layout(
            title="Anatomical Volumes Trajectory",
            xaxis_title="Visit Sequence",
            yaxis_title="Volume (mL)",
            template="plotly_dark",
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_vols, use_container_width=True)
