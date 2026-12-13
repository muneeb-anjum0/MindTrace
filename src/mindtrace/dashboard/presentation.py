"""Editorial composition; native Streamlit owns widget colors and state styling."""

from typing import Any

import streamlit as st

THEME = {
    "base": "light",
    "primaryColor": "#E63946",
    "backgroundColor": "#FAF9F6",
    "secondaryBackgroundColor": "#F0EEE9",
    "textColor": "#171717",
    "font": "sans serif",
}


def identity() -> None:
    st.markdown(
        """<style>
.mt-masthead {border-bottom:5px solid #171717;padding:12px 0 20px;margin-bottom:28px}
.mt-masthead .mt-kicker {font:700 12px monospace;letter-spacing:.18em;color:#666666}
.mt-masthead .mt-title {font:900 clamp(36px,5vw,68px)/1 sans-serif;
letter-spacing:-.065em;color:#171717;margin:12px 0}
.mt-stamp {display:inline-block;background:#F4D35E;color:#171717;padding:6px 10px;
font:700 11px monospace;transform:rotate(-2deg);border:2px solid #171717}
.mt-dots {height:18px;background-image:radial-gradient(#171717 1px,transparent 1px);
background-size:7px 7px;max-width:200px;margin-top:14px}
.st-key-scoreboard [data-testid="stMetric"] {border-top:4px solid #171717;
padding:18px 8px;border-bottom:1px solid #171717}
.st-key-scoreboard [data-testid="stColumn"]:first-child {border-left:8px solid #E63946}
/* Contrast-only exceptions: native red tags need black text for AA;
   disabled controls remain readable without making them appear enabled. */
[data-testid="stMultiSelect"] [data-tag] > span,
[data-testid="stMultiSelect"] [data-tag] > button {color:#000000}
[data-testid="stButton"] button:disabled {color:#666666;opacity:1}
.st-key-notebook {border-left:6px solid #F4D35E;padding-left:22px}
.st-key-workbench {border-top:3px solid #171717;padding-top:20px}
@media (prefers-reduced-motion: reduce) {
.mt-stamp {transform:none}
}
</style>""",
        unsafe_allow_html=True,
    )


def masthead(number: int, title: str, description: str) -> None:
    # All text comes from fixed application labels, never API/model output.
    st.markdown(
        f'<div class="mt-masthead"><div class="mt-kicker">MINDTRACE / RESEARCH DESK '
        f'/ {number:02d}</div><div class="mt-title">{title}</div>'
        f'<span class="mt-stamp">LOCAL EXPERIMENTS • TRACEABLE EVIDENCE</span>'
        '<div class="mt-dots" aria-hidden="true"></div></div>',
        unsafe_allow_html=True,
    )
    st.caption(description)


def scientific_chart(figure: Any) -> None:
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="#FAF9F6",
        plot_bgcolor="#FFFFFF",
        font={"family": "Arial, sans-serif", "color": "#171717", "size": 13},
        hoverlabel={"bgcolor": "#FFFFFF", "font_color": "#171717"},
        height=340,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"orientation": "h", "y": -0.2},
    )
    figure.update_xaxes(linecolor="#171717", gridcolor="#E5E2DA")
    figure.update_yaxes(linecolor="#171717", gridcolor="#E5E2DA")
    st.plotly_chart(figure, theme=None, width="stretch")
