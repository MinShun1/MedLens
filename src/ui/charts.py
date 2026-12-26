"""Charts, drawn like readings on a bedside monitor: sky-blue bars on a navy
screen, with a yellow marker for what matters."""

import math

import altair as alt
import numpy as np
import pandas as pd

from src.results import RetrievedRecord

# Contrast against the screen: 7.0:1 for ACCENT and CONTEXT, and 9.0:1 for MARKER.
# The dark labels drawn on ACCENT have 8.6:1.
ACCENT = "#97C6DA"
CONTEXT = "#97C6DA"
MARKER = "#FFD277"
LABEL = "#12233A"
SCREEN = {
    "background": "#1B3350",
    "view": {"stroke": None},
    "axis": {"labelColor": "#D6E6EE", "titleColor": "#FFFFFF", "gridColor": "#35526F", "domainColor": "#35526F", "tickColor": "#35526F"},
}
BIN_WIDTH = 0.01


def diagnosis_bars(counts: pd.DataFrame) -> alt.LayerChart:
    """Records per diagnosis, largest first. Expects columns: diagnosis, records, share."""
    base = alt.Chart(counts).encode(
        y=alt.Y(
            "diagnosis:N",
            sort="-x",
            title=None,
            axis=alt.Axis(ticks=False, domain=False, labelLimit=240, minExtent=175, labelPadding=10, labelFontSize=13),
        ),
        x=alt.X("records:Q", title=None, axis=None, scale=alt.Scale(domainMin=0)),
        tooltip=[
            alt.Tooltip("diagnosis:N", title="Diagnosis"),
            alt.Tooltip("records:Q", title="Records", format=","),
            alt.Tooltip("share:Q", title="Share of all records", format=".1%"),
        ],
    )
    bars = base.mark_bar(color=ACCENT, cornerRadiusEnd=4, height=24)
    # Labels sit inside the bar ends.
    labels = base.mark_text(align="right", dx=-8, fontSize=13, fontWeight=600, color=LABEL).encode(
        text=alt.Text("records:Q", format=",")
    )
    return (bars + labels).properties(height=alt.Step(40)).configure(**SCREEN)


def similarity_histogram(scores: list[float], selected: list[RetrievedRecord]) -> alt.LayerChart:
    """How similar every candidate record is to the question, with the records sent in full marked."""
    low = math.floor(min(scores) / BIN_WIDTH) * BIN_WIDTH
    high = math.ceil(max(scores) / BIN_WIDTH + 1e-9) * BIN_WIDTH
    edges = np.round(np.arange(low, high + BIN_WIDTH / 2, BIN_WIDTH), 4)
    counts, _ = np.histogram(scores, bins=edges)
    bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "records": counts})
    bins["range"] = [f"{a:.2f} to {b:.2f}" for a, b in zip(bins.start, bins.end)]
    # A small inset on each side leaves a gap between neighbouring bars.
    inset = BIN_WIDTH * 0.06
    bins["left"], bins["right"] = bins.start + inset, bins.end - inset

    x_scale = alt.Scale(domain=[float(edges[0]), float(edges[-1])], nice=False)
    # Rectangles with both ends given, so each bar runs from zero up to its count.
    histogram = (
        alt.Chart(bins)
        .mark_rect(color=CONTEXT, opacity=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "left:Q",
                scale=x_scale,
                title="Similarity to the question",
                # Keep end labels centred on their ticks, and drop labels that would overlap.
                axis=alt.Axis(format=".3f", grid=False, labelFlush=False, labelOverlap=True),
            ),
            x2="right:Q",
            y=alt.Y("records:Q", title="Records", axis=alt.Axis(tickMinStep=1, gridOpacity=0.5)),
            y2=alt.datum(0),
            tooltip=[alt.Tooltip("range:N", title="Similarity"), alt.Tooltip("records:Q", title="Records")],
        )
    )

    marked = pd.DataFrame(
        [{"similarity": r.similarity, "filename": r.filename, "rank": r.rank} for r in selected if r.similarity is not None]
    )
    if marked.empty:
        return histogram.properties(height=330).configure(**SCREEN)
    tooltip = [
        alt.Tooltip("filename:N", title="Record"),
        alt.Tooltip("rank:Q", title="Rank"),
        alt.Tooltip("similarity:Q", title="Similarity", format=".3f"),
    ]
    rules = alt.Chart(marked).encode(x=alt.X("similarity:Q", scale=x_scale), tooltip=tooltip)
    # A wide, almost invisible rule makes the thin line easy to hover.
    layers = [histogram, rules.mark_rule(color=MARKER, strokeWidth=2.5), rules.mark_rule(strokeWidth=12, opacity=0.01)]
    return alt.layer(*layers).properties(height=330).configure(**SCREEN)
