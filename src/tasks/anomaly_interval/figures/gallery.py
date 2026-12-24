"""Offline figure index and issuer-level inspection of the fitted graph."""
import json
from pathlib import Path

from .design import GROUPS, ring_positions

TITLES = {
    "method": ["Forecast inputs and outcome measurement"],
    "graph": ["Full graph and strongest links", "Strongest links with issuer labels",
              "Delay distribution and network weights", "Incoming links for Target and NVIDIA"],
    "case_studies": ["Earnings disclosures and realized intervals", "Forecast onset mass and observed intervals"],
    "benchmark": ["Occurrence and onset", "Paired differences in average precision",
                  "Interval overlap and endpoint errors", "Severity, duration and direction",
                  "Recipients and industry groups", "Headline sentiment"],
    "calibration": ["Risk and cumulative onset", "Effect of temperature scaling",
                    "Monthly risk", "Peak intensity by forecast decile"],
    "outcomes": ["Interval rates by filing status", "Onset and censoring"],
    "alerts": ["Daily alert capacity", "Directional return check"],
    "robustness": ["Alert capacity and label overlap", "Sensitivity to 18 label definitions",
                   "Random seeds and graph stability"],
    "subgroups": ["Year", "Liquidity", "Industry", "Filing category"],
}


def write_gallery(folder, records, plots, selected):
    issuers = records["issuers"]
    edges = records["edges"]
    nodes = []
    for symbol, angle in ring_positions(issuers).items():
        info = issuers.loc[symbol]
        group, color = GROUPS[info.group]
        links = edges[edges.recipient == symbol].sort_values("incoming_rank")
        nodes.append(dict(symbol=symbol, angle=angle, name=info["name"], group=group, color=color,
                          sources=[[x.source, x.weight, x.delay] for x in links.itertuples()]))
    sections = {}
    for category, titles in TITLES.items():
        names = [name for name in plots if name.startswith(category+"/")]
        sections[category] = [[name, title, name in selected] for name, title in zip(names, titles, strict=True)]
    if sum(map(len, sections.values())) != len(plots):
        raise ValueError("Missing figure category")
    data = json.dumps(dict(nodes=nodes, sections=sections), ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("gallery.html").read_text("utf8")
    (folder / "index.html").write_text(template.replace("/*DATA*/null", data), encoding="utf8")
