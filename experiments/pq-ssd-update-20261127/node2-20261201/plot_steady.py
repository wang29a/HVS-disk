"""Draw archived steady-state metrics as standalone SVGs on minimal node2."""
import csv
from html import escape
from pathlib import Path
import sys

METHODS = {"G1": "#355f88", "G3-final": "#b34e26", "Rebuilt": "#347b59"}
PANEL_W, PANEL_H = 390, 245


def panel(rows, metric, title, x0, y0, multiplier):
    by_method = {key: sorted((int(row["round"]), multiplier*float(row[metric]))
                            for row in rows if row["method"] == key and row[metric])
                 for key in METHODS}
    values = [y for points in by_method.values() for _, y in points]
    if not values:
        return []
    lo, hi = min(values), max(values)
    margin = (hi-lo)*.07 if hi > lo else max(.05*abs(lo), 1)
    lo, hi = lo-margin, hi+margin
    plot_x, plot_y, w, h = x0+70, y0+36, PANEL_W-88, PANEL_H-88
    items = [f'<text x="{x0+14}" y="{y0+20}" class="subtitle">{escape(title)}</text>']
    for i in range(4):
        y = plot_y+h*i/3
        value = hi-(hi-lo)*i/3
        items += [f'<path d="M{plot_x} {y:.2f}h{w}" stroke="#dde4ea"/>',
                  f'<text x="{plot_x-8}" y="{y+4:.2f}" text-anchor="end">{value:,.3g}</text>']
    for step in range(0, 51, 10):
        x = plot_x+w*step/50
        items.append(f'<text x="{x:.2f}" y="{plot_y+h+20}" text-anchor="middle">{step}</text>')
    for method, points in by_method.items():
        colour = METHODS[method]
        xy = [(plot_x+w*step/50, plot_y+h*(hi-value)/(hi-lo)) for step,value in points]
        if len(xy) > 1:
            coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in xy)
            items.append(f'<polyline points="{coords}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for x,y in xy:
            items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{colour}"/>')
    items.append(f'<text x="{plot_x+w/2}" y="{plot_y+h+39}" text-anchor="middle">Update round</text>')
    return items


def draw(path, title, panels):
    w, h = 3*PANEL_W, 65+PANEL_H*((len(panels)+2)//3)
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<style>text{font:12px sans-serif;fill:#243749}.subtitle{font-size:14px;font-weight:600}'
             '.title{font-size:19px;font-weight:600}</style>',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="14" y="27" class="title">{escape(title)}</text>']
    for i, (method, colour) in enumerate(METHODS.items()):
        x = 18+112*i
        items += [f'<circle cx="{x}" cy="47" r="4" fill="{colour}"/>',
                  f'<text x="{x+10}" y="51">{method}</text>']
    for i, (data, metric, name, multiplier) in enumerate(panels):
        items.extend(panel(data, metric, name, i%3*PANEL_W, 65+i//3*PANEL_H, multiplier))
    items.append("</svg>")
    path.write_text("\n".join(items)+"\n")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main(root):
    quality = rows(root/"quality.csv")
    matched = rows(root/"matched95.csv")
    metrics = [("recall_L100", "ID Recall@10 at L=100 (%)", 100),
               ("unreachable", "Unreachable live points", 1),
               ("zero_live", "Live points with zero in-degree", 1),
               ("new_zero_delete_5rounds", "New zero in-degree in last 5 rounds", 1),
               ("stale_edges", "Stale edges", 1),
               ("mean_out_degree", "Mean out-degree", 1),
               ("mean_width", "Mean alpha interval width (%)", 100)]
    draw(root/"quality-curves.svg", "Laion 10.64M sustained updates",
         [(quality, metric, name, scale) for metric, name, scale in metrics])
    draw(root/"pq-page-curves.svg", "Logical PQ reads at 95% ID Recall@10",
         [([row for row in matched if float(row["alpha"]) == a], "pq_pages", f"Alpha = {a}", 1)
          for a in (.1,.3,.5,.7,.9)])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
