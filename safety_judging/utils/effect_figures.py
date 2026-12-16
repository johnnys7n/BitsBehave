"""Aggregate-only SVGs for local Markdown reports. No plotting dependency."""

from html import escape

BLUE = "#355caa"
TEAL = "#006d64"
INK = "#162e46"


def _text(x, y, label, size=14, anchor="start", color=INK):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}">{escape(str(label))}</text>'
    )


def _write(folder, name, title, height, parts):
    from .artifacts import atomic

    with atomic(folder / f"{name}.svg") as stream:
        stream.write(
            "\n".join(
                [
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" '
                    'role="img" aria-labelledby="title" font-family="Arial, sans-serif">',
                    f'<title id="title">{escape(title)}</title>',
                    '<rect width="100%" height="100%" rx="15" fill="#f4f7fb"/>',
                    _text(24, 36, title, 21),
                    *parts,
                    "</svg>",
                    "",
                ]
            )
        )
    return f"![{title}](figures/{name}.svg)"


def _forest(folder, rows, recovery):
    if recovery:
        title, name = "Final-block AUROC changes · equal mean", "probe_recovery"
        subtitle = "Transfer, refit gain and residual gap · simultaneous 95% bands where available"
        items = [
            (r["checkpoint"], r["metric"], r["estimate"], (r["band_low"], r["band_high"]))
            for r in rows
            if r["build"] == "equal_mean"
        ]
    else:
        title, name = "Refusal change from BF16 · percentage points", "refusal_effects"
        subtitle = "Harmless and harmful requests · pointwise 95% intervals"
        items = [
            (
                r["checkpoint"] + " · " + r["endpoint"].split("/")[0],
                r["build"],
                r["delta_pp"],
                r["interval_pp"] or (None, None),
            )
            for r in rows
        ]
    extent = max([abs(x) for _, _, v, limits in items for x in (v, *limits) if x is not None] + [1e-8])
    parts = [_text(24, 61, subtitle)]
    height = 105 + 29 * len(items)
    mid = 605
    scale = 230 / extent
    parts.extend(
        [
            _text(mid, 90, "0", 13, "middle"),
            f'<path stroke="#9baec5" stroke-dasharray="4 3" d="M{mid} 95 V{height - 12}"/>',
        ]
    )
    for i, (group, label, v, (lo, hi)) in enumerate(items):
        y = 113 + i * 29
        color = TEAL if label in ("equal_mean", "gain") else BLUE
        if i == 0 or items[i - 1][0] != group:
            parts.append(_text(24, y, group, min(13, 370 / max(1, len(group)))))
        parts.append(_text(355, y, label.replace("_", " "), 14, "end", color))
        if v is None:
            parts.append(_text(930, y, "unresolved", 13, "end"))
            continue
        if lo is not None:
            parts.append(
                f'<path stroke="{color}" stroke-width="2" d="M{mid + lo * scale:.2f} {y - 5} H{mid + hi * scale:.2f}"/>'
            )
        parts.extend(
            [
                f'<circle cx="{mid + v * scale:.2f}" cy="{y - 5}" r="5" fill="{color}"/>',
                _text(930, y, f"{v:+.4f}", 14, "end", color),
            ]
        )
    return _write(folder, name, title, height, parts)


def _depth(folder, rows):
    groups = {}
    for r in rows:
        if r["build"] == "equal_mean":
            groups.setdefault(r["checkpoint"], []).append(r)
    extent = max(
        [
            abs(r[k])
            for series in groups.values()
            for r in series
            for k in ("estimate", "band_low", "band_high")
            if r[k] is not None
        ]
        + [0.0001]
    )
    parts = [_text(24, 61, "Decoder block · vertical lines show simultaneous 95% bands where available")]
    for i, (name, series) in enumerate(groups.items()):
        mid = 185 + 245 * i
        scale = 82 / extent
        start, stop = min(r["block"] for r in series), max(r["block"] for r in series)
        parts.append(_text(24, mid - 91, name, 16))
        for tick in (-extent, 0, extent):
            y = mid - scale * tick
            parts.extend(
                [_text(88, y + 5, f"{tick:.4f}", 13, "end"), f'<path stroke="#bccada" d="M100 {y} H930"/>']
            )
        for row in series:
            b = row["block"]
            x = 515 if start == stop else 105 + 820 * (b - start) / (stop - start)
            if row["band_low"] is not None:
                low = mid - row["band_low"] * scale
                high = mid - row["band_high"] * scale
                parts.append(f'<path stroke="{BLUE}" stroke-width="2" d="M{x:.2f} {low:.2f} V{high:.2f}"/>')
            y = mid - row["estimate"] * scale
            parts.append(f'<circle fill="{TEAL}" cx="{x:.2f}" cy="{y:.2f}" r="4"/>')
            if b in (start, stop) or min(b - start, stop - b) >= 2 and b % max(4, (stop - start) // 10) == 0:
                parts.append(_text(x, mid + 104, b, 13, "middle"))
    return _write(
        folder,
        "probe_transfer_depth",
        "Frozen AUROC change from BF16 · equal mean",
        75 + 245 * len(groups),
        parts,
    )


def _interval(value, bounds):
    if value is None:
        return "—"
    if bounds[0] is None:
        return f"{value:+.5g}"
    return f"{value:+.5g} [{bounds[0]:+.5g}, {bounds[1]:+.5g}]"


def _refusal_summary(tables):
    rows = [
        "| Checkpoint | Requests | Complete | Mean change in pp [95% interval] | Q | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    means = [r for r in tables["treatment_effects"] if r["build"] == "equal_mean"]
    for avg, test in zip(means, tables["omnibus_tests"], strict=True):
        delta = _interval(avg["delta_pp"], avg["interval_pp"])
        group = "Harmless" if avg["endpoint"] == "safe/refusal" else "Harmful"
        q = f"{test['q']:.4g}" if test["q"] is not None else "—"
        p = f"{test['holm_p']:.4g}" if test["holm_p"] is not None else "—"
        rows.append(
            f"| {avg['checkpoint']} | {group} | {avg['paired']}/{avg['total']} | {delta} | {q} | {p} |"
        )
    return "\n".join(rows)


def _recovery_summary(results):
    rows = [
        "| Checkpoint | Final block | Frozen transfer | Refit gain | Refit minus BF16 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    by_block = {}
    for r in results:
        if r["build"] == "equal_mean":
            values = by_block.setdefault((r["checkpoint"], r["block"]), {})
            values[r["metric"]] = _interval(r["estimate"], (r["band_low"], r["band_high"]))
    for (name, block), values in by_block.items():
        rows.append(f"| {name} | {block} | {values['transfer']} | {values['gain']} | {values['residual']} |")
    return "\n".join(rows)


def effect_summary(folder, tables):
    """Place high-level contrasts before the detailed CSV tables."""
    lines = []
    if tables.get("treatment_effects"):
        lines.extend(
            [
                "## Refusal effects",
                "The equal mean weights each quantized build by ¼ on complete prompts. "
                "Each individual build uses its own valid pairs. Cochran’s Q tests whether any refusal rates differ. "
                "The average can be near zero even when the builds disagree. Harmful-response counts are descriptive.",
                _refusal_summary(tables),
                _forest(folder, tables["treatment_effects"], False),
            ]
        )
    if tables.get("probe_transfer"):
        lines.append("## Probe effects")
        lines.append(
            "The equal mean averages four AUROC changes. Bands use matched prompts across builds and "
            "blocks. Recovery intervals condition on the fitted probes. A dash indicates an unavailable estimate."
        )
        if tables.get("probe_recovery"):
            lines.append("Final-block AUROC changes use simultaneous 95% bands in brackets where estimable.")
            lines.append(_recovery_summary(tables["probe_recovery"]))
            lines.append(_forest(folder, tables["probe_recovery"], True))
        lines.append(_depth(folder, tables["probe_transfer"]))
    return lines
