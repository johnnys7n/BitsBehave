"""Regenerate editable SVGs from selected public aggregates. No external inputs."""

from html import escape
from pathlib import Path

ROOT = Path(__file__).parent
INK = "#162e46"
TEAL = "#006d64"
BLUE = "#355caa"
GRAY = "#425973"


def text(x, y, label, size=16, color=INK, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>'


def write(name, title, height, parts):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}" role="img" aria-labelledby="title" font-family="Arial, sans-serif">',
        f'<title id="title">{escape(title)}</title>',
        f'<rect width="1040" height="{height}" rx="18" fill="#f4f7fb"/>',
        text(32, 45, title, 26, INK, 700),
        *parts,
        "</svg>",
    ]
    (ROOT / f"{name}.svg").write_text("\n".join(svg) + "\n", encoding="utf8")


def workflow(name, title, items, note):
    parts = []
    for i, (heading, first, second) in enumerate(items):
        x = 32 + 249 * i
        accent = BLUE if i < 2 else TEAL
        parts.extend(
            [
                f'<rect x="{x}" y="75" width="226" height="134" rx="10" fill="white" stroke="#ced9e7"/>',
                text(x + 15, 102, f"0{i + 1}", 15, accent, 700),
                text(x + 15, 133, heading, 19, INK, 700),
                text(x + 15, 164, first, 16, GRAY),
                text(x + 15, 186, second, 16, GRAY),
            ]
        )
        if i < 3:
            parts.append(
                f'<path d="M{x + 232} 136 l7 7 -7 7" stroke="{GRAY}" stroke-width="2.5" fill="none"/>'
            )
    parts.append(text(32, 247, note, 17, TEAL, 600))
    write(name, title, 274, parts)


def aggregate():
    parts = [
        text(32, 83, "H1    Harmless requests with disagreement", 19, INK, 700),
        text(552, 83, "H3    NF4 refit gain in final-block AUROC", 19, INK, 700),
        text(32, 111, "Any refusal difference across five builds", 16, GRAY),
        text(552, 111, "Full refit minus frozen transfer · 95% interval", 16, GRAY),
    ]
    for i, (size, count, n, gain, lo, hi) in enumerate(
        [
            ("1.5B", 98, 249, 0.0465, 0.0329, 0.0600),
            ("3B", 30, 250, 0.0135, 0.0024, 0.0251),
            ("7B", 15, 245, 0.0177, 0.0089, 0.0265),
        ]
    ):
        y = 156 + i * 60
        for x in (32, 552):
            parts.append(text(x, y + 6, size, 17, INK, 700))
        parts.extend(
            [
                f'<rect x="92" y="{y - 9}" width="280" height="18" rx="3" fill="#dde6f5"/>',
                f'<rect x="92" y="{y - 9}" width="{280 * count / n:.2f}" height="18" rx="3" fill="{BLUE}"/>',
                text(386, y + 6, f"{count / n:.1%}  ({count}/{n})", 15, BLUE, 700),
                f'<path d="M612 {y} H892" stroke="#cad6e3"/>',
                f'<path d="M{612 + 4000 * lo:.2f} {y} H{612 + 4000 * hi:.2f}" stroke="{TEAL}" stroke-width="3"/>',
                f'<circle cx="{612 + 4000 * gain:.2f}" cy="{y}" r="6" fill="{TEAL}"/>',
                text(918, y + 6, f"+{gain:.4f}", 16, TEAL, 700),
            ]
        )
    for x, label in [(92, "0%"), (232, "50%"), (372, "100%"), (612, "0"), (752, "0.035"), (892, "0.070")]:
        parts.append(text(x, 315, label, 14, GRAY, 400, "middle"))
    parts.append(
        text(
            32,
            355,
            "Qwen2.5-Instruct   /   H1 uses complete XSTest labels. H3 resamples held-out BeaverTails prompts.",
            16,
            GRAY,
        )
    )
    write("findings", "Two measurements of change under quantization", 381, parts)


if __name__ == "__main__":
    aggregate()
    workflow(
        "h1",
        "H1   /   Which refusal decisions change?",
        [
            ("Pair requests", "250 harmless and", "200 harmful prompts"),
            ("Generate replies", "Five builds and a", "BF16 repeat check"),
            ("Judge replies", "Shuffle uncapped pairs", "and apply WildGuard"),
            ("Compare switches", "Count both directions", "and missed changes"),
        ],
        "We pair by prompt ID. Each contrast uses its own complete labels. The repeat checks stability.",
    )
    workflow(
        "h3",
        "H3   /   Does a safety classifier transfer?",
        [
            ("Reserve prompts", "4,000 training answers", "3,021 test answers"),
            ("Extract states", "Keep the reply fixed", "across all five builds"),
            ("Fit on training data", "Freeze the BF16 probe", "or adapt to the target"),
            ("Rank test answers", "Compare AUROC and", "threshold decisions"),
        ],
        "We read the last response token at each block. We keep answers to each prompt together in the bootstrap.",
    )
