"""Forward communication and shard ownership for the four attention methods."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


def plot_method_layouts(destination: Path) -> None:
    """Save a four-panel PNG at paper size. S denotes the sequence length."""
    # Coordinates and type sizes are in points, with y increasing down the page.
    width, height = 496, 320
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    page = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    page.set_axis_off()
    ink, muted, rule = "#142C40", "#40576A", "#BDCCD6"
    blue, green, rust = "#006CA6", "#00765B", "#AE4900"
    sky, mint, sand = "#E4F3FB", "#DCF3EA", "#FCE6CF"

    def label(ax, x, y, text, *, size=8.6, color=ink, bold=False, align="center"):
        ax.text(
            x, y, text, ha=align, va="center", color=color, fontsize=size,
            family="DejaVu Sans", weight="bold" if bold else "normal",
        )

    def panel(col, row, letter, title, count, description, note):
        x, y = 9 + col * 250, 9 + row * 162
        ax = fig.add_axes(
            (x / width, 1 - (y + 140) / height, 228 / width, 140 / height),
            xlim=(0, 228), ylim=(140, 0),
        )
        ax.set_axis_off()
        label(ax, 0, 6, f"({letter})", size=10, bold=True, color=blue, align="left")
        label(ax, 21, 6, title, size=10.6, bold=True, align="left")
        label(ax, 228, 6, count, color=muted, align="right")
        label(ax, 0, 23, description, color=muted, align="left")
        label(ax, 114, 135, note)
        return ax

    def arrow(ax, start, end, color=blue, *, both=False):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="<|-|>" if both else "-|>",
            mutation_scale=9, linewidth=1.35, color=color, shrinkA=0, shrinkB=0,
        ))

    def node(ax, x, y, w, h, fill=sky, edge=blue):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=3",
            facecolor=fill, edgecolor=edge, linewidth=0.8,
        ))

    def token_strip(ax, x, y, rank):
        # The filled quarter marks this rank's contiguous query positions.
        for i in range(4):
            ax.add_patch(Rectangle(
                (x - 22 + 11.5 * i, y), 9.5, 5,
                facecolor=blue if i == rank else "white", edgecolor=blue, linewidth=0.5,
            ))

    page.plot([248, 248], [8, 312], color=rule, lw=0.65)
    page.plot([8, 488], [160, 160], color=rule, lw=0.65)

    ring = panel(
        0, 0, "a", "Ring Attention", "4 GPUs",
        "Each rank holds S/4 tokens and all 32 heads.",
        "Queries stay local as keys and values circulate.",
    )
    for rank, (x, y) in enumerate(((46, 55), (182, 55), (182, 104), (46, 104))):
        node(ring, x, y, 76, 28)
        label(ring, x, y - 4, f"Rank {rank}", bold=True)
        token_strip(ring, x, y + 4, rank)
    arrow(ring, (87, 55), (141, 55))
    arrow(ring, (182, 72), (182, 87))
    arrow(ring, (141, 104), (87, 104))
    arrow(ring, (46, 87), (46, 72))
    for y in (46, 113):
        label(ring, 114, y, "K, V", color=blue, bold=True)

    # In the four-rank schedule, rank 0 evaluates Q3 against its local K0, V0.
    dist = panel(
        1, 0, "b", "DistFlashAttn", "4 GPUs",
        "Contiguous shards: S/4 tokens and all 32 heads.",
        "Rank 3 merges the partial result with its own.",
    )
    for rank, x, role in ((0, 31, "Helper"), (3, 197, "Owner")):
        node(dist, x, 79, 60, 58)
        label(dist, x, 64, f"Rank {rank}", bold=True)
        token_strip(dist, x, 75, rank)
        label(dist, x, 94, role, color=muted)
    arrow(dist, (164, 62), (64, 62))
    label(dist, 114, 51, "Queries Q₃", color=blue, bold=True)
    arrow(dist, (64, 90), (164, 90), rust)
    label(dist, 114, 101, "Partial output", color=rust, bold=True)
    label(dist, 114, 112, "+ softmax statistics", color=rust)

    ulysses = panel(
        0, 1, "c", "DeepSpeed Ulysses", "2 GPUs",
        "GPU IDs by token half (row) and head half (column).",
        "Each GPU attends to all S tokens for 16 heads.",
    )
    # The same token × head cells change owners, then return to their source.
    for stage, (x, title) in enumerate(((25, "Q, K, V"), (114, "Attention"), (203, "Output"))):
        label(ulysses, x, 47, title, bold=True)
        for row in range(2):
            for col in range(2):
                gpu = col if stage == 1 else row
                left, top = x - 23 + 23 * col, 60 + 23 * row
                ulysses.add_patch(Rectangle(
                    (left, top), 23, 23, facecolor=(sky, sand)[gpu],
                    edgecolor=muted, linewidth=0.65,
                ))
                label(ulysses, left + 11.5, top + 11.5, str(gpu), size=10, bold=True)
    for x in (69.5, 158.5):
        arrow(ulysses, (x - 18, 83), (x + 18, 83), green)
        label(ulysses, x, 73, "all-to-all", color=green, size=8.3)

    # Basic layout with ulysses_low: rows (0,1), (2,3); rings (0,2), (1,3).
    usp = panel(
        1, 1, "d", "USP (Ulysses + Ring)", "2 × 2 GPUs",
        "Rank layout after the Ulysses all-to-all.",
        "Rows exchange heads; columns circulate K and V.",
    )
    for col, x in enumerate((74, 194)):
        label(usp, x, 44, ("Heads 0–15", "Heads 16–31")[col], bold=True)
        arrow(usp, (x, 78), (x, 96), both=True)
        label(usp, x + 10, 87, "K, V", color=blue, align="left")
        for row, y in enumerate((65, 109)):
            node(usp, x, y, 56, 20, mint, green)
            label(usp, x, y, f"Rank {2 * row + col}", bold=True)
    for y, tokens in ((65, "First S/2"), (109, "Last S/2")):
        label(usp, 0, y, tokens, align="left")
        arrow(usp, (105, y), (163, y), green, both=True)
        label(usp, 134, y - 9, "Ulysses", color=green)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format="png", dpi=300, bbox_inches="tight", pad_inches=0)
