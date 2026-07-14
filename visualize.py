from pathlib import Path


def plot_loss_curve(losses: list[float], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.5))
        plt.plot(range(len(losses)), losses, linewidth=1.5)
        plt.xlabel("Training step")
        plt.ylabel("Cross-entropy loss")
        plt.title("Character-level GPT training loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path
    except ModuleNotFoundError:
        svg_path = output_path.with_suffix(".svg")
        _write_loss_svg(losses, svg_path)
        return svg_path


def plot_loss_curve_with_checkpoints(
    losses: list[float],
    checkpoints: list[tuple[int, float]],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path).with_suffix(".svg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_loss_checkpoint_svg(losses, checkpoints, output_path)
    return output_path


def write_system_diagram(output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "# GPT Skeleton Module Diagram\n\n"
        "Scope: this diagram describes the original `gpt_skeleton.py` core model modules.\n"
        "The later experiment files only provide data, training, visualization, and report outputs.\n\n"
        "Mature GPT runtime framework:\n"
        "raw text / corpus\n"
        "  -> tokenizer and batch sampler\n"
        "  -> GPT model core\n"
        "  -> logits\n"
        "  -> training loss + optimizer update\n"
        "  -> autoregressive generation / evaluation\n\n"
        "Implemented in `gpt_skeleton.py`:\n"
        "1. GPT\n"
        "   idx\n"
        "     -> token_embedding_table\n"
        "     -> position_embedding_table\n"
        "     -> Transformer Block x n_layer\n"
        "     -> final LayerNorm `ln_f`\n"
        "     -> language-model head `lm_head`\n"
        "     -> logits\n"
        "     -> optional cross-entropy loss when targets are provided\n\n"
        "2. Block\n"
        "   x\n"
        "     -> LayerNorm `ln1`\n"
        "     -> MultiHeadCausalSelfAttention\n"
        "     -> residual add\n"
        "     -> LayerNorm `ln2`\n"
        "     -> MLP\n"
        "     -> residual add\n\n"
        "3. MultiHeadCausalSelfAttention\n"
        "   input x\n"
        "     -> several SingleHeadCausalSelfAttention modules\n"
        "     -> concatenate heads\n"
        "     -> output projection\n\n"
        "4. SingleHeadCausalSelfAttention\n"
        "   x\n"
        "     -> key / query / value linear projections\n"
        "     -> scaled attention scores\n"
        "     -> causal lower-triangular mask\n"
        "     -> softmax\n"
        "     -> weighted sum of values\n\n"
        "5. MLP\n"
        "   Linear(n_embd, 4 * n_embd)\n"
        "     -> GELU\n"
        "     -> Linear(4 * n_embd, n_embd)\n\n"
        "6. Generation path\n"
        "   context ids\n"
        "     -> crop to block_size\n"
        "     -> GPT forward\n"
        "     -> last-step logits\n"
        "     -> temperature / optional top_k\n"
        "     -> multinomial sampling\n"
        "     -> append sampled token\n\n"
        "Mature system parts not owned by the skeleton core:\n"
        "- large-scale dataset pipeline\n"
        "- train / validation split\n"
        "- checkpoint manager\n"
        "- experiment tracking\n"
        "- evaluation suite\n"
        "- deployment or serving interface\n",
        encoding="utf-8",
    )


def plot_system_diagram(output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ModuleNotFoundError:
        svg_path = output_path.with_suffix(".svg")
        _write_system_svg(svg_path)
        return svg_path

    labels = [
        "text",
        "tokenizer",
        "embedding",
        "transformer",
        "logits",
        "loss / generate",
    ]

    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.set_axis_off()

    box_w, box_h = 1.35, 0.55
    xs = [0.2 + i * 1.6 for i in range(len(labels))]
    y = 0.85

    for i, (x, label) in enumerate(zip(xs, labels)):
        box = FancyBboxPatch(
            (x, y),
            box_w,
            box_h,
            boxstyle="round,pad=0.08,rounding_size=0.06",
            linewidth=1.2,
            edgecolor="#2f3a4a",
            facecolor="#e8eef7",
        )
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + box_h / 2, label, ha="center", va="center", fontsize=10)
        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.08, y + box_h / 2),
                xytext=(x + box_w + 0.08, y + box_h / 2),
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#2f3a4a"},
            )

    ax.set_xlim(0, xs[-1] + box_w + 0.3)
    ax.set_ylim(0.3, 1.8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def write_demo_architecture_diagram(output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_path.with_suffix(".svg")
    _write_demo_architecture_svg(svg_path)
    return svg_path


def _write_loss_svg(losses: list[float], output_path: Path) -> None:
    width, height = 900, 520
    margin_left, margin_right = 70, 30
    margin_top, margin_bottom = 55, 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    lo, hi = min(losses), max(losses)
    if hi == lo:
        hi += 1.0
        lo -= 1.0

    points = []
    denom = max(1, len(losses) - 1)
    for i, loss in enumerate(losses):
        x = margin_left + (i / denom) * plot_w
        y = margin_top + (1 - (loss - lo) / (hi - lo)) * plot_h
        points.append(f"{x:.2f},{y:.2f}")

    grid = []
    for j in range(5):
        y = margin_top + j * plot_h / 4
        value = hi - j * (hi - lo) / 4
        grid.append(
            f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#d7dde8" />'
        )
        grid.append(
            f'<text x="18" y="{y + 4:.2f}" font-size="13" fill="#445">{value:.2f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width / 2}" y="30" text-anchor="middle" font-size="22" font-family="Arial" fill="#1f2937">Character-level GPT training loss</text>
{''.join(grid)}
<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#2f3a4a" />
<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#2f3a4a" />
<polyline points="{' '.join(points)}" fill="none" stroke="#2563eb" stroke-width="3" />
<text x="{width / 2}" y="{height - 22}" text-anchor="middle" font-size="15" font-family="Arial" fill="#334155">Training step</text>
<text x="22" y="{height / 2}" text-anchor="middle" font-size="15" font-family="Arial" fill="#334155" transform="rotate(-90 22 {height / 2})">Cross-entropy loss</text>
<text x="{margin_left}" y="{height - margin_bottom + 28}" font-size="13" font-family="Arial" fill="#445">0</text>
<text x="{width - margin_right}" y="{height - margin_bottom + 28}" text-anchor="end" font-size="13" font-family="Arial" fill="#445">{len(losses) - 1}</text>
</svg>
"""
    output_path.write_text(svg, encoding="utf-8")


def _write_loss_checkpoint_svg(
    losses: list[float],
    checkpoints: list[tuple[int, float]],
    output_path: Path,
) -> None:
    width, height = 1100, 640
    margin_left, margin_right = 92, 54
    margin_top, margin_bottom = 70, 92
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    max_step = max(len(losses), max(step for step, _ in checkpoints))
    lo = min(min(losses), min(loss for _, loss in checkpoints))
    hi = max(max(losses), max(loss for _, loss in checkpoints))
    y_pad = (hi - lo) * 0.08
    lo -= y_pad
    hi += y_pad

    def sx(step: int) -> float:
        return margin_left + (step / max_step) * plot_w

    def sy(loss: float) -> float:
        return margin_top + (1 - (loss - lo) / (hi - lo)) * plot_h

    # Downsample the dense curve so the SVG stays readable.
    stride = max(1, len(losses) // 1600)
    points = []
    for i in range(0, len(losses), stride):
        points.append(f"{sx(i + 1):.2f},{sy(losses[i]):.2f}")
    if len(losses) % stride != 0:
        points.append(f"{sx(len(losses)):.2f},{sy(losses[-1]):.2f}")

    y_grid = []
    for j in range(6):
        y = margin_top + j * plot_h / 5
        value = hi - j * (hi - lo) / 5
        y_grid.append(
            f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#e2e8f0" />'
        )
        y_grid.append(
            f'<text x="{margin_left - 14}" y="{y + 5:.2f}" text-anchor="end" font-size="13" font-family="Arial" fill="#475569">{value:.2f}</text>'
        )

    checkpoint_parts = []
    label_offsets = {
        0: (12, -24, "start"),
        300: (34, 34, "start"),
        3000: (18, -28, "start"),
        30000: (-12, -18, "end"),
    }
    tick_offsets = {
        0: (-10, 25, "end"),
        300: (12, 43, "start"),
        3000: (0, 25, "middle"),
        30000: (0, 25, "middle"),
    }
    for step, loss in checkpoints:
        x = sx(step)
        y = sy(loss)
        dx, dy, anchor = label_offsets.get(step, (10, -12, "start"))
        tdx, tdy, tick_anchor = tick_offsets.get(step, (0, 25, "middle"))
        checkpoint_parts.extend(
            [
                f'<line x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{height - margin_bottom}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="6 6" />',
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5" />',
                f'<text x="{x + dx:.2f}" y="{y + dy:.2f}" text-anchor="{anchor}" font-size="13" font-family="Arial" font-weight="700" fill="#111827">step {step}: {loss:.4f}</text>',
                f'<text x="{x + tdx:.2f}" y="{height - margin_bottom + tdy}" text-anchor="{tick_anchor}" font-size="12" font-family="Arial" fill="#475569">{step}</text>',
            ]
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width / 2}" y="34" text-anchor="middle" font-size="24" font-family="Arial" font-weight="700" fill="#111827">Training Loss Curve</text>
{''.join(y_grid)}
<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.4" />
<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.4" />
<polyline points="{' '.join(points)}" fill="none" stroke="#2563eb" stroke-width="2.4" />
{''.join(checkpoint_parts)}
<text x="{width / 2}" y="{height - 24}" text-anchor="middle" font-size="15" font-family="Arial" fill="#334155">Training step</text>
<text x="24" y="{height / 2}" text-anchor="middle" font-size="15" font-family="Arial" fill="#334155" transform="rotate(-90 24 {height / 2})">Cross-entropy loss</text>
</svg>
"""
    output_path.write_text(svg, encoding="utf-8")


def _write_system_svg(output_path: Path) -> None:
    width, height = 1280, 860
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="640" y="38" text-anchor="middle" font-size="24" font-family="Arial" fill="#111827">GPT Skeleton Module Map</text>',
        '<text x="640" y="64" text-anchor="middle" font-size="14" font-family="Arial" fill="#4b5563">Scope: original gpt_skeleton.py core modules; experiment files are wrappers for data, training, visualization, and report outputs.</text>',
    ]

    def box(x, y, w, h, title, lines, fill="#eef2ff", stroke="#334155"):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{y + 25}" font-size="16" font-family="Arial" font-weight="700" fill="#111827">{title}</text>'
        )
        for i, line in enumerate(lines):
            parts.append(
                f'<text x="{x + 14}" y="{y + 50 + i * 22}" font-size="13" font-family="Arial" fill="#374151">{line}</text>'
            )

    def arrow(x1, y1, x2, y2):
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#475569" stroke-width="1.4"/>')
        parts.append(f'<polygon points="{x2},{y2} {x2 - 9},{y2 - 5} {x2 - 9},{y2 + 5}" fill="#475569"/>')

    box(
        40,
        100,
        210,
        112,
        "Mature Runtime",
        ["corpus -> tokenizer", "batch sampler", "optimizer / eval"],
        fill="#f8fafc",
    )
    box(
        305,
        92,
        300,
        128,
        "GPT",
        ["token_embedding_table", "position_embedding_table", "blocks -> ln_f -> lm_head", "forward(idx, targets) -> logits/loss"],
    )
    box(
        660,
        92,
        250,
        128,
        "Output Paths",
        ["training: logits -> CE loss", "generation: last logits", "temperature/top_k sampling"],
        fill="#ecfdf5",
        stroke="#047857",
    )
    arrow(250, 156, 305, 156)
    arrow(605, 156, 660, 156)

    box(
        80,
        300,
        260,
        150,
        "Block",
        ["ln1 -> self-attention", "residual add", "ln2 -> MLP", "residual add"],
    )
    box(
        390,
        285,
        300,
        180,
        "MultiHeadCausalSelfAttention",
        ["SingleHead x n_head", "concatenate head outputs", "linear output projection", "preserves B x T x C shape"],
    )
    box(
        740,
        270,
        330,
        210,
        "SingleHeadCausalSelfAttention",
        ["key / query / value projections", "scaled q @ k^T attention scores", "causal lower-triangular mask", "softmax over previous tokens", "weighted sum of values"],
    )
    arrow(340, 375, 390, 375)
    arrow(690, 375, 740, 375)

    box(
        80,
        540,
        260,
        128,
        "MLP",
        ["Linear: n_embd -> 4*n_embd", "GELU nonlinearity", "Linear: 4*n_embd -> n_embd"],
    )
    box(
        390,
        540,
        300,
        128,
        "Generation Method",
        ["crop context to block_size", "forward pass", "sample next token", "append and repeat"],
        fill="#ecfdf5",
        stroke="#047857",
    )
    box(
        740,
        540,
        360,
        160,
        "Not Core Skeleton Ownership",
        ["large dataset pipeline", "train/validation evaluation suite", "checkpoint/experiment tracker", "serving or deployment layer"],
        fill="#fff7ed",
        stroke="#c2410c",
    )

    parts.append(
        '<text x="40" y="805" font-size="14" font-family="Arial" fill="#4b5563">Implemented modules in skeleton: GPT, Block, MultiHeadCausalSelfAttention, SingleHeadCausalSelfAttention, MLP, forward loss path, autoregressive generate path.</text>'
    )
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def _write_demo_architecture_svg(output_path: Path) -> None:
    width, height = 1650, 1040
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="825" y="58" text-anchor="middle" font-size="38" font-family="Arial" font-weight="700" fill="#111827">GPT Demo Architecture</text>',
    ]

    colors = {
        "core": ("#dbeafe", "#2563eb"),
        "wrapper": ("#dcfce7", "#16a34a"),
        "omitted": ("#fee2e2", "#dc2626"),
        "planned": ("#fef3c7", "#d97706"),
        "neutral": ("#f1f5f9", "#475569"),
    }

    def rect(x, y, w, h, label, kind="core", size=14, weight="700"):
        fill, stroke = colors[kind]
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        lines = label.split("\n")
        start_y = y + h / 2 - (len(lines) - 1) * 9 + 5
        for i, line in enumerate(lines):
            parts.append(
                f'<text x="{x + w / 2}" y="{start_y + i * 20}" text-anchor="middle" font-size="{size}" font-family="Arial" font-weight="{weight}" fill="#111827">{line}</text>'
            )

    def title(x, y, text):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="20" font-family="Arial" font-weight="700" fill="#111827">{text}</text>'
        )

    def arrow_down(x, y1, y2):
        parts.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="#334155" stroke-width="1.5"/>')
        parts.append(f'<polygon points="{x},{y2} {x - 6},{y2 - 10} {x + 6},{y2 - 10}" fill="#334155"/>')

    def arrow_right(x1, y, x2):
        parts.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#334155" stroke-width="1.5"/>')
        parts.append(f'<polygon points="{x2},{y} {x2 - 10},{y - 6} {x2 - 10},{y + 6}" fill="#334155"/>')

    def text(x, y, label, size=13, color="#334155", anchor="start", weight="400"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-family="Arial" font-weight="{weight}" fill="{color}">{label}</text>'
        )

    def plus(x, y):
        parts.append(f'<circle cx="{x}" cy="{y}" r="15" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>')
        parts.append(f'<line x1="{x - 8}" y1="{y}" x2="{x + 8}" y2="{y}" stroke="#334155" stroke-width="1.5"/>')
        parts.append(f'<line x1="{x}" y1="{y - 8}" x2="{x}" y2="{y + 8}" stroke="#334155" stroke-width="1.5"/>')

    # Legend
    legend_x, legend_y = 1130, 108
    for i, (kind, label) in enumerate(
        [
            ("core", "已实现：gpt_skeleton.py 核心模块"),
            ("wrapper", "AI 补充：实验包装与输出模块"),
            ("omitted", "省略项：本 demo 未实现模块"),
        ]
    ):
        fill, stroke = colors[kind]
        y = legend_y + i * 36
        parts.append(f'<rect x="{legend_x}" y="{y}" width="22" height="18" rx="4" fill="{fill}" stroke="{stroke}"/>')
        text(legend_x + 32, y + 14, label, size=13)

    # Left: whole model path
    title(92, 135, "运行/训练流程")
    x, w, h = 120, 230, 54
    y0, gap = 165, 64
    stages = [
        ("Tiny Shakespeare\ncorpus", "wrapper"),
        ("char tokenizer\nstoi / itos", "wrapper"),
        ("get_batch\nrandom windows", "wrapper"),
        ("token ids\nidx, targets", "wrapper"),
        ("token embedding\nnn.Embedding", "core"),
        ("position embedding\nnn.Embedding", "core"),
        ("Dropout\nnot implemented", "omitted"),
        ("Transformer Block\nx n_layer", "core"),
        ("final LayerNorm\nln_f", "core"),
        ("Linear lm_head\nlogits", "core"),
        ("CE loss / sampling", "core"),
        ("optimizer step\nor text samples", "wrapper"),
    ]
    centers = []
    for i, (label, kind) in enumerate(stages):
        y = y0 + i * gap
        rect(x, y, w, h, label, kind)
        centers.append((x + w / 2, y, y + h))
        if i < len(stages) - 1:
            arrow_down(x + w / 2, y + h, y + gap)
    # Training loop: optimizer update returns to the next random batch.
    loop_top = y0 + 2 * gap + h / 2
    loop_bottom = y0 + 11 * gap + h / 2
    parts.append(
        f'<path d="M{x + w + 35} {loop_bottom} C{x + w + 125} {loop_bottom} {x + w + 125} {loop_top} {x + w + 35} {loop_top}" fill="none" stroke="#16a34a" stroke-width="2.0" stroke-dasharray="7 5"/>'
    )
    parts.append(
        f'<polygon points="{x + w + 35},{loop_top} {x + w + 47},{loop_top - 7} {x + w + 47},{loop_top + 7}" fill="#16a34a"/>'
    )
    text(x + w + 88, (loop_top + loop_bottom) / 2, "repeat\ntraining\nloop", size=14, color="#15803d", weight="700")

    # Middle: block details
    block_x, block_y, block_w, block_h = 480, 115, 500, 870
    parts.append(f'<rect x="{block_x}" y="{block_y}" width="{block_w}" height="{block_h}" rx="18" fill="#fff7fb" stroke="#64748b" stroke-width="1.7"/>')
    parts.append(f'<text x="{block_x + block_w / 2}" y="{block_y + 34}" text-anchor="middle" font-size="20" font-family="Arial" font-weight="700" fill="#111827">Transformer Block</text>')
    text(block_x + block_w / 2, block_y + 62, "x = x + sa(ln1(x)); x = x + mlp(ln2(x))", size=13, anchor="middle")

    main_x = 685
    rect(main_x - 115, 205, 230, 42, "Block input x", "neutral")
    rect(main_x - 115, 275, 230, 42, "LayerNorm ln1", "core")
    rect(main_x - 140, 345, 280, 58, "MultiHeadCausal\nSelfAttention", "core")
    rect(main_x - 115, 435, 230, 42, "Dropout\nnot implemented", "omitted", size=12)
    plus(main_x, 525)
    rect(main_x - 125, 570, 250, 42, "x1 = x + sa(ln1(x))", "core", size=13)
    rect(main_x - 115, 640, 230, 42, "LayerNorm ln2", "core")
    rect(main_x - 115, 710, 230, 50, "MLP\nLinear-GELU-Linear", "core")
    rect(main_x - 115, 795, 230, 42, "Dropout\nnot implemented", "omitted", size=12)
    plus(main_x, 875)
    rect(main_x - 125, 920, 250, 42, "Block output", "core")
    for y1, y2 in [(247, 275), (317, 345), (403, 435), (477, 510), (540, 570), (612, 640), (682, 710), (760, 795), (837, 860), (890, 920)]:
        arrow_down(main_x, y1, y2)

    # First residual branch: original x is added to attention output.
    parts.append('<path d="M570 226 C530 226 530 525 670 525" fill="none" stroke="#7c3aed" stroke-width="1.8"/>')
    parts.append('<polygon points="670,525 658,518 658,532" fill="#7c3aed"/>')
    text(520, 360, "residual: original x", size=13, color="#6d28d9", weight="700")
    text(720, 502, "sa(ln1(x))", size=13, color="#2563eb", weight="700")

    # Second residual branch: x1 is added to MLP output.
    parts.append('<path d="M560 591 C515 591 515 875 670 875" fill="none" stroke="#7c3aed" stroke-width="1.8"/>')
    parts.append('<polygon points="670,875 658,868 658,882" fill="#7c3aed"/>')
    text(520, 720, "residual: x1", size=13, color="#6d28d9", weight="700")
    text(720, 850, "mlp(ln2(x1))", size=13, color="#2563eb", weight="700")

    # Right: attention detail
    attn_x, attn_y, attn_w, attn_h = 1030, 250, 520, 575
    parts.append(f'<rect x="{attn_x}" y="{attn_y}" width="{attn_w}" height="{attn_h}" rx="18" fill="#f8fbff" stroke="#64748b" stroke-width="1.7"/>')
    parts.append(f'<text x="{attn_x + attn_w / 2}" y="{attn_y + 34}" text-anchor="middle" font-size="20" font-family="Arial" font-weight="700" fill="#111827">Attention Heads</text>')
    head_w = 130
    for i, label in enumerate(["Head 1", "Head ...", "Head H"]):
        hx = 1065 + i * 155
        rect(hx, 315, head_w, 38, label, "neutral", size=13)
        rect(hx, 380, head_w, 44, "Q K V\nLinear", "core", size=12)
        rect(hx, 445, head_w, 44, "MatMul\nQK^T", "core", size=12)
        rect(hx, 510, head_w, 44, "Causal\nMask", "core", size=12)
        rect(hx, 575, head_w, 38, "Softmax", "core", size=12)
        rect(hx, 640, head_w, 44, "MatMul\nwith V", "core", size=12)
        for y1, y2 in [(353, 380), (424, 445), (489, 510), (554, 575), (613, 640)]:
            arrow_down(hx + head_w / 2, y1, y2)
    rect(1195, 750, 230, 48, "concat heads -> projection", "core", size=13)
    arrow_down(1290, 684, 750)

    # Connection between overall block and detail panes
    arrow_right(350, y0 + 7 * gap + h / 2, block_x)
    arrow_right(825, 374, attn_x)

    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")

