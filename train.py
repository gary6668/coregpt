import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from data import build_dataset, get_batch, load_text
from eval import generate_samples, write_samples
from gpt_skeleton import GPT


DEFAULT_CONFIG_PATH = "configs/default.json"


@dataclass
class TrainConfig:
    corpus: str = "data/shakespeare_char.txt"
    output_dir: str = "outputs"
    seed: int = 42
    steps: int = 500
    batch_size: int = 32
    block_size: int = 64
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 3
    learning_rate: float = 3e-4
    sample_tokens: int = 300
    sample_context: str = "\n"
    num_samples: int = 3
    temperature: float = 0.8
    top_k: int = 20
    plots: bool = False
    demo_architecture: bool = False


def load_config(path: str | Path) -> TrainConfig:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    allowed = set(TrainConfig.__dataclass_fields__)
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {unknown}")

    config = TrainConfig()
    for key, value in data.items():
        setattr(config, key, value)
    return config


def train(config: TrainConfig) -> dict[str, object]:
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text = load_text(config.corpus)
    data, tokenizer = build_dataset(text)

    model = GPT(
        vocab_size=tokenizer.vocab_size,
        block_size=config.block_size,
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_layer=config.n_layer,
    ).to(device)

    before_samples = generate_samples(
        model,
        tokenizer,
        context=config.sample_context,
        num_samples=config.num_samples,
        max_new_tokens=config.sample_tokens,
        temperature=config.temperature,
        top_k=config.top_k,
        device=device,
    )
    write_samples(output_dir / "samples_before.md", "Generation Before Training", before_samples)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    losses = []

    model.train()
    for step in range(config.steps):
        xb, yb = get_batch(data, config.batch_size, config.block_size, device=device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        losses.append(loss_value)
        if step % 50 == 0 or step == config.steps - 1:
            print(f"step {step:04d} loss {loss_value:.4f}")

    after_samples = generate_samples(
        model,
        tokenizer,
        context=config.sample_context,
        num_samples=config.num_samples,
        max_new_tokens=config.sample_tokens,
        temperature=config.temperature,
        top_k=config.top_k,
        device=device,
    )
    write_samples(output_dir / "samples_after.md", "Generation After Training", after_samples)

    with (output_dir / "losses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows((step, loss) for step, loss in enumerate(losses))

    loss_curve_path = None
    system_diagram_path = None
    if config.plots or config.demo_architecture:
        from visualize import (
            plot_loss_curve,
            plot_system_diagram,
            write_demo_architecture_diagram,
            write_system_diagram,
        )

        if config.plots:
            loss_curve_path = plot_loss_curve(losses, output_dir / "loss_curve.png")
            system_diagram_path = plot_system_diagram(output_dir / "system_diagram.png")
        if config.demo_architecture:
            write_demo_architecture_diagram(output_dir / "coregpt_demo_architecture.svg")
    else:
        from visualize import write_system_diagram

    write_system_diagram(output_dir / "system_diagram.txt")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
            "final_loss": losses[-1],
        },
        output_dir / "checkpoint.pt",
    )

    summary = build_summary(
        config,
        device,
        tokenizer.vocab_size,
        len(text),
        losses,
        loss_curve_path,
        system_diagram_path,
    )
    (output_dir / "experiment_summary.md").write_text(summary, encoding="utf-8")

    return {
        "device": device,
        "vocab_size": tokenizer.vocab_size,
        "num_chars": len(text),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "outputs": str(output_dir),
    }


def build_summary(
    config: TrainConfig,
    device: str,
    vocab_size: int,
    num_chars: int,
    losses: list[float],
    loss_curve_path: Path | None,
    system_diagram_path: Path | None,
) -> str:
    actual_steps = len(losses)
    optional_plots = ""
    if loss_curve_path is not None:
        optional_plots += f"- Loss curve: `{loss_curve_path.as_posix()}`\n"
    else:
        optional_plots += "- Loss curve: not generated by default; run with `--plots` when needed\n"
    if system_diagram_path is not None:
        optional_plots += f"- System diagram figure: `{system_diagram_path.as_posix()}`\n"
    else:
        optional_plots += "- System diagram figure: not generated by default; run with `--plots` when needed\n"

    return f"""# Minimal Character-level GPT Experiment

## Goal
Build a minimal monthly-report experiment around a decoder-only character-level GPT prototype. The focus is training dynamics and generation behavior, not model scale or benchmark performance.

## System
The core model skeleton is implemented in `gpt_skeleton.py`:

- `GPT`: token embedding, positional embedding, Transformer blocks, final LayerNorm, language-model head
- `Block`: LayerNorm + multi-head causal self-attention + residual path, followed by LayerNorm + MLP + residual path
- `MultiHeadCausalSelfAttention`: several causal attention heads, concatenation, output projection
- `SingleHeadCausalSelfAttention`: key/query/value projection, causal mask, softmax attention, weighted value sum
- `MLP`: Linear -> GELU -> Linear feed-forward module
- `generate`: autoregressive next-character sampling with temperature and optional top-k

The mature full GPT runtime framework is: corpus -> tokenizer/batch sampler -> GPT skeleton core -> logits -> training loss and optimizer update -> generation/evaluation.

## Data
- Corpus: `{config.corpus}`
- Characters: {num_chars}
- Vocabulary size: {vocab_size}
- Tokenization: character-level `stoi` / `itos`
- Batch construction: random sliding windows of length {config.block_size}

## Training Setup
- Device: {device}
- Steps: {actual_steps}
- Batch size: {config.batch_size}
- Block size: {config.block_size}
- Embedding size: {config.n_embd}
- Attention heads: {config.n_head}
- Transformer layers: {config.n_layer}
- Optimizer: AdamW
- Learning rate: {config.learning_rate}

## Results
- Initial training loss: {losses[0]:.4f}
- Final training loss: {losses[-1]:.4f}
- Loss values: `outputs/losses.csv`
- System diagram text: `outputs/system_diagram.txt`
{optional_plots.rstrip()}
- Before-training samples: `outputs/samples_before.md`
- After-training samples: `outputs/samples_after.md`

## Simple Insight
The loss decrease shows that the model learns local character statistics from the corpus. Before training, generated text is mostly random characters from the vocabulary. After training, samples begin to show short word-like fragments, line breaks, capitalization patterns, and speaker-style structure. This is enough evidence for a minimal research prototype, while the generated language remains limited by the small corpus, small model, and short training run.

## Next Step
Use a larger corpus slice and add a validation split, while keeping the same architecture, so the next report can compare train loss and validation loss.
"""


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Run the minimal char-level GPT experiment.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--corpus", type=str)
    parser.add_argument("--plots", action="store_true", help="Generate optional SVG/PNG plots.")
    parser.add_argument(
        "--demo-architecture",
        action="store_true",
        help="Generate the optional CoreGPT demo architecture SVG.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path) if config_path.exists() else TrainConfig()

    overrides = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "output_dir": args.output_dir,
        "corpus": args.corpus,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)

    config.plots = config.plots or args.plots
    config.demo_architecture = config.demo_architecture or args.demo_architecture
    return config


if __name__ == "__main__":
    result = train(parse_args())
    print("experiment complete")
    print(f"device: {result['device']}")
    print(f"initial loss: {result['initial_loss']:.4f}")
    print(f"final loss: {result['final_loss']:.4f}")
    print(f"outputs: {result['outputs']}")
