import argparse
import csv
import time
from pathlib import Path

import torch

from data import build_dataset, get_batch, load_text
from eval import generate_samples, write_samples
from gpt_skeleton import GPT
from train import TrainConfig, load_config


def parse_checkpoint_steps(text: str) -> list[int]:
    steps = sorted({int(part.strip()) for part in text.split(",") if part.strip()})
    if not steps or steps[0] < 0:
        raise ValueError("Checkpoint steps must be non-negative integers.")
    return steps


@torch.no_grad()
def estimate_loss(model, data, config, device, eval_batches=8) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        xb, yb = get_batch(data, config.batch_size, config.block_size, device=device)
        _, loss = model(xb, yb)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint_sample(model, tokenizer, config, device, output_dir, step, data) -> float:
    loss = estimate_loss(model, data, config, device)
    torch.manual_seed(config.seed + 1000)
    samples = generate_samples(
        model,
        tokenizer,
        context=config.sample_context,
        num_samples=config.num_samples,
        max_new_tokens=config.sample_tokens,
        temperature=config.temperature,
        top_k=config.top_k,
        device=device,
    )
    write_samples(
        output_dir / f"samples_step_{step}.md",
        f"Generation at Step {step}",
        samples,
    )
    return loss


def run(config: TrainConfig, checkpoint_steps: list[int], output_dir: Path) -> None:
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    max_step = max(checkpoint_steps)
    losses = []
    checkpoint_rows = []
    start_time = time.perf_counter()

    if 0 in checkpoint_steps:
        loss = save_checkpoint_sample(model, tokenizer, config, device, output_dir, 0, data)
        checkpoint_rows.append({"step": 0, "loss": loss, "elapsed_seconds": 0.0})
        print(f"checkpoint 0 loss {loss:.4f}")

    model.train()
    for update in range(1, max_step + 1):
        xb, yb = get_batch(data, config.batch_size, config.block_size, device=device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        if update % 100 == 0 or update in checkpoint_steps:
            print(f"step {update:05d} loss {losses[-1]:.4f}")

        if update in checkpoint_steps:
            eval_loss = save_checkpoint_sample(
                model, tokenizer, config, device, output_dir, update, data
            )
            elapsed = time.perf_counter() - start_time
            checkpoint_rows.append(
                {"step": update, "loss": eval_loss, "elapsed_seconds": elapsed}
            )
            print(f"checkpoint {update} eval_loss {eval_loss:.4f} elapsed {elapsed:.1f}s")

    with (output_dir / "losses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "loss"])
        writer.writerows((i + 1, loss) for i, loss in enumerate(losses))

    with (output_dir / "checkpoint_losses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "elapsed_seconds"])
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    elapsed = time.perf_counter() - start_time
    seconds_per_step = elapsed / max(1, max_step)
    estimate_30000 = seconds_per_step * 30000

    summary = [
        "# Checkpoint Experiment Summary",
        "",
        f"- Device: {device}",
        f"- Corpus: `{config.corpus}`",
        f"- Vocabulary size: {tokenizer.vocab_size}",
        f"- Checkpoints: {', '.join(str(s) for s in checkpoint_steps)}",
        f"- Total elapsed seconds: {elapsed:.1f}",
        f"- Average seconds per training step: {seconds_per_step:.4f}",
        f"- Estimated 30000-step runtime: {estimate_30000 / 60:.1f} minutes",
        "",
        "## Checkpoint Losses",
        "",
    ]
    for row in checkpoint_rows:
        summary.append(
            f"- Step {row['step']}: eval loss {row['loss']:.4f}, elapsed {row['elapsed_seconds']:.1f}s"
        )
    summary.extend(
        [
            "",
            "## Sample Files",
            "",
            *[f"- `samples_step_{step}.md`" for step in checkpoint_steps],
        ]
    )
    (output_dir / "checkpoint_summary.md").write_text("\n".join(summary), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Run checkpoint sample experiment.")
    parser.add_argument("--config", default="configs/monthly_report.json")
    parser.add_argument("--checkpoints", default="0,300,3000")
    parser.add_argument("--output-dir", default="outputs/checkpoint_report")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    cfg.output_dir = args.output_dir
    run(cfg, parse_checkpoint_steps(args.checkpoints), Path(args.output_dir))
