from pathlib import Path

import torch


@torch.no_grad()
def generate_samples(
    model,
    tokenizer,
    context: str = "\n",
    num_samples: int = 3,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 20,
    device: str | torch.device = "cpu",
) -> list[str]:
    model.eval()

    if context:
        context_ids = tokenizer.encode(context)
    else:
        context_ids = [0]

    samples = []
    for _ in range(num_samples):
        idx = torch.tensor([context_ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        samples.append(tokenizer.decode(out[0].tolist()))
    return samples


def write_samples(path: str | Path, title: str, samples: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sections = [f"# {title}", ""]
    for i, sample in enumerate(samples, start=1):
        sections.extend([f"## Sample {i}", "```text", sample, "```", ""])

    path.write_text("\n".join(sections), encoding="utf-8")
