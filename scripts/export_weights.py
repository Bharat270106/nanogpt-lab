"""Export PyTorch checkpoints to pickle-free NumPy .npz + JSON configs for lightweight deployment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def export_checkpoint_to_npz(
    ckpt_path: Path,
    npz_path: Path,
    config_path: Path,
) -> tuple[Path, Path]:
    """Export unique model parameters from a PyTorch checkpoint into .npz (no pickle)."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict: dict[str, torch.Tensor] = payload["model_state_dict"]
    config = dict(payload["config"])
    config["tokenizer_type"] = payload.get("tokenizer_type", "char")

    # Skip lm_head.weight because it is tied to transformer.wte.weight
    arrays = {
        name: tensor.detach().cpu().numpy().astype(np.float32)
        for name, tensor in state_dict.items()
        if name != "lm_head.weight"
    }
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return npz_path, config_path


def main() -> None:
    artifacts_dir = Path("artifacts")
    for kind in ("char", "bpe"):
        ckpt = artifacts_dir / f"{kind}_ckpt.pt"
        if ckpt.exists():
            npz, cfg = export_checkpoint_to_npz(
                ckpt,
                artifacts_dir / f"{kind}_weights.npz",
                artifacts_dir / f"{kind}_config.json",
            )
            print(f"Exported {kind}: {npz} ({npz.stat().st_size // 1024} KB), {cfg}")


if __name__ == "__main__":
    main()
