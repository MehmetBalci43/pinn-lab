"""Export trained PyTorch MLP weights (~20 KB JSON) for live in-browser inference & exact autodiff."""

from __future__ import annotations

import json
from pathlib import Path
import torch.nn as nn

from pinn_lab.core.trainer import PINNTrainer, TrainConfig
from .model import Heat1DConfig, Heat1DInverseProblem


def export_live_mlp_weights(output_path: Path) -> dict:
    """Train 1D heat PINN and export early + converged Linear weights/biases for browser execution."""
    cfg = Heat1DConfig(
        experiment_id="live_browser_mlp",
        title="Live Browser MLP Weights",
        subtitle="Trained 2->20x4->1 tanh weights for real-time browser forward + analytical autodiff",
        description="Compact trained PyTorch MLP weights exported for real-time browser inference.",
        noise_level_pct=10.0,
        normalized=True,
        device="cpu",
        dtype="float64",
    )
    problem = Heat1DInverseProblem(cfg)

    def extract_weights(net: nn.Module) -> list[dict]:
        layers = []
        for m in net.modules():
            if isinstance(m, nn.Linear):
                layers.append(
                    {
                        "W": [[round(float(x), 6) for x in row] for row in m.weight.detach().cpu().numpy()],
                        "b": [round(float(x), 6) for x in m.bias.detach().cpu().numpy()],
                    }
                )
        return layers

    PINNTrainer(
        problem,
        TrainConfig(adam_steps=120, adam_lr=2e-3, lbfgs_steps=0, num_snapshots=2, print_every=0),
    ).train(label="live_early")
    early_layers = extract_weights(problem.net)
    early_params = problem.current_inverse_params()

    PINNTrainer(
        problem,
        TrainConfig(adam_steps=1880, adam_lr=2e-3, adam_lr_min=2e-4, lbfgs_steps=500, num_snapshots=2, print_every=600),
    ).train(label="live_final")
    final_layers = extract_weights(problem.net)
    final_params = problem.current_inverse_params()

    payload = {
        "architecture": problem.net.layer_sizes,
        "activation": "tanh",
        "scaling": {
            "L": cfg.wall.L,
            "t_max": cfg.wall.t_max,
            "T_ref": cfg.T_ref,
            "k": cfg.wall.k,
        },
        "early": {
            "step": 120,
            "alpha": early_params["alpha"],
            "q_w": early_params["q_w"],
            "layers": early_layers,
        },
        "converged": {
            "step": 2500,
            "alpha": final_params["alpha"],
            "q_w": final_params["q_w"],
            "layers": final_layers,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024.0
    print(
        f"  -> Exported live MLP weights: {output_path.name} ({size_kb:.1f} KB) | "
        f"alpha={final_params['alpha']:.4g}, q_w={final_params['q_w']:.1f}",
        flush=True,
    )
    return payload
