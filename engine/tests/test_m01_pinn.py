"""End-to-end smoke tests for Module 01 PINN model, trainer, and bundle exporter."""

from pathlib import Path
import numpy as np

from pinn_lab.core.exporter import export_experiment_bundle, update_manifest
from pinn_lab.core.schema import ExperimentBundle, LabManifest
from pinn_lab.core.trainer import PINNTrainer, TrainConfig
from pinn_lab.modules.m01_heat_1d.model import (
    Heat1DConfig,
    Heat1DInverseProblem,
    MODULE_META,
)


def test_pinn_forward_backward_and_export(tmp_path: Path):
    cfg = Heat1DConfig(
        experiment_id="smoke_test",
        title="Smoke Test",
        subtitle="Quick end-to-end validation",
        description="Validates autograd, Adam+L-BFGS step, JSON schema, and Float32 binary export.",
        hidden_layers=2,
        hidden_neurons=10,
        num_sensor_x=8,
        num_sensor_t=20,
        num_collocation=100,
        num_bc_points=20,
        num_ic_points=20,
        eval_nx=11,
        eval_nt=13,
    )
    problem = Heat1DInverseProblem(cfg)
    trainer = PINNTrainer(
        problem,
        TrainConfig(
            adam_steps=20,
            lbfgs_steps=5,
            log_every=10,
            num_snapshots=4,
            print_every=0,
        ),
    )
    result = trainer.train(label="smoke")
    bundle = problem.build_bundle(result, optimizer_schedule="Adam (20) + L-BFGS (5)")

    json_path, bin_path = export_experiment_bundle(tmp_path, bundle, result.binary_builder)
    manifest_path = update_manifest(tmp_path, MODULE_META, [bundle])

    # Validate round-trip deserialization through Pydantic
    loaded_bundle = ExperimentBundle.model_validate_json(json_path.read_text(encoding="utf-8"))
    loaded_manifest = LabManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    assert loaded_bundle.experiment_id == "smoke_test"
    assert len(loaded_bundle.inverse_params) == 2
    assert len(loaded_bundle.binary.snapshots) >= 2
    assert len(loaded_manifest.modules) == 1

    raw = np.fromfile(bin_path, dtype="<f4")
    assert raw.size == loaded_bundle.binary.total_floats
    assert np.isfinite(raw).all()
