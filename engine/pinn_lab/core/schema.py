"""Shared Pydantic data contract for PINN Lab experiment bundles.

Every research module exports:
1. `experiment.json` — lightweight metadata, loss history, inverse parameter trajectories,
   sensor locations/data, and binary layout descriptors.
2. `fields.bin`      — little-endian Float32 binary blob containing exact and predicted
   fields across evaluation grid & recorded epoch snapshots.

A root `manifest.json` indexes all available modules and experiment bundles for the UI.
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


SCHEMA_VERSION = "1.0.0"


class AxisSpec(BaseModel):
    """Describes one coordinate axis of the PDE domain (e.g., x, y, t)."""

    name: str = Field(..., description="Short symbol, e.g. 'x', 't'")
    label: str = Field(..., description="Human-readable label, e.g. 'Location'")
    unit: str = Field(..., description="Physical unit, e.g. 'm', 's'")
    min: float
    max: float
    size: int = Field(..., ge=1, description="Number of grid points along this axis")
    values: list[float] = Field(..., description="Monotonic grid coordinate values")


class FieldSpec(BaseModel):
    """Describes the primary predicted physical quantity (e.g., Temperature T)."""

    name: str = Field(..., description="Symbol, e.g. 'T'")
    label: str = Field(..., description="Human-readable label, e.g. 'Temperature'")
    unit: str = Field(..., description="Physical unit, e.g. '°C'")


class InverseParamSpec(BaseModel):
    """Metadata and convergence trajectory for one unknown inverse parameter."""

    name: str = Field(..., description="Code identifier, e.g. 'alpha', 'q_w'")
    symbol: str = Field(..., description="LaTeX symbol, e.g. '\\\\alpha', 'q_w'")
    label: str = Field(..., description="Human-readable name")
    unit: str
    true_value: float
    initial_value: float
    final_value: float
    relative_error_pct: float = Field(..., description="|final - true| / |true| * 100")
    paper_value: float | None = Field(
        default=None,
        description="Reference value reported in the original paper (if applicable)",
    )
    history: list[float] = Field(
        ..., description="Parameter estimate at each logged step in history.steps"
    )


class LossHistory(BaseModel):
    """Training loss trajectories logged at sparse step intervals."""

    steps: list[int] = Field(..., description="Global optimization step indices")
    phase: list[Literal["adam", "lbfgs"]] = Field(
        ..., description="Active optimizer phase at each logged step"
    )
    elapsed_sec: list[float] = Field(
        ..., description="Cumulative wall-clock seconds at each logged step"
    )
    total: list[float]
    components: dict[str, list[float]] = Field(
        ...,
        description="Named loss terms (e.g. 'data', 'pde', 'lbc', 'rbc', 'ic')",
    )


class SensorDataset(BaseModel):
    """Sparse (possibly noisy) training observations used to solve the inverse problem."""

    noise_level_pct: float = Field(..., ge=0.0)
    region_label: str = Field(
        default="Full domain [0, L]",
        description="Human-readable description of spatial sensor coverage",
    )
    spatial_range: tuple[float, float] = Field(
        ..., description="(x_min, x_max) where sensors are placed"
    )
    num_points: int = Field(..., ge=0)
    # Coordinates and values for plotting sparse sensor markers (subsampled if huge)
    coords: dict[str, list[float]] = Field(
        ..., description="Axis name -> list of coordinate values"
    )
    observed: list[float] = Field(..., description="Observed (possibly noisy) values")
    exact: list[float] = Field(..., description="Noise-free exact values at sensor coords")


class BinaryBufferSlice(BaseModel):
    """Byte/element offset descriptor inside `fields.bin` (little-endian float32)."""

    offset_floats: int = Field(..., ge=0)
    length_floats: int = Field(..., ge=1)
    shape: list[int] = Field(..., description="Row-major shape, e.g. [nt, nx]")
    min: float
    max: float


class SnapshotEntry(BaseModel):
    """One recorded training checkpoint for the interactive Epoch Player."""

    step: int
    phase: Literal["adam", "lbfgs"]
    elapsed_sec: float
    loss_total: float
    l2_relative_error: float
    max_abs_error: float
    params: dict[str, float] = Field(
        ..., description="Snapshot estimates of inverse parameters"
    )
    pred_slice: BinaryBufferSlice


class FieldBinaryLayout(BaseModel):
    """Describes the structure of the companion `fields.bin` file."""

    filename: str = "fields.bin"
    dtype: Literal["float32"] = "float32"
    endianness: Literal["little"] = "little"
    total_floats: int
    exact_slice: BinaryBufferSlice
    snapshots: list[SnapshotEntry]


class TrainingSummary(BaseModel):
    """Summary metrics and configuration of the training run."""

    device: str
    dtype: str
    seed: int
    network_layers: list[int]
    activation: str
    normalized: bool
    optimizer_schedule: str
    total_steps: int
    total_wall_sec: float
    final_l2_relative_error: float
    final_max_abs_error: float
    final_rmse: float
    loss_weights: dict[str, float]


class ExperimentBundle(BaseModel):
    """Top-level `experiment.json` contract for any PINN Lab module."""

    schema_version: str = SCHEMA_VERSION
    module_id: str
    experiment_id: str
    title: str
    subtitle: str
    description: str
    tags: dict[str, str | float | bool] = Field(default_factory=dict)
    axes: list[AxisSpec]
    field: FieldSpec
    training: TrainingSummary
    inverse_params: list[InverseParamSpec]
    history: LossHistory
    sensors: SensorDataset
    binary: FieldBinaryLayout
    extra: dict[str, Any] = Field(default_factory=dict)


class ExperimentManifestEntry(BaseModel):
    """Lightweight catalog entry in `manifest.json`."""

    module_id: str
    experiment_id: str
    title: str
    subtitle: str
    tags: dict[str, str | float | bool]
    json_path: str
    bin_path: str
    final_l2_relative_error: float
    final_max_abs_error: float
    total_wall_sec: float
    param_errors_pct: dict[str, float]


class ModuleManifest(BaseModel):
    """Describes a registered research module in `manifest.json`."""

    module_id: str
    title: str
    paper_citation: str
    paper_doi: str | None = None
    pde_latex: str
    experiments: list[ExperimentManifestEntry]


class LabManifest(BaseModel):
    """Root `manifest.json` read by the frontend on startup."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str
    modules: list[ModuleManifest]
