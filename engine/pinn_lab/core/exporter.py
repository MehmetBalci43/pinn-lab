"""Experiment bundle exporter (JSON metadata + Float32 binary fields + manifest)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from .schema import (
    BinaryBufferSlice,
    ExperimentBundle,
    ExperimentManifestEntry,
    FieldBinaryLayout,
    LabManifest,
    ModuleManifest,
    SnapshotEntry,
)


class BinaryFieldBuilder:
    """Packs float32 numpy arrays sequentially into a single contiguous binary blob."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._offset: int = 0

    def append(self, array: np.ndarray) -> BinaryBufferSlice:
        arr = np.ascontiguousarray(array, dtype="<f4")  # little-endian float32
        flat = arr.ravel()
        buf_slice = BinaryBufferSlice(
            offset_floats=self._offset,
            length_floats=int(flat.size),
            shape=[int(d) for d in arr.shape],
            min=float(np.min(flat)),
            max=float(np.max(flat)),
        )
        self._chunks.append(flat)
        self._offset += int(flat.size)
        return buf_slice

    @property
    def total_floats(self) -> int:
        return self._offset

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self._chunks:
            path.write_bytes(b"")
            return
        combined = np.concatenate(self._chunks)
        combined.tofile(path)


def export_experiment_bundle(
    output_root: Path,
    bundle: ExperimentBundle,
    binary_builder: BinaryFieldBuilder,
) -> tuple[Path, Path]:
    """Write `experiment.json` and `fields.bin` for one experiment."""
    exp_dir = output_root / bundle.module_id / bundle.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    json_path = exp_dir / "experiment.json"
    bin_path = exp_dir / bundle.binary.filename

    binary_builder.write(bin_path)
    json_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return json_path, bin_path


def update_manifest(
    output_root: Path,
    module_meta: dict[str, str | None],
    bundles: list[ExperimentBundle],
) -> Path:
    """Create or update the root `manifest.json` with a module's exported experiments."""
    manifest_path = output_root / "manifest.json"
    existing_modules: dict[str, ModuleManifest] = {}

    if manifest_path.exists():
        loaded = LabManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        for mod in loaded.modules:
            existing_modules[mod.module_id] = mod

    module_id = str(module_meta["module_id"])
    # Merge with existing experiments in this module when running a single --presets subset
    merged_entries: dict[str, ExperimentManifestEntry] = {}
    if module_id in existing_modules:
        for old_entry in existing_modules[module_id].experiments:
            merged_entries[old_entry.experiment_id] = old_entry

    for b in bundles:
        merged_entries[b.experiment_id] = ExperimentManifestEntry(
            module_id=b.module_id,
            experiment_id=b.experiment_id,
            title=b.title,
            subtitle=b.subtitle,
            tags=b.tags,
            json_path=f"{b.module_id}/{b.experiment_id}/experiment.json",
            bin_path=f"{b.module_id}/{b.experiment_id}/{b.binary.filename}",
            final_l2_relative_error=b.training.final_l2_relative_error,
            final_max_abs_error=b.training.final_max_abs_error,
            total_wall_sec=b.training.total_wall_sec,
            param_errors_pct={
                p.name: p.relative_error_pct for p in b.inverse_params
            },
        )
    entries = list(merged_entries.values())

    existing_modules[module_id] = ModuleManifest(
        module_id=module_id,
        title=str(module_meta["title"]),
        paper_citation=str(module_meta["paper_citation"]),
        paper_doi=module_meta.get("paper_doi"),
        pde_latex=str(module_meta["pde_latex"]),
        experiments=entries,
    )

    manifest = LabManifest(
        generated_at=datetime.now(timezone.utc).isoformat(),
        modules=list(existing_modules.values()),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path
