/**
 * Shared TypeScript data contract mirroring `engine/pinn_lab/core/schema.py` (v1.0.0).
 *
 * The frontend UI loads:
 *   1. `/experiments/manifest.json` -> `LabManifest`
 *   2. `/experiments/<module>/<exp>/experiment.json` -> `ExperimentBundle`
 *   3. `/experiments/<module>/<exp>/fields.bin` -> `ArrayBuffer` sliced via `Float32Array`
 */

export const SCHEMA_VERSION = "1.0.0";

export type OptimizerPhase = "adam" | "lbfgs";

export interface AxisSpec {
  name: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  size: number;
  values: number[];
}

export interface FieldSpec {
  name: string;
  label: string;
  unit: string;
}

export interface InverseParamSpec {
  name: string;
  symbol: string;
  label: string;
  unit: string;
  true_value: number;
  initial_value: number;
  final_value: number;
  relative_error_pct: number;
  paper_value: number | null;
  history: number[];
}

export interface LossHistory {
  steps: number[];
  phase: OptimizerPhase[];
  elapsed_sec: number[];
  total: number[];
  components: Record<string, number[]>;
}

export interface SensorDataset {
  noise_level_pct: number;
  region_label: string;
  spatial_range: [number, number];
  num_points: number;
  coords: Record<string, number[]>;
  observed: number[];
  exact: number[];
}

export interface BinaryBufferSlice {
  offset_floats: number;
  length_floats: number;
  shape: number[];
  min: number;
  max: number;
}

export interface SnapshotEntry {
  step: number;
  phase: OptimizerPhase;
  elapsed_sec: number;
  loss_total: number;
  l2_relative_error: number;
  max_abs_error: number;
  params: Record<string, number>;
  pred_slice: BinaryBufferSlice;
}

export interface FieldBinaryLayout {
  filename: string;
  dtype: "float32";
  endianness: "little";
  total_floats: number;
  exact_slice: BinaryBufferSlice;
  snapshots: SnapshotEntry[];
}

export interface TrainingSummary {
  device: string;
  dtype: string;
  seed: number;
  network_layers: number[];
  activation: string;
  normalized: boolean;
  optimizer_schedule: string;
  total_steps: number;
  total_wall_sec: number;
  final_l2_relative_error: number;
  final_max_abs_error: number;
  final_rmse: number;
  loss_weights: Record<string, number>;
}

export interface ExperimentBundle {
  schema_version: string;
  module_id: string;
  experiment_id: string;
  title: string;
  subtitle: string;
  description: string;
  tags: Record<string, string | number | boolean>;
  axes: AxisSpec[];
  field: FieldSpec;
  training: TrainingSummary;
  inverse_params: InverseParamSpec[];
  history: LossHistory;
  sensors: SensorDataset;
  binary: FieldBinaryLayout;
  extra: Record<string, unknown>;
}

export interface ExperimentManifestEntry {
  module_id: string;
  experiment_id: string;
  title: string;
  subtitle: string;
  tags: Record<string, string | number | boolean>;
  json_path: string;
  bin_path: string;
  final_l2_relative_error: number;
  final_max_abs_error: number;
  total_wall_sec: number;
  param_errors_pct: Record<string, number>;
}

export interface ModuleManifest {
  module_id: string;
  title: string;
  paper_citation: string;
  paper_doi: string | null;
  pde_latex: string;
  experiments: ExperimentManifestEntry[];
}

export interface LabManifest {
  schema_version: string;
  generated_at: string;
  modules: ModuleManifest[];
}

/**
 * Helper to extract a Float32Array view for any slice in `fields.bin`.
 */
export function readFieldSlice(
  buffer: ArrayBuffer,
  slice: BinaryBufferSlice
): Float32Array {
  return new Float32Array(
    buffer,
    slice.offset_floats * Float32Array.BYTES_PER_ELEMENT,
    slice.length_floats
  );
}
