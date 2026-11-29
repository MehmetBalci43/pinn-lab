/**
 * Cached loader for `/experiments/manifest.json` and per-experiment JSON + Float32 binary bundles.
 */

import {
  ExperimentBundle,
  ExperimentManifestEntry,
  LabManifest,
  LoadedExperiment,
  readFieldSlice,
} from "../types/experiment";

let manifestPromise: Promise<LabManifest> | null = null;
const experimentCache = new Map<string, Promise<LoadedExperiment>>();

export function loadLabManifest(): Promise<LabManifest> {
  if (!manifestPromise) {
    manifestPromise = fetch("/experiments/manifest.json").then((res) => {
      if (!res.ok) {
        throw new Error(`Failed to load manifest.json (${res.status})`);
      }
      return res.json() as Promise<LabManifest>;
    });
  }
  return manifestPromise;
}

export function loadExperiment(
  entry: ExperimentManifestEntry
): Promise<LoadedExperiment> {
  const key = `${entry.module_id}/${entry.experiment_id}`;
  const existing = experimentCache.get(key);
  if (existing) return existing;

  const promise = Promise.all([
    fetch(`/experiments/${entry.json_path}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to load ${entry.json_path} (${r.status})`);
      return r.json() as Promise<ExperimentBundle>;
    }),
    fetch(`/experiments/${entry.bin_path}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to load ${entry.bin_path} (${r.status})`);
      return r.arrayBuffer();
    }),
  ]).then(([bundle, buffer]) => {
    const exactField = readFieldSlice(buffer, bundle.binary.exact_slice);
    return { bundle, buffer, exactField };
  });

  experimentCache.set(key, promise);
  return promise;
}
