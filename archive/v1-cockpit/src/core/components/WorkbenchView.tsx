import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { LoadedExperiment, ModuleManifest } from "../types/experiment";
import { EpochPlayer } from "./EpochPlayer";
import { FieldHeatmapCanvas } from "./FieldHeatmapCanvas";
import { LossChart } from "./LossChart";
import { MathBlock } from "./MathBlock";
import { ParamConvergenceChart } from "./ParamConvergenceChart";
import { SliceProfileChart } from "./SliceProfileChart";

type RightPanelTab = "params" | "loss" | "weights";

interface WorkbenchViewProps {
  moduleManifest: ModuleManifest;
  selectedExpId: string;
  onSelectExperiment: (experimentId: string) => void;
  loaded: LoadedExperiment | null;
  loading: boolean;
  error: string | null;
  isActive: boolean;
}

export function WorkbenchView({
  moduleManifest,
  selectedExpId,
  onSelectExperiment,
  loaded,
  loading,
  error,
  isActive,
}: WorkbenchViewProps) {
  const [snapshotIdx, setSnapshotIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(130);
  const [rightTab, setRightTab] = useState<RightPanelTab>("params");

  const [selectedTIdx, setSelectedTIdx] = useState(35);
  const [selectedXIdx, setSelectedXIdx] = useState(15);

  // Reset snapshot index ONLY when the loaded experiment ID actually changes
  const loadedExpId = loaded?.bundle.experiment_id;
  useEffect(() => {
    if (!loaded) return;
    setPlaying(false);
    setSnapshotIdx(Math.max(0, loaded.bundle.binary.snapshots.length - 1));
    setSelectedTIdx(
      Math.round((2100 / loaded.bundle.axes[0].max) * (loaded.bundle.axes[0].size - 1))
    );
    setSelectedXIdx(Math.round(0.3 * (loaded.bundle.axes[1].size - 1)));
  }, [loadedExpId]);

  // Advance epoch playback only while tab is visible (preserves exact index when hidden!)
  useEffect(() => {
    if (!playing || !isActive || !loaded) return;
    const maxIdx = loaded.bundle.binary.snapshots.length - 1;
    const id = window.setInterval(() => {
      setSnapshotIdx((prev) => (prev >= maxIdx ? 0 : prev + 1));
    }, speedMs);
    return () => window.clearInterval(id);
  }, [playing, isActive, speedMs, loaded]);

  const activeSnap =
    loaded?.bundle.binary.snapshots[snapshotIdx] ??
    loaded?.bundle.binary.snapshots[0];

  return (
    <div className="flex h-full flex-col overflow-hidden bg-[#0B0C0F]">
      {/* Compact Focused Control Bar (No KPI Wall) */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-[#0B0C0F] px-5 py-2.5">
        <div className="flex items-center gap-3">
          <label className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">
            Scenario
          </label>
          <select
            value={selectedExpId}
            onChange={(e) => onSelectExperiment(e.target.value)}
            className="rounded-md border border-white/15 bg-[#111216] px-3 py-1.5 font-mono text-xs text-[#F0F1F5] outline-none transition hover:border-white/30"
          >
            {moduleManifest.experiments.map((exp) => (
              <option key={exp.experiment_id} value={exp.experiment_id}>
                {exp.title}
              </option>
            ))}
          </select>
        </div>

        {/* Focused Inverse Readouts Only */}
        {loaded && activeSnap && (
          <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
            {loaded.bundle.inverse_params.map((p) => {
              const cur = activeSnap.params[p.name] ?? p.final_value;
              const err = (Math.abs(cur - p.true_value) / Math.abs(p.true_value)) * 100;
              const cls =
                err < 1.0
                  ? "text-[#34D399]"
                  : err < 5.0
                    ? "text-[#FBBF24]"
                    : "text-[#FB7185]";
              return (
                <div key={p.name} className="flex items-baseline gap-1.5">
                  <span className="text-[10px] text-[#9499A8]">{p.name}:</span>
                  <span className="font-bold text-[#F0F1F5]">
                    {Math.abs(cur) < 1e-2 ? cur.toExponential(3) : cur.toFixed(1)}
                  </span>
                  <span className={`text-[10.5px] font-semibold ${cls}`}>
                    ({err.toFixed(2)}%)
                  </span>
                </div>
              );
            })}
            <div className="h-4 w-px bg-white/10" />
            <div className="flex items-baseline gap-1.5">
              <span className="text-[10px] text-[#9499A8]">Field L₂:</span>
              <span className="font-bold text-[#22D3EE]">
                {(activeSnap.l2_relative_error * 100).toFixed(2)}%
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Main Calm 2-Column Workspace */}
      <div className="flex-1 overflow-y-auto px-5 py-4 pb-8">
        {loading && !loaded && (
          <div className="flex h-64 items-center justify-center gap-2 font-mono text-xs text-[#9499A8]">
            <Loader2 className="h-4 w-4 animate-spin text-[#FF6B2C]" />
            Loading experiment binary tensor...
          </div>
        )}
        {error && (
          <div className="rounded-lg border border-[#FB7185]/40 bg-[#FB7185]/10 p-4 font-mono text-xs text-[#FB7185]">
            {error}
          </div>
        )}

        {loaded && activeSnap && (
          <div className="mx-auto grid max-w-[1440px] grid-cols-1 gap-4 xl:grid-cols-12">
            {/* Left Stage (7 cols): Linked 2D Contour + 1D Slice */}
            <div className="space-y-4 xl:col-span-7">
              <FieldHeatmapCanvas
                experiment={loaded}
                snapshotIndex={snapshotIdx}
                selectedTIdx={selectedTIdx}
                selectedXIdx={selectedXIdx}
                onSelectCoord={(ti, xi) => {
                  setSelectedTIdx(ti);
                  setSelectedXIdx(xi);
                }}
              />
              <SliceProfileChart
                experiment={loaded}
                snapshotIndex={snapshotIdx}
                selectedTIdx={selectedTIdx}
                selectedXIdx={selectedXIdx}
                onChangeTIdx={setSelectedTIdx}
                onChangeXIdx={setSelectedXIdx}
              />
            </div>

            {/* Right Stage (5 cols): Calm Tabbed Inspector (No Chart Overload) */}
            <div className="flex flex-col gap-3 xl:col-span-5">
              <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-[#050507] p-1 font-mono text-[11px]">
                {(
                  [
                    { id: "params", label: "Inverse Params" },
                    { id: "loss", label: "Loss Curves" },
                    { id: "weights", label: "Weights & Setup" },
                  ] as { id: RightPanelTab; label: string }[]
                ).map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setRightTab(t.id)}
                    className={`flex-1 rounded-md py-1.5 transition ${
                      rightTab === t.id
                        ? "bg-[#181A20] font-semibold text-[#F0F1F5] ring-1 ring-white/15"
                        : "text-[#9499A8] hover:text-[#F0F1F5]"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {rightTab === "params" && (
                <ParamConvergenceChart
                  params={loaded.bundle.inverse_params}
                  steps={loaded.bundle.history.steps}
                  phase={loaded.bundle.history.phase}
                  activeStep={activeSnap.step}
                  activeParamValues={activeSnap.params}
                />
              )}

              {rightTab === "loss" && (
                <LossChart
                  history={loaded.bundle.history}
                  activeStep={activeSnap.step}
                />
              )}

              {rightTab === "weights" && (
                <div className="panel-surface space-y-4 rounded-lg p-4">
                  <div>
                    <div className="font-mono text-[10px] font-semibold tracking-wider text-[#9499A8] uppercase">
                      Scenario Notes
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-[#9499A8]">
                      {loaded.bundle.description}
                    </p>
                  </div>

                  <div className="border-t border-white/10 pt-3">
                    <div className="font-mono text-[10px] font-semibold tracking-wider text-[#9499A8] uppercase">
                      Loss Weights (λ)
                    </div>
                    <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
                      {Object.entries(loaded.bundle.training.loss_weights).map(([k, v]) => (
                        <div
                          key={k}
                          className="flex items-center justify-between rounded border border-white/10 bg-[#050507]/70 px-2.5 py-1.5"
                        >
                          <span className="text-[#9499A8] uppercase">λ_{k}</span>
                          <span className="font-semibold text-[#F0F1F5]">{v}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="border-t border-white/10 pt-3">
                    <div className="font-mono text-[10px] font-semibold tracking-wider text-[#9499A8] uppercase">
                      Architecture & Solver Config
                    </div>
                    <dl className="mt-2 space-y-1.5 font-mono text-xs tabular-nums">
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Network</dt>
                        <dd className="text-[#F0F1F5]">
                          {loaded.bundle.training.network_layers.join(" → ")} ({loaded.bundle.training.activation})
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Optimizer</dt>
                        <dd className="text-[#F0F1F5]">{loaded.bundle.training.optimizer_schedule}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Scaling</dt>
                        <dd className="text-[#F0F1F5]">
                          {loaded.bundle.training.normalized ? "Fourier-Normalized" : "Raw Physical Units"}
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Sensors</dt>
                        <dd className="text-[#22D3EE]">
                          {loaded.bundle.sensors.num_points} pts · {loaded.bundle.sensors.noise_level_pct}% noise
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Sensor Zone</dt>
                        <dd className="text-[#F0F1F5]">{loaded.bundle.sensors.region_label}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-[#9499A8]">Wall Clock</dt>
                        <dd className="text-[#34D399]">{loaded.bundle.training.total_wall_sec.toFixed(1)} s</dd>
                      </div>
                    </dl>
                  </div>
                </div>
              )}

              {/* Compact Governing PDE Reminder Card */}
              <div className="panel-surface rounded-lg px-4 py-3">
                <div className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">
                  Active Physics Constraint
                </div>
                <div className="mt-1.5 overflow-x-auto text-xs">
                  <MathBlock latex={moduleManifest.pde_latex} />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Persistent Bottom Epoch Scrubber */}
      {loaded && (
        <EpochPlayer
          snapshots={loaded.bundle.binary.snapshots}
          activeIndex={snapshotIdx}
          onChangeIndex={(idx) => {
            setPlaying(false);
            setSnapshotIdx(idx);
          }}
          playing={playing}
          onTogglePlay={() => setPlaying((p) => !p)}
          speedMs={speedMs}
          onChangeSpeedMs={setSpeedMs}
        />
      )}
    </div>
  );
}
