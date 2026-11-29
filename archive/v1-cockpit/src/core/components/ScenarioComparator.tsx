import { ExperimentManifestEntry } from "../types/experiment";

interface ScenarioComparatorProps {
  experiments: ExperimentManifestEntry[];
  activeExperimentId: string;
  onSelect: (experimentId: string) => void;
}

function errorBadgeClass(errPct: number): string {
  if (errPct < 1.0) {
    return "bg-[#34D399]/15 text-[#34D399] ring-1 ring-[#34D399]/30";
  }
  if (errPct < 5.0) {
    return "bg-[#FBBF24]/15 text-[#FBBF24] ring-1 ring-[#FBBF24]/30";
  }
  return "bg-[#FB7185]/15 text-[#FB7185] ring-1 ring-[#FB7185]/30";
}

export function ScenarioComparator({
  experiments,
  activeExperimentId,
  onSelect,
}: ScenarioComparatorProps) {
  return (
    <div className="panel-surface rounded-lg p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-mono text-[11px] font-semibold tracking-[0.1em] text-[#F0F1F5] uppercase">
            Experiment Matrix & Paper Benchmark (Billah et al., 2023 Table 1)
          </h3>
          <p className="text-[11px] text-[#9499A8]">
            Click any run to load its epoch snapshots into the workbench
          </p>
        </div>
        <div className="font-mono text-[10px] text-[#9499A8]">
          Paper Ref (3M Adam, 11.1h):{" "}
          <span className="text-[#22D3EE]">0% noise → α 0.27%, q_w 0.11%</span>
        </div>
      </div>

      <div className="mt-3 overflow-x-auto">
        <table className="w-full border-collapse text-left font-mono text-xs tabular-nums">
          <thead>
            <tr className="border-b border-white/10 text-[10px] tracking-wider text-[#9499A8] uppercase">
              <th className="py-2 pr-3">Scenario</th>
              <th className="px-3 py-2">Noise</th>
              <th className="px-3 py-2">Optimizer</th>
              <th className="px-3 py-2 text-right">Wall Time</th>
              <th className="px-3 py-2 text-right">Field L₂</th>
              <th className="px-3 py-2 text-right">α Error</th>
              <th className="pl-3 py-2 text-right">q_w Error</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06]">
            {experiments.map((exp) => {
              const isActive = exp.experiment_id === activeExperimentId;
              const alphaErr = exp.param_errors_pct["alpha"] ?? 0;
              const qwErr = exp.param_errors_pct["q_w"] ?? 0;

              return (
                <tr
                  key={exp.experiment_id}
                  onClick={() => onSelect(exp.experiment_id)}
                  className={`cursor-pointer transition ${
                    isActive
                      ? "bg-[#FF6B2C]/12 text-[#F0F1F5]"
                      : "text-[#9499A8] hover:bg-white/[0.03] hover:text-[#F0F1F5]"
                  }`}
                >
                  <td className="py-2 pr-3 font-sans text-xs font-medium">
                    <div className="flex items-center gap-2">
                      <span
                        className={`h-2 w-2 rounded-full ${
                          isActive ? "bg-[#FF6B2C]" : "bg-white/15"
                        }`}
                      />
                      <span className={isActive ? "text-[#F0F1F5]" : ""}>{exp.title}</span>
                    </div>
                  </td>
                  <td className="px-3 py-2">{String(exp.tags["noise_pct"] ?? 0)}%</td>
                  <td className="px-3 py-2">{String(exp.tags["optimizer"] ?? "-")}</td>
                  <td className="px-3 py-2 text-right">{exp.total_wall_sec.toFixed(1)}s</td>
                  <td className="px-3 py-2 text-right">
                    {(exp.final_l2_relative_error * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-2 text-right">
                    <span
                      className={`inline-block rounded px-1.5 py-0.5 text-[10.5px] ${errorBadgeClass(
                        alphaErr
                      )}`}
                    >
                      {alphaErr.toFixed(2)}%
                    </span>
                  </td>
                  <td className="pl-3 py-2 text-right">
                    <span
                      className={`inline-block rounded px-1.5 py-0.5 text-[10.5px] ${errorBadgeClass(
                        qwErr
                      )}`}
                    >
                      {qwErr.toFixed(2)}%
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
