import { ArrowRight, Layers, Sparkles } from "lucide-react";
import { LoadedExperiment, ModuleManifest } from "../types/experiment";
import { MathBlock } from "./MathBlock";
import { ScenarioComparator } from "./ScenarioComparator";

interface PaperOverviewProps {
  moduleManifest: ModuleManifest;
  activeExperimentId: string;
  activeExperiment: LoadedExperiment | null;
  onSelectExperiment: (experimentId: string, openInspector?: boolean) => void;
}

const WEIGHT_META: Record<string, { label: string; color: string; eq: string }> = {
  data: { label: "Data Fit", color: "#22D3EE", eq: String.raw`\mathcal{L}_{\text{Data}}` },
  pde: { label: "Heat PDE", color: "#FF6B2C", eq: String.raw`\mathcal{L}_{\text{PDE}}` },
  lbc: { label: "Left Flux BC", color: "#E11D48", eq: String.raw`\mathcal{L}_{\text{LBC}}` },
  rbc: { label: "Right Adiabatic", color: "#FBBF24", eq: String.raw`\mathcal{L}_{\text{RBC}}` },
  ic: { label: "Initial Cond.", color: "#A78BFA", eq: String.raw`\mathcal{L}_{\text{IC}}` },
};

export function PaperOverview({
  moduleManifest,
  activeExperimentId,
  activeExperiment,
  onSelectExperiment,
}: PaperOverviewProps) {
  const bundle = activeExperiment?.bundle;
  const weights = bundle?.training.loss_weights ?? {
    data: 10,
    pde: 10,
    lbc: 1,
    rbc: 1,
    ic: 1,
  };
  const maxW = Math.max(...Object.values(weights), 1);

  return (
    <div className="h-full overflow-y-auto bg-[#0B0C0F] px-6 py-5">
      <div className="mx-auto max-w-6xl space-y-5">
        {/* 1. Compact Paper Header & Physical Setup */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="panel-surface rounded-lg p-5 lg:col-span-7">
            <div className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[#FF6B2C] uppercase">
              01 // RESEARCH MODULE OVERVIEW
            </div>
            <h1 className="mt-1.5 text-xl font-semibold tracking-tight text-[#F0F1F5]">
              {moduleManifest.title}
            </h1>
            <p className="mt-1 text-xs leading-relaxed text-[#9499A8]">
              {moduleManifest.paper_citation}
            </p>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-md border border-white/10 bg-[#050507]/70 p-3">
                <div className="font-mono text-[10px] tracking-wider text-[#22D3EE] uppercase">
                  Forward Problem
                </div>
                <p className="mt-1 text-xs leading-relaxed text-[#9499A8]">
                  Predict the full spatio-temporal temperature field{" "}
                  <MathBlock latex={String.raw`\hat{T}(x,t)`} /> across a 1 m aluminum wall
                  over 3600 s from sparse interior sensor readings.
                </p>
              </div>
              <div className="rounded-md border border-white/10 bg-[#050507]/70 p-3">
                <div className="font-mono text-[10px] tracking-wider text-[#FF6B2C] uppercase">
                  Inverse Problem (Simultaneous)
                </div>
                <p className="mt-1 text-xs leading-relaxed text-[#9499A8]">
                  Recover the unknown material diffusivity{" "}
                  <MathBlock latex={String.raw`\alpha`} /> and inaccessible left-wall heat
                  flux <MathBlock latex={String.raw`q_w`} /> as trainable parameters during
                  backpropagation.
                </p>
              </div>
            </div>
          </div>

          {/* Governing Equations Card */}
          <div className="panel-surface flex flex-col justify-between rounded-lg p-5 lg:col-span-5">
            <div>
              <div className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[#9499A8] uppercase">
                Governing PDE & Dual Neumann BCs
              </div>
              <div className="mt-3 space-y-2.5 rounded-md border border-white/10 bg-[#050507]/80 p-3.5 text-sm">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] text-[#9499A8]">PDE</span>
                  <MathBlock
                    latex={String.raw`\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}`}
                  />
                </div>
                <div className="h-px bg-white/[0.06]" />
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] text-[#FF6B2C]">Left (x=0)</span>
                  <MathBlock
                    latex={String.raw`-k\left.\frac{\partial T}{\partial x}\right|_{x=0} = q_w`}
                  />
                </div>
                <div className="h-px bg-white/[0.06]" />
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] text-[#9499A8]">Right (x=L)</span>
                  <MathBlock
                    latex={String.raw`\left.\frac{\partial T}{\partial x}\right|_{x=L} = 0`}
                  />
                </div>
                <div className="h-px bg-white/[0.06]" />
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] text-[#9499A8]">IC (t=0)</span>
                  <MathBlock latex={String.raw`T(x, 0) = 0^\circ\text{C}`} />
                </div>
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between font-mono text-[11px] text-[#9499A8]">
              <span>Aluminum true α = 9.868e-5 m²/s</span>
              <span>q_w = 10,000 W/m²</span>
            </div>
          </div>
        </section>

        {/* 2. Visual PINN Architecture & Pipeline (Paper Fig. 2) */}
        <section className="panel-surface rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[#9499A8] uppercase">
                How the PINN Works — Architecture & Composite Loss
              </div>
              <p className="mt-0.5 text-xs text-[#9499A8]">
                Active scenario:{" "}
                <span className="font-mono text-[#F0F1F5]">
                  {bundle?.title ?? "0% Noise — Adam + L-BFGS"}
                </span>
              </p>
            </div>
            <button
              onClick={() => onSelectExperiment(activeExperimentId, true)}
              className="flex items-center gap-1.5 rounded-md bg-[#FF6B2C] px-3 py-1.5 font-mono text-[11px] font-semibold text-[#050507] transition hover:brightness-110"
            >
              Open in PINN Inspector
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* 4-Stage Pipeline Flow */}
          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-4">
            <PipelineStage
              step="01"
              title="Fourier Scaling"
              accent="#22D3EE"
              body={
                bundle?.training.normalized === false
                  ? "Raw physical inputs x ∈ [0,1], t ∈ [0,3600] (causes tanh saturation & slow convergence)."
                  : "Normalizes x/L, t/t_max ∈ [0,1] so α becomes Fourier Fo ≈ 0.355 and q̂ ≈ 1.41."
              }
            />
            <PipelineStage
              step="02"
              title="Neural Network"
              accent="#F0F1F5"
              body={`Fully-connected MLP [${
                bundle?.training.network_layers.join(" → ") ?? "2 → 20 → 20 → 20 → 20 → 1"
              }] with ${bundle?.training.activation ?? "tanh"} activations for smooth 2nd derivatives.`}
            />
            <PipelineStage
              step="03"
              title="Autodiff Residuals"
              accent="#FF6B2C"
              body="PyTorch autograd computes ∂T̂/∂t, ∂T̂/∂x, and ∂²T̂/∂x² directly through the graph to evaluate PDE & Neumann residuals."
            />
            <PipelineStage
              step="04"
              title="Adam → L-BFGS"
              accent="#34D399"
              body={`${
                bundle?.training.optimizer_schedule ?? "Adam (2000) + L-BFGS (800)"
              } jointly updates network weights θ and unknown physical parameters (α, q_w).`}
            />
          </div>

          {/* Loss Weights Bar Breakdown */}
          <div className="mt-4 grid grid-cols-1 gap-4 border-t border-white/10 pt-4 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold tracking-wider text-[#9499A8] uppercase">
                <Layers className="h-3.5 w-3.5 text-[#FF6B2C]" />
                Composite Loss Function
              </div>
              <div className="mt-2 rounded-md border border-white/10 bg-[#050507]/80 px-3.5 py-3">
                <MathBlock
                  latex={String.raw`\mathcal{L} = \lambda_{\text{Data}}\mathcal{L}_{\text{Data}} + \lambda_{\text{PDE}}\mathcal{L}_{\text{PDE}} + \lambda_{\text{LBC}}\mathcal{L}_{\text{LBC}} + \lambda_{\text{RBC}}\mathcal{L}_{\text{RBC}} + \lambda_{\text{IC}}\mathcal{L}_{\text{IC}}`}
                  className="text-xs"
                />
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-[#9499A8]">
                <Sparkles className="mr-1 inline h-3 w-3 text-[#34D399]" />
                <strong>Key speedup vs. paper:</strong> Billah et al. trained raw units for{" "}
                <span className="font-mono text-[#F0F1F5]">3,000,000 Adam steps (11.1 h)</span>.
                Fourier non-dimensionalization + L-BFGS achieves equivalent accuracy in{" "}
                <span className="font-mono text-[#34D399]">~45–65 seconds</span>.
              </p>
            </div>

            <div className="lg:col-span-7">
              <div className="font-mono text-[10px] font-semibold tracking-wider text-[#9499A8] uppercase">
                Active Loss Term Weights (λ)
              </div>
              <div className="mt-2.5 space-y-2">
                {Object.entries(weights).map(([key, val]) => {
                  const meta = WEIGHT_META[key] ?? {
                    label: key.toUpperCase(),
                    color: "#9499A8",
                    eq: key,
                  };
                  const pct = Math.max(6, (val / maxW) * 100);
                  return (
                    <div key={key} className="flex items-center gap-3">
                      <div className="w-32 font-mono text-[11px] text-[#9499A8]">
                        {meta.label}
                      </div>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/[0.06]">
                        <div
                          className="h-full rounded-full transition-all duration-200"
                          style={{ width: `${pct}%`, backgroundColor: meta.color }}
                        />
                      </div>
                      <div className="w-12 text-right font-mono text-xs font-semibold tabular-nums text-[#F0F1F5]">
                        λ = {val}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        {/* 3. Benchmark Matrix (Click to inspect any run) */}
        <ScenarioComparator
          experiments={moduleManifest.experiments}
          activeExperimentId={activeExperimentId}
          onSelect={(id) => onSelectExperiment(id, true)}
        />
      </div>
    </div>
  );
}

function PipelineStage({
  step,
  title,
  accent,
  body,
}: {
  step: string;
  title: string;
  accent: string;
  body: string;
}) {
  return (
    <div className="rounded-md border border-white/10 bg-[#050507]/70 p-3">
      <div className="flex items-center gap-2">
        <span
          className="font-mono text-[10px] font-bold"
          style={{ color: accent }}
        >
          {step}
        </span>
        <span className="text-xs font-semibold text-[#F0F1F5]">{title}</span>
      </div>
      <p className="mt-1.5 text-[11.5px] leading-relaxed text-[#9499A8]">{body}</p>
    </div>
  );
}
