import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Loader2 } from "lucide-react";
import { LoadedExperiment } from "./core/types/experiment";
import { loadExperiment, loadLabManifest } from "./core/utils/loader";
import { Chapter1HeatLaw } from "./essay/Chapter1HeatLaw";
import { Chapter2NoisyProblem } from "./essay/Chapter2NoisyProblem";
import { Chapter3PhysicsPolice } from "./essay/Chapter3PhysicsPolice";
import { Chapter4InverseDiscovery } from "./essay/Chapter4InverseDiscovery";
import { Chapter5Benchmark } from "./essay/Chapter5Benchmark";
import { ChapterAutodiffLoss } from "./essay/ChapterAutodiffLoss";
import { ChapterErrorAndLoss } from "./essay/ChapterErrorAndLoss";
import { ChapterMLP } from "./essay/ChapterMLP";

const TOTAL_CHAPTERS = 8;

const NEEDED_EXPERIMENTS = [
  "clean_adam_lbfgs",
  "noisy10_adam_lbfgs",
  "pure_nn_no_physics",
  "unnormalized_adam",
  "sensor_stress_right_half",
];

export function App() {
  const [step, setStep] = useState<number>(1);
  const [experiments, setExperiments] = useState<Record<string, LoadedExperiment>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadLabManifest()
      .then((manifest) => {
        const mod = manifest.modules.find((m) => m.module_id === "m01_heat_1d");
        if (!mod) throw new Error("Module m01_heat_1d not found in manifest.json");
        const targets = mod.experiments.filter((e) =>
          NEEDED_EXPERIMENTS.includes(e.experiment_id)
        );
        return Promise.all(
          targets.map(async (entry) => [entry.experiment_id, await loadExperiment(entry)] as const)
        );
      })
      .then((pairs) => {
        if (cancelled) return;
        const map: Record<string, LoadedExperiment> = {};
        pairs.forEach(([id, data]) => {
          map[id] = data;
        });
        setExperiments(map);
        setLoading(false);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(String(err));
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Keyboard navigation (← / →)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }
      if (e.key === "ArrowRight") {
        setStep((s) => Math.min(TOTAL_CHAPTERS, s + 1));
      } else if (e.key === "ArrowLeft") {
        setStep((s) => Math.max(1, s - 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const progressPct = (step / TOTAL_CHAPTERS) * 100;
  const noisyExp = experiments["noisy10_adam_lbfgs"];
  const noPhysicsExp = experiments["pure_nn_no_physics"];
  const cleanExp = experiments["clean_adam_lbfgs"];

  return (
    <div className="flex min-h-screen w-full flex-col bg-[#09090b] text-zinc-100">
      {/* Ultra-thin Top Progress Bar */}
      <div className="fixed top-0 right-0 left-0 z-30 h-[2px] bg-white/[0.06]">
        <div
          className="h-full bg-[#FF6B2C] transition-all duration-300 ease-out"
          style={{ width: `${progressPct}%` }}
        />
      </div>

      {/* Minimal Header */}
      <header className="mx-auto flex w-full max-w-4xl items-center justify-between px-6 pt-6 pb-2">
        <div className="font-mono text-[11px] tracking-[0.14em] text-zinc-500 uppercase">
          01 // 1D Heat Inverse
        </div>

        {/* Minimal Step Dots */}
        <div className="flex items-center gap-1.5">
          {Array.from({ length: TOTAL_CHAPTERS }, (_, i) => i + 1).map((n) => (
            <button
              key={n}
              onClick={() => setStep(n)}
              aria-label={`Bölüm ${n}`}
              className={`h-1.5 rounded-full transition-all duration-200 ${
                step === n
                  ? "w-6 bg-[#FF6B2C]"
                  : n < step
                    ? "w-1.5 bg-zinc-500 hover:bg-zinc-300"
                    : "w-1.5 bg-zinc-800 hover:bg-zinc-600"
              }`}
            />
          ))}
          <span className="ml-2 font-mono text-[11px] tabular-nums text-zinc-500">
            {step} / {TOTAL_CHAPTERS}
          </span>
        </div>
      </header>

      {/* Main Centered Visual Essay Stage */}
      <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col justify-center px-6 py-8">
        {error ? (
          <div className="font-mono text-xs text-rose-400">
            Veri yüklenemedi: {error}
          </div>
        ) : loading ? (
          <div className="flex items-center justify-center gap-2 font-mono text-xs text-zinc-500">
            <Loader2 className="h-4 w-4 animate-spin text-[#FF6B2C]" />
            Deney verileri hazırlanıyor...
          </div>
        ) : (
          <>
            {/* 01: Live Heat Law */}
            <div className={step === 1 ? "block" : "hidden"}>
              <Chapter1HeatLaw isActive={step === 1} />
            </div>

            {/* 02: Noisy Real-World Problem */}
            {noisyExp && (
              <div className={step === 2 ? "block" : "hidden"}>
                <Chapter2NoisyProblem noisyExperiment={noisyExp} />
              </div>
            )}

            {/* 03: Animated Neural Network & Forward Pass */}
            <div className={step === 3 ? "block" : "hidden"}>
              <ChapterMLP isActive={step === 3} />
            </div>

            {/* 04: Live Physics Residual Probe (AutoDiff -> Penalty -> Backprop) */}
            {noisyExp && (
              <div className={step === 4 ? "block" : "hidden"}>
                <ChapterAutodiffLoss experiment={noisyExp} />
              </div>
            )}

            {/* 05: Physics Policing Animation (PINN vs Pure NN) */}
            {noisyExp && (
              <div className={step === 5 ? "block" : "hidden"}>
                <Chapter3PhysicsPolice
                  noisyExperiment={noisyExp}
                  noPhysicsExperiment={noPhysicsExp}
                  isActive={step === 5}
                />
              </div>
            )}

            {/* 06: Inverse Discovery (α & q_w + L-BFGS) */}
            {noisyExp && (
              <div className={step === 6 ? "block" : "hidden"}>
                <Chapter4InverseDiscovery experiment={noisyExp} isActive={step === 6} />
              </div>
            )}

            {/* 07: 2D Error Contour & Log10 Loss Curve */}
            {(cleanExp ?? noisyExp) && (
              <div className={step === 7 ? "block" : "hidden"}>
                <ChapterErrorAndLoss
                  experiment={cleanExp ?? noisyExp}
                  isActive={step === 7}
                />
              </div>
            )}

            {/* 08: Benchmark Comparison & PyTorch L-BFGS Code */}
            <div className={step === 8 ? "block" : "hidden"}>
              <Chapter5Benchmark experiments={experiments} />
            </div>
          </>
        )}
      </main>

      {/* Minimal Bottom Prev / Next Navigation */}
      <footer className="mx-auto flex w-full max-w-4xl items-center justify-between px-6 pt-2 pb-7">
        <button
          onClick={() => setStep((s) => Math.max(1, s - 1))}
          disabled={step === 1}
          className="flex items-center gap-2 rounded-full px-3.5 py-2 font-mono text-xs text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-25"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Önceki
        </button>

        <span className="hidden font-mono text-[10.5px] text-zinc-600 sm:inline">
          ← / → tuşlarıyla gez · Space ile oynat
        </span>

        <button
          onClick={() => setStep((s) => Math.min(TOTAL_CHAPTERS, s + 1))}
          disabled={step === TOTAL_CHAPTERS}
          className="flex items-center gap-2 rounded-full bg-white/[0.07] px-4 py-2 font-mono text-xs text-zinc-100 transition hover:bg-[#FF6B2C] hover:text-[#09090b] disabled:pointer-events-none disabled:opacity-25"
        >
          Sonraki
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </footer>
    </div>
  );
}
