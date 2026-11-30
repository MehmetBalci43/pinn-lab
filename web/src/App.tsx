import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Loader2 } from "lucide-react";
import { useLang } from "./core/i18n";
import { LoadedExperiment, readFieldSlice } from "./core/types/experiment";
import { LiveMLPBundle } from "./core/utils/liveMLP";
import { loadExperiment, loadLabManifest } from "./core/utils/loader";
import { Chapter1HeatLaw } from "./essay/Chapter1HeatLaw";
import { Chapter2NoisyProblem } from "./essay/Chapter2NoisyProblem";
import { Chapter3PhysicsPolice } from "./essay/Chapter3PhysicsPolice";
import { Chapter4InverseDiscovery } from "./essay/Chapter4InverseDiscovery";
import { Chapter5Benchmark } from "./essay/Chapter5Benchmark";
import { ChapterAutodiffLoss } from "./essay/ChapterAutodiffLoss";
import { ChapterDualNetFlux, DualNetBundle } from "./essay/ChapterDualNetFlux";
import { ChapterErrorAndLoss } from "./essay/ChapterErrorAndLoss";
import { ChapterMLP } from "./essay/ChapterMLP";
import { ChapterPinnLoop } from "./essay/ChapterPinnLoop";
import {
  LoadedModule02,
  M02Chapter1LivePlate,
  M02Chapter2Reconstruct,
  M02Chapter3Discovery,
  Module02Bundle,
} from "./modules/m02-heat-2d/Module02Essay";

type ModuleKey = "m01" | "m02";

const CHAPTER_COUNTS: Record<ModuleKey, number> = {
  m01: 10,
  m02: 3,
};

const NEEDED_EXPERIMENTS = [
  "clean_adam_lbfgs",
  "noisy10_adam_lbfgs",
  "pure_nn_no_physics",
  "unnormalized_adam",
  "sensor_stress_right_half",
];

export function App() {
  const { lang, setLang, t } = useLang();
  const [activeModule, setActiveModule] = useState<ModuleKey>("m01");
  const [stepByModule, setStepByModule] = useState<Record<ModuleKey, number>>({
    m01: 1,
    m02: 1,
  });

  const [experiments, setExperiments] = useState<Record<string, LoadedExperiment>>({});
  const [liveMLP, setLiveMLP] = useState<LiveMLPBundle | null>(null);
  const [dualNet, setDualNet] = useState<DualNetBundle | null>(null);
  const [mod02, setMod02] = useState<LoadedModule02 | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const step = stepByModule[activeModule];
  const totalChapters = CHAPTER_COUNTS[activeModule];

  const setStep = (updater: number | ((prev: number) => number)) => {
    setStepByModule((prev) => {
      const cur = prev[activeModule];
      const next = typeof updater === "function" ? updater(cur) : updater;
      return {
        ...prev,
        [activeModule]: Math.min(CHAPTER_COUNTS[activeModule], Math.max(1, next)),
      };
    });
  };

  useEffect(() => {
    let cancelled = false;

    const loadAll = async () => {
      const manifest = await loadLabManifest();
      const mod = manifest.modules.find((m) => m.module_id === "m01_heat_1d");
      if (!mod) throw new Error("Module m01_heat_1d not found in manifest.json");

      const targets = mod.experiments.filter((e) =>
        NEEDED_EXPERIMENTS.includes(e.experiment_id)
      );

      const [expPairs, liveJson, dualJson, m02Json, m02Bin] = await Promise.all([
        Promise.all(
          targets.map(async (entry) => [entry.experiment_id, await loadExperiment(entry)] as const)
        ),
        fetch("/experiments/m01_heat_1d/live_mlp_weights.json").then((r) =>
          r.ok ? (r.json() as Promise<LiveMLPBundle>) : null
        ),
        fetch("/experiments/m01_heat_1d/dual_net_sinusoidal.json?v=2").then((r) =>
          r.ok ? (r.json() as Promise<DualNetBundle>) : null
        ),
        fetch("/experiments/m02_heat_2d/inverse_2d.json").then((r) =>
          r.ok ? (r.json() as Promise<Module02Bundle>) : null
        ),
        fetch("/experiments/m02_heat_2d/fields_2d.bin").then((r) =>
          r.ok ? r.arrayBuffer() : null
        ),
      ]);

      if (cancelled) return;
      const map: Record<string, LoadedExperiment> = {};
      expPairs.forEach(([id, data]) => {
        map[id] = data;
      });
      setExperiments(map);
      setLiveMLP(liveJson);
      setDualNet(dualJson);
      if (m02Json && m02Bin) {
        setMod02({
          bundle: m02Json,
          exact3D: readFieldSlice(m02Bin, m02Json.binary.exact_slice),
          pred3D: readFieldSlice(m02Bin, m02Json.binary.pred_slice),
        });
      }
      setLoading(false);
    };

    loadAll().catch((err) => {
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
        setStep((s) => s + 1);
      } else if (e.key === "ArrowLeft") {
        setStep((s) => s - 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeModule]);

  const progressPct = (step / totalChapters) * 100;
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

      {/* Minimal Header: Module Switcher + EN/TR Toggle + Step Dots */}
      <header className="mx-auto flex w-full max-w-4xl flex-wrap items-center justify-between gap-3 px-6 pt-6 pb-2">
        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.02] p-0.5 font-mono text-[11px]">
          <button
            onClick={() => setActiveModule("m01")}
            className={`rounded-full px-3 py-1 transition ${
              activeModule === "m01"
                ? "bg-white/10 font-semibold text-zinc-100"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            01 // 1D Heat Inverse
          </button>
          <button
            onClick={() => setActiveModule("m02")}
            className={`rounded-full px-3 py-1 transition ${
              activeModule === "m02"
                ? "bg-white/10 font-semibold text-zinc-100"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            02 // 2D Heat Diffusion
          </button>
        </div>

        <div className="flex items-center gap-4">
          {/* Minimal EN | TR Toggle */}
          <div className="flex items-center rounded-full border border-white/10 bg-white/[0.02] p-0.5 font-mono text-[10.5px]">
            <button
              onClick={() => setLang("en")}
              className={`rounded-full px-2 py-0.5 transition ${
                lang === "en"
                  ? "bg-[#FF6B2C] font-semibold text-[#09090b]"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              EN
            </button>
            <button
              onClick={() => setLang("tr")}
              className={`rounded-full px-2 py-0.5 transition ${
                lang === "tr"
                  ? "bg-[#FF6B2C] font-semibold text-[#09090b]"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              TR
            </button>
          </div>

          {/* Minimal Step Dots */}
          <div className="flex items-center gap-1.5">
            {Array.from({ length: totalChapters }, (_, i) => i + 1).map((n) => (
              <button
                key={n}
                onClick={() => setStep(n)}
                aria-label={`${t("Chapter", "Bölüm")} ${n}`}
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
              {step} / {totalChapters}
            </span>
          </div>
        </div>
      </header>

      {/* Main Centered Visual Essay Stage */}
      <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col justify-center px-6 py-8">
        {error ? (
          <div className="font-mono text-xs text-rose-400">
            {t("Failed to load data:", "Veri yüklenemedi:")} {error}
          </div>
        ) : loading ? (
          <div className="flex items-center justify-center gap-2 font-mono text-xs text-zinc-500">
            <Loader2 className="h-4 w-4 animate-spin text-[#FF6B2C]" />
            {t("Loading experiment bundles...", "Deney verileri hazırlanıyor...")}
          </div>
        ) : (
          <>
            {/* === MODULE 01 (10 Chapters) === */}
            <div className={activeModule === "m01" ? "block" : "hidden"}>
              <div className={step === 1 ? "block" : "hidden"}>
                <Chapter1HeatLaw isActive={activeModule === "m01" && step === 1} />
              </div>

              {noisyExp && (
                <div className={step === 2 ? "block" : "hidden"}>
                  <Chapter2NoisyProblem noisyExperiment={noisyExp} />
                </div>
              )}

              <div className={step === 3 ? "block" : "hidden"}>
                <ChapterMLP isActive={activeModule === "m01" && step === 3} />
              </div>

              {/* 04: Animated Complete PINN Training Loop (Billah et al. Fig. 2) */}
              <div className={step === 4 ? "block" : "hidden"}>
                <ChapterPinnLoop />
              </div>

              {/* 05: Live In-Browser PyTorch MLP & Analytical Residual Probe */}
              {liveMLP && (
                <div className={step === 5 ? "block" : "hidden"}>
                  <ChapterAutodiffLoss liveMLP={liveMLP} />
                </div>
              )}

              {/* 06: Physics Policing (PINN vs Pure NN) */}
              {noisyExp && (
                <div className={step === 6 ? "block" : "hidden"}>
                  <Chapter3PhysicsPolice
                    noisyExperiment={noisyExp}
                    noPhysicsExperiment={noPhysicsExp}
                    isActive={activeModule === "m01" && step === 6}
                  />
                </div>
              )}

              {/* 07: Inverse Discovery (α & q_w + L-BFGS) */}
              {noisyExp && (
                <div className={step === 7 ? "block" : "hidden"}>
                  <Chapter4InverseDiscovery
                    experiment={noisyExp}
                    isActive={activeModule === "m01" && step === 7}
                  />
                </div>
              )}

              {/* 08: 2D Error Contour & Log10 Loss Curve */}
              {(cleanExp ?? noisyExp) && (
                <div className={step === 8 ? "block" : "hidden"}>
                  <ChapterErrorAndLoss
                    experiment={cleanExp ?? noisyExp}
                    isActive={activeModule === "m01" && step === 8}
                  />
                </div>
              )}

              {/* 09: 625× Speedup Benchmark */}
              <div className={step === 9 ? "block" : "hidden"}>
                <Chapter5Benchmark experiments={experiments} />
              </div>

              {/* 10: Time-Varying Boundary Flux q_w(t) */}
              {dualNet && (
                <div className={step === 10 ? "block" : "hidden"}>
                  <ChapterDualNetFlux
                    data={dualNet}
                    isActive={activeModule === "m01" && step === 10}
                  />
                </div>
              )}
            </div>

            {/* === MODULE 02 (3 Chapters) === */}
            <div className={activeModule === "m02" ? "block" : "hidden"}>
              <div className={step === 1 ? "block" : "hidden"}>
                <M02Chapter1LivePlate isActive={activeModule === "m02" && step === 1} />
              </div>

              {mod02 && (
                <div className={step === 2 ? "block" : "hidden"}>
                  <M02Chapter2Reconstruct
                    data={mod02}
                    isActive={activeModule === "m02" && step === 2}
                  />
                </div>
              )}

              {mod02 && (
                <div className={step === 3 ? "block" : "hidden"}>
                  <M02Chapter3Discovery data={mod02} />
                </div>
              )}
            </div>
          </>
        )}
      </main>

      {/* Minimal Bottom Prev / Next Navigation */}
      <footer className="mx-auto flex w-full max-w-4xl items-center justify-between px-6 pt-2 pb-7">
        <button
          onClick={() => setStep((s) => s - 1)}
          disabled={step === 1}
          className="flex items-center gap-2 rounded-full px-3.5 py-2 font-mono text-xs text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-25"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          {t("Previous", "Önceki")}
        </button>

        <span className="hidden font-mono text-[10.5px] text-zinc-600 sm:inline">
          {t("← / → to navigate · Space to play", "← / → tuşlarıyla gez · Space ile oynat")}
        </span>

        <button
          onClick={() => setStep((s) => s + 1)}
          disabled={step === totalChapters}
          className="flex items-center gap-2 rounded-full bg-white/[0.07] px-4 py-2 font-mono text-xs text-zinc-100 transition hover:bg-[#FF6B2C] hover:text-[#09090b] disabled:pointer-events-none disabled:opacity-25"
        >
          {t("Next", "Sonraki")}
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </footer>
    </div>
  );
}
