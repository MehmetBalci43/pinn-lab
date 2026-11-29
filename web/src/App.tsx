import { useEffect, useState } from "react";
import { Activity, BookOpen, Flame, FlaskConical } from "lucide-react";
import { PaperOverview } from "./core/components/PaperOverview";
import { WorkbenchView } from "./core/components/WorkbenchView";
import { MODULE_REGISTRY } from "./core/registry";
import { LabManifest, LoadedExperiment } from "./core/types/experiment";
import { loadExperiment, loadLabManifest } from "./core/utils/loader";

type WorkspaceTab = "overview" | "live" | "workbench";

export function App() {
  const [manifest, setManifest] = useState<LabManifest | null>(null);
  const [manifestError, setManifestError] = useState<string | null>(null);
  const [activeModuleId, setActiveModuleId] = useState<string>("m01_heat_1d");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("overview");

  // Lifted experiment state shared across PaperOverview and PINN Inspector
  const [selectedExpId, setSelectedExpId] = useState<string>("clean_adam_lbfgs");
  const [loadedExp, setLoadedExp] = useState<LoadedExperiment | null>(null);
  const [expLoading, setExpLoading] = useState<boolean>(false);
  const [expError, setExpError] = useState<string | null>(null);

  useEffect(() => {
    loadLabManifest()
      .then((m) => {
        setManifest(m);
        const mod = m.modules.find((x) => x.module_id === activeModuleId) ?? m.modules[0];
        if (mod) {
          setActiveModuleId(mod.module_id);
          if (mod.experiments.length > 0) {
            setSelectedExpId(mod.experiments[0].experiment_id);
          }
        }
      })
      .catch((err) => setManifestError(String(err)));
  }, []);

  const reg = MODULE_REGISTRY[activeModuleId] ?? MODULE_REGISTRY["m01_heat_1d"];
  const activeManifestMod = manifest?.modules.find(
    (m) => m.module_id === activeModuleId
  );

  // Load selected experiment bundle whenever module or scenario changes
  useEffect(() => {
    if (!activeManifestMod) return;
    const entry =
      activeManifestMod.experiments.find((e) => e.experiment_id === selectedExpId) ??
      activeManifestMod.experiments[0];
    if (!entry) return;

    let cancelled = false;
    setExpLoading(true);
    setExpError(null);
    loadExperiment(entry)
      .then((exp) => {
        if (!cancelled) {
          setLoadedExp(exp);
          setExpLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setExpError(String(err));
          setExpLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeManifestMod, selectedExpId]);

  useEffect(() => {
    document.documentElement.style.setProperty("--module-accent", reg.accentColor);
  }, [reg.accentColor]);

  const LiveViewport = reg.LiveViewport;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#050507] text-[#F0F1F5]">
      {/* Minimal Obsidian Top Bar */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-white/10 bg-[#0B0C0F] px-4">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-6 w-6 items-center justify-center rounded bg-[#FF6B2C]/20 text-[#FF6B2C] ring-1 ring-[#FF6B2C]/40">
              <FlaskConical className="h-3.5 w-3.5" />
            </div>
            <span className="font-sans text-sm font-semibold tracking-tight text-[#F0F1F5]">
              PINN LAB
            </span>
          </div>

          <span className="text-white/15">/</span>

          <select
            value={activeModuleId}
            onChange={(e) => setActiveModuleId(e.target.value)}
            className="rounded border border-white/10 bg-[#111216] px-2.5 py-1 font-mono text-[11px] font-medium text-[#F0F1F5] outline-none transition hover:border-white/25"
            aria-label="Select Research Module"
          >
            {Object.values(MODULE_REGISTRY).map((m) => (
              <option key={m.moduleId} value={m.moduleId}>
                {m.code} — {m.shortTitle}
              </option>
            ))}
          </select>
        </div>

        {/* Clean 3-Tab Mode Switcher */}
        <nav className="flex items-center gap-1 rounded-lg border border-white/10 bg-[#050507] p-0.5 font-mono text-[11px]">
          <button
            onClick={() => setActiveTab("overview")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 transition ${
              activeTab === "overview"
                ? "bg-[#FF6B2C] font-semibold text-[#050507]"
                : "text-[#9499A8] hover:text-[#F0F1F5]"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" />
            Paper & Pipeline
          </button>
          <button
            onClick={() => setActiveTab("live")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 transition ${
              activeTab === "live"
                ? "bg-[#FF6B2C] font-semibold text-[#050507]"
                : "text-[#9499A8] hover:text-[#F0F1F5]"
            }`}
          >
            <Flame className="h-3.5 w-3.5" />
            Live Physics
          </button>
          <button
            onClick={() => setActiveTab("workbench")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 transition ${
              activeTab === "workbench"
                ? "bg-[#FF6B2C] font-semibold text-[#050507]"
                : "text-[#9499A8] hover:text-[#F0F1F5]"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            PINN Inspector
          </button>
        </nav>

        <div className="hidden items-center gap-2 font-mono text-[10px] text-[#9499A8] md:flex">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-[#34D399]" />
          <span>
            {manifest
              ? `${manifest.modules.reduce((acc, m) => acc + m.experiments.length, 0)} runs`
              : "loading..."}
          </span>
        </div>
      </header>

      {/* Persistent Mounted Views (CSS hidden preserves 100% of simulation & scrubber state!) */}
      <main className="relative flex-1 overflow-hidden">
        {/* Tab 1: Paper & Pipeline Overview */}
        <div className={activeTab === "overview" ? "h-full w-full" : "hidden"}>
          {manifestError ? (
            <div className="flex h-full items-center justify-center p-6 font-mono text-xs text-[#FB7185]">
              Failed to load manifest: {manifestError}
            </div>
          ) : activeManifestMod ? (
            <PaperOverview
              moduleManifest={activeManifestMod}
              activeExperimentId={selectedExpId}
              activeExperiment={loadedExp}
              onSelectExperiment={(id, openInspector) => {
                setSelectedExpId(id);
                if (openInspector) setActiveTab("workbench");
              }}
            />
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-xs text-[#9499A8]">
              Loading module...
            </div>
          )}
        </div>

        {/* Tab 2: Live Physics (stays mounted — never resets t, u[], or pause state!) */}
        <div className={activeTab === "live" ? "h-full w-full" : "hidden"}>
          <LiveViewport isActive={activeTab === "live"} />
        </div>

        {/* Tab 3: PINN Inspector (stays mounted — preserves epoch scrubber & crosshairs!) */}
        <div className={activeTab === "workbench" ? "h-full w-full" : "hidden"}>
          {activeManifestMod ? (
            <WorkbenchView
              moduleManifest={activeManifestMod}
              selectedExpId={selectedExpId}
              onSelectExperiment={setSelectedExpId}
              loaded={loadedExp}
              loading={expLoading}
              error={expError}
              isActive={activeTab === "workbench"}
            />
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-xs text-[#9499A8]">
              Loading module...
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
