import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OverviewView } from './components/OverviewView';
import { InteractiveTutorView } from './components/InteractiveTutorView';
import { HintLoraLabView } from './components/HintLoraLabView';
import { BenchmarksView } from './components/BenchmarksView';
import { AppConfig, BenchmarksResponse, ColabReplayBundle, TabId } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [replay, setReplay] = useState<ColabReplayBundle | null>(null);
  const [benchLoading, setBenchLoading] = useState(true);

  const loadBenchmarks = (refresh = false) => {
    setBenchLoading(true);
    fetch(`/api/benchmarks${refresh ? '?refresh=true' : ''}`)
      .then((r) => r.json())
      .then((d: BenchmarksResponse) => setBenchmarks(d))
      .catch(() => {})
      .finally(() => setBenchLoading(false));
  };

  useEffect(() => {
    fetch('/api/config')
      .then((r) => r.json())
      .then((d: AppConfig) => setConfig(d))
      .catch(() => {});

    loadBenchmarks(false);

    fetch('/api/research/colab-replay')
      .then((r) => r.json())
      .then((d: ColabReplayBundle) => setReplay(d))
      .catch(() => {});
  }, []);

  return (
    <div
      className={`min-h-screen text-[#0F172A] relative overflow-x-hidden ${
        activeTab === 'benchmarks' ? 'bg-[#F8FAFC]' : 'bg-white'
      }`}
    >
      <div className="fixed inset-0 bg-dashed-grid pointer-events-none" />

      <div className="relative z-10">
        <Navbar
          activeTab={activeTab}
          onTabChange={setActiveTab}
          liveLlmAvailable={config?.execution_modes?.live_llm_available ?? false}
        />

        <main>
          {activeTab === 'overview' && <OverviewView onNavigate={setActiveTab} />}
          {activeTab === 'studio' && <InteractiveTutorView config={config} />}
          {activeTab === 'llm' && <HintLoraLabView replay={replay} />}
          {activeTab === 'benchmarks' && (
            <BenchmarksView data={benchmarks} loading={benchLoading} onRefresh={() => loadBenchmarks(true)} />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
