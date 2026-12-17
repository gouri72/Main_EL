import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OverviewView } from './components/OverviewView';
import { InteractiveTutorView } from './components/InteractiveTutorView';
import { BenchmarksView } from './components/BenchmarksView';
import { AppConfig, BenchmarksResponse, TabId } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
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
          modelStatus={config?.model_status}
        />

        <main>
          {activeTab === 'overview' && <OverviewView onNavigate={setActiveTab} />}
          {activeTab === 'tutor' && <InteractiveTutorView config={config} />}
          {activeTab === 'benchmarks' && (
            <BenchmarksView
              data={benchmarks}
              loading={benchLoading}
              onRefresh={() => loadBenchmarks(true)}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
