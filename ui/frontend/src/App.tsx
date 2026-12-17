import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OverviewView } from './components/OverviewView';
import { InteractiveTutorView } from './components/InteractiveTutorView';
import { BenchmarksView } from './components/BenchmarksView';
import { AppConfig, BenchmarksResponse, ModelBackendStatus, TabId } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelBackendStatus | undefined>();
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
      .then((d: AppConfig) => { setConfig(d); setModelStatus(d.model_status); })
      .catch(() => {});

    loadBenchmarks(false);
    const refreshModel = () => fetch('/api/health')
      .then((r) => r.ok ? r.json() : Promise.reject())
      .then((d) => setModelStatus(d.model_status))
      .catch(() => {});
    const timer = window.setInterval(refreshModel, 2500);
    return () => window.clearInterval(timer);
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
          modelStatus={modelStatus ?? config?.model_status}
        />

        <main>
          {activeTab === 'overview' && <OverviewView onNavigate={setActiveTab} />}
          {activeTab === 'tutor' && <InteractiveTutorView config={config ? { ...config, model_status: modelStatus ?? config.model_status } : null} />}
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
