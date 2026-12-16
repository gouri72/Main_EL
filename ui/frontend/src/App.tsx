import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OverviewView } from './components/OverviewView';
import { LiveSimView } from './components/LiveSimView';
import { BenchmarksView } from './components/BenchmarksView';
import { AppConfig, BenchmarksResponse, DomainFilter, TabId } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [benchLoading, setBenchLoading] = useState(true);

  const [family, setFamily] = useState<'A' | 'B' | 'C'>('A');
  const [profile, setProfile] = useState<string>('novice');
  const [policy, setPolicy] = useState<string>('linear_q');
  const [domain, setDomain] = useState<DomainFilter>('coding');

  useEffect(() => {
    fetch('/api/config')
      .then((r) => r.json())
      .then((d: AppConfig) => setConfig(d))
      .catch(() => {});

    fetch('/api/benchmarks')
      .then((r) => r.json())
      .then((d: BenchmarksResponse) => setBenchmarks(d))
      .catch(() => {})
      .finally(() => setBenchLoading(false));
  }, []);

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-100 relative overflow-x-hidden">
      {/* Subtle Dashed-Grid Overlay */}
      <div className="fixed inset-0 bg-dashed-grid pointer-events-none" />

      <div className="relative z-10">
        <Navbar
          activeTab={activeTab}
          onTabChange={setActiveTab}
          family={family}
          profile={profile}
          policy={policy}
        />

        <main>
          {activeTab === 'overview' && <OverviewView onNavigate={setActiveTab} />}
          {activeTab === 'sim' && (
            <LiveSimView
              config={config}
              family={family}
              profile={profile}
              policy={policy}
              domain={domain}
              onFamilyChange={setFamily}
              onProfileChange={setProfile}
              onPolicyChange={setPolicy}
              onDomainChange={setDomain}
            />
          )}
          {activeTab === 'benchmarks' && (
            <BenchmarksView data={benchmarks} loading={benchLoading} />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
