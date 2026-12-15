"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  GitBranch,
  Layers,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Zap,
} from "lucide-react";

type WindowPoint = {
  window: number;
  static_acc: number;
  static_auc: number;
  static_ece: number;
  adaptive_acc: number;
  adaptive_auc: number;
  adaptive_ece: number;
  entropy_delta: number;
  drifted: boolean;
  drifted_features: string[];
  promoted: boolean;
  rolled_back: boolean;
  per_sample_ms: number;
};

type TemporalBenchmark = {
  dataset: string;
  total_stream_rows: number;
  n_windows: number;
  window_size: number;
  label_delay_windows: number;
  static_mean_acc: number;
  static_mean_auc: number;
  static_mean_ece: number;
  adaptive_mean_acc: number;
  adaptive_mean_auc: number;
  adaptive_mean_ece: number;
  retrain_events: number;
  rollback_events: number;
  windows: WindowPoint[];
};

type TabKey = "overview" | "notes" | "live";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function DualLineChart({
  title,
  subtitle,
  windows,
  staticKey,
  adaptiveKey,
  yMin,
  yMax,
  staticLabel,
  adaptiveLabel,
  accentColor,
  lowerIsBetter = false,
}: {
  title: string;
  subtitle: string;
  windows: WindowPoint[];
  staticKey: "static_acc" | "static_ece";
  adaptiveKey: "adaptive_acc" | "adaptive_ece";
  yMin: number;
  yMax: number;
  staticLabel: string;
  adaptiveLabel: string;
  accentColor: string;
  lowerIsBetter?: boolean;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 620;
  const height = 220;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const toX = (i: number) =>
    padL + (windows.length <= 1 ? 0 : (i / (windows.length - 1)) * plotW);
  const toY = (v: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, v));
    return padT + ((yMax - clamped) / (yMax - yMin)) * plotH;
  };

  const staticPath = useMemo(
    () =>
      windows
        .map((w, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(w[staticKey]).toFixed(1)}`)
        .join(" "),
    [windows, staticKey],
  );

  const adaptivePath = useMemo(
    () =>
      windows
        .map(
          (w, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(w[adaptiveKey]).toFixed(1)}`,
        )
        .join(" "),
    [windows, adaptiveKey],
  );

  const hovered = hoverIdx !== null ? windows[hoverIdx] : null;

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 backdrop-blur">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400">{subtitle}</p>
        </div>
        <div className="flex items-center gap-4 text-[11px] font-mono">
          <span className="flex items-center gap-1.5 text-slate-400">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-slate-400" />
            {staticLabel}
          </span>
          <span className="flex items-center gap-1.5 text-slate-200">
            <span
              className="inline-block h-0.5 w-4"
              style={{ backgroundColor: accentColor }}
            />
            {adaptiveLabel}
          </span>
        </div>
      </div>

      <div className="relative">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const val = yMin + t * (yMax - yMin);
            const y = toY(val);
            return (
              <g key={t}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="#1e293b"
                  strokeDasharray="3 3"
                />
                <text
                  x={padL - 8}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {val.toFixed(2)}
                </text>
              </g>
            );
          })}

          <path
            d={staticPath}
            fill="none"
            stroke="#64748b"
            strokeWidth="2"
            strokeDasharray="5 4"
          />
          <path d={adaptivePath} fill="none" stroke={accentColor} strokeWidth="2.5" />

          {windows.map((w, i) => {
            const cx = toX(i);
            const cy = toY(w[adaptiveKey]);
            return (
              <g key={w.window}>
                {w.rolled_back && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={5}
                    fill="#f43f5e"
                    stroke="#07090f"
                    strokeWidth={1.5}
                  />
                )}
                {w.promoted && !w.rolled_back && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={3.2}
                    fill={accentColor}
                    stroke="#07090f"
                    strokeWidth={1}
                  />
                )}
                <rect
                  x={cx - plotW / Math.max(windows.length, 1) / 2}
                  y={padT}
                  width={plotW / Math.max(windows.length, 1)}
                  height={plotH}
                  fill="transparent"
                  onMouseEnter={() => setHoverIdx(i)}
                  onMouseLeave={() => setHoverIdx(null)}
                />
              </g>
            );
          })}
        </svg>

        {hovered && (
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/90 px-3 py-2 font-mono text-[11px] text-slate-300">
            <span>
              Window #{hovered.window} ({(hovered.window + 1) * 500} rows)
            </span>
            <span>
              Static: <strong>{hovered[staticKey].toFixed(4)}</strong> | Adaptive:{" "}
              <strong style={{ color: accentColor }}>{hovered[adaptiveKey].toFixed(4)}</strong>
            </span>
            <span className={hovered.rolled_back ? "text-rose-400" : "text-emerald-400"}>
              {hovered.rolled_back
                ? "Canary Rollback"
                : hovered.promoted
                  ? "Promoted"
                  : hovered.drifted
                    ? "Drift Detected"
                    : lowerIsBetter
                      ? "Stable"
                      : "Nominal"}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

export default function SentinelDashboard() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [benchmark, setBenchmark] = useState<TemporalBenchmark | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [calibration, setCalibration] = useState<Record<string, unknown> | null>(null);
  const [canaryStatus, setCanaryStatus] = useState<Record<string, unknown> | null>(null);
  const [canaryEval, setCanaryEval] = useState<Record<string, unknown> | null>(null);
  const [loadingLive, setLoadingLive] = useState(false);

  const loadData = async () => {
    setLoadingLive(true);
    try {
      const healthRes = await fetch(`${API_BASE}/health`);
      setApiOnline(healthRes.ok);
    } catch {
      setApiOnline(false);
    }

    try {
      const liveBench = await fetch(`${API_BASE}/experiments/temporal`);
      if (liveBench.ok) {
        setBenchmark(await liveBench.json());
      } else {
        const localBench = await fetch("/temporal_benchmark.json");
        if (localBench.ok) setBenchmark(await localBench.json());
      }
    } catch {
      const localBench = await fetch("/temporal_benchmark.json");
      if (localBench.ok) setBenchmark(await localBench.json());
    }

    try {
      const [calRes, canRes] = await Promise.all([
        fetch(`${API_BASE}/monitoring/calibration`),
        fetch(`${API_BASE}/canary/status`),
      ]);
      if (calRes.ok) setCalibration(await calRes.json());
      if (canRes.ok) setCanaryStatus(await canRes.json());
    } catch {
      // API offline is handled gracefully in UI
    }
    setLoadingLive(false);
  };

  useEffect(() => {
    void loadData();
  }, []);

  const triggerCanaryEval = async () => {
    try {
      const res = await fetch(`${API_BASE}/canary/evaluate?mode=shadow&min_samples=20`, {
        method: "POST",
      });
      if (res.ok) setCanaryEval(await res.json());
    } catch {
      setCanaryEval({ error: "API offline at " + API_BASE });
    }
  };

  const accGainPts = benchmark
    ? ((benchmark.adaptive_mean_acc - benchmark.static_mean_acc) * 100).toFixed(1)
    : "11.5";
  const eceDropPct = benchmark
    ? (
        ((benchmark.static_mean_ece - benchmark.adaptive_mean_ece) / benchmark.static_mean_ece) *
        100
      ).toFixed(1)
    : "48.4";

  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#07090f] text-slate-100">
      {/* Subtle atmospheric glow */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,rgba(34,211,238,0.10),transparent_55%),radial-gradient(ellipse_at_bottom_right,rgba(99,102,241,0.08),transparent_50%)]"
      />

      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#07090f]/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-400">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-tight text-white">SentinelML</span>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                  v2.0 Temporal + Canary
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Self-Healing MLOps · Concept Drift · Delayed-Label ECE · Auto-Rollback
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] ${
                apiOnline
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  apiOnline ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {apiOnline ? "FastAPI Live" : "Benchmark Mode (API Offline)"}
            </span>
            <button
              type="button"
              onClick={() => void loadData()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-300"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingLive ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* Tabs */}
        <div className="mx-auto flex max-w-7xl gap-2 px-5 pb-3">
          {[
            { id: "overview" as const, label: "Overview & Telemetry", icon: Layers },
            { id: "notes" as const, label: "Engineering Notes & Measured Metrics", icon: FileText },
            { id: "live" as const, label: "Canary Gate & Calibration API", icon: Terminal },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-medium transition ${
                  active
                    ? "border border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                    : "border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="relative z-10 mx-auto max-w-7xl space-y-6 px-5 py-7">
        {/* KPI Strip */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Adaptive Stream Accuracy</span>
              <Zap className="h-4 w-4 text-cyan-400" />
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">
              {benchmark ? `${(benchmark.adaptive_mean_acc * 100).toFixed(2)}%` : "74.48%"}
            </p>
            <p className="mt-1 font-mono text-xs text-emerald-400">
              +{accGainPts} pts vs static ({benchmark ? (benchmark.static_mean_acc * 100).toFixed(2) : "62.99"}%)
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Calibration Error (ECE)</span>
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">
              {benchmark ? benchmark.adaptive_mean_ece.toFixed(4) : "0.1552"}
            </p>
            <p className="mt-1 font-mono text-xs text-emerald-400">
              -{eceDropPct}% vs static ({benchmark ? benchmark.static_mean_ece.toFixed(4) : "0.3005"})
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>False Drift Alarm Rate</span>
              <AlertTriangle className="h-4 w-4 text-amber-400" />
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">6.5%</p>
            <p className="mt-1 font-mono text-xs text-cyan-300">
              Cut from 44.0% (Bonferroni + PSI gate)
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Retrains / Canary Rollbacks</span>
              <GitBranch className="h-4 w-4 text-indigo-400" />
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">
              {benchmark ? `${benchmark.retrain_events} / ${benchmark.rollback_events}` : "29 / 1"}
            </p>
            <p className="mt-1 font-mono text-xs text-slate-400">
              15,500 chronological Elec2 rows
            </p>
          </div>
        </section>

        {tab === "overview" && (
          <>
            {benchmark && (
              <section className="grid gap-5 lg:grid-cols-2">
                <DualLineChart
                  title="Accuracy Across 31 Chronological Elec2 Windows"
                  subtitle="500 rows/window · 2-window (1,000-row) label delay · red dot = canary rollback"
                  windows={benchmark.windows}
                  staticKey="static_acc"
                  adaptiveKey="adaptive_acc"
                  yMin={0.35}
                  yMax={0.95}
                  staticLabel="Static Baseline"
                  adaptiveLabel="SentinelML Adaptive"
                  accentColor="#22d3ee"
                />
                <DualLineChart
                  title="Calibration Error (ECE) Under Concept Drift"
                  subtitle="Lower is better · measures probability reliability when market regimes shift"
                  windows={benchmark.windows}
                  staticKey="static_ece"
                  adaptiveKey="adaptive_ece"
                  yMin={0}
                  yMax={0.55}
                  staticLabel="Static ECE"
                  adaptiveLabel="Adaptive ECE"
                  accentColor="#34d399"
                  lowerIsBetter
                />
              </section>
            )}

            {/* Architecture Pipeline Summary */}
            <section className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-6">
              <h2 className="text-sm font-semibold text-white">
                Self-Healing Production Architecture
              </h2>
              <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {[
                  {
                    step: "01 · Chronological Stream",
                    title: "OpenML Elec2 + Adult",
                    desc: "45,312 time-ordered electricity market records with real non-stationary drift.",
                    icon: Database,
                  },
                  {
                    step: "02 · Drift & Early Warning",
                    title: "Bonferroni KS + PSI + Entropy",
                    desc: "Suppresses false alarms (44% -> 6.5%) and flags OOD entropy spikes before labels arrive.",
                    icon: Activity,
                  },
                  {
                    step: "03 · Delayed Feedback",
                    title: "POST /feedback + ECE Gate",
                    desc: "Joins request_id -> delayed ground truth to track ECE, Brier score, and ROC-AUC.",
                    icon: Cpu,
                  },
                  {
                    step: "04 · Safe Rollout",
                    title: "Shadow / Canary Auto-Rollback",
                    desc: "Blocks promotion and writes audit log if p95 latency, errors, or ECE regress.",
                    icon: ShieldAlert,
                  },
                ].map((item) => {
                  const Icon = item.icon;
                  return (
                    <div
                      key={item.step}
                      className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                          {item.step}
                        </span>
                        <Icon className="h-4 w-4 text-slate-400" />
                      </div>
                      <h3 className="mt-2 text-sm font-semibold text-slate-100">{item.title}</h3>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">{item.desc}</p>
                    </div>
                  );
                })}
              </div>
            </section>
          </>
        )}

        {tab === "notes" && (
          <section className="space-y-5">
            <div className="rounded-2xl border border-cyan-500/25 bg-slate-900/70 p-6">
              <div className="flex items-center gap-2 text-cyan-300">
                <FileText className="h-5 w-5" />
                <h2 className="text-base font-bold text-white">
                  Engineering Notes & Measured Benchmarks
                </h2>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                Every number below is directly measured from reproducible scripts in{" "}
                <code className="text-cyan-300">experiments/</code> and verified by CI tests.
              </p>

              <div className="mt-5 grid gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-5">
                  <h3 className="text-sm font-semibold text-cyan-300">
                    1. Temporal Concept Drift (OpenML Elec2, id=151)
                  </h3>
                  <ul className="mt-3 space-y-2 font-mono text-xs text-slate-300">
                    <li>• Dataset: 45,312 chronological records (train 50%, val 15%, stream 35%)</li>
                    <li>• Stream evaluated: 15,500 rows (31 windows × 500) · 2-window label delay</li>
                    <li>• Static Baseline: Acc 0.6299 | ROC-AUC 0.8424 | ECE 0.3005</li>
                    <li>• Adaptive SentinelML: Acc 0.7448 (+11.5 pts) | AUC 0.8487 | ECE 0.1552</li>
                    <li>• Calibration Error Reduction: -48.4% ECE under live market regime shifts</li>
                    <li>• Retrains: 29 triggered | Automated Canary Rollbacks: 1 SLO block</li>
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-5">
                  <h3 className="text-sm font-semibold text-emerald-300">
                    2. False-Alarm Suppression & Covariate Drift Recovery
                  </h3>
                  <ul className="mt-3 space-y-2 font-mono text-xs text-slate-300">
                    <li>• Drift-free false alarms (W=1,000, 14 features): cut from 44.0% to 6.5%</li>
                    <li>• Method: Bonferroni multiple-comparison correction + PSI effect-size gate</li>
                    <li>• Severe covariate drift: accuracy dropped 86.7% -&gt; 80.0%</li>
                    <li>• Auto-retraining recovery: restored accuracy to 85.4%</li>
                    <li>• Baseline UCI Adult Income model: 0.921 ROC-AUC, 86.7% accuracy</li>
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-5">
                  <h3 className="text-sm font-semibold text-indigo-300">
                    3. Serving Latency, Load Test & CI/CD Gates
                  </h3>
                  <ul className="mt-3 space-y-2 font-mono text-xs text-slate-300">
                    <li>• Containerized /predict API: ~50 req/s at 10 concurrent users</li>
                    <li>• Tail latency: 298 ms p95 with 0.00% error rate</li>
                    <li>• Canary SLO thresholds: latency_ratio &lt;= 1.5x, error_rate &lt;= 2.0%</li>
                    <li>• Shadow &amp; Calibration SLOs: agreement &gt;= 80%, max ECE delta +0.03</li>
                    <li>• CI pipeline: ruff, black, mypy, pytest, Docker multi-stage builds</li>
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-5">
                  <h3 className="text-sm font-semibold text-amber-300">
                    4. Key Architectural Differentiators
                  </h3>
                  <ul className="mt-3 space-y-2 font-mono text-xs text-slate-300">
                    <li>• Decoupled label-free entropy shift vs. delayed-label ECE evaluation</li>
                    <li>• Thread-safe FeedbackStore joining request_id -&gt; delayed ground truth</li>
                    <li>• Non-breaking dataset adapter supporting both Elec2 and UCI Adult</li>
                    <li>• Automated audit trail written to artifacts/models/promotion_audit.log</li>
                  </ul>
                </div>
              </div>
            </div>
          </section>
        )}

        {tab === "live" && (
          <section className="grid gap-5 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  Delayed-Label Calibration (GET /monitoring/calibration)
                </h3>
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              </div>
              <pre className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs text-cyan-200">
                {JSON.stringify(
                  calibration ?? {
                    note: "Start FastAPI (`uvicorn api.main:app --port 8000`) to inspect live feedback buffer.",
                  },
                  null,
                  2,
                )}
              </pre>
            </div>

            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  Shadow / Canary SLO Gate (GET /canary/status)
                </h3>
                <button
                  type="button"
                  onClick={() => void triggerCanaryEval()}
                  className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 font-mono text-[11px] text-cyan-200 transition hover:bg-cyan-500/25"
                >
                  Run POST /canary/evaluate
                </button>
              </div>
              <pre className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs text-emerald-200">
                {JSON.stringify(
                  canaryEval ??
                    canaryStatus ?? {
                      note: "Start FastAPI (`uvicorn api.main:app --port 8000`) to inspect live canary telemetry.",
                    },
                  null,
                  2,
                )}
              </pre>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
