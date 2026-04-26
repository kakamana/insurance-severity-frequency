"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

const REGIONS = [
  "Abu Dhabi", "Dubai", "Sharjah", "Ajman",
  "Ras Al Khaimah", "Fujairah", "Umm Al Quwain",
];

type Quote = {
  policy_id: string;
  expected_loss: number;
  expected_loss_glm: number;
  freq: number;
  severity: number;
  p95: number;
  disclaimer: string;
};

export default function Home() {
  const [form, setForm] = useState({
    policy_id: "P-DEMO",
    exposure_yrs: 1.0,
    vehicle_age: 6,
    region: "Dubai",
    driver_age: 32,
    driver_gender: "M",
  });
  const [q, setQ] = useState<Quote | null>(null);
  const [loading, setLoading] = useState(false);

  function set(k: string, v: any) {
    setForm({ ...form, [k]: v });
  }

  async function run() {
    setLoading(true);
    try {
      const res = await fetch(`${API}/quote`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      setQ(await res.json());
    } finally {
      setLoading(false);
    }
  }

  const max = q ? Math.max(q.expected_loss, q.expected_loss_glm, q.p95, 1) : 1;

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">Motor Insurance - Pure Premium Quote</h1>
      <p className="opacity-70 mb-6">
        Tweedie GLM + LightGBM frequency-severity + p95 quantile.
        Adjust the sliders, see the breakdown.
      </p>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 rounded-2xl border p-4">
        <Slider label="Driver age" min={18} max={80} v={form.driver_age} onChange={(v) => set("driver_age", v)} />
        <Slider label="Vehicle age" min={0} max={25} v={form.vehicle_age} onChange={(v) => set("vehicle_age", v)} />
        <Slider label="Exposure (yrs)" min={0.1} max={1.0} step={0.05} v={form.exposure_yrs} onChange={(v) => set("exposure_yrs", v)} />
        <Select label="Region" v={form.region} options={REGIONS} onChange={(v) => set("region", v)} />
        <Select label="Driver gender" v={form.driver_gender} options={["M", "F"]} onChange={(v) => set("driver_gender", v)} />
      </div>

      <button
        onClick={run}
        disabled={loading}
        className="mt-4 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Quoting..." : "Get quote"}
      </button>

      {q && (
        <>
          <div className="mt-8 grid grid-cols-2 md:grid-cols-4 gap-4">
            <Stat label="Expected loss (LGBM)" value={`AED ${q.expected_loss.toLocaleString()}`} />
            <Stat label="Expected loss (GLM)" value={`AED ${q.expected_loss_glm.toLocaleString()}`} />
            <Stat label="Frequency" value={q.freq.toFixed(3)} />
            <Stat label="p95 tail" value={`AED ${q.p95.toLocaleString()}`} />
          </div>

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-3">Breakdown</div>
            <Bar label="Expected loss (LGBM)" v={q.expected_loss} max={max} color="bg-emerald-500" />
            <Bar label="Expected loss (GLM)" v={q.expected_loss_glm} max={max} color="bg-sky-500" />
            <Bar label="Severity per claim" v={q.severity} max={max} color="bg-amber-500" />
            <Bar label="p95 tail" v={q.p95} max={max} color="bg-rose-500" />
          </div>

          <p className="mt-6 text-xs opacity-60 italic">{q.disclaimer}</p>
        </>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-xl font-semibold mt-1">{value}</div>
    </div>
  );
}

function Slider({
  label, v, onChange, min, max, step = 1,
}: { label: string; v: number; onChange: (n: number) => void; min: number; max: number; step?: number }) {
  return (
    <label className="flex flex-col text-sm">
      <span className="opacity-70 mb-1">{label}: <b>{v}</b></span>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function Select({
  label, v, options, onChange,
}: { label: string; v: string; options: string[]; onChange: (s: string) => void }) {
  return (
    <label className="flex flex-col text-sm">
      <span className="opacity-70 mb-1">{label}</span>
      <select value={v} onChange={(e) => onChange(e.target.value)}
        className="rounded-md border px-2 py-1">
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

function Bar({ label, v, max, color }: { label: string; v: number; max: number; color: string }) {
  const w = Math.max(2, Math.min(100, (v / max) * 100));
  return (
    <div className="mb-3">
      <div className="flex justify-between text-xs opacity-70 mb-1">
        <span>{label}</span>
        <span>AED {v.toLocaleString()}</span>
      </div>
      <div className="w-full h-3 rounded-full bg-slate-200 overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${w}%` }} />
      </div>
    </div>
  );
}
