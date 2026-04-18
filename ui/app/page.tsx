"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type Prediction = {
  account_id: string;
  churn_probability_90d: number;
  expected_days_to_churn: number;
  clv_12m: number;
  top_risk_factors: string[];
};

const demoAccount = {
  account_id: "A123456",
  plan_tier: "pro",
  seats: 22,
  mrr: 349,
  seats_active_ratio: 0.43,
  feature_adoption: 0.31,
  days_since_last_login: 19,
  support_tickets: 4,
  payment_failures_90d: 1,
  signup_age_months: 14,
  contract_months_remaining: 0,
  industry: "tech",
  country: "US",
  signup_channel: "paid",
};

export default function Home() {
  const [pred, setPred] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(demoAccount),
    });
    setPred(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">CLV & Churn - SaaS</h1>
      <p className="opacity-70 mb-6">
        Who will churn, when, and how much revenue is at stake.
      </p>

      <button
        onClick={run}
        disabled={loading}
        className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Scoring..." : "Score demo account"}
      </button>

      {pred && (
        <div className="mt-8 grid grid-cols-3 gap-4">
          <Stat
            label="Churn P (90d)"
            value={(pred.churn_probability_90d * 100).toFixed(1) + "%"}
          />
          <Stat
            label="Expected days to churn"
            value={pred.expected_days_to_churn.toFixed(0)}
          />
          <Stat label="12-mo CLV" value={"$" + pred.clv_12m.toFixed(0)} />
          <div className="col-span-3 text-sm opacity-80">
            Top risk factors: {pred.top_risk_factors.join(", ")}
          </div>
        </div>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}
