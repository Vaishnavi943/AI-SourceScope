import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface ChartDatum { name: string; [series: string]: string | number | null }
export interface ChartSeries { key: string; name: string }

// The agent gets the accent colour; the two simple pipelines are neutral shades.
const PALETTE: Record<string, string> = {
  AGENT: "hsl(var(--primary))",
  A: "hsl(var(--muted-foreground))",
  B: "hsl(var(--muted-foreground) / 0.45)",
};
const AXIS = { fontSize: 11, fill: "hsl(var(--muted-foreground))" };

/** Grouped bars, one bar per pipeline. Missing values simply draw no bar. */
export function ComparisonChart({ data, series, percent = true, height = 260 }:
  { data: ChartDatum[]; series: ChartSeries[]; percent?: boolean; height?: number }) {
  const fmt = (v: number) => (percent ? `${Math.round(v * 100)}%` : v.toFixed(2));
  return (
    <div style={{ height }} role="img" aria-label={`Bar chart comparing ${series.map((s) => s.name).join(", ")}`}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="hsl(var(--border))" />
          <XAxis dataKey="name" tick={AXIS} interval={0} tickLine={false} axisLine={false} />
          <YAxis domain={[0, 1]} tickFormatter={fmt} tick={AXIS} width={44} tickLine={false} axisLine={false} />
          <Tooltip
            formatter={(v) => (typeof v === "number" ? fmt(v) : "n/a")}
            contentStyle={{ background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", borderRadius: 12, fontSize: 12 }}
            cursor={{ fill: "hsl(var(--muted))" }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {series.map((s) => <Bar key={s.key} dataKey={s.key} name={s.name} fill={PALETTE[s.key] ?? "hsl(var(--foreground))"} radius={[4, 4, 0, 0]} />)}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
