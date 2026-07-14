import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { EdaChartPoint } from "@/types";

export function DualMetricChart({
  data,
  primaryLabel,
  secondaryLabel,
  primaryColor = "#5eead4",
  secondaryColor = "#7dd3fc",
}: {
  data: EdaChartPoint[];
  primaryLabel: string;
  secondaryLabel: string;
  primaryColor?: string;
  secondaryColor?: string;
}) {
  return (
    <div className="h-72 rounded-[24px] border border-white/10 bg-slate-950/50 p-4">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
          <XAxis dataKey="name" stroke="#94a3b8" tickLine={false} axisLine={false} />
          <YAxis stroke="#94a3b8" tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={{
              background: "#08111d",
              border: "1px solid rgba(255,255,255,0.08)",
              borderRadius: 18,
            }}
          />
          <Legend />
          <Line type="monotone" dataKey="value" name={primaryLabel} stroke={primaryColor} strokeWidth={3} dot={false} />
          <Line
            type="monotone"
            dataKey="secondary"
            name={secondaryLabel}
            stroke={secondaryColor}
            strokeWidth={3}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
