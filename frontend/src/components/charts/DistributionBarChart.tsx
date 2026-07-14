import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { EdaChartPoint } from "@/types";

export function DistributionBarChart({ data }: { data: EdaChartPoint[] }) {
  return (
    <div className="h-72 rounded-[24px] border border-white/10 bg-slate-950/50 p-4">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data}>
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
          <Bar dataKey="value" fill="#2dd4bf" radius={[12, 12, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
