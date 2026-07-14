import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const data = [
  { epoch: 1, train: 0.48, val: 0.45 },
  { epoch: 2, train: 0.57, val: 0.54 },
  { epoch: 3, train: 0.66, val: 0.61 },
  { epoch: 4, train: 0.72, val: 0.69 },
  { epoch: 5, train: 0.76, val: 0.71 },
];

export function AccuracyPreviewChart() {
  return (
    <div className="h-72 rounded-[24px] border border-white/10 bg-slate-950/40 p-4">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
          <XAxis dataKey="epoch" stroke="#94a3b8" tickLine={false} axisLine={false} />
          <YAxis stroke="#94a3b8" tickLine={false} axisLine={false} domain={[0.4, 0.8]} />
          <Tooltip
            contentStyle={{
              background: "#0f172a",
              borderRadius: 16,
              border: "1px solid rgba(255,255,255,0.08)",
            }}
          />
          <Line type="monotone" dataKey="train" stroke="#6ee7b7" strokeWidth={3} dot={false} />
          <Line type="monotone" dataKey="val" stroke="#67e8f9" strokeWidth={3} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
