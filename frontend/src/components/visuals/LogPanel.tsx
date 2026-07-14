import type { TrainingLogItem } from "@/types";

export function LogPanel({ logs }: { logs: TrainingLogItem[] }) {
  return (
    <div className="max-h-80 overflow-auto rounded-[24px] border border-white/10 bg-slate-950/55 p-4">
      <div className="space-y-3">
        {logs.map((log) => (
          <div key={`${log.time}-${log.stage}`} className="rounded-2xl border border-white/10 bg-white/[0.03] p-3">
            <div className="flex items-center justify-between gap-3">
              <p className="text-sm font-medium text-white">{log.stage}</p>
              <span className="text-xs uppercase tracking-[0.24em] text-slate-500">{log.time}</span>
            </div>
            <p className="mt-2 text-sm leading-6 text-slate-400">{log.message}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
