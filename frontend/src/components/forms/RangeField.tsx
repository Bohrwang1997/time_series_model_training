type RangeFieldProps = {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  hint: string;
  onChange: (value: number) => void;
};

function clampValue(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

export function RangeField({
  label,
  value,
  min,
  max,
  step,
  hint,
  onChange,
}: RangeFieldProps) {
  return (
    <label className="block rounded-3xl border border-white/10 bg-slate-950/50 p-4">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <span className="text-sm text-slate-200">{label}</span>
          <p className="mt-1 text-xs text-slate-500">{hint}</p>
        </div>
        <input
          type="number"
          className="w-28 rounded-2xl border border-white/10 bg-slate-900 px-3 py-2 text-right text-sm text-white outline-none ring-0"
          value={value}
          min={min}
          max={max}
          step={step}
          onChange={(event) => onChange(clampValue(Number(event.target.value), min, max))}
        />
      </div>
      <input
        aria-label={label}
        type="range"
        className="h-2 w-full cursor-pointer appearance-none rounded-full bg-white/10 accent-emerald-300"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(event) => onChange(clampValue(Number(event.target.value), min, max))}
      />
      <div className="mt-3 flex justify-between text-[11px] uppercase tracking-[0.24em] text-slate-500">
        <span>{min}</span>
        <span>当前 {value}</span>
        <span>{max}</span>
      </div>
    </label>
  );
}
