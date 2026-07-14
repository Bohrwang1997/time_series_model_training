export function Badge({
  tone = "neutral",
  children,
}: {
  tone?: "neutral" | "success" | "warning";
  children: string;
}) {
  const toneClass =
    tone === "success"
      ? "border-emerald-300/25 bg-emerald-300/10 text-emerald-200"
      : tone === "warning"
        ? "border-amber-300/25 bg-amber-300/10 text-amber-200"
        : "border-white/10 bg-white/5 text-slate-300";

  return (
    <span className={`inline-flex rounded-full border px-3 py-1 text-xs ${toneClass}`}>
      {children}
    </span>
  );
}
