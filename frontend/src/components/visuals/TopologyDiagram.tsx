type TopologyNode = {
  id: string;
  label: string;
  detail: string;
};

export function TopologyDiagram({ nodes }: { nodes: TopologyNode[] }) {
  return (
    <div className="overflow-hidden rounded-[28px] border border-white/10 bg-[linear-gradient(180deg,rgba(12,20,31,0.95),rgba(7,12,20,0.92))] p-5">
      <div className="grid gap-4 xl:grid-cols-2">
        {nodes.map((node, index) => (
          <div key={node.id} className="relative rounded-[24px] border border-white/10 bg-white/[0.03] p-4">
            {index < nodes.length - 1 ? (
              <div className="pointer-events-none absolute -right-5 top-1/2 hidden h-px w-10 bg-gradient-to-r from-emerald-300/70 to-transparent xl:block" />
            ) : null}
            <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">{`Step 0${index + 1}`}</p>
            <h3 className="mt-3 text-base font-semibold text-white">{node.label}</h3>
            <p className="mt-2 text-sm leading-6 text-slate-400">{node.detail}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
