import { useLocation, useNavigate } from "react-router-dom";

import { isTrainingNavigationLocked, normalizePath, workflowSteps } from "@/navigation/workflow";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export function StepHeader() {
  const location = useLocation();
  const navigate = useNavigate();
  const trainingStatus = useWorkbenchStore((state) => state.trainingMonitor.status);
  const currentPath = normalizePath(location.pathname);
  const navigationLocked = isTrainingNavigationLocked(trainingStatus);

  return (
    <div className="mb-6 overflow-x-auto rounded-[28px] border border-white/10 bg-white/[0.04] p-3 backdrop-blur">
      <div className="flex min-w-max items-center gap-3">
        {workflowSteps.map((step, index) => {
          const active = currentPath === step.to;
          const disabled = navigationLocked && !active;
          return (
            <button
              type="button"
              key={step.to}
              onClick={() => {
                if (!disabled) {
                  navigate(step.to);
                }
              }}
              disabled={disabled}
              aria-label={`步骤导航-${step.label}`}
              className={`flex items-center gap-3 rounded-2xl px-4 py-3 transition ${
                active
                  ? "bg-emerald-300 text-slate-950"
                  : disabled
                    ? "cursor-not-allowed bg-white/[0.02] text-slate-500"
                    : "bg-white/[0.03] text-slate-300 hover:bg-white/[0.07]"
              }`}
            >
              <span className={`inline-flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold ${active ? "bg-slate-950/10" : "bg-white/10"}`}>
                {index + 1}
              </span>
              <span className="text-sm font-medium">{step.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
