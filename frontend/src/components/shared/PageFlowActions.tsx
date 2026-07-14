import { ArrowRight, Lock } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";

import { getNextStep, isTrainingNavigationLocked } from "@/navigation/workflow";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export function PageFlowActions() {
  const location = useLocation();
  const navigate = useNavigate();
  const trainingStatus = useWorkbenchStore((state) => state.trainingMonitor.status);
  const nextStep = getNextStep(location.pathname);
  const navigationLocked = isTrainingNavigationLocked(trainingStatus);
  const buttonDisabled = navigationLocked || !nextStep;

  return (
    <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-[28px] border border-white/10 bg-white/[0.04] px-5 py-4">
      <div className="text-sm text-slate-300">
        {navigationLocked
          ? `当前状态为“${trainingStatus}”，训练结束或终止前已锁定跨页面跳转。`
          : nextStep
            ? `下一步将进入“${nextStep.label}”。`
            : "当前已到达流程末页。"}
      </div>
      <button
        type="button"
        className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition ${
          buttonDisabled
            ? "cursor-not-allowed border border-white/10 bg-white/[0.03] text-slate-500"
            : "bg-emerald-300 text-slate-950 hover:bg-emerald-200"
        }`}
        onClick={() => {
          if (!buttonDisabled && nextStep) {
            navigate(nextStep.to);
          }
        }}
        disabled={buttonDisabled}
        aria-label="下一步"
      >
        {navigationLocked ? <Lock className="h-4 w-4" /> : <ArrowRight className="h-4 w-4" />}
        {nextStep ? "下一步" : "已是最后一步"}
      </button>
    </div>
  );
}
