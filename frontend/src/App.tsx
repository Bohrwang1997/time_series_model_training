import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppShell } from "@/components/layout/AppShell";
import DatasetPage from "@/pages/DatasetPage";
import ModelsPage from "@/pages/ModelsPage";
import ResultsPage from "@/pages/ResultsPage";
import TrainingPage from "@/pages/TrainingPage";
import TuningPage from "@/pages/TuningPage";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function App() {
  const initialize = useWorkbenchStore((state) => state.initialize);

  useEffect(() => {
    void initialize();
  }, [initialize]);

  return (
    <BrowserRouter>
      <AppShell>
        <Routes>
          <Route path="/" element={<Navigate to="/dataset" replace />} />
          <Route path="/dataset" element={<DatasetPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/tuning" element={<TuningPage />} />
          <Route path="/training" element={<TrainingPage />} />
          <Route path="/results" element={<ResultsPage />} />
        </Routes>
      </AppShell>
    </BrowserRouter>
  );
}
