import { useEffect, useMemo, useState } from "react";
import { getRaces, predictEnsemble, predictSingleModel } from "@/lib/api";
import type {
  Race,
  EnsembleResult,
  SingleModelResult,
  MainTab,
} from "@/lib/predictionTypes";

export function usePrediction() {
  const [races, setRaces] = useState<Race[]>([]);
  const [year, setYear] = useState<number>(2023);
  const [event, setEvent] = useState<string>("");
  const [mode, setMode] = useState<"ensemble" | "single">("ensemble");
  const [model, setModel] = useState<"logreg" | "hgb" | "xgboost">("xgboost");
  const [loading, setLoading] = useState(false);
  const [ensembleResult, setEnsembleResult] = useState<EnsembleResult | null>(
    null,
  );
  const [singleResult, setSingleResult] = useState<SingleModelResult | null>(
    null,
  );
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState<MainTab>("overview");

  useEffect(() => {
    async function loadRaces() {
      try {
        const data = await getRaces();
        const loadedRaces: Race[] = data.races;
        setRaces(loadedRaces);

        const years = [...new Set(loadedRaces.map((r) => r.year))].sort();
        const latestYear = years[years.length - 1];
        setYear(latestYear);

        const eventsForLatest = loadedRaces
          .filter((r) => r.year === latestYear)
          .map((r) => r.event_name);

        if (eventsForLatest.length > 0) {
          setEvent(eventsForLatest[0]);
        }
      } catch {
        setError("Failed to load races from API.");
      }
    }

    loadRaces();
  }, []);

  const years = useMemo(() => {
    return [...new Set(races.map((r) => r.year))].sort((a, b) => a - b);
  }, [races]);

  const events = useMemo(() => {
    return races.filter((r) => r.year === year).map((r) => r.event_name);
  }, [races, year]);

  function selectYear(next: number) {
    const available = races.filter((race) => race.year === next);
    setYear(next);
    if (!available.some((race) => race.event_name === event)) {
      setEvent(available[0]?.event_name ?? "");
    }
  }

  async function handlePredict() {
    if (!event) return;

    setLoading(true);
    setError("");
    setEnsembleResult(null);
    setSingleResult(null);

    try {
      if (mode === "ensemble") {
        const data = await predictEnsemble(year, event);
        setEnsembleResult(data);
      } else {
        const data = await predictSingleModel(year, event, model);
        setSingleResult(data);
      }
      setActiveTab("overview");
    } catch {
      setError("Prediction request failed. Check the API server.");
    } finally {
      setLoading(false);
    }
  }

  const chartRows = useMemo(() => {
    if (mode === "ensemble" && ensembleResult) {
      const grouped: Record<string, { lap: number; value: number }[]> = {};
      for (const row of ensembleResult.summary) {
        if (!grouped[row.model]) grouped[row.model] = [];
        grouped[row.model].push({ lap: row.lap, value: row.win_probability });
      }
      Object.keys(grouped).forEach((k) =>
        grouped[k].sort((a, b) => a.lap - b.lap),
      );
      return grouped;
    }

    if (mode === "single" && singleResult) {
      return {
        [model.toUpperCase()]: singleResult.summary.map((row) => ({
          lap: row.lap,
          value: row.win_probability,
        })),
      };
    }

    return {};
  }, [ensembleResult, singleResult, mode, model]);

  const groupedEnsembleSummary =
    ensembleResult?.summary.reduce<
      Record<number, typeof ensembleResult.summary>
    >((acc, row) => {
      if (!acc[row.lap]) acc[row.lap] = [];
      acc[row.lap].push(row);
      return acc;
    }, {}) ?? {};

  const hasPrediction =
    (mode === "ensemble" && ensembleResult !== null) ||
    (mode === "single" && singleResult !== null);

  return {
    year,
    setYear: selectYear,
    event,
    setEvent,
    mode,
    setMode,
    model,
    setModel,
    loading,
    ensembleResult,
    singleResult,
    error,
    activeTab,
    setActiveTab,
    years,
    events,
    handlePredict,
    chartRows,
    groupedEnsembleSummary,
    hasPrediction,
  };
}
