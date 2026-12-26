import { factors } from "@/lib/sensitivity.mjs";
import { useEffect, useRef, useState } from "react";
import { compareScenario } from "@/lib/api";
import { formatDriverName } from "@/lib/predictionHelpers";
import type { ReplaySnapshot } from "@/lib/predictionTypes";

type Mode = "Sensitivity" | "Guided" | "Sandbox" | "Advanced";

export default function Guided({ snapshot }: { snapshot: ReplaySnapshot }) {
  const [mode, setMode] = useState<Mode>("Guided");
  const [result, setResult] =
    useState<Awaited<ReturnType<typeof compareScenario>>>();
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  const input =
    "mt-1 block w-full rounded-lg border border-white/20 bg-slate-950 p-2 text-white";
  const numberInput = `${input} tabular-nums`;
  const driverList = snapshot.drivers;

  return (
    <section className="mt-5 rounded-2xl border border-cyan-300/25 bg-slate-900 p-5 text-sm">
      <h2 className="text-lg font-semibold">Strategy Lab</h2>
      <p className="mt-1 text-slate-300">
        Branch from lap {snapshot.lap} using the currently supported race state.
        Comparisons use the same field, cutoff and random seed.
      </p>
      <div
        className="mt-4 flex flex-wrap gap-2"
        role="group"
        aria-label="Strategy mode"
      >
        {(["Guided", "Sandbox", "Advanced", "Sensitivity"] as const).map(
          (item) => (
            <button
              key={item}
              type="button"
              disabled={busy}
              aria-pressed={mode === item}
              onClick={() => {
                setMode(item);
                setResult(undefined);
                setMessage("");
              }}
              className={`rounded-lg border px-4 py-2 font-semibold ${mode === item ? "border-cyan-200 bg-cyan-300 text-slate-950" : "border-white/20 bg-slate-950 text-slate-200"}`}
            >
              {item}
            </button>
          ),
        )}
      </div>
      <p className="mt-2 text-slate-300">
        {mode === "Sensitivity"
          ? "Research only · Enter total seconds relative to staying out for one pit window. Zero means no effect. Avoid counting the same delay twice. These fixed offsets do not simulate events or overtaking."
          : mode === "Guided"
            ? "A simple one-stop what-if against staying out."
            : mode === "Sandbox"
              ? "Choose a stop lap and, optionally, model a compound change."
              : "Set simulation count, seed, pace variability and degradation explicitly."}
      </p>
      <form
        className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 lg:items-end"
        onChange={() => {
          setResult(undefined);
          setMessage("");
        }}
        onSubmit={async (event) => {
          event.preventDefault();
          const data = new FormData(event.currentTarget);
          const selectedCompound =
            mode === "Guided" ? "same" : String(data.get("compound") ?? "same");
          const advanced = mode === "Advanced";
          const controller = new AbortController();
          request.current?.abort();
          request.current = controller;
          setBusy(true);
          setResult(undefined);
          setMessage(`1 of 2 · Running baseline…`);
          try {
            const response = await compareScenario(
              snapshot,
              {
                driver: String(data.get("driver")),
                lap: Number(data.get("lap")),
                loss: Number(data.get("loss")),
                samples: advanced ? Number(data.get("samples")) : 1000,
                seed: advanced ? Number(data.get("seed")) : 42,
                ...(selectedCompound !== "same"
                  ? {
                      compound: selectedCompound,
                      paceDelta: Number(data.get("paceDelta")),
                      degradation: Number(data.get("compoundDegradation")),
                    }
                  : {}),
                ...(advanced && data.get("paceSigma") !== ""
                  ? { paceSigma: Number(data.get("paceSigma")) }
                  : {}),
                ...(advanced && data.get("profileDegradation") !== ""
                  ? {
                      profileDegradation: Number(
                        data.get("profileDegradation"),
                      ),
                    }
                  : {}),
                offsets:
                  mode === "Sensitivity"
                    ? factors.map((_, i) => Number(data.get("factor" + i)))
                    : undefined,
              },
              controller.signal,
              () => setMessage("2 of 2 · Running scenario…"),
            );
            if (controller.signal.aborted) return;
            setResult(response);
            setMessage("");
          } catch (error) {
            if (!controller.signal.aborted)
              setMessage(
                (error instanceof Error
                  ? error.message
                  : "Comparison unavailable.") +
                  " Adjust the scenario or choose another replay lap.",
              );
          } finally {
            if (!controller.signal.aborted) setBusy(false);
          }
        }}
      >
        <label>
          Driver
          <select className={input} disabled={busy} name="driver" required>
            {driverList.map((d) => (
              <option key={d.driver_id} value={d.driver_id}>
                {formatDriverName(d.driver_id)} · {d.compound ?? "Unknown"}
              </option>
            ))}
          </select>
        </label>
        <label>
          Stop lap
          <input
            className={numberInput}
            disabled={busy}
            required
            type="number"
            name="lap"
            min={snapshot.lap + 1}
            max={snapshot.max_lap - 1}
            defaultValue={Math.min(snapshot.lap + 5, snapshot.max_lap - 1)}
          />
        </label>
        <label>
          Pit loss (seconds)
          <input
            className={numberInput}
            disabled={busy}
            required
            type="number"
            name="loss"
            min="0.1"
            max="120"
            step="0.1"
            defaultValue="23"
          />
        </label>
        {mode !== "Guided" && (
          <label>
            Tyre compound
            <select
              className={input}
              disabled={busy}
              name="compound"
              defaultValue="same"
            >
              <option value="same">Stay on current compound</option>
              <option value="HARD">Change to Hard</option>
              <option value="MEDIUM">Change to Medium</option>
              <option value="SOFT">Change to Soft</option>
            </select>
          </label>
        )}
        {mode !== "Guided" && (
          <>
            <label>
              Compound pace adjustment (seconds per lap)
              <input
                className={numberInput}
                disabled={busy}
                required={false}
                type="number"
                name="paceDelta"
                min="-5"
                max="5"
                step="0.01"
                defaultValue="0"
              />
            </label>
            <label>
              New tyre degradation (seconds per lap of age)
              <input
                className={numberInput}
                disabled={busy}
                required={false}
                type="number"
                name="compoundDegradation"
                min="0"
                max="0.15"
                step="0.001"
                defaultValue="0.03"
              />
            </label>
          </>
        )}
        {mode === "Advanced" && (
          <>
            <label>
              Simulation count
              <input
                className={numberInput}
                disabled={busy}
                required
                type="number"
                name="samples"
                min="100"
                max="10000"
                step="100"
                defaultValue="1000"
              />
            </label>
            <label>
              Random seed
              <input
                className={numberInput}
                disabled={busy}
                required
                type="number"
                name="seed"
                min="0"
                max="2147483647"
                step="1"
                defaultValue="42"
              />
            </label>
            <label>
              Driver pace variation (seconds per lap, blank = estimated)
              <input
                className={numberInput}
                disabled={busy}
                type="number"
                name="paceSigma"
                min="0"
                max="5"
                step="0.01"
                placeholder="Estimated"
              />
            </label>
            <label>
              Driver degradation (seconds per lap of tyre age, blank =
              estimated)
              <input
                className={numberInput}
                disabled={busy}
                type="number"
                name="profileDegradation"
                min="0"
                max="0.15"
                step="0.001"
                placeholder="Estimated"
              />
            </label>
          </>
        )}
        {mode === "Sensitivity" &&
          factors.map(([name, min, max], i) => (
            <label key={name}>
              {name} ({min} to {max} s)
              <input
                className={numberInput}
                disabled={busy}
                required
                type="number"
                name={"factor" + i}
                min={min}
                max={max}
                step="0.1"
                defaultValue="0"
              />
            </label>
          ))}
        {busy && (
          <button
            type="button"
            className="rounded-lg border p-2"
            onClick={() => {
              request.current?.abort();
              setBusy(false);
              setMessage("Comparison cancelled.");
            }}
          >
            Cancel comparison
          </button>
        )}
        <button
          disabled={busy}
          className="rounded-lg bg-cyan-300 p-2 font-semibold text-slate-950 disabled:opacity-50"
        >
          {busy ? "Comparing…" : "Compare with staying out"}
        </button>
      </form>
      {mode === "Sandbox" && (
        <p className="mt-3 text-xs text-amber-200">
          Compound changes require explicit pace and degradation assumptions.
          Use Sensitivity for pit-window time adjustments.
        </p>
      )}
      {mode === "Advanced" && (
        <p className="mt-3 text-xs text-amber-200">
          Overrides affect only the selected driver. Pace variation is a
          standard deviation. Values outside the displayed limits are rejected.
        </p>
      )}
      <div role="status" aria-live="polite" className="mt-3">
        {message}
        {result && (
          <>
            <p className="mb-2 text-slate-200">
              {formatDriverName(result.scenario.driver)} · stop on lap{" "}
              {result.scenario.lap} · pit loss {result.scenario.loss.toFixed(1)}{" "}
              s
              {result.scenario.compound
                ? ` · change to ${result.scenario.compound}`
                : " · same compound"}
            </p>
            {result.scenario.offsets && (
              <p className="mb-3 text-amber-200">
                {result.scenario.offsets
                  .map((v, i) => factors[i][0] + " " + v + " s")
                  .join(" · ")}{" "}
                · Adjusted loss {result.effectiveLoss.toFixed(1)} s. Safety car
                savings reduce loss.
              </p>
            )}
            {result.scenario.compound && (
              <p className="mb-2 text-xs text-slate-300">
                Compound assumptions · pace adjustment{" "}
                {result.scenario.paceDelta?.toFixed(2)} s/lap · degradation{" "}
                {result.scenario.degradation?.toFixed(3)} s per lap of tyre age
              </p>
            )}
            {(result.scenario.paceSigma !== undefined ||
              result.scenario.profileDegradation !== undefined) && (
              <p className="mb-2 text-xs text-slate-300">
                Selected-driver overrides · pace variation{" "}
                {result.scenario.paceSigma?.toFixed(2) ?? "estimated"} s/lap ·
                degradation{" "}
                {result.scenario.profileDegradation?.toFixed(3) ?? "estimated"}{" "}
                s per lap of tyre age
              </p>
            )}
            {(() => {
              const delta =
                result.pair[0].expected_finish_position -
                result.pair[1].expected_finish_position;
              return (
                <p className="font-semibold text-cyan-200">
                  {Math.abs(delta) < 0.005
                    ? "No change in average finish"
                    : `Scenario finishes ${Math.abs(delta).toFixed(2)} places ${delta > 0 ? "ahead" : "behind"} on average`}
                </p>
              );
            })()}
            <div className="my-3 grid gap-3 sm:grid-cols-2">
              {result.pair.map((row, i) => (
                <p key={i} className="rounded-lg bg-slate-950 p-3">
                  {i ? "Scenario" : "Stay out"} · Average P
                  {row.expected_finish_position.toFixed(2)} · Middle 80% P
                  {Math.floor(row.finish_position_distribution.p10)}–P
                  {Math.ceil(row.finish_position_distribution.p90)}
                </p>
              ))}
            </div>
            {result.excluded.length > 0 && (
              <p>
                Excluded drivers ·{" "}
                {result.excluded
                  .map((d) => formatDriverName(d.driver_id))
                  .join(", ")}
              </p>
            )}
            <p className="break-words text-xs text-slate-400">
              Exploratory only · {result.samples.toLocaleString()} paired draws
              · seed {result.seed} · dataset {result.dataset} · {result.version}
            </p>
            <p className="mt-1 break-words text-xs text-slate-400">
              Future retirements and race events are not simulated. Position
              ranges describe simulated outcomes, not calibrated probabilities.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
