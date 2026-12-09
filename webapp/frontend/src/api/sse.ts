/** Live progress over server-sent events (GET /api/v1/analyses/{id}/events).
 *
 * The stream replays every event from the start (GA generations, log lines), so a
 * reopened tab rebuilds the GA chart. EventSource reconnects on its own and sends
 * Last-Event-ID; the server resumes after it. The stream ends with an `end` event,
 * after which the connection is closed here (otherwise EventSource would reconnect).
 */
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { keys } from "./hooks";
import type { ErrorEvent, GAEvent, LogEvent, StageEvent } from "./types";

export interface LiveState {
  ga: GAEvent[];
  logs: LogEvent[];
  lastStage: StageEvent | null;
  error: ErrorEvent | null;
  connected: boolean;
  ended: boolean;
}

const MAX_LOGS = 600;

export function useAnalysisEvents(id: string | undefined, enabled: boolean): LiveState {
  const qc = useQueryClient();
  const [state, setState] = useState<LiveState>({
    ga: [],
    logs: [],
    lastStage: null,
    error: null,
    connected: false,
    ended: false,
  });
  const seen = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (!id || !enabled || typeof EventSource === "undefined") return;
    seen.current = new Set();
    setState({ ga: [], logs: [], lastStage: null, error: null, connected: false, ended: false });
    const es = new EventSource(`/api/v1/analyses/${id}/events`);
    let invalidateTimer: number | undefined;
    const refresh = () => {
      window.clearTimeout(invalidateTimer);
      invalidateTimer = window.setTimeout(() => qc.invalidateQueries({ queryKey: keys.analysis(id) }), 150);
    };
    const parse = (e: MessageEvent) => {
      if (e.lastEventId) {
        if (seen.current.has(e.lastEventId)) return null;
        seen.current.add(e.lastEventId);
      }
      try {
        return JSON.parse(e.data);
      } catch {
        return null;
      }
    };
    es.onopen = () => setState((s) => ({ ...s, connected: true }));
    es.onerror = () => setState((s) => ({ ...s, connected: false }));
    es.addEventListener("stage", (e) => {
      const d = parse(e as MessageEvent) as StageEvent | null;
      if (!d) return;
      setState((s) => ({ ...s, lastStage: d }));
      refresh();
    });
    es.addEventListener("ga", (e) => {
      const d = parse(e as MessageEvent) as GAEvent | null;
      if (!d) return;
      setState((s) => ({ ...s, ga: [...s.ga, d] }));
    });
    es.addEventListener("log", (e) => {
      const d = parse(e as MessageEvent) as LogEvent | null;
      if (!d) return;
      const id_ = Number((e as MessageEvent).lastEventId) || undefined;
      setState((s) => ({ ...s, logs: [...s.logs, { ...d, id: id_ }].slice(-MAX_LOGS) }));
    });
    es.addEventListener("error", (e) => {
      // a named "error" event from the server (not a transport error, which has no data)
      const me = e as MessageEvent;
      if (!me.data) return;
      const d = parse(me) as ErrorEvent | null;
      if (!d) return;
      setState((s) => ({
        ...s,
        error: d,
        logs: [...s.logs, { level: "error" as const, msg: d.message, ts: d.ts }].slice(-MAX_LOGS),
      }));
      refresh();
    });
    es.addEventListener("done", (e) => {
      parse(e as MessageEvent);
      refresh();
    });
    es.addEventListener("end", () => {
      es.close();
      setState((s) => ({ ...s, ended: true, connected: false }));
      qc.invalidateQueries({ queryKey: keys.analysis(id) });
      qc.invalidateQueries({ queryKey: ["analyses"] });
    });
    return () => {
      window.clearTimeout(invalidateTimer);
      es.close();
    };
  }, [id, enabled, qc]);

  return state;
}
