"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";

import { Card } from "@/components/Card";
import { PageHeader } from "@/components/PageHeader";
import { StatusBadge } from "@/components/StatusBadge";
import { DataFlow } from "@/features/dashboard/DataFlow";
import { useHealth } from "@/hooks/useHealth";
import { useRealtimeStatus } from "@/hooks/useWebSocket";
import { anomaliesApi } from "@/lib/anomalies";
import { camerasApi } from "@/lib/cameras";
import { API_BASE_URL } from "@/lib/config";
import { useDisplayTimezone } from "@/lib/settings";
import { shorelinesApi } from "@/lib/shorelines";
import { stationsApi } from "@/lib/stations";
import type {
  AnomalyEvent,
  AnomalySummary,
  Camera,
  MonitoringStation,
  ShorelineObservationSummary,
} from "@/lib/types";

function eventTone(event: AnomalyEvent | null): "ok" | "warn" | "error" | "neutral" {
  const label = event?.classification ?? event?.state;
  if (!label) return "neutral";
  if (label === "NORMAL") return "ok";
  if (label === "DATA_UNRELIABLE") return "warn";
  if (label.includes("RETREAT")) return "error";
  if (label.includes("UNUSUAL") || label.includes("DRAWDOWN")) return "warn";
  if (event?.state === "ANOMALY_DETECTED") return "error";
  return "neutral";
}

function SnapshotStat({
  href,
  label,
  value,
  detail,
}: {
  href: string;
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <Link
      href={href}
      className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 transition-colors hover:border-reef hover:bg-white"
    >
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-slate-900">{value}</p>
      <p className="mt-1 text-xs text-slate-500">{detail}</p>
    </Link>
  );
}

export function DashboardOverview() {
  const { service, db, loading, error, refresh } = useHealth();
  const realtime = useRealtimeStatus();
  const { formatDateTime, label: timezoneLabel } = useDisplayTimezone();

  const [stations, setStations] = useState<MonitoringStation[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [summary, setSummary] = useState<AnomalySummary | null>(null);
  const [events, setEvents] = useState<AnomalyEvent[]>([]);
  const [observations, setObservations] = useState<ShorelineObservationSummary[]>([]);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    setOverviewLoading(true);
    const results = await Promise.allSettled([
      stationsApi.listMonitoringStations(),
      camerasApi.list(),
      anomaliesApi.summary(),
      anomaliesApi.list({ limit: 5 }),
      shorelinesApi.listObservations({ limit: 5 }),
    ]);

    const failed: string[] = [];
    const [stationResult, cameraResult, summaryResult, eventResult, observationResult] = results;

    if (stationResult.status === "fulfilled") setStations(stationResult.value);
    else failed.push("stations");

    if (cameraResult.status === "fulfilled") setCameras(cameraResult.value);
    else failed.push("cameras");

    if (summaryResult.status === "fulfilled") setSummary(summaryResult.value);
    else failed.push("anomaly summary");

    if (eventResult.status === "fulfilled") setEvents(eventResult.value.items);
    else failed.push("recent events");

    if (observationResult.status === "fulfilled") setObservations(observationResult.value);
    else failed.push("waterline observations");

    setOverviewError(
      failed.length > 0 ? `Could not load: ${failed.join(", ")}.` : null,
    );
    setOverviewLoading(false);
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  const stationById = useMemo(
    () => new Map(stations.map((station) => [station.id, station])),
    [stations],
  );

  const latestEvent = events[0] ?? null;
  const latestObservation = observations[0] ?? null;
  const enabledCameras = cameras.filter((camera) => camera.enabled).length;
  const linkedTideStations = stations.reduce(
    (total, station) => total + station.tide_station_count,
    0,
  );

  const serviceTone = error ? "error" : service ? "ok" : "neutral";
  const dbTone = db?.reachable ? "ok" : db ? "error" : "neutral";
  const realtimeTone =
    realtime.status === "open" ? "ok" : realtime.status === "connecting" ? "warn" : "error";

  return (
    <div className="space-y-6">
      <PageHeader
        title="Monitoring dashboard"
        description="Operational overview of stations, cameras, waterline observations and anomaly detection."
      />

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card title="Backend service">
          <div className="flex items-center justify-between">
            <StatusBadge tone={serviceTone}>
              {error ? "unreachable" : service?.status ?? (loading ? "checking…" : "unknown")}
            </StatusBadge>
            <button
              onClick={() => {
                refresh();
                void loadOverview();
              }}
              className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-800"
              aria-label="Refresh dashboard data"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden /> refresh
            </button>
          </div>
          <p className="mt-3 text-xs text-slate-500">
            {service ? `v${service.version} · ${service.environment}` : API_BASE_URL}
          </p>
        </Card>

        <Card title="Database">
          <StatusBadge tone={dbTone}>
            {db ? (db.reachable ? "connected" : "unreachable") : "unknown"}
          </StatusBadge>
          <dl className="mt-3 space-y-1 text-xs text-slate-500">
            <div className="flex justify-between">
              <dt>PostgreSQL</dt>
              <dd>{db?.server_version ?? "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt>TimescaleDB</dt>
              <dd>{db?.timescaledb_version ?? "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt>PostGIS</dt>
              <dd>{db?.postgis_version ?? "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt>Latency</dt>
              <dd>{db?.latency_ms != null ? `${db.latency_ms} ms` : "—"}</dd>
            </div>
          </dl>
        </Card>

        <Card title="Realtime channel">
          <StatusBadge tone={realtimeTone}>{realtime.status}</StatusBadge>
          <p className="mt-3 text-xs text-slate-500">
            Push channel for live observations, stream status and anomaly events.
          </p>
        </Card>

        <Card title="Latest detection">
          <div className="flex items-center justify-between gap-2">
            <StatusBadge tone={eventTone(latestEvent)}>
              {latestEvent
                ? (latestEvent.classification ?? latestEvent.state)
                : overviewLoading
                  ? "checking…"
                  : "no events"}
            </StatusBadge>
          </div>
          <p className="mt-3 text-xs text-slate-500">
            {latestEvent
              ? `${formatDateTime(latestEvent.detected_at)} · ${
                  stationById.get(latestEvent.monitoring_station_id)?.code ??
                  `station #${latestEvent.monitoring_station_id}`
                }`
              : "Anomaly events will appear here once the detector runs."}
          </p>
          <p className="mt-1 text-[11px] text-slate-400">
            An anomaly never confirms a tsunami — official advisories remain authoritative.
          </p>
        </Card>
      </div>

      <Card
        title="Operational snapshot"
        subtitle={`Current registry and detection totals. Times shown in ${timezoneLabel}.`}
      >
        {overviewError && (
          <p className="mb-3 flex items-center gap-2 text-xs text-amber-700">
            <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
            {overviewError}
          </p>
        )}
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <SnapshotStat
            href="/stations"
            label="Monitoring stations"
            value={String(stations.length)}
            detail={`${linkedTideStations} linked tide station(s)`}
          />
          <SnapshotStat
            href="/cameras"
            label="Cameras"
            value={String(cameras.length)}
            detail={`${enabledCameras} enabled`}
          />
          <SnapshotStat
            href="/shoreline"
            label="Latest waterline"
            value={
              overviewLoading
                ? "…"
                : latestObservation
                  ? formatDateTime(latestObservation.observed_at)
                  : "none"
            }
            detail={
              latestObservation
                ? `${latestObservation.camera_code ?? `camera #${latestObservation.camera_id}`} · ${
                    latestObservation.station_code ?? "station"
                  }`
                : "No stored observations yet"
            }
          />
          <SnapshotStat
            href="/anomalies"
            label="Anomaly events"
            value={summary ? String(summary.total) : overviewLoading ? "…" : "—"}
            detail={
              summary
                ? Object.entries(summary.by_classification)
                    .filter(([key]) => key !== "NORMAL")
                    .slice(0, 2)
                    .map(([key, count]) => `${key}: ${count}`)
                    .join(" · ") || "No flagged events"
                : "Summary unavailable"
            }
          />
        </div>
        {overviewLoading && (
          <p className="mt-3 flex items-center gap-2 text-xs text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
            Loading monitoring data…
          </p>
        )}
      </Card>

      <Card
        title="Data flow"
        subtitle="camera → waterline → baseline → anomaly → dashboard"
      >
        <DataFlow />
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card
          title="Recent anomaly events"
          subtitle="Newest detections across all stations"
          className="space-y-3"
        >
          <div className="flex justify-end">
            <Link href="/anomalies" className="text-xs text-reef hover:underline">
              View all events
            </Link>
          </div>
          {events.length === 0 ? (
            <p className="text-sm text-slate-400">
              No anomaly events recorded yet. Run the detector against a camera or recording.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="min-w-full text-left text-xs">
                <thead className="text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Detected</th>
                    <th className="py-2 pr-3">Station</th>
                    <th className="py-2 pr-3">Classification</th>
                    <th className="py-2 pr-3">Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {events.map((event) => (
                    <tr key={event.id}>
                      <td className="whitespace-nowrap py-2 pr-3 text-slate-600">
                        {formatDateTime(event.detected_at)}
                      </td>
                      <td className="whitespace-nowrap py-2 pr-3 text-slate-600">
                        {stationById.get(event.monitoring_station_id)?.code ??
                          `station #${event.monitoring_station_id}`}
                      </td>
                      <td className="py-2 pr-3">
                        <StatusBadge tone={eventTone(event)}>
                          {event.classification ?? event.state}
                        </StatusBadge>
                      </td>
                      <td className="max-w-[18rem] py-2 pr-3 text-slate-500">
                        {event.reason ?? event.explanation ?? "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card
          title="Latest waterline observations"
          subtitle="Most recent stored shoreline extractions"
          className="space-y-3"
        >
          <div className="flex justify-end">
            <Link href="/shoreline" className="text-xs text-reef hover:underline">
              View shoreline data
            </Link>
          </div>
          {observations.length === 0 ? (
            <p className="text-sm text-slate-400">
              No waterline observations stored yet. Start a camera stream or process a recording.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="min-w-full text-left text-xs">
                <thead className="text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Observed</th>
                    <th className="py-2 pr-3">Station</th>
                    <th className="py-2 pr-3">Camera</th>
                    <th className="py-2 pr-3">Position px</th>
                    <th className="py-2 pr-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {observations.map((observation, index) => (
                    <tr key={`${observation.camera_id}-${observation.observed_at}-${index}`}>
                      <td className="whitespace-nowrap py-2 pr-3 text-slate-600">
                        {formatDateTime(observation.observed_at)}
                      </td>
                      <td className="whitespace-nowrap py-2 pr-3 text-slate-600">
                        {observation.station_code ??
                          `station #${observation.monitoring_station_id}`}
                      </td>
                      <td className="py-2 pr-3 text-slate-600">
                        {observation.camera_code ?? `camera #${observation.camera_id}`}
                      </td>
                      <td className="py-2 pr-3">
                        {observation.shoreline_position_px !== null &&
                        observation.shoreline_position_px !== undefined
                          ? observation.shoreline_position_px.toFixed(1)
                          : "—"}
                      </td>
                      <td className="py-2 pr-3 text-slate-500">
                        {observation.extraction_status ?? "observation"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
