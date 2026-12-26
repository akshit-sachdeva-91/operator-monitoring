export type Level = "L1" | "L2" | "L3" | "L4";
export type Status = "open" | "acknowledged" | "resolved";

export interface AlertEvent {
  id: string;
  type: string;
  level: Level;
  camera: string;
  source_id: number | null;
  track_id: number | null;
  confidence: number;
  start_time: number; // unix seconds
  end_time: number | null;
  status: Status;
  acknowledged_at: number | null;
  created_at: number; // when the alert was raised
  snapshot: string | null;
  clip: string | null;
}

export interface Source {
  id: number;
  name: string;
  config: string;
  kind: "file" | "image" | "webcam" | "rtsp";
  status: "pending" | "running" | "done" | "error" | "stopped";
  error: string | null;
}

export interface TrackedPerson {
  track_id: number;
  fatigue: number;
  phone: boolean;
  down: boolean;
  in_workstation: boolean;
}

export interface Progress {
  seconds: number; // how long the condition has lasted
  limit: number; // when it becomes an alert
  alert: boolean;
}

export interface LiveState {
  fps: number;
  people: TrackedPerson[];
  progress: Record<string, Progress>;
  door_watched: boolean;
  door_open: boolean | null; // null = still learning how the closed door looks, or not watched
  door_must_open: boolean; // false: anyone standing at the door raises the alert
  empty_alert: boolean; // an empty workstation raises an alert
}

export type Area = [number, number][]; // corners as shares of the picture size, 0..1

export interface AreaSettings {
  door: Area | null; // null = as in the room settings
  workstation: Area | null;
  empty_alert: boolean | null;
}

/** Webcam settings, remembered in this browser, so the areas are still there the next time the webcam starts. */
export function savedSettings(): AreaSettings {
  try {
    const s = JSON.parse(localStorage.getItem("webcam") ?? "");
    return { door: s.door ?? null, workstation: s.workstation ?? null, empty_alert: s.empty_alert ?? null };
  } catch {
    return { door: null, workstation: null, empty_alert: null };
  }
}

export function saveSettings(sourceId: number, settings: AreaSettings): Promise<unknown> {
  return api(`/sources/${sourceId}/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
}

export class SignedOutError extends Error {}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const message = typeof body?.detail === "string" ? body.detail : `Request failed (${res.status})`;
    throw res.status === 401 ? new SignedOutError(message) : new Error(message);
  }
  return res.json() as Promise<T>;
}

export function post<T>(path: string, body?: unknown): Promise<T> {
  return api<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export function uploadFile(file: File, config: string): Promise<Source> {
  const form = new FormData();
  form.set("file", file);
  form.set("config", config);
  return api<Source>("/videos", { method: "POST", body: form });
}

interface CheckText {
  name: string; // short name of the check
  title: string; // what happened
  advice: string; // what to do about it
}

export const CHECKS: Record<string, CheckText> = {
  no_operator: { name: "Workstation", title: "Workstation is empty", advice: "Call the operator or send someone to the workstation." },
  phone_use: { name: "Phone use", title: "Operator is using a phone", advice: "Remind the operator to put the phone away." },
  fatigue: { name: "Fatigue", title: "Operator looks tired", advice: "Offer a break or swap the operator." },
  fall: { name: "Fall", title: "Someone has fallen", advice: "Send help to the room now." },
  door_entry: { name: "Restricted door", title: "Restricted door opened", advice: "Check who opened it and whether they are allowed there." },
};

export const checkText = (type: string): CheckText =>
  CHECKS[type] ?? { name: type, title: type, advice: "Look at the clip." };

export const LEVEL_NAMES: Record<Level, string> = { L4: "Emergency", L3: "Critical", L2: "Supervisory alert", L1: "Warning" };

export const levelText = (l: Level) => `${l} ${LEVEL_NAMES[l]}`;

export interface Rule {
  level: Level;
  duration_s: number;
  threshold?: number;
  escalate_to?: Level;
  escalate_after_s?: number; // the condition lasts this long
  escalate_unacked_s?: number; // nobody acknowledged it for this long
}
export type Rules = Record<string, Rule>;

const span = (s: number) => (s < 120 ? `${s} s` : `${s / 60} min`);

export function ruleText(type: string, r: Rule): string {
  const start = type === "door_entry" ? "Alert at once" : `Alert after ${span(r.duration_s)}`;
  if (r.escalate_unacked_s) return `${start}. ${levelText(r.escalate_to!)} if not acknowledged in ${span(r.escalate_unacked_s)}`;
  if (r.escalate_after_s) return `${start}. ${levelText(r.escalate_to!)} if it lasts over ${span(r.escalate_after_s)}`;
  return start;
}

/** "L4 Emergency in 1:20", while an open alert is on its way to a higher level. */
export function nextLevel(e: AlertEvent, r: Rule | undefined, now: number): string | null {
  if (!r?.escalate_to || e.level >= r.escalate_to) return null;
  let left: number;
  if (r.escalate_unacked_s && e.status === "open") left = e.created_at + r.escalate_unacked_s - now;
  else if (r.escalate_after_s && e.end_time === null) left = e.start_time + r.escalate_after_s - now;
  else return null;
  const s = Math.max(0, Math.ceil(left));
  return `${levelText(r.escalate_to)} in ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** Cameras and webcams, where areas can be marked on the picture. */
export const canMark = (s: Source) => s.kind === "webcam" || s.kind === "rtsp";
export const isLive = (s: Source) => s.status === "running" || s.status === "pending";
export const clock = (seconds: number) => new Date(seconds * 1000).toLocaleTimeString();
export const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** "sample_chair" -> "Sample chair" */
export function configName(name: string): string {
  if (name === "default") return "Standard (whole picture)";
  const words = name.replace(/[_-]+/g, " ");
  return words[0].toUpperCase() + words.slice(1);
}
