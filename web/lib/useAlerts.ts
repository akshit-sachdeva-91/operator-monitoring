import { useCallback, useEffect, useRef, useState } from "react";
import { checkText, levelText, type AlertEvent, type Level } from "./api";

export interface Toast {
  event: AlertEvent;
  raised: boolean; // the level went up on an alert that was already known
  at: number; // when the pop-up appeared
}

const REPEAT_MS = 10_000; // an alert sounds again while it goes on, until someone reacts
const QUIET_MS = 30_000; // people walking in and out of the door area: one sound, not one per person
const HIDE_MS = 12_000; // the pop-up of an incident that is over disappears by itself
const isUrgent = (l: Level) => l === "L3" || l === "L4";

/** Live events, plus a pop-up and a sound for each new one. */
export function useAlerts() {
  const [events, setEvents] = useState<AlertEvent[]>([]);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [connected, setConnected] = useState(true);
  const [sound, setSound] = useState(true);
  const [blocked, setBlocked] = useState(false); // browsers stay silent until the first click on the page
  const known = useRef<Map<string, Level> | null>(null);
  const sounded = useRef<Record<string, { at: number; level: Level }>>({}); // per camera and alert type
  const soundOn = useRef(true);
  const players = useRef<Record<string, HTMLAudioElement>>({});

  const play = useCallback((level: Level) => {
    if (!soundOn.current) return;
    const name = isUrgent(level) ? "urgent" : "notice";
    const audio = (players.current[name] ??= new Audio(`/sounds/${name}.wav`));
    audio.currentTime = 0;
    audio.play().then(() => setBlocked(false), (e) => { if (e.name === "NotAllowedError") setBlocked(true); });
  }, []);

  const dismiss = useCallback((id: string) => setToasts((all) => all.filter((t) => t.event.id !== id)), []);

  useEffect(() => {
    soundOn.current = localStorage.getItem("sound") !== "off";
    setSound(soundOn.current);
  }, []);

  const toggleSound = useCallback(() => {
    soundOn.current = !soundOn.current;
    localStorage.setItem("sound", soundOn.current ? "on" : "off");
    setSound(soundOn.current);
    setBlocked(false);
    play("L1"); // lets the user hear that it works
  }, [play]);

  useEffect(() => {
    const stream = new EventSource("/api/events/stream");
    stream.onopen = () => setConnected(true);
    stream.onerror = () => setConnected(false); // the browser reconnects by itself
    stream.onmessage = (m) => {
      const list = JSON.parse(m.data) as AlertEvent[];
      setEvents(list);
      const before = known.current;
      known.current = new Map(list.map((e) => [e.id, e.level]));
      if (!before) return; // alerts from before this page was opened
      const fresh = list
        .filter((e) => e.status === "open" && before.get(e.id) !== e.level)
        .map((event) => ({ event, raised: before.has(event.id), at: Date.now() }))
        .filter((f) => !f.raised || f.event.end_time === null); // over: the list shows the higher level, nothing else
      if (!fresh.length) return;
      setToasts((all) => [...fresh, ...all.filter((t) => !fresh.some((f) => f.event.id === t.event.id))].slice(0, 4));
      const worst = fresh.map((f) => f.event).sort((a, b) => b.level.localeCompare(a.level))[0];
      const loud = fresh.filter(({ event: e }) => {
        if (e.end_time !== null) return false; // already back to normal: never a sound
        const last = sounded.current[`${e.source_id} ${e.type}`];
        return !last || e.level > last.level || Date.now() - last.at > QUIET_MS;
      }).map((f) => f.event);
      if (!loud.length) return;
      for (const e of loud) sounded.current[`${e.source_id} ${e.type}`] = { at: Date.now(), level: e.level };
      play(loud.some((e) => e.level === "L4") ? "L4" : loud.some((e) => isUrgent(e.level)) ? "L3" : "L1");
      if (document.hidden && "Notification" in window && Notification.permission === "granted") {
        new Notification(checkText(worst.type).title, { body: `${levelText(worst.level)} · ${worst.camera}`, tag: worst.id });
      }
    };
    return () => stream.close();
  }, [play]);

  const current = (t: Toast) => events.find((e) => e.id === t.event.id);
  // Someone reacted in the list, or on another computer: the pop-up has done its job.
  const visible = toasts.filter((t) => current(t)?.status === "open");

  // Back to normal: nobody has to acknowledge anything to make the pop-up go away.
  const temporary = visible.filter((t) => current(t)?.end_time !== null)
    .map((t) => `${t.event.id} ${t.at}`).join();
  useEffect(() => {
    if (!temporary) return;
    const timer = setInterval(() => {
      for (const [id, at] of temporary.split(",").map((x) => x.split(" "))) if (Date.now() - Number(at) > HIDE_MS) dismiss(id);
    }, 500);
    return () => clearInterval(timer);
  }, [temporary, dismiss]);

  // Only while it is still going on, and not in an old tab that lost the server.
  const active = connected
    ? visible.map(current).filter((e) => e?.end_time === null).map((e) => e!.level).sort().pop() ?? null
    : null; // the highest level that is happening now
  useEffect(() => {
    if (!active) {
      Object.values(players.current).forEach((audio) => audio.pause()); // back to green: silent at once
      return;
    }
    const timer = setInterval(() => play(active), REPEAT_MS);
    return () => clearInterval(timer);
  }, [active, play]);

  return { events, toasts: visible, dismiss, connected, sound, toggleSound, blocked };
}
