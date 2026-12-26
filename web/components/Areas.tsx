import { useEffect, useState, type PointerEvent, type RefObject } from "react";
import { api, errorText, saveSettings, type Area, type AreaSettings, type Source } from "@/lib/api";

type Zone = "door" | "workstation";
const NAMES: Record<Zone, string> = { door: "restricted door", workstation: "seat area" };
type Point = [number, number];
const WHOLE: Area = [[0, 0], [1, 0], [1, 1], [0, 1]];

interface Props {
  source: Source;
  emptyAlert: boolean; // whether an empty workstation raises an alert at the moment
  picture: RefObject<HTMLImageElement | null>;
}

/** Draw the restricted door and the seat directly on the picture, and switch the empty-workstation alert on or off. */
export function Areas({ source, emptyAlert, picture }: Props) {
  const [settings, setSettings] = useState<AreaSettings | null>(null); // null until loaded
  const [drawing, setDrawing] = useState<Zone | null>(null);
  const [from, setFrom] = useState<Point | null>(null);
  const [to, setTo] = useState<Point | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<AreaSettings>(`/sources/${source.id}/settings`).then(setSettings, (e) => setError(errorText(e)));
  }, [source.id]);

  useEffect(() => {
    if (!drawing) return;
    const cancel = (e: KeyboardEvent) => { if (e.key === "Escape") setDrawing(null); };
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [drawing]);

  function change(next: AreaSettings) {
    setSettings(next);
    if (source.kind === "webcam") localStorage.setItem("webcam", JSON.stringify(next)); // for its next start
    saveSettings(source.id, next).then(() => setError(""), (e) => setError(errorText(e)));
  }

  /** The visible picture inside its frame; there are black bars unless the camera is 16:9. */
  function visible() {
    const img = picture.current!;
    const ratio = (img.naturalWidth || 16) / (img.naturalHeight || 9);
    const width = Math.min(img.clientWidth, img.clientHeight * ratio);
    const height = width / ratio;
    return { left: (img.clientWidth - width) / 2, top: (img.clientHeight - height) / 2, width, height };
  }

  function point(e: PointerEvent): Point {
    const box = picture.current!.getBoundingClientRect();
    const v = visible();
    const share = (x: number) => Math.min(1, Math.max(0, x));
    return [share((e.clientX - box.left - v.left) / v.width), share((e.clientY - box.top - v.top) / v.height)];
  }

  function finish(e: PointerEvent) {
    if (!from || !drawing || !settings) return;
    const end = point(e);
    const [x1, x2] = [Math.min(from[0], end[0]), Math.max(from[0], end[0])];
    const [y1, y2] = [Math.min(from[1], end[1]), Math.max(from[1], end[1])];
    setFrom(null);
    setTo(null);
    if (x2 - x1 < 0.03 || y2 - y1 < 0.03) return; // a click, not a drag: keep waiting
    const area: Area = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
    setDrawing(null);
    change({ ...settings, [drawing]: area });
  }

  if (!settings) return error ? <p className="error" role="alert">{error}</p> : null;
  const v = from && to ? visible() : null;
  return (
    <>
      {drawing && (
        <div className="draw" onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); setFrom(point(e)); setTo(point(e)); }}
          onPointerMove={(e) => from && setTo(point(e))} onPointerUp={finish} onPointerCancel={() => { setFrom(null); setTo(null); }}>
          {!from && <p>Hold the mouse button and drag a box around the {NAMES[drawing]}. Esc cancels.</p>}
          {v && from && to && (
            <i className={drawing} style={{
              left: v.left + Math.min(from[0], to[0]) * v.width, top: v.top + Math.min(from[1], to[1]) * v.height,
              width: Math.abs(to[0] - from[0]) * v.width, height: Math.abs(to[1] - from[1]) * v.height,
            }} />
          )}
        </div>
      )}
      <div className="areas">
        <button aria-pressed={drawing === "door"} onClick={() => setDrawing(drawing === "door" ? null : "door")}>
          {settings.door ? "Move the restricted door" : "Mark the restricted door"}
        </button>
        {settings.door && <button onClick={() => change({ ...settings, door: null })}>Remove door</button>}
        <button aria-pressed={drawing === "workstation"} onClick={() => setDrawing(drawing === "workstation" ? null : "workstation")}>Mark the seat area</button>
        {settings.workstation && <button onClick={() => change({ ...settings, workstation: WHOLE })}>Use the whole picture</button>}
        <span className="spacer" />
        <label className="inline">
          <input type="checkbox" checked={settings.empty_alert ?? emptyAlert} onChange={(e) => change({ ...settings, empty_alert: e.target.checked })} />
          Alert when the workstation is empty
        </label>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </>
  );
}
