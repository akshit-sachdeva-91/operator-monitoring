import { useEffect, useRef } from "react";
import { Areas } from "./Areas";
import { canMark, isLive, type AlertEvent, type LiveState, type Source } from "@/lib/api";

const KIND = { file: "Video", image: "Photo", webcam: "Webcam", rtsp: "Live camera" };

function statusText(source: Source, state: LiveState | null, alerts: number): string {
  if (source.status === "error") return "Could not be checked";
  if (isLive(source)) return state?.fps ? (source.kind === "image" ? "Checking the photo…" : `Watching live · ${state.fps} fps`) : "Starting…";
  const end = source.status === "stopped" ? "Stopped" : "Finished";
  return `${end} · ${alerts ? `${alerts} ${alerts === 1 ? "alert" : "alerts"} found` : "nothing found"}`;
}

interface Props {
  source: Source;
  state: LiveState | null;
  events: AlertEvent[]; // alerts of this source
  onStop: () => void;
}

export function LiveView({ source, state, events, onStop }: Props) {
  const { id } = source;
  const live = isLive(source);
  const picture = useRef<HTMLImageElement>(null);

  useEffect(() => {
    const img = picture.current;
    return () => { if (img) img.src = ""; }; // a removed image would keep its live connection open
  }, [id]);

  const people = state?.people.length ?? 0;
  const starting = live && !state?.fps && !source.error;
  return (
    <section className="panel live">
      <div className="live-head">
        <h2>{source.name}</h2>
        <span className="muted">{KIND[source.kind]} · {statusText(source, state, events.length)}</span>
        {live && !!state?.fps && <span className="people">{people} {people === 1 ? "person" : "people"} in view</span>}
        <span className="spacer" />
        {live && <button onClick={onStop}>Stop</button>}
      </div>
      {source.error && <p className="error" role="alert">{source.error}</p>}
      <div className="screen">
        <img key={id} ref={picture} src={`/api/sources/${id}/live.mjpg`} alt={`Picture from ${source.name}`} />
        {starting && <p className="starting"><i className="spinner" /> Loading the models. The picture appears in about 10 seconds.</p>}
        {live && !starting && canMark(source) && <Areas key={`areas-${id}`} source={source} emptyAlert={state?.empty_alert ?? true} picture={picture} />}
      </div>
      <p className="legend muted">
        <i className="key ok" /> Person <i className="key warn" /> Phone or tired <i className="key bad" /> Person down
        <i className="key seat" /> Workstation area {state?.door_watched && <><i className="key door" /> Restricted door</>}
      </p>
    </section>
  );
}
