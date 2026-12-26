const PATHS: Record<string, string> = {
  no_operator: "M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM4 21a8 8 0 0 1 16 0",
  phone_use: "M8 2h8a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1ZM11 18.5h2",
  fatigue: "M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5Z",
  fall: "M12 3 2 20.5h20L12 3ZM12 10v4.5M12 17.5v.1",
  door_entry: "M6 21V3h12v18M3 21h18M14.5 12v.1",
  webcam: "M3 7h11v10H3zM14 11l7-4v10l-7-4",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v4h16v-4",
  rtsp: "M4 5h16v11H4zM8 20h8M12 16v4",
  bell: "M6 10a6 6 0 0 1 12 0c0 6 2 7 2 7H4s2-1 2-7ZM10 20.5a2.2 2.2 0 0 0 4 0",
  mute: "M6 10a6 6 0 0 1 12 0c0 6 2 7 2 7H4s2-1 2-7ZM10 20.5a2.2 2.2 0 0 0 4 0M3 3l18 18",
  ok: "M4.5 12.5l5 5 10-11",
};

export function Icon({ name, size = 20 }: { name: string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={PATHS[name] ?? PATHS.fall} />
    </svg>
  );
}
