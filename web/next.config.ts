import type { NextConfig } from "next";

// Built to plain files in web/out, which FastAPI serves next to the API (same origin, no CORS).
const config: NextConfig = { output: "export" };

export default config;
