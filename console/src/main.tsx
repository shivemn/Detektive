import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { http } from "./api";
import { keepDecisionsHere } from "./local";
import type { Source } from "./types";
import "./styles.css";

/// A read-only API (the public demo) gets decisions kept in the browser.
async function live(): Promise<Source> {
  try {
    return (await http.overview()).read_only ? keepDecisionsHere(http) : http;
  } catch {
    return http; // the console shows the error itself
  }
}

async function start() {
  // the demo build carries a recorded snapshot instead of talking to the API
  const source = import.meta.env.MODE === "demo" ? (await import("./demo")).demoSource() : live();
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App source={await source} />
    </StrictMode>,
  );
}

start();
