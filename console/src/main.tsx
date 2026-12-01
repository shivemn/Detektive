import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { http } from "./api";
import "./styles.css";

async function start() {
  // the demo build carries a recorded snapshot instead of talking to the API
  const source = import.meta.env.MODE === "demo" ? (await import("./demo")).demoSource() : http;
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App source={await source} />
    </StrictMode>,
  );
}

start();
