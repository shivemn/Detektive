import { useEffect, useRef } from "react";
import cytoscape from "cytoscape";
import type { Core, ElementDefinition } from "cytoscape";
import { account, inrShort, short } from "../format";
import { layout } from "../layout";
import type { AlertView, Graph } from "../types";

interface Props {
  graph: Graph;
  alert: AlertView;
  /// Payments to show strongly while a reason is hovered.
  highlight: Set<number> | null;
  theme: string;
  onAccount: (id: number) => void;
}

interface Bundle {
  src: number;
  dst: number;
  pattern: boolean;
  alert: boolean;
  txs: number[];
  inr: number;
  first: number;
}

/// Payments between the same two accounts drawn as one line, labelled with
/// how many there were and their total; the alerted payment always alone.
function bundles(g: Graph): Bundle[] {
  const out = new Map<string, Bundle>();
  for (const e of [...g.edges].sort((a, b) => a.ts - b.ts || a.tx_id - b.tx_id)) {
    const key = e.alert ? `alert` : `${e.src}>${e.dst}>${e.pattern}`;
    const b = out.get(key);
    if (b) {
      b.txs.push(e.tx_id);
      b.inr += e.amount_inr ?? 0;
    } else {
      out.set(key, {
        src: e.src,
        dst: e.dst,
        pattern: e.pattern,
        alert: e.alert,
        txs: [e.tx_id],
        inr: e.amount_inr ?? 0,
        first: e.ts,
      });
    }
  }
  return [...out.values()];
}

/// More payments in the pattern than this, and their labels show only when
/// pointed at: a fan of twenty labels on top of each other reads as none.
const LABELLED = 8;

function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/// The payments around an alert, money moving left to right. The ones that
/// make up its pattern are drawn strong and labelled with amount and time
/// (or, for several between the same two accounts, how many and their
/// total); the rest are faded. Click an account to open it.
export function CaseGraph({ graph, alert, highlight, theme, onAccount }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const cy = useRef<Core | null>(null);
  const opened = useRef(onAccount);
  opened.current = onAccount;

  useEffect(() => {
    if (!box.current) return;
    const pos = layout(graph, alert);
    const hue = css(`--p-${alert.pattern}`) || css("--p-none");
    const all = bundles(graph);
    const quiet = all.filter((b) => b.pattern && !b.alert).length > LABELLED;
    // a large pattern is drawn zoomed out; text is scaled back up by this
    // much so it stays readable, whatever the zoom
    let k = 1;
    const px = (size: number) => () => size * k;
    const elements: ElementDefinition[] = [
      ...graph.nodes.map((n) => ({
        data: { id: `a${n.id}`, account: n.id, label: account(n.id), role: n.role },
        position: pos.get(n.id),
        classes: n.role,
      })),
      ...all.map((b) => ({
        data: {
          id: `p${b.txs[0]}`,
          txs: b.txs,
          source: `a${b.src}`,
          target: `a${b.dst}`,
          label:
            b.txs.length === 1
              ? `${inrShort(b.inr)} · ${short(b.first)}`
              : `${b.txs.length}× · ${inrShort(b.inr)}`,
          width: b.pattern ? 2.6 + Math.min(3, Math.log2(b.txs.length)) : 1.2,
        },
        classes: [b.alert ? "alert" : "", b.pattern ? "pattern" : "faded", quiet && !b.alert ? "quiet" : ""].join(" "),
      })),
    ];
    const ink = css("--ink");
    const ink2 = css("--ink-2");
    const line = css("--line-strong");
    const panel = css("--panel");

    const instance = cytoscape({
      container: box.current,
      elements,
      layout: { name: "preset", fit: true, padding: 48 },
      minZoom: 0.2,
      maxZoom: 3,
      style: [
        {
          selector: "node",
          style: {
            "background-color": panel,
            "border-width": 1.5,
            "border-color": line,
            width: 18,
            height: 18,
            label: "data(label)",
            "font-family": "ui-monospace, Menlo, Consolas, monospace",
            "font-size": px(11),
            color: ink2,
            "text-valign": "bottom",
            "text-margin-y": 4,
          },
        },
        {
          selector: "node.sender, node.receiver, node.ring",
          style: {
            width: 26,
            height: 26,
            "border-width": 3,
            "border-color": hue,
            color: ink,
            "font-size": px(12.5),
            "font-weight": "bold",
          },
        },
        { selector: "node.receiver", style: { "background-color": hue } },
        {
          selector: "edge",
          style: {
            "curve-style": "bezier",
            "control-point-step-size": 26,
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.9,
            width: 1.2,
            "line-color": line,
            "target-arrow-color": line,
            opacity: 0.55,
          },
        },
        {
          selector: "edge.pattern",
          style: {
            width: "data(width)",
            "line-color": hue,
            "target-arrow-color": hue,
            opacity: 1,
            label: "data(label)",
            "font-size": px(11.5),
            "font-family": "ui-monospace, Menlo, Consolas, monospace",
            color: ink,
            "text-background-color": panel,
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            "text-rotation": "autorotate",
          },
        },
        {
          selector: "edge.alert",
          style: {
            width: 4.5,
            "line-color": ink,
            "target-arrow-color": ink,
            "z-index": 10,
            label: "data(label)",
            "font-weight": "bold",
          },
        },
        { selector: "edge.pattern.quiet", style: { label: "" } },
        { selector: "edge.dim", style: { opacity: 0.12, label: "" } },
        { selector: "node.dim", style: { opacity: 0.3 } },
        {
          selector: "edge.hit",
          style: {
            opacity: 1,
            width: 3.4,
            label: "data(label)",
            "font-size": px(11.5),
            "font-family": "ui-monospace, Menlo, Consolas, monospace",
            color: ink,
            "text-background-color": panel,
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            "text-rotation": "autorotate",
            "z-index": 20,
          },
        },
        {
          selector: "edge.hover",
          style: {
            opacity: 1,
            label: "data(label)",
            "font-size": px(11.5),
            "font-family": "ui-monospace, Menlo, Consolas, monospace",
            color: ink,
            "text-background-color": panel,
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            "text-rotation": "autorotate",
            "z-index": 30,
          },
        },
      ],
    });
    // fit the picture to the box, but do not blow a small pattern up past
    // life size
    const fit = () => {
      instance.resize();
      instance.fit(undefined, 48);
      if (instance.zoom() > 1.4) {
        instance.zoom(1.4);
        instance.center();
      }
    };
    fit();
    // the box can change size, or be hidden when drawn (on a phone, the
    // alert is drawn behind the queue): fit again once it has a size
    const box_ = box.current;
    let seen = "";
    const resized = new ResizeObserver(() => {
      const size = `${box_.clientWidth}x${box_.clientHeight}`;
      if (box_.clientWidth === 0 || size === seen) return;
      seen = size;
      fit();
    });
    resized.observe(box_);
    let pending = 0;
    const rescale = () => {
      k = 1 / Math.min(1, Math.max(instance.zoom(), 0.3));
      instance.style().update();
    };
    rescale();
    instance.on("zoom", () => {
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(rescale);
    });
    instance.on("tap", "node", (evt) => opened.current(evt.target.data("account")));
    instance.on("mouseover", "edge", (evt) => evt.target.addClass("hover"));
    instance.on("mouseout", "edge", (evt) => evt.target.removeClass("hover"));
    // no pointer to rest on a touch screen: a tap shows a payment's label
    instance.on("tap", "edge", (evt) => evt.target.toggleClass("hover"));
    cy.current = instance;
    return () => {
      resized.disconnect();
      cancelAnimationFrame(pending);
      instance.destroy();
      cy.current = null;
    };
  }, [graph, alert, theme]);

  useEffect(() => {
    const c = cy.current;
    if (!c) return;
    c.batch(() => {
      c.elements().removeClass("dim hit");
      if (!highlight || highlight.size === 0) return;
      c.edges().forEach((e) => {
        const txs: number[] = e.data("txs");
        e.addClass(txs.some((t) => highlight.has(t)) ? "hit" : "dim");
      });
      const ends = new Set<string>();
      c.edges(".hit").forEach((e) => {
        ends.add(e.data("source"));
        ends.add(e.data("target"));
      });
      c.nodes().forEach((n) => {
        if (!ends.has(n.id())) n.addClass("dim");
      });
    });
  }, [highlight, graph, alert, theme]);

  return <div className="graph" ref={box} role="img" aria-label="Payments around the alert, in time order" />;
}
