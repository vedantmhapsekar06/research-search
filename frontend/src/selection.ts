import { useSyncExternalStore } from "react";
import { byline, type Paper } from "./api";

/** Papers picked for comparison or for the assistant. Kept in this browser between visits. */
export interface Picked {
  id: string;
  title: string;
  byline: string;
}
export const MAX_PICKED = 8;
const KEY = "selected-papers";

function load(): Picked[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    if (!Array.isArray(saved)) return [];
    return saved.filter((p) => [p?.id, p?.title, p?.byline].every((x) => typeof x === "string")).slice(0, MAX_PICKED);
  } catch {
    return [];
  }
}

let picked = load();
const listeners = new Set<() => void>();

function set(next: Picked[]) {
  picked = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Private browsing can refuse storage; the selection then lasts until the page closes.
  }
  listeners.forEach((changed) => changed());
}

export const selection = {
  toggle(paper: Pick<Paper, "id" | "title" | "authors" | "author_count" | "year">) {
    if (picked.some((p) => p.id === paper.id)) selection.remove(paper.id);
    else if (picked.length < MAX_PICKED) set([...picked, { id: paper.id, title: paper.title, byline: byline(paper) }]);
  },
  remove: (id: string) => set(picked.filter((p) => p.id !== id)),
  clear: () => set([]),
};

export const useSelection = () =>
  useSyncExternalStore(
    (changed) => {
      listeners.add(changed);
      return () => listeners.delete(changed);
    },
    () => picked,
  );
