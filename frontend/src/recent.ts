import { useSyncExternalStore } from "react";

/** Searches made in this browser, newest first. They stay here and are never kept on the server. */
export interface Recent {
  question: string;
  link: string;
  at: number;
}
const KEY = "recent-searches";
const SHOWN = 10;

function load(): Recent[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    if (!Array.isArray(saved)) return [];
    return saved
      .filter((r) => typeof r?.question === "string" && String(r?.link).startsWith("#/search?") && typeof r?.at === "number")
      .slice(0, SHOWN);
  } catch {
    return [];
  }
}

let recent = load();
const listeners = new Set<() => void>();

function set(next: Recent[]) {
  recent = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Storage is blocked; the list then lasts until the page closes.
  }
  listeners.forEach((changed) => changed());
}

export const addRecent = (question: string, link: string) =>
  set([{ question, link, at: Date.now() }, ...recent.filter((r) => r.question !== question)].slice(0, SHOWN));

export const clearRecent = () => set([]);

export const useRecent = () =>
  useSyncExternalStore(
    (changed) => {
      listeners.add(changed);
      return () => listeners.delete(changed);
    },
    () => recent,
  );
