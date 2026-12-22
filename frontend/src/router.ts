import { useSyncExternalStore } from "react";

const subscribe = (changed: () => void) => {
  window.addEventListener("hashchange", changed);
  return () => window.removeEventListener("hashchange", changed);
};

/** The page and its parameters, both kept in the part of the address after "#". */
export function readRoute() {
  const [path, query = ""] = window.location.hash.replace(/^#\/?/, "").split("?");
  const params = new URLSearchParams(query);
  const [page, id = ""] = path.split("/");
  // Links made before search had its own page were "#/?q=…".
  return { page: page || (params.has("q") ? "search" : ""), id: decodeURIComponent(id), params };
}

export function useRoute() {
  useSyncExternalStore(subscribe, () => window.location.hash);
  return readRoute();
}

const LAST_SEARCH = "last-search";
let lastSearch = "";
try {
  lastSearch = sessionStorage.getItem(LAST_SEARCH) ?? "";
} catch {
  // Storage is blocked: the search is still kept until the page is reloaded.
}

/** The search the reader is working on, so other pages can lead back to it. Empty once they clear it. */
export function keepSearch(link: string) {
  if (link === lastSearch) return;
  lastSearch = link;
  try {
    sessionStorage.setItem(LAST_SEARCH, link);
  } catch {
    // As above.
  }
}

export const currentSearch = () => lastSearch || "#/search";

export const paperLink = (id: string, question?: string) =>
  `#/paper/${encodeURIComponent(id)}${question ? `?${new URLSearchParams({ q: question })}` : ""}`;
