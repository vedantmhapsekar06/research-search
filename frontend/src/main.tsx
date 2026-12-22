import { Component, type ReactNode, StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { AssistantPage } from "./AssistantPage";
import { ComparePage } from "./ComparePage";
import { DashboardPage } from "./DashboardPage";
import { PaperPage } from "./PaperPage";
import { SelectionBar } from "./parts";
import { currentSearch, keepSearch, useRoute } from "./router";
import { SearchPage } from "./SearchPage";
import "./styles.css";

const PAGES = [
  ["", "Dashboard"],
  ["search", "Search"],
  ["compare", "Compare"],
  ["assistant", "Assistant"],
] as const;

/** One broken page shows a way out instead of a blank screen, and the menu keeps working. */
class Boundary extends Component<{ children: ReactNode }, { broken: boolean }> {
  state = { broken: false };
  static getDerivedStateFromError() {
    return { broken: true };
  }
  render() {
    if (!this.state.broken) return this.props.children;
    return (
      <main className="page">
        <h1>This page stopped working</h1>
        <p>Your selected papers are saved.</p>
        <button className="primary" onClick={() => window.location.reload()}>
          Reload
        </button>
      </main>
    );
  }
}

function App() {
  const { page, id, params } = useRoute();
  useEffect(() => {
    // The braces matter: newer browsers return a promise here, and React would call it as a cleanup.
    window.scrollTo(0, 0);
  }, [page, id]);
  const question = params.get("q") ?? "";
  if (page === "search" && question) keepSearch(window.location.hash);
  return (
    <>
      <header className="top">
        <a className="brand" href="#/">
          Research Search
        </a>
        <nav aria-label="Main">
          {PAGES.map(([path, name]) => (
            <a key={path} href={path === "search" ? currentSearch() : `#/${path}`} aria-current={page === path ? "page" : undefined}>
              {name}
            </a>
          ))}
        </nav>
      </header>
      <Boundary key={`${page}/${id}`}>
      {page === "search" ? (
        <SearchPage />
      ) : page === "paper" ? (
        <PaperPage key={id} id={id} question={question} />
      ) : page === "compare" ? (
        <ComparePage />
      ) : page === "assistant" ? (
        <AssistantPage />
      ) : (
        <DashboardPage />
      )}
      </Boundary>
      {page !== "compare" && page !== "assistant" && <SelectionBar />}
      <footer className="quiet">
        <p>
          Papers come from <a href="https://openalex.org">OpenAlex</a> and <a href="https://arxiv.org">arXiv</a>. Thank you to
          arXiv for use of its open access interoperability.
        </p>
        <p>
          Recent searches are kept for 90 days with an anonymous cookie; you can clear them on the dashboard. Questions and
          paper text are sent to Groq to write the AI parts, so leave out personal details.
        </p>
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
