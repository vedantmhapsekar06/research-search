import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Evaluate } from "./Evaluate";
import { SearchPage } from "./SearchPage";
import { Study } from "./Study";
import "./styles.css";

const readRoute = () => window.location.hash.replace(/^#\/?/, "").split("?")[0];

function App() {
  const [route, setRoute] = useState(readRoute);
  useEffect(() => {
    const update = () => {
      const next = readRoute();
      setRoute((current) => {
        if (current !== next) window.scrollTo(0, 0);
        return next;
      });
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  return (
    <>
      <header className="top">
        <a className="brand" href="#/">
          Research Search
        </a>
        <nav aria-label="Main">
          <a href="#/" aria-current={route === "" ? "page" : undefined}>
            Search
          </a>
          <a href="#/evaluate" aria-current={route === "evaluate" ? "page" : undefined}>
            Evaluation
          </a>
          <a href="#/study" aria-current={route === "study" ? "page" : undefined}>
            Take the study
          </a>
        </nav>
      </header>
      {route === "evaluate" ? <Evaluate /> : route === "study" ? <Study /> : <SearchPage />}
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
