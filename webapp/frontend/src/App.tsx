import { lazy, Suspense, type ReactNode } from "react";
import { createBrowserRouter, Navigate } from "react-router";
import { AppLayout } from "./components/layout/AppLayout";
import { SkeletonRows } from "./components/ui/skeleton";
import Home from "./pages/Home";
import NotFound from "./pages/NotFound";

const NewAnalysis = lazy(() => import("./pages/NewAnalysis"));
const Analyses = lazy(() => import("./pages/Analyses"));
const Compare = lazy(() => import("./pages/Compare"));
const Research = lazy(() => import("./pages/Research"));
const About = lazy(() => import("./pages/About"));
const AnalysisPage = lazy(() => import("./pages/analysis/AnalysisPage"));
const OverviewTab = lazy(() => import("./pages/analysis/OverviewTab"));
const FilesTab = lazy(() => import("./pages/analysis/FilesTab"));
const MapTab = lazy(() => import("./pages/analysis/MapTab"));
const ModelTab = lazy(() => import("./pages/analysis/ModelTab"));
const BacktestTab = lazy(() => import("./pages/analysis/BacktestTab"));
const ExportTab = lazy(() => import("./pages/analysis/ExportTab"));

function Page({ children }: { children: ReactNode }) {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-6xl p-6">
          <SkeletonRows rows={8} />
        </div>
      }
    >
      {children}
    </Suspense>
  );
}

export const router = createBrowserRouter([
  {
    path: "/",
    element: <AppLayout />,
    children: [
      { index: true, element: <Home /> },
      { path: "new", element: <Page><NewAnalysis /></Page> },
      { path: "analyses", element: <Page><Analyses /></Page> },
      { path: "compare", element: <Page><Compare /></Page> },
      { path: "research", element: <Page><Research /></Page> },
      { path: "about", element: <Page><About /></Page> },
      {
        path: "a/:id",
        element: <Page><AnalysisPage /></Page>,
        children: [
          { index: true, element: <Navigate to="overview" replace /> },
          { path: "overview", element: <Page><OverviewTab /></Page> },
          { path: "files", element: <Page><FilesTab /></Page> },
          { path: "map", element: <Page><MapTab /></Page> },
          { path: "model", element: <Page><ModelTab /></Page> },
          { path: "backtest", element: <Page><BacktestTab /></Page> },
          { path: "export", element: <Page><ExportTab /></Page> },
        ],
      },
      { path: "*", element: <NotFound /> },
    ],
  },
]);
