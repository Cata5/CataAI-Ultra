"use client";

import type { NormalizedArchitecture } from "../architecture";
import type { ExplanationLevel } from "../content";
import type { AcademyTab } from "../types";
import { ModelStudio } from "./ModelStudio";

interface OverviewViewProps {
  arch: NormalizedArchitecture;
  level: ExplanationLevel;
  compareIds: string[];
  onNavigate: (tab: AcademyTab) => void;
  onOpenLab: (arch: NormalizedArchitecture) => void;
  onOpenLibrary: () => void;
  onToggleCompare: (id: string) => void;
}

export function OverviewView(props: OverviewViewProps) {
  return <ModelStudio {...props} />;
}
