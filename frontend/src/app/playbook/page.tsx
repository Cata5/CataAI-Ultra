import type { Metadata } from "next";
import { TrainingPlaybookView } from "@/features/playbook/TrainingPlaybookView";

export const metadata: Metadata = {
  title: "Training Playbook · NeuralFoundry",
  description: "Pre-flight checks, live diagnostics, troubleshooting, and field notes for NeuralFoundry training runs.",
};

export default function PlaybookPage() {
  return <TrainingPlaybookView />;
}
