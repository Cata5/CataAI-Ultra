import type { Metadata } from "next";
import { AcademyView } from "@/features/academy/AcademyView";

export const metadata: Metadata = {
  title: "Academy · NeuralFoundry",
  description: "Explore, explain and redraft the Transformer architectures in your NeuralFoundry registry.",
};

export default function AcademyPage() {
  return <AcademyView />;
}
