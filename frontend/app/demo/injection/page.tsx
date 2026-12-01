"use client";

import Link from "next/link";

import { DemoInjectionView } from "@/features/demo/DemoInjectionView";
import { useDebugMode } from "@/lib/settings";

export default function DemoInjectionPage() {
  const [debugMode] = useDebugMode();
  const serverEnabled = process.env.NEXT_PUBLIC_DEMO_INJECTION_ENABLED === "true";

  if (!debugMode) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
        Debug mode is off. Enable it in{" "}
        <Link href="/settings" className="font-medium text-reef underline">
          Settings
        </Link>{" "}
        to open the injection demo.
      </div>
    );
  }

  if (!serverEnabled) {
    return (
      <div className="rounded-xl border border-amber-200 bg-amber-50 p-6 text-sm text-amber-800">
        The injection demo API is disabled on this server. Set{" "}
        <code className="rounded bg-white px-1 py-0.5">DEMO_INJECTION_ENABLED=true</code> and{" "}
        <code className="rounded bg-white px-1 py-0.5">
          NEXT_PUBLIC_DEMO_INJECTION_ENABLED=true
        </code>
        , then rebuild the frontend.
      </div>
    );
  }

  return <DemoInjectionView />;
}
