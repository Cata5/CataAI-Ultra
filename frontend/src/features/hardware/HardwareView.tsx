"use client";

import React from "react";
import { useHardwareTelemetry } from "@/hooks/useHardwareTelemetry";
import { TelemetryCard } from "@/components/ui/TelemetryCard";
import { Button } from "@/components/ui/Button";
import {
  Cpu,
  Zap,
  Gauge,
  Thermometer,
  Layers,
  HardDrive,
  RefreshCw,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Activity,
  Shield,
} from "lucide-react";
import { cn } from "@/lib/utils";

export const HardwareView: React.FC = () => {
  const { telemetry, isLoading, error, refresh } = useHardwareTelemetry(2000);

  const deviceName = telemetry?.device_name || "Waiting for device telemetry…";
  const vramUsedRaw = telemetry?.used_vram_mb ?? telemetry?.memory_used_mb;
  const vramTotalRaw = telemetry?.total_vram_mb ?? telemetry?.memory_total_mb;
  const vramUsedMb = vramUsedRaw != null ? Math.round(vramUsedRaw) : null;
  const vramTotalMb = vramTotalRaw != null ? Math.round(vramTotalRaw) : null;
  const vramFreeMb = vramTotalMb != null && vramUsedMb != null ? Math.max(0, vramTotalMb - vramUsedMb) : null;
  const vramPercent =
    vramTotalMb != null && vramUsedMb != null && vramTotalMb > 0
      ? Math.round((vramUsedMb / vramTotalMb) * 100)
      : null;

  const temp = telemetry?.temperature_c != null ? Math.round(telemetry.temperature_c) : null;
  const tempWarn = temp != null && temp >= 80;

  const gpuUtil = telemetry?.gpu_utilization_pct ?? telemetry?.gpu_util_percent;
  const powerW = telemetry?.power_draw_w ?? telemetry?.power_draw_watts;
  const powerLimitW = telemetry?.power_limit_w ?? telemetry?.power_limit_watts;

  const smClock = telemetry?.sm_clock_mhz;
  const memClock = telemetry?.memory_clock_mhz ?? telemetry?.mem_clock_mhz;

  const ramTotalMb = telemetry?.system_ram_total_mb ?? null;
  const ramFreeMb = telemetry?.system_ram_free_mb ?? null;
  const ramUsedMb =
    telemetry?.system_ram_used_mb ??
    (ramTotalMb != null && ramFreeMb != null ? Math.max(0, ramTotalMb - ramFreeMb) : null);
  const ramUsedGb =
    telemetry?.system_ram_used_gb ??
    (ramUsedMb != null ? (ramUsedMb / 1024).toFixed(1) : null);
  const ramTotalGb =
    telemetry?.system_ram_total_gb ??
    (ramTotalMb != null ? (ramTotalMb / 1024).toFixed(1) : null);
  const cudaBuild = telemetry?.cuda_version;
  const backendLabel = telemetry?.cuda_available
    ? `CUDA ${cudaBuild || telemetry?.compute_capability || "available"}`
    : `CPU only${cudaBuild ? ` (CUDA ${cudaBuild} build)` : ""}`;

  const capability = (available: boolean | undefined, label: string) =>
    available ? (
      <span className="text-[#4ade80] flex items-center gap-1 font-semibold">
        <CheckCircle2 className="w-3 h-3" /> {label}
      </span>
    ) : (
      <span className="text-[#737373] flex items-center gap-1 font-semibold">
        <XCircle className="w-3 h-3" /> Not available
      </span>
    );

  return (
    <div className="space-y-4 font-mono text-xs">
      {/* Top Banner */}
      <div className="panel p-3.5 bg-[#202020] border-[#333333] flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <Cpu className="w-5 h-5 text-[#A3A3A3]" />
          <div>
            <h3 className="font-semibold text-[#F2F2F2] uppercase tracking-wider text-xs">
              HARDWARE TELEMETRY & RUNTIME CAPABILITIES
            </h3>
            <p className="text-[11px] text-[#737373]">
              {telemetry?.cuda_available
                ? "Direct NVML kernel telemetry, refreshed every 2 seconds"
                : "CPU runtime telemetry — no CUDA device is currently available"}
            </p>
          </div>
        </div>

        <Button
          variant="secondary"
          size="sm"
          onClick={() => void refresh()}
          loading={isLoading}
          icon={<RefreshCw className="w-3.5 h-3.5" />}
        >
          Refresh Telemetry
        </Button>
      </div>

      {error && (
        <div className="p-3 rounded bg-[#f87171]/10 border border-[#f87171]/30 text-[#f87171] flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>Telemetry degraded: {error}</span>
        </div>
      )}

      {/* Main Hardware Telemetry Card */}
      <TelemetryCard telemetry={telemetry} error={error} isLoading={isLoading} />

      {/* Detailed Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
        {/* Core & Clocks */}
        <div className="panel p-3 bg-[#202020] border-[#333333] space-y-2">
          <div className="text-[10px] text-[#737373] uppercase font-medium flex items-center justify-between">
            <span>Clock Frequencies</span>
            <Gauge className="w-3.5 h-3.5 text-[#A3A3A3]" />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">SM Core Clock:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {smClock != null && smClock > 0 ? `${smClock} MHz` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Memory Clock:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {memClock != null && memClock > 0 ? `${memClock} MHz` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Core Compute:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {gpuUtil != null ? `${Math.round(gpuUtil)}%` : "—"}
              </span>
            </div>
          </div>
        </div>

        {/* Thermals & Power */}
        <div className="panel p-3 bg-[#202020] border-[#333333] space-y-2">
          <div className="text-[10px] text-[#737373] uppercase font-medium flex items-center justify-between">
            <span>Thermal & Power</span>
            <Thermometer className="w-3.5 h-3.5 text-[#A3A3A3]" />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">GPU Temperature:</span>
              <span
                className={cn(
                  "font-semibold font-mono-num",
                  tempWarn ? "text-[#facc15]" : "text-[#4ade80]"
                )}
              >
                {temp != null && temp > 0 ? `${temp}°C` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Power Draw:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {powerW != null && powerW > 0 ? `${powerW.toFixed(1)} W` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Power Ceiling:</span>
              <span className="font-semibold font-mono-num text-[#737373]">
                {powerLimitW != null && powerLimitW > 0 ? `${powerLimitW.toFixed(0)} W` : "—"}
              </span>
            </div>
          </div>
        </div>

        {/* VRAM Breakdown */}
        <div className="panel p-3 bg-[#202020] border-[#333333] space-y-2">
          <div className="text-[10px] text-[#737373] uppercase font-medium flex items-center justify-between">
            <span>VRAM Allocation</span>
            <Layers className="w-3.5 h-3.5 text-[#A3A3A3]" />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Active VRAM:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {vramUsedMb != null && vramPercent != null ? `${vramUsedMb} MB (${vramPercent}%)` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Available Headroom:</span>
              <span className="font-semibold font-mono-num text-[#4ade80]">
                {vramFreeMb != null ? `${vramFreeMb} MB` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Total Capacity:</span>
              <span className="font-semibold font-mono-num text-[#737373]">
                {vramTotalMb != null ? `${vramTotalMb} MB` : "—"}
              </span>
            </div>
          </div>
        </div>

        {/* Host Memory & Platform */}
        <div className="panel p-3 bg-[#202020] border-[#333333] space-y-2">
          <div className="text-[10px] text-[#737373] uppercase font-medium flex items-center justify-between">
            <span>Host Memory</span>
            <HardDrive className="w-3.5 h-3.5 text-[#A3A3A3]" />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">System RAM:</span>
              <span className="font-semibold font-mono-num text-[#F2F2F2]">
                {ramUsedGb != null && ramTotalGb != null ? `${ramUsedGb} / ${ramTotalGb} GB` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">Compute Backend:</span>
              <span className="font-semibold text-[#F2F2F2]">{backendLabel}</span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#A3A3A3]">PyTorch Build:</span>
              <span className="font-semibold text-[#737373]">
                {telemetry?.torch_version || "—"}
                {telemetry?.cpu_threads ? ` · ${telemetry.cpu_threads} CPU threads` : ""}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Driver & Kernel Support Strip */}
      <div className="panel p-3.5 bg-[#202020] border-[#333333] space-y-2">
        <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wide flex items-center gap-1.5">
          <Shield className="w-3.5 h-3.5 text-[#A3A3A3]" /> Acceleration Stack Status
        </h4>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
          <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between">
            <span className="text-[#A3A3A3]">NVML Telemetry:</span>
            {capability(telemetry?.cuda_available, "Active")}
          </div>
          <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between">
            <span className="text-[#A3A3A3]">FlashAttention-2:</span>
            {capability(telemetry?.flash_attention_available, "Installed")}
          </div>
          <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between">
            <span className="text-[#A3A3A3]">Fused Cross-Entropy:</span>
            {capability(telemetry?.liger_kernel_available, "Liger installed")}
          </div>
          <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between">
            <span className="text-[#A3A3A3]">Optimizer Engine:</span>
            {capability(telemetry?.muon_available, "Muon + AdamW")}
          </div>
        </div>
      </div>
    </div>
  );
};
