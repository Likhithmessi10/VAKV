import React from "react";
import type { LucideIcon } from "lucide-react";

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  unit?: string;
  icon: LucideIcon;
  trend?: string;
  color?: "indigo" | "blue" | "emerald" | "purple" | "amber" | "rose";
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  unit,
  icon: Icon,
  trend,
  color = "indigo"
}) => {
  const colorStyles = {
    indigo: "border-indigo-500/20 bg-indigo-950/10 text-indigo-400",
    blue: "border-blue-500/20 bg-blue-950/10 text-blue-400",
    emerald: "border-emerald-500/20 bg-emerald-950/10 text-emerald-400",
    purple: "border-purple-500/20 bg-purple-950/10 text-purple-400",
    amber: "border-amber-500/20 bg-amber-950/10 text-amber-400",
    rose: "border-rose-500/20 bg-rose-950/10 text-rose-400"
  };

  return (
    <div className={`p-5 rounded-2xl border ${colorStyles[color]} backdrop-blur-sm relative overflow-hidden transition-all duration-300 hover:scale-[1.02]`}>
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium text-slate-400 uppercase tracking-wider">{title}</p>
          <div className="flex items-baseline space-x-1 mt-2">
            <h3 className="text-2xl font-bold text-white tracking-tight">{value}</h3>
            {unit && <span className="text-sm font-semibold text-slate-400">{unit}</span>}
          </div>
          {subtitle && <p className="text-xs text-slate-400 mt-1">{subtitle}</p>}
        </div>

        <div className={`p-2.5 rounded-xl border ${colorStyles[color]}`}>
          <Icon className="h-5 w-5" />
        </div>
      </div>

      {trend && (
        <div className="mt-3 pt-3 border-t border-slate-800/60 flex items-center justify-between text-xs">
          <span className="text-emerald-400 font-medium">{trend}</span>
          <span className="text-slate-400">vs Baseline</span>
        </div>
      )}
    </div>
  );
};
