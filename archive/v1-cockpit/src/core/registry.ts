/**
 * Extensible Module Registry for PINN Lab.
 */

import type { ComponentType } from "react";
import { LiveHeatViewport } from "../modules/m01-heat-1d/LiveHeatViewport";

export interface ModuleDefinition {
  moduleId: string;
  code: string;
  shortTitle: string;
  accentColor: string;
  LiveViewport: ComponentType<{ isActive: boolean }>;
}

export const MODULE_REGISTRY: Record<string, ModuleDefinition> = {
  m01_heat_1d: {
    moduleId: "m01_heat_1d",
    code: "01 // 1D HEAT INVERSE",
    shortTitle: "Billah et al. (2023)",
    accentColor: "#FF6B2C",
    LiveViewport: LiveHeatViewport,
  },
};
