// We use the generated hooks directly from the @workspace/api-client-react package.
// This file acts as a centralized export point and adds any localized React Query configurations or helpers.
import {
  useChurnHealth,
  useChurnModelInfo,
  useChurnPredict,
  useChurnPredictBatch,
  type CustomerFeatures,
  type PredictionResult,
  type ModelInfo,
  type HealthStatus,
} from "@workspace/api-client-react";

export {
  useChurnHealth,
  useChurnModelInfo,
  useChurnPredict,
  useChurnPredictBatch,
};

export type { CustomerFeatures, PredictionResult, ModelInfo, HealthStatus };
