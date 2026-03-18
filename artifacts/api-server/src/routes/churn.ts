import { Router, type IRouter, type Request, type Response } from "express";

const router: IRouter = Router();

const PYTHON_API_URL = process.env.PYTHON_API_URL || "http://localhost:8000";

async function proxyToPython(
  path: string,
  method: string,
  body?: unknown,
): Promise<{ status: number; data: unknown }> {
  const url = `${PYTHON_API_URL}${path}`;
  const opts: RequestInit = {
    method,
    headers: { "Content-Type": "application/json" },
  };
  if (body !== undefined) {
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  const data = await res.json();
  return { status: res.status, data };
}

router.get("/churn/health", async (_req: Request, res: Response) => {
  try {
    const { status, data } = await proxyToPython("/health", "GET");
    res.status(status).json(data);
  } catch {
    res.status(503).json({ status: "error", message: "Python API недоступен. Запустите: python churn_prediction/run_api.py" });
  }
});

router.get("/churn/model/info", async (_req: Request, res: Response) => {
  try {
    const { status, data } = await proxyToPython("/model/info", "GET");
    res.status(status).json(data);
  } catch {
    res.status(503).json({ error: "Python API недоступен" });
  }
});

router.post("/churn/predict", async (req: Request, res: Response) => {
  try {
    const { status, data } = await proxyToPython("/predict", "POST", req.body);
    res.status(status).json(data);
  } catch {
    res.status(503).json({ error: "Python API недоступен. Убедитесь, что FastAPI сервер запущен." });
  }
});

router.post("/churn/predict/batch", async (req: Request, res: Response) => {
  try {
    const { status, data } = await proxyToPython("/predict/batch", "POST", req.body);
    res.status(status).json(data);
  } catch {
    res.status(503).json({ error: "Python API недоступен" });
  }
});

export default router;
