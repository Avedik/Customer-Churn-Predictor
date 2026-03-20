import { spawn } from "child_process";
import { existsSync } from "fs";
import path from "path";
import app from "./app";

function findWorkspaceRoot(): string {
  // In Replit (dev and VM deployment), REPL_HOME points to the workspace
  const replHome = process.env["REPL_HOME"];
  if (replHome && existsSync(path.join(replHome, "churn_prediction"))) {
    return replHome;
  }
  // Common Replit paths
  const candidates = [
    "/home/runner/workspace",
    "/home/runner",
    process.cwd(),
  ];
  for (const candidate of candidates) {
    if (existsSync(path.join(candidate, "churn_prediction"))) {
      return candidate;
    }
  }
  return process.cwd();
}

function findPython3(workspaceRoot: string): string {
  const candidates = [
    path.join(workspaceRoot, ".pythonlibs", "bin", "python3"),
    path.join(workspaceRoot, ".pythonlibs", "bin", "python"),
    "/home/runner/workspace/.pythonlibs/bin/python3",
    "/home/runner/workspace/.pythonlibs/bin/python",
    "/home/runner/.local/bin/python3",
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return "python3";
}

function spawnFastApi(): void {
  const workspaceRoot = findWorkspaceRoot();
  const churnDir = path.join(workspaceRoot, "churn_prediction");
  const python = findPython3(workspaceRoot);

  if (!existsSync(churnDir)) {
    console.error(`[fastapi] Directory not found: ${churnDir}`);
    return;
  }

  console.log(`[fastapi] Starting uvicorn in ${churnDir}`);
  console.log(`[fastapi] Using python: ${python}`);

  const pythonLibs = path.join(workspaceRoot, ".pythonlibs");
  const sitePackages = [
    path.join(pythonLibs, "lib", "python3.12", "site-packages"),
    path.join(pythonLibs, "lib", "python3.11", "site-packages"),
    path.join(pythonLibs, "lib", "python3.10", "site-packages"),
  ];

  const extraPythonPath = sitePackages.filter(existsSync).join(":");
  const existingPythonPath = process.env["PYTHONPATH"] || "";
  const pythonPath = extraPythonPath
    ? `${extraPythonPath}:${existingPythonPath}`
    : existingPythonPath;

  const startScript = path.join(churnDir, "start_api.sh");
  const [cmd, cmdArgs] = existsSync(startScript)
    ? (["bash", [startScript]] as const)
    : ([python, ["run_api.py"]] as const);

  const child = spawn(cmd, [...cmdArgs], {
    cwd: churnDir,
    env: {
      ...process.env,
      PORT: "8000",
      PYTHONPATH: pythonPath,
    },
    stdio: "pipe",
  });

  child.stdout?.on("data", (d: Buffer) =>
    process.stdout.write(`[fastapi] ${d}`),
  );
  child.stderr?.on("data", (d: Buffer) =>
    process.stderr.write(`[fastapi] ${d}`),
  );
  child.on("exit", (code) => {
    if (code !== 0 && code !== null) {
      console.error(
        `[fastapi] Exited with code ${code}, restarting in 5s...`,
      );
      setTimeout(spawnFastApi, 5000);
    }
  });
  child.on("error", (err) => {
    console.error(`[fastapi] spawn error: ${err.message}`);
    setTimeout(spawnFastApi, 5000);
  });
}

const rawPort = process.env["PORT"];

if (!rawPort) {
  throw new Error(
    "PORT environment variable is required but was not provided.",
  );
}

const port = Number(rawPort);

if (Number.isNaN(port) || port <= 0) {
  throw new Error(`Invalid PORT value: "${rawPort}"`);
}

// In development, the separate FastAPI workflow handles startup.
// In production, we spawn FastAPI ourselves.
if (process.env["NODE_ENV"] !== "development") {
  spawnFastApi();
}

app.listen(port, () => {
  console.log(`Server listening on port ${port}`);
});
