import type { Configurations } from "../config";
import type { AnonymousUsageLogger } from "../telemetry";
import { strict as assert } from "node:assert";
import { once } from "node:events";
import { createServer } from "node:http";
import { defaultConfigData } from "../config/default";
import { TabbyApiClient } from "./tabbyApiClient";

describe("TabbyApiClient", () => {
  it("connects to a healthy Tabby server", async () => {
    const health = {
      device: "cpu",
      arch: "x86_64",
      cpu_info: "test",
      cpu_count: 1,
      cuda_devices: [],
      version: { build_date: "", build_timestamp: "", git_sha: "", git_describe: "0.8.0" },
    };
    const server = createServer((request, response) => {
      response.setHeader("Connection", "close");
      response.setHeader("Content-Type", "application/json");
      if (request.method === "GET" && request.url === "/v1/health") {
        response.end(JSON.stringify(health));
      } else {
        response.writeHead(404).end("{}");
      }
    });
    const previousNoProxy = process.env["no_proxy"];
    process.env["no_proxy"] = "127.0.0.1";
    server.listen(0, "127.0.0.1");
    try {
      await once(server, "listening");
      const address = server.address();
      assert(address && typeof address !== "string");

      const configurations = {
        getMergedConfig: () => ({
          ...defaultConfigData,
          server: { ...defaultConfigData.server, endpoint: `http://127.0.0.1:${address.port}` },
        }),
      } as Configurations;
      const telemetry = { uniqueEvent: async (_event: string) => {} } as AnonymousUsageLogger;
      const client = new TabbyApiClient(configurations, telemetry);
      await client.connect();

      assert.equal(client.getStatus(), "ready", client.getHelpMessage());
      assert.deepEqual(client.getServerHealth(), health);
    } finally {
      if (previousNoProxy === undefined) {
        delete process.env["no_proxy"];
      } else {
        process.env["no_proxy"] = previousNoProxy;
      }
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });
});
