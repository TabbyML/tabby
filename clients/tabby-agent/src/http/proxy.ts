import { Dispatcher, ProxyAgent, EnvHttpProxyAgent, fetch as undiciFetch } from "undici";
import { parse as uriParse } from "uri-js";
import { isBrowser } from "../env";
import { getLogger } from "../logger";

export type ProxyConfig =
  | {
      url: string;
      authorization?: string;
      noProxy?: string;
    }
  | { fromEnv: true };

const logger = getLogger("Proxy");

function createProxyForUrl(url: string, configs: ProxyConfig[]): Dispatcher | null {
  const { host } = uriParse(url);
  if (!host) {
    return null;
  }
  for (const config of configs) {
    if ("fromEnv" in config && config["fromEnv"]) {
      logger.info("Using proxy from environment variables.");
      return new EnvHttpProxyAgent();
    } else if ("url" in config && config["url"]) {
      const noProxyList = config["noProxy"]?.split(/,|\s+/).map((item) => item.trim());
      if (!noProxyList || !noProxyList.includes(host)) {
        logger.info(`Using proxy ${config["url"]}.`);
        return new ProxyAgent({
          uri: config["url"],
          token: config["authorization"],
        });
      }
    }
  }
  return null;
}

export function createProxyOptions(url: string, configs: ProxyConfig[]) {
  if (isBrowser) {
    return {};
  }
  const dispatcher = createProxyForUrl(url, configs);
  if (!dispatcher) {
    return {};
  }

  // Node's Undici 8+ fetch uses callbacks that the bundled Undici 6 dispatcher cannot handle.
  const undiciMajor = Number(process.versions["undici"]?.split(".")[0]);
  return {
    dispatcher,
    // openapi-fetch 0.7 passes a URL string and RequestInit to this hook.
    fetch: undiciMajor >= 8 ? (undiciFetch as typeof globalThis.fetch) : undefined,
  };
}
