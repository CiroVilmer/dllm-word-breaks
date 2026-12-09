import type { NextConfig } from "next";

// Same default as src/lib/api/client.ts (DEFAULT_API_ORIGIN). Next reads this file at build time.
const API_ORIGIN = process.env.DLLM_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  experimental: {
    agentUpgrade: "security",
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_ORIGIN}/api/:path*` }];
  },
  turbopack: {
    rules: {
      "*.css": {
        // CSS modules are left out: `as: "*.css"` would turn them into global CSS and their
        // imported class map would come back empty.
        condition: { not: { path: /\.module\.css$/ } },
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
