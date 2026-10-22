import type { NextConfig } from "next";

// Same default as src/lib/api/client.ts (DEFAULT_API_ORIGIN). Next reads this file at build time.
const API_ORIGIN = process.env.DLLM_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_ORIGIN}/api/:path*` }];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
