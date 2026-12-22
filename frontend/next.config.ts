import type { NextConfig } from "next";

const apiOrigin = process.env.INTERNAL_API_ORIGIN || "http://localhost:8000";

const nextConfig: NextConfig = {
  experimental: {
    proxyTimeout: 300_000,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${apiOrigin}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
