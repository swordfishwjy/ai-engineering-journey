import type { NextConfig } from "next";

const nextConfig: NextConfig = {
	output: "export", // fully static: no server functions, nothing that could call an API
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
