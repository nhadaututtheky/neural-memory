import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";
import sitemap from "@astrojs/sitemap";
import { starlightSidebar } from "./src/site-nav.mjs";

const description =
  "Persistent memory for AI agents. An open-source MCP server that stores memories as a neural graph and recalls them by spreading activation, offline and with no LLM calls.";

export default defineConfig({
  site: "https://neuralmemory.theio.vn",
  trailingSlash: "always",
  integrations: [
    starlight({
      title: "NeuralMemory",
      description,
      logo: { src: "./src/assets/logo.svg", alt: "NeuralMemory" },
      favicon: "/favicon.svg",
      customCss: ["./src/styles/theme.css"],
      components: {
        Head: "./src/components/starlight/Head.astro",
      },
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: "https://github.com/nhadaututtheky/neural-memory",
        },
      ],
      editLink: { baseUrl: "https://github.com/nhadaututtheky/neural-memory/edit/main/" },
      sidebar: starlightSidebar(),
      lastUpdated: false,
      pagination: true,
      head: [
        {
          tag: "script",
          content:
            "(function(){var q=new URLSearchParams(location.search).get('theme');if(q==='light'||q==='dark')localStorage.setItem('starlight-theme',q);if(!localStorage.getItem('starlight-theme'))localStorage.setItem('starlight-theme','dark');})();",
        },
        { tag: "script", attrs: { src: "/scripts/quickstart.js", defer: true } },
      ],
    }),
    sitemap(),
  ],
});
