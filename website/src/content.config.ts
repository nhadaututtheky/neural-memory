import { defineCollection, z } from "astro:content";
import { docsLoader } from "@astrojs/starlight/loaders";
import { docsSchema } from "@astrojs/starlight/schema";
import { glob } from "astro/loaders";

export const collections = {
  docs: defineCollection({
    loader: docsLoader(),
    schema: docsSchema(),
  }),
  prose: defineCollection({
    loader: glob({ pattern: "**/*.md", base: "./src/content/prose" }),
    schema: z.object({
      title: z.string(),
      description: z.string().optional(),
    }),
  }),
};
