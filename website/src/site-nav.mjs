/** Sidebar and llms.txt section order. Slugs match Starlight ids. */
export const nav = [
  {
    label: "Getting Started",
    items: [
      ["Installation", "getting-started/installation"],
      ["Quick Start", "getting-started/quickstart"],
      ["CLI Guide", "getting-started/cli"],
      ["CLI Reference", "getting-started/cli-reference"],
    ],
  },
  {
    label: "Concepts",
    items: [
      ["How It Works", "concepts/how-it-works"],
      ["Neurons & Synapses", "concepts/neurons-synapses"],
      ["Memory Types", "concepts/memory-types"],
      ["Spreading Activation", "concepts/spreading-activation"],
      ["Glossary", "concepts/glossary"],
    ],
  },
  {
    label: "Guides",
    items: [
      ["Quickstart Guide", "guides/quickstart-guide"],
      ["NeuralMemory or CLAUDE.md?", "guides/neuralmemory-or-claude-md"],
      ["Integration", "guides/integration"],
      ["MCP Server", "guides/mcp-server"],
      ["Agent Clients", "guides/clients"],
      ["Grok Bot", "guides/grok-bot"],
      ["Embedding Setup", "guides/embedding-setup"],
      ["Cloud Sync", "guides/cloud-sync"],
      ["Brain Sharing", "guides/brain-sharing"],
      ["Multi-Brain Setup", "guides/multi-brain-setup"],
      ["Brain Health Guide", "guides/brain-health"],
      ["Agent Memory Governance", "guides/agent-memory-governance"],
      ["OpenClaw Plugin", "guides/openclaw-plugin"],
      ["Use with Rune", "guides/use-with-rune"],
      ["Memory Layer Unification", "guides/memory-layer-unification"],
      ["Cognitive Reasoning", "guides/cognitive-reasoning"],
      ["Temporal Recall Recipes", "guides/temporal-recipes"],
      ["Schema v21 Migration", "guides/schema-v21-migration"],
      ["Learning Habits", "guides/learning-habits"],
      ["Safety & Security", "guides/safety"],
      ["Observability", "guides/observability"],
      ["Adding a capture language", "guides/adding-language-support"],
      ["Docs Chatbot", "guides/docs-chatbot"],
    ],
  },
  {
    label: "API Reference",
    items: [
      ["MCP Tools", "api/mcp-tools"],
      ["Python API", "api/python"],
      ["Server API", "api/server"],
    ],
  },
  {
    label: "Architecture",
    items: [
      ["Overview", "architecture/overview"],
      ["Scalability", "architecture/scalability"],
    ],
  },
  {
    label: "Use Cases",
    items: [
      ["Overview", "use-cases"],
      ["Coding Agent Memory", "use-cases/coding-agent-memory"],
      ["Decision & Incident Log", "use-cases/decision-log"],
      ["Knowledge from Documents", "use-cases/document-knowledge"],
    ],
  },
  {
    label: "Compare",
    items: [
      ["Overview", "compare"],
      ["NeuralMemory vs Mem0", "compare/neuralmemory-vs-mem0"],
      ["NeuralMemory vs Graphiti / Zep", "compare/neuralmemory-vs-graphiti"],
      ["NeuralMemory vs Vector RAG", "compare/neuralmemory-vs-vector-rag"],
    ],
  },
  {
    label: "Reference",
    items: [
      ["Benchmarks", "benchmarks"],
      ["FAQ", "faq"],
      ["Contributing", "contributing"],
      ["Changelog", "changelog"],
    ],
  },
  {
    label: "Pro",
    items: [
      ["Why Pro", "/landing/pro/", true],
      ["Pro Quickstart", "guides/pro-quickstart"],
      ["Pricing", "landing/pricing"],
    ],
  },
  {
    label: "Blog",
    items: [
      ["Why I Built NeuralMemory", "blog/why-i-built-neuralmemory"],
      ["Honest Comparison 2026", "blog/honest-comparison-2026"],
      ["OpenClaw Integration", "blog/neural-memory-openclaw"],
    ],
  },
];

export function starlightSidebar() {
  return [
    { label: "Home", link: "/" },
    ...nav.map((group) => ({
      label: group.label,
      items: group.items.map(([label, slug, isLink]) =>
        isLink ? { label, link: slug } : { label, slug },
      ),
    })),
  ];
}

export const navSlugs = new Set(
  nav.flatMap((group) => group.items.filter((item) => !item[2]).map((item) => item[1])),
);
