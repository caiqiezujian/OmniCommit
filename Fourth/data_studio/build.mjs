import { build } from "esbuild";
import { readFile, writeFile } from "node:fs/promises";

await build({
  entryPoints: ["src/main.jsx"],
  bundle: true,
  outfile: "static/app.js",
  minify: true,
  legalComments: "eof",
  target: "es2020",
  define: { "process.env.NODE_ENV": '"production"' },
});

const notices = [];
for (const name of ["react", "react-dom", "scheduler", "lucide-react"]) {
  const dir = "node_modules/" + name;
  const { version } = JSON.parse(await readFile(dir + "/package.json", "utf8"));
  const license = await readFile(dir + "/LICENSE", "utf8");
  notices.push(name + " " + version + "\n\n" + license.trim().replace(/[ \t]+\r?$/gm, ""));
}
await writeFile("static/third-party.txt", notices.join("\n\n---\n\n") + "\n");
