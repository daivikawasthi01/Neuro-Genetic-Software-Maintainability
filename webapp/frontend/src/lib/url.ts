import { z } from "zod";

/** Mirrors services/github.URL_RE on the server: https://github.com/<owner>/<repo> only. */
export const GITHUB_URL_RE =
  /^(?:https?:\/\/)?(?:www\.)?github\.com\/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))\/([A-Za-z0-9._-]{1,100}?)(?:\.git)?\/?$/;

export const githubUrlSchema = z
  .string()
  .trim()
  .min(1, "Paste a GitHub repository URL.")
  .refine((v) => GITHUB_URL_RE.test(v), {
    message: "Enter a GitHub repository URL like https://github.com/owner/repo",
  })
  .refine(
    (v) => {
      const m = v.match(GITHUB_URL_RE);
      return !!m && m[2] !== "." && m[2] !== "..";
    },
    { message: "That is not a valid repository name." },
  );

export function parseGithubUrl(v: string): { owner: string; name: string; url: string } | null {
  const m = v.trim().match(GITHUB_URL_RE);
  if (!m || m[2] === "." || m[2] === "..") return null;
  return { owner: m[1], name: m[2], url: `https://github.com/${m[1]}/${m[2]}` };
}

export const advancedSchema = z.object({
  ga_population: z.coerce.number().int().min(4, "At least 4").max(40, "At most 40"),
  ga_generations: z.coerce.number().int().min(2, "At least 2").max(30, "At most 30"),
  seed: z.coerce.number().int().min(0, "0 or more").max(2 ** 31 - 1),
  as_of: z
    .string()
    .optional()
    .refine((v) => !v || /^\d{4}-\d{2}-\d{2}$/.test(v), "Use YYYY-MM-DD"),
});

export type AdvancedSettings = z.infer<typeof advancedSchema>;
