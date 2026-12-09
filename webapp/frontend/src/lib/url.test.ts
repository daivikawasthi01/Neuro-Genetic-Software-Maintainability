import { describe, expect, it } from "vitest";
import { advancedSchema, githubUrlSchema, parseGithubUrl } from "./url";

describe("githubUrlSchema", () => {
  it.each([
    "https://github.com/pallets/flask",
    "github.com/pallets/flask",
    "https://www.github.com/pallets/flask.git",
    "https://github.com/dotnet/efcore/",
  ])("accepts %s", (url) => {
    expect(githubUrlSchema.safeParse(url).success).toBe(true);
  });

  it.each([
    "",
    "https://gitlab.com/a/b",
    "https://github.com/pallets",
    "https://github.com/pallets/flask/tree/main",
    "https://github.com/-bad/repo",
    "https://github.com/owner/..",
  ])("rejects %s", (url) => {
    expect(githubUrlSchema.safeParse(url).success).toBe(false);
  });
});

describe("parseGithubUrl", () => {
  it("normalises to a canonical URL", () => {
    expect(parseGithubUrl(" github.com/pallets/flask.git ")).toEqual({
      owner: "pallets",
      name: "flask",
      url: "https://github.com/pallets/flask",
    });
  });
});

describe("advancedSchema", () => {
  it("bounds the GA settings", () => {
    expect(advancedSchema.safeParse({ ga_population: 10, ga_generations: 8, seed: 42 }).success).toBe(true);
    expect(advancedSchema.safeParse({ ga_population: 2, ga_generations: 8, seed: 42 }).success).toBe(false);
    expect(advancedSchema.safeParse({ ga_population: 10, ga_generations: 8, seed: 42, as_of: "2025/01/01" }).success).toBe(false);
  });
});
