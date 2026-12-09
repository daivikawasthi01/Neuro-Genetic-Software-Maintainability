export type Category = "A" | "B" | "C";

export const CATEGORY_INFO: Record<Category, { name: string; hex: string; hexDark: string; cls: string }> = {
  A: { name: "Structural", hex: "#4c72b0", hexDark: "#7fa3e0", cls: "bg-cat-a" },
  B: { name: "Textual", hex: "#55a868", hexDark: "#7fcf93", cls: "bg-cat-b" },
  C: { name: "Evolutionary", hex: "#8172b2", hexDark: "#ab9de6", cls: "bg-cat-c" },
};

export const CATEGORIES: Category[] = ["A", "B", "C"];

export function categoryColor(cat: string, dark = false): string {
  const info = CATEGORY_INFO[cat as Category] ?? CATEGORY_INFO.A;
  return dark ? info.hexDark : info.hex;
}
