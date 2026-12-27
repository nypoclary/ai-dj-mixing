import { describe, expect, it } from "vitest";
import { isSong, place, type Slots } from "./files";

const file = (name: string) => ({ name }) as File;
const [a, b, c] = ["a.mp3", "b.MP3", "c.flac"].map(file);
const empty: Slots = [null, null];

describe("dropping songs", () => {
  it("fills both places with two songs", () => {
    expect(place(empty, [a, b], 1)).toEqual({ slots: [a, b], problem: null });
  });
  it("replaces both older choices, so new songs only meet each other", () => {
    expect(place([c, c], [a, b], null).slots).toEqual([a, b]);
  });
  it("puts one song where it was dropped, or in the free place", () => {
    expect(place(empty, [a], 1).slots).toEqual([null, a]);
    expect(place(empty, [a], null).slots).toEqual([a, null]);
    expect(place([a, null], [b], null).slots).toEqual([a, b]);
  });
  it("refuses other files and more than two songs", () => {
    expect(isSong(file("cover.jpg"))).toBe(false);
    expect(place([a, null], [file("cover.jpg")], 1)).toMatchObject({ slots: [a, null] });
    expect(place(empty, [a, b, c], null).problem).toContain("two songs");
    expect(place(empty, [a, file("cover.jpg")], null).problem).toContain("left out");
  });
});
