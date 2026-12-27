// Which dropped file goes into which place. Kept apart from the page so it can be tested.

export const AUDIO = [".mp3", ".m4a", ".wav", ".flac", ".ogg"];
export type Slots = [File | null, File | null];

export const isSong = (file: { name: string }) =>
  AUDIO.some((ending) => file.name.toLowerCase().endsWith(ending));

/** Put dropped files into the two places. `at` is the place they were dropped on, or null. */
export function place(slots: Slots, dropped: File[], at: 0 | 1 | null): { slots: Slots; problem: string | null } {
  const songs = dropped.filter(isSong);
  const next: Slots = [...slots];
  if (!songs.length)
    return { slots, problem: "That is not a song file. Use MP3, M4A, WAV, FLAC or OGG." };
  if (songs.length > 2) return { slots, problem: "Drop only two songs. They are mixed with each other." };
  if (songs.length === 2) return { slots: [songs[0], songs[1]], problem: null };
  next[at ?? (next[0] && !next[1] ? 1 : 0)] = songs[0];
  return {
    slots: next,
    problem: dropped.length > 1 ? "One of the files is not a song, so it was left out." : null,
  };
}
