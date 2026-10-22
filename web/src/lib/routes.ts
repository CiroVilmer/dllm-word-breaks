/**
 * Next hands dynamic route params still percent-encoded [measured: next start, Next 16.4.2,
 * `/runs/a%23b%401/s0` gave runId "a%23b%401", n = 1]. The API client encodes ids itself, so the
 * page decodes once first. A malformed sequence is returned unchanged (the API will answer 404).
 */
export function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}
