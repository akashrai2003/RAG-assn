// arXiv uses physics package delimiters which KaTeX does not expand.
export function displayTex(source: string) {
  return source
    .replaceAll(String.raw`\quantity(`, "(")
    .replaceAll(String.raw`\qty(`, "(")
    .replaceAll(String.raw`\qty{ `, String.raw`\left\{ `)
    .replaceAll(" } ).", String.raw` \right\} ).`);
}
