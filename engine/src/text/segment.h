// Long-text splitting for synthesis. Past about 3.5 to 4 s of one continuous generation the model can hold narrow
// tones (upstream issue #5, "high-pitched squealing"), and ellipses ("..." / "…") can trigger pause buzz.
// split_text normalizes ellipses into clean clause breaks, weights inline vocalization tags ([Laughter], [Sigh],
// [Surprise-oh], ...) by their spoken duration (~4 words = 8 units), and keeps fragments at or below max_units
// (default 20 units = 10 words or <= 3.5 s), falling back to conjunction or word boundaries on run-on clauses.
#pragma once
#include <string>
#include <vector>

namespace fornace_voice {

// Normalizes ellipses and splits text into fragments bounded by max_units (1 CJK char = 1 unit, 1 word = 2 units,
// 1 inline [Tag] = 8 units). Cuts at sentence ends first, then clause punctuation, then conjunctions or balanced
// word boundaries inside run-on clauses over max_units.
std::vector<std::string> split_text(const std::string& text, int max_units);

}  // namespace fornace_voice
