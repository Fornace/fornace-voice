#include "text/segment.h"

#include <algorithm>
#include <cmath>

#include "text/unicode.h"

namespace fornace_voice {
namespace {

constexpr int kTagUnits = 8;  // ~1.0 to 1.2 s of spoken laugh/sigh/gasp (~4 words)

struct Clause {
  size_t begin = 0, end = 0;  // code points, [begin, end)
  int units = 0;
  bool sentence_end = false;
};

bool is_cjk(char32_t c) {
  return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3041 && c <= 0x3096) || (c >= 0x309d && c <= 0x309f) ||
         (c >= 0x30a1 && c <= 0x30fa) || (c >= 0x30fc && c <= 0x30ff) || (c >= 0xac00 && c <= 0xd7a3);
}
bool is_word_char(char32_t c) { return !is_cjk(c) && (unicode::is_L(c) || unicode::is_N(c)); }
bool is_apostrophe(char32_t c) { return c == U'\'' || c == U'\u2019'; }
bool is_ws(char32_t c) { return unicode::is_ws(c); }
bool is_closer(char32_t c) {
  return c == U'"' || c == U'\'' || c == U')' || c == U']' || c == U'\u00bb' || c == U'\u201d' || c == U'\u2019';
}
bool is_wide_sentence_end(char32_t c) { return c == U'\u3002' || c == U'\uff01' || c == U'\uff1f'; }
bool is_sentence_end(char32_t c) {
  return c == U'.' || c == U'!' || c == U'?' || c == U'\u2026' || is_wide_sentence_end(c);
}
bool is_wide_clause_mark(char32_t c) {
  return c == U'\uff0c' || c == U'\u3001' || c == U'\uff1b' || c == U'\uff1a';
}
bool is_upper_latin(char32_t c) {
  return (c >= U'A' && c <= U'Z') || (c >= 0x00C0 && c <= 0x00DE && c != 0x00D7);
}
char32_t to_lower_latin(char32_t c) {
  if ((c >= U'A' && c <= U'Z') || (c >= 0x00C0 && c <= 0x00DE && c != 0x00D7)) return c + 32;
  return c;
}

// Recognizes inline vocalization tags such as [Laughter], [Sigh], [Surprise-oh], [Breathing].
// Returns the index past ']' if s[pos..] starts with a valid tag, else 0.
size_t tag_end(const std::u32string& s, size_t pos, size_t limit) {
  if (pos >= limit || s[pos] != U'[') return 0;
  const size_t cap = std::min(limit, pos + 36);
  bool has_alpha = false;
  for (size_t i = pos + 1; i < cap; ++i) {
    const char32_t c = s[i];
    if (c == U']') return (has_alpha && i > pos + 1) ? (i + 1) : 0;
    const bool alpha = (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
    const bool ok = alpha || (c >= U'0' && c <= U'9') || c == U'-' || c == U'_' || c == U' ';
    if (!ok) return 0;
    has_alpha = has_alpha || alpha;
  }
  return 0;
}

// Replaces "..." and "…" so raw ellipses never trigger pause buzz in the acoustic model:
// - after existing punctuation ("?...", "!...", ",..."): keeps that punctuation;
// - at end of text or before an uppercase starter: becomes ".";
// - mid-sentence before lowercase continuation: becomes ", ".
std::u32string normalize_ellipses(const std::u32string& in) {
  std::u32string out;
  out.reserve(in.size() + 4);
  const size_t n = in.size();
  for (size_t i = 0; i < n;) {
    const bool is_ell = (in[i] == U'\u2026') || (in[i] == U'.' && i + 1 < n && in[i + 1] == U'.');
    if (!is_ell) {
      out.push_back(in[i++]);
      continue;
    }
    while (i < n && (in[i] == U'.' || in[i] == U'\u2026')) ++i;
    size_t prev = out.size();
    while (prev > 0 && is_ws(out[prev - 1])) --prev;
    if (prev == 0) {
      while (i < n && is_ws(in[i])) ++i;
      continue;
    }
    out.resize(prev);
    const char32_t last = out.back();
    const bool already_punct = is_sentence_end(last) || is_wide_clause_mark(last) ||
                               last == U',' || last == U';' || last == U':';
    size_t look = i;
    while (look < n && (is_ws(in[look]) || is_closer(in[look]))) ++look;
    // Skip an inline [Tag] when checking whether the continuation starts a new capitalized sentence.
    if (size_t te = tag_end(in, look, n)) {
      look = te;
      while (look < n && is_ws(in[look])) ++look;
    }
    if (!already_punct) {
      if (look >= n || is_upper_latin(in[look])) {
        out.push_back(U'.');
      } else {
        out.push_back(U',');
      }
    }
    if (i < n && !is_ws(in[i]) && !is_closer(in[i])) {
      out.push_back(U' ');
    }
  }
  return out;
}

// "dott. Rossi", "Mr. Smith": the full stop after a title is not a sentence end.
bool is_title(const std::u32string& s, size_t clause_begin, size_t dot) {
  static const char32_t* const kTitles[] = {U"dott", U"dr", U"sig", U"prof", U"ing", U"avv",
                                            U"mr",   U"mrs", U"ms", U"st"};
  size_t b = dot;
  while (b > clause_begin && is_word_char(s[b - 1])) --b;
  std::u32string word = s.substr(b, dot - b);
  for (char32_t& ch : word) ch = to_lower_latin(ch);
  for (const char32_t* t : kTitles) {
    if (word == t) return true;
  }
  return false;
}

bool is_conjunction(const std::u32string& w) {
  static const char32_t* const kConj[] = {
      U"e",      U"ed",      U"o",        U"od",     U"ma",     U"per\u00f2", U"invece", U"mentre",
      U"perch\u00e9", U"perche", U"quindi", U"allora", U"oppure", U"eppure", U"anzi",   U"cos\u00ec",
      U"quando", U"dove",    U"and",      U"or",     U"but",    U"yet",        U"so",     U"while",
      U"because", U"though", U"although", U"when",   U"where",  U"et",         U"ou",     U"mais",
      U"donc",   U"quand",   U"und",      U"oder",   U"aber",   U"weil",       U"wenn",   U"y",
      U"pero",   U"porque",  U"cuando"};
  for (const char32_t* c : kConj) {
    if (w == c) return true;
  }
  return false;
}

int count_units(const std::u32string& s, size_t begin, size_t end) {
  int units = 0;
  for (size_t i = begin; i < end;) {
    if (size_t te = tag_end(s, i, end)) {
      units += kTagUnits;
      i = te;
    } else if (is_cjk(s[i])) {
      ++units;
      ++i;
    } else if (is_word_char(s[i])) {
      units += 2;
      while (i < end && (is_word_char(s[i]) ||
                         (is_apostrophe(s[i]) && i + 1 < end && is_word_char(s[i + 1])))) {
        ++i;
      }
    } else {
      ++i;
    }
  }
  return units;
}

std::vector<Clause> clauses_of(const std::u32string& s) {
  std::vector<Clause> out;
  const size_t n = s.size();
  size_t start = 0;
  auto push = [&](size_t end, bool sentence_end) {
    Clause c{start, end, count_units(s, start, end), sentence_end};
    start = end;
    if (c.units == 0 && !out.empty()) {
      out.back().end = c.end;
      out.back().sentence_end = out.back().sentence_end || c.sentence_end;
    } else {
      out.push_back(c);
    }
  };
  for (size_t i = 0; i < n; ++i) {
    if (size_t te = tag_end(s, i, n)) {
      i = te - 1;
      continue;
    }
    const char32_t c = s[i];
    if (is_sentence_end(c)) {
      size_t j = i + 1;
      while (j < n && (is_sentence_end(s[j]) || is_closer(s[j]))) ++j;
      if (is_wide_sentence_end(c) || j == n || (is_ws(s[j]) && !(c == U'.' && is_title(s, start, i)))) {
        push(j, true);
        i = j - 1;
      }
    } else if (is_wide_clause_mark(c) ||
               ((c == U',' || c == U';' || c == U':') && i + 1 < n && is_ws(s[i + 1]))) {
      push(i + 1, false);
    }
  }
  if (start < n) push(n, true);
  if (out.size() > 1 && out.front().units == 0) {
    out[1].begin = out[0].begin;
    out.erase(out.begin());
  }
  return out;
}

struct Span {
  size_t begin = 0;
  int units = 0;
  bool is_tag = false;
  std::u32string lower_word;
};

// Splits a single punctuation-free clause whose length exceeds max_units at natural conjunctions
// (or balanced word boundaries when no conjunction is in range).
void split_long_clause(const std::u32string& s, const Clause& c, int max_units, std::vector<Clause>& out) {
  if (c.units <= max_units || max_units <= 0) {
    out.push_back(c);
    return;
  }
  std::vector<Span> spans;
  for (size_t i = c.begin; i < c.end;) {
    if (size_t te = tag_end(s, i, c.end)) {
      spans.push_back(Span{i, kTagUnits, true, {}});
      i = te;
    } else if (is_cjk(s[i])) {
      spans.push_back(Span{i, 1, false, {}});
      ++i;
    } else if (is_word_char(s[i])) {
      const size_t wb = i;
      std::u32string lw;
      while (i < c.end && (is_word_char(s[i]) ||
                           (is_apostrophe(s[i]) && i + 1 < c.end && is_word_char(s[i + 1])))) {
        lw.push_back(to_lower_latin(s[i]));
        ++i;
      }
      spans.push_back(Span{wb, 2, false, std::move(lw)});
    } else {
      ++i;
    }
  }
  if (spans.size() <= 1) {
    out.push_back(c);
    return;
  }

  size_t cur_span = 0;
  size_t char_begin = c.begin;
  int rem_units = c.units;
  while (rem_units > max_units && cur_span + 1 < spans.size()) {
    const double chunks = std::ceil(static_cast<double>(rem_units) / max_units);
    const double ideal = static_cast<double>(rem_units) / chunks;
    const int min_conj_units = std::max(6, static_cast<int>(std::floor(ideal * 0.55)));

    size_t best_conj = 0, best_any = 0;
    double best_conj_dist = 1e9, best_any_dist = 1e9;
    int u = 0;
    for (size_t k = cur_span + 1; k < spans.size(); ++k) {
      u += spans[k - 1].units;
      if (u > max_units && k > cur_span + 1) break;
      // Keep an inline [Tag] attached to the words that follow it when possible.
      if (spans[k - 1].is_tag && u == kTagUnits && u + spans[k].units <= max_units) continue;
      if (rem_units - u < 4 && spans.size() - k < 2 && k > cur_span + 1) continue;

      const double dist = std::abs(static_cast<double>(u) - ideal);
      if (dist < best_any_dist) {
        best_any_dist = dist;
        best_any = k;
      }
      if (u >= min_conj_units && u <= max_units && is_conjunction(spans[k].lower_word) && dist < best_conj_dist) {
        best_conj_dist = dist;
        best_conj = k;
      }
      if (u >= max_units) break;
    }

    const size_t cut_k = best_conj ? best_conj : (best_any ? best_any : (cur_span + 1));
    const size_t char_end = spans[cut_k].begin;
    const int piece_units = count_units(s, char_begin, char_end);
    out.push_back(Clause{char_begin, char_end, piece_units, false});
    rem_units -= piece_units;
    char_begin = char_end;
    cur_span = cut_k;
  }
  out.push_back(Clause{char_begin, c.end, count_units(s, char_begin, c.end), c.sentence_end});
}

}  // namespace

std::vector<std::string> split_text(const std::string& text, int max_units) {
  std::u32string raw;
  unicode::utf8_to_u32(text, raw);
  const std::u32string s = normalize_ellipses(raw);

  const std::vector<Clause> raw_clauses = clauses_of(s);
  std::vector<Clause> clauses;
  clauses.reserve(raw_clauses.size());
  for (const Clause& c : raw_clauses) split_long_clause(s, c, max_units, clauses);

  auto trim_u32 = [&](size_t begin, size_t end) -> std::string {
    while (begin < end && is_ws(s[begin])) ++begin;
    while (end > begin && is_ws(s[end - 1])) --end;
    std::string utf8;
    if (begin < end) unicode::u32_to_utf8(s.substr(begin, end - begin), utf8);
    return utf8;
  };

  int total = 0;
  for (const Clause& c : clauses) total += c.units;
  if (max_units <= 0 || total <= max_units) {
    std::string single = trim_u32(0, s.size());
    return single.empty() ? std::vector<std::string>{text} : std::vector<std::string>{std::move(single)};
  }

  std::vector<std::string> fragments;
  auto emit = [&](size_t begin, size_t end) {
    std::string utf8 = trim_u32(begin, end);
    if (!utf8.empty()) fragments.push_back(std::move(utf8));
  };

  size_t group_begin = 0;
  int group_units = 0;
  for (size_t i = 0; i < clauses.size();) {
    size_t j = i;
    int units = 0;
    do units += clauses[j].units; while (!clauses[j++].sentence_end && j < clauses.size());
    const size_t begin = clauses[i].begin, end = clauses[j - 1].end;
    if (units <= max_units) {
      if (group_units > 0 && group_units + units > max_units) {
        emit(group_begin, begin);
        group_units = 0;
      }
      if (group_units == 0) group_begin = begin;
      group_units += units;
    } else {
      if (group_units > 0) emit(group_begin, begin);
      group_units = 0;
      const double target = static_cast<double>(units) / std::ceil(static_cast<double>(units) / max_units);
      size_t piece_begin = begin;
      int piece_units = 0;
      for (size_t k = i; k < j; ++k) {
        if (piece_units > 0 && piece_units + clauses[k].units > max_units) {
          emit(piece_begin, clauses[k].begin);
          piece_begin = clauses[k].begin;
          piece_units = 0;
        }
        piece_units += clauses[k].units;
        if (piece_units >= target && k + 1 < j) {
          emit(piece_begin, clauses[k].end);
          piece_begin = clauses[k].end;
          piece_units = 0;
        }
      }
      emit(piece_begin, end);
    }
    i = j;
  }
  if (group_units > 0) emit(group_begin, s.size());
  if (fragments.empty()) return {text};
  return fragments;
}

}  // namespace fornace_voice
