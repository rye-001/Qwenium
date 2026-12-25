#pragma once
// score_rows.h — the scores a check pass hands to the verifier: for every word, or for a short list of words.
//
// A row belongs to one position. Whole rows hold a score per word of the vocabulary, in order. Listed rows
// hold the scores of the words in `ids`, the same number in every row, in no useful order; the words left
// out are ones the request's sampler cannot draw (short_list_holds says whether that is so).
// Header-only and model-free.
// Unit test: tests/unit/test_score_rows.cpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace qinf {

struct ScoreRows {
    std::vector<float>   values;  // row after row
    std::vector<int32_t> ids;     // empty: whole rows. Else values[i] is the score of word ids[i]

    ScoreRows() = default;
    ScoreRows(std::vector<float> whole) : values(std::move(whole)) {}   // implicit: a verify that returns whole rows
    ScoreRows(std::vector<float> scores, std::vector<int32_t> words) : values(std::move(scores)), ids(std::move(words)) {}

    bool listed() const { return !ids.empty(); }
};

// Room between the lowest score that can be drawn and the end of the list, in errors of the rough scores.
// Below this the list is not used. A measured threshold, not a bound: the best words' errors are not random (the
// small copy sees least of what sets them apart). Qwen4, 24,205 places of prose, code, chats and a little Persian,
// Chinese and German (2026-12-25): half have 13 or more, 0.1 % less than 5, and the one list that missed a word
// which could be drawn had 4.5.
constexpr float kShortListRoom = 5.0f;

// Does a list hold every word that scores `lowest` or more? The words were picked by their rough scores,
// which are off by one offset per row and by an error; both are measured on the list itself. False also for
// scores that are not finite: the caller then takes whole rows.
inline bool short_list_holds(const float* scores, const float* rough, std::size_t n, float lowest) {
    if (n < 2) return false;
    double offset = 0.0;
    float  cut = rough[0];
    for (std::size_t i = 0; i < n; ++i) {
        offset += static_cast<double>(scores[i]) - rough[i];
        cut = std::min(cut, rough[i]);
    }
    offset /= static_cast<double>(n);
    double var = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(scores[i]) - rough[i] - offset;
        var += d * d;
    }
    const double error = std::sqrt(var / static_cast<double>(n));
    return lowest - offset - cut >= kShortListRoom * error;   // false when anything is NaN
}

}  // namespace qinf
