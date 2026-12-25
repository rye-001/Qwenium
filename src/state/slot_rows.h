#pragma once
// slot_rows.h — where each slot's rows lie in a recipe's row tables.
//
// Responsibility: the arithmetic from (slot, row) to a table row, when slots may
//   have different amounts of room. All tables of a recipe that are addressed by
//   the same row numbers (Qwen4: K, V, the indexer keys, the MTP head's) share one
//   layout and change together.
// Slot s holds table rows [first[s], first[s] + room[s]); slots lie one after the
//   other, without gaps. `version` changes with every change of the layout: a graph
//   names the tables and their size, so it must carry the version in its shape key.
// NOT for: the bytes (simple_kv_cache moves them) or when to change (the recipe).
// Unit test: tests/unit/test_slot_rows.cpp

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct SlotRows {
    uint32_t              n_ctx_max = 0;   // the most rows a slot may ever hold
    std::vector<int64_t>  first;
    std::vector<uint32_t> room;
    uint64_t              version = 0;

    uint32_t n_slots() const { return static_cast<uint32_t>(room.size()); }
    int64_t  total() const { return room.empty() ? 0 : first.back() + room.back(); }

    // Every slot with the same room; all of it (rows == n_ctx_max) is the layout
    // slot * n_ctx_max + row.
    static SlotRows equal(uint32_t n_slots, uint32_t rows, uint32_t n_ctx_max) {
        SlotRows r;
        r.n_ctx_max = n_ctx_max;
        r.room.assign(n_slots, rows);
        r.place();
        return r;
    }

    // This layout with another room for one slot.
    SlotRows with_room(uint32_t slot, uint32_t rows) const {
        if (slot >= n_slots() || rows == 0 || rows > n_ctx_max)
            throw std::runtime_error("SlotRows: room of slot " + std::to_string(slot) + " (of " + std::to_string(n_slots()) +
                                     ") expected 1.." + std::to_string(n_ctx_max) + " rows, actual " + std::to_string(rows));
        SlotRows r = *this;
        r.room[slot] = rows;
        r.place();
        ++r.version;
        return r;
    }

private:
    void place() {
        first.resize(room.size());
        int64_t at = 0;
        for (size_t s = 0; s < room.size(); ++s) { first[s] = at; at += room[s]; }
    }
};
