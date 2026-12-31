#pragma once
// kv_row_store.h — a slot's K/V rows by position, as bytes, for the
// conversation store (session/slot_snapshot, capture_span / load_span).
//
// Responsibility: say how many bytes rows [r0, r1) of a slot are, and copy
//   them out and in. simple_kv_cache gives every row; WindowKvCache the last
//   ones its window can still need. Nodes loaded one after another, each
//   starting where the last ended, leave a slot as if it had been fed.
// Unit tests: test_kv_cache_simple.cpp, test_kv_cache_window.cpp

#include <cstddef>
#include <cstdint>

class KvRowStore {
public:
    virtual ~KvRowStore() = default;

    virtual size_t span_bytes(uint32_t r0, uint32_t r1) const = 0;
    virtual void read_rows(uint32_t slot, uint32_t r0, uint32_t r1, uint8_t* out) const = 0;
    virtual void write_rows(uint32_t slot, uint32_t r0, uint32_t r1, const uint8_t* in) = 0;

    // What the bytes depend on beside the model (CompatHeader::build_path_tag).
    virtual uint64_t path_tag() const = 0;
    virtual void set_path_salt(uint64_t salt) = 0;
};
