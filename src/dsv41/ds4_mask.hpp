// Constrained decoding for the server's JSON response formats (GEN mask=1): the server's grammar decides which tokens
// may come next, the engine picks among them.  Before each token of a masked answer the engine writes `MQ <rid>`; the
// server answers on stdin with `MK <rid> <base64>` (little-endian uint32 words, bit v set: token v allowed; tokens past
// the words are not) or `MF <rid>` (no mask for the rest of this request).  `mask_after=<id>`: the mask starts after
// the engine writes that token (</think>: the thinking is free), and no draft at or past it is verified before then.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::ds4::mask {

// standard base64 (RFC 4648, '=' padding optional); false on any other character
inline bool decode_base64(const char* s, size_t n, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(n / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const char c = s[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+') v = 62;
        else if (c == '/') v = 63;
        else if (c == '=') break;
        else return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) ((acc >> bits) & 0xffu));
        }
    }
    return true;
}

// the request id of an MK / MF line ("MK <rid> ...", "MF <rid>"); false for any other line
inline bool reply_rid(const std::string& line, long long& rid) {
    if (line.size() < 4 || (line.compare(0, 3, "MK ") != 0 && line.compare(0, 3, "MF ") != 0)) return false;
    const char* p = line.c_str() + 3;
    char* e = nullptr;
    rid = std::strtoll(p, &e, 10);
    return e != p && (*e == ' ' || *e == '\0');
}

// An MK / MF line read: `free` for MF; else `words` the allowed set.  false (with `err`): a reply the engine cannot use
// (bad base64, or a mask that allows nothing - the request then runs without one rather than on no token at all)
inline bool parse_reply(const std::string& line, bool& free, std::vector<uint32_t>& words, std::string& err) {
    free = false;
    words.clear();
    if (line.compare(0, 3, "MF ") == 0) {
        free = true;
        return true;
    }
    const size_t sp = line.find(' ', 3);
    if (line.compare(0, 3, "MK ") != 0 || sp == std::string::npos) {
        err = "a mask reply that is neither MK <rid> <base64> nor MF <rid>";
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!decode_base64(line.c_str() + sp + 1, line.size() - sp - 1, bytes) || bytes.empty()) {
        err = "a mask that is not base64";
        return false;
    }
    words.assign((bytes.size() + 3) / 4, 0u);
    for (size_t i = 0; i < bytes.size(); ++i) words[i / 4] |= (uint32_t) bytes[i] << (8 * (i % 4));
    bool any = false;
    for (uint32_t w : words) any = any || w != 0u;
    if (!any) {
        err = "a mask that allows no token";
        words.clear();
        return false;
    }
    return true;
}

inline bool allowed(const std::vector<uint32_t>& words, int t) {
    return t >= 0 && (size_t) (t >> 5) < words.size() && ((words[(size_t) (t >> 5)] >> (t & 31)) & 1u) != 0u;
}

// how many of `n` drafts may be verified before the mask starts: the drafts before the first `after` (the token itself
// is then the verdict's own pick, and the token after it is masked); `after` < 0: all of them
inline int keep_before(const int* drafts, int n, int after) {
    if (after < 0) return n;
    for (int i = 0; i < n; ++i)
        if (drafts[i] == after) return i;
    return n;
}

// One request's mask: asked for (mask=1), when it starts (mask_after; -1 at once), started, given up (MF)
struct State {
    bool on = false;
    int after = -1;
    bool armed = false;
    bool free = false;
    void begin(bool requested, int after_tok) {
        on = requested;
        after = after_tok;
        armed = requested && after_tok < 0;
        free = false;
    }
    bool active() const { return on && armed && !free; }   // the next pick is masked (no drafts)
    int cut() const { return on && !armed && !free ? after : -1; }   // the drafts end before this token (-1: none)
    void wrote(int t) {   // a token the engine wrote: the one after `after` is the first masked
        if (on && !armed && t == after) armed = true;
    }
};

}  // namespace strata::ds4::mask
