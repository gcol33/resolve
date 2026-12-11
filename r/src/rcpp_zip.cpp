// rcpp_zip.cpp - CRC-32 of a byte vector, for the stored ZIP entries that
// resolve.write_output() assembles in R.
#include <Rcpp.h>

#include <array>
#include <cstdint>

namespace {
// CRC-32 as ZIP (PKWARE APPNOTE 4.4.7) defines it: reflected polynomial
// 0xEDB88320, initial value and final XOR 0xFFFFFFFF.
std::array<std::uint32_t, 256> make_crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t n = 0; n < 256; ++n) {
        std::uint32_t c = n;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        table[n] = c;
    }
    return table;
}
}  // namespace

// [[Rcpp::export(.zip_crc32)]]
Rcpp::RawVector zip_crc32(Rcpp::RawVector bytes) {
    static const std::array<std::uint32_t, 256> table = make_crc_table();
    std::uint32_t c = 0xFFFFFFFFu;
    const R_xlen_t n = bytes.size();
    const Rbyte* p = RAW(bytes);
    for (R_xlen_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    c ^= 0xFFFFFFFFu;
    Rcpp::RawVector out(4);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<Rbyte>((c >> (8 * i)) & 0xFFu);
    return out;
}
