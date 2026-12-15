/// @file wavelet.hpp
/// @defgroup group_wavelet Wavelet Toolbox
/// @brief Filter banks, 1-D/2-D DWT and multilevel transforms, Haar lifting, stationary/MODWT transforms, denoising, wavelet packets, and continuous wavelets.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_WAVELET_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_WAVELET_API __declspec(dllexport)
#    elif defined(NUMKIT_WAVELET_STATIC)
#      define NUMKIT_WAVELET_API
#    else
#      define NUMKIT_WAVELET_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_WAVELET_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_WAVELET_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::wavelet {

/// @addtogroup group_wavelet
/// @{

/// @brief Register all `wavelet.*` builtins into a plugin context.
/// @param ctx  Target plugin context receiving the `wavelet` entries.
NUMKIT_WAVELET_API void install(PluginContext &ctx);

// ── Filter Banks & Filter Helpers ─────────────────────────────────────────────

/// @brief Compute wavelet decomposition/reconstruction filter banks (`wfilters(wname[, type])`).
/// @param wname  Wavelet family name (`'haar'`, `'db1'..'db10'`, `'sym2'..'sym10'`, `'coif1'..'coif5'`, `'bior*'`, `'rbio*'`).
/// @param type   Optional filter subset (`'d'`, `'r'`, `'l'`, `'h'`).
/// @param outs   Output slice `[Lo_D[, Hi_D[, Lo_R[, Hi_R]]]]` or `[M]` (`2 x Lf` matrix when \p type is given).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void wfilters(const Value &wname, const Value &type, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wname  Wavelet family name.
/// @param type   Optional filter subset (`'d'`, `'r'`, `'l'`, `'h'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `Lo_D` vector or `2 x Lf` filter matrix when \p type is specified.
[[nodiscard]] inline Value wfilters(const Value &wname, const Value &type = Value(), keel::Allocator *mr = nullptr) {
    Value out; wfilters(wname, type, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref wfilters returning `[Lo_D, Hi_D[, Lo_R[, Hi_R]]]`.
/// @tparam N     Number of outputs (`2 <= N <= 4`).
/// @param wname  Wavelet family name.
/// @param type   Optional filter subset.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple of filter vectors.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> wfilters(const Value &wname, const Value &type = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; wfilters(wname, type, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Construct orthogonal filter quadruple from a scaling filter (`[Lo_D, Hi_D, Lo_R, Hi_R] = orthfilt(w)`).
/// @param w     Non-empty scaling filter vector with finite non-zero sum.
/// @param outs  Output slice `[Lo_D[, Hi_D[, Lo_R[, Hi_R]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void orthfilt(const Value &w, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param w   Non-empty scaling filter vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Decomposition low-pass filter `Lo_D`.
[[nodiscard]] inline Value orthfilt(const Value &w, keel::Allocator *mr = nullptr) {
    Value out; orthfilt(w, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref orthfilt returning `[Lo_D, Hi_D[, Lo_R[, Hi_R]]]`.
/// @tparam N  Number of outputs (`2 <= N <= 4`).
/// @param w   Non-empty scaling filter vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple of orthogonal filter vectors.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> orthfilt(const Value &w, keel::Allocator *mr = nullptr) {
    Value buf[N]; orthfilt(w, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Compute quadrature mirror filter (`qmf(x[, p])`).
/// @param x   Input numeric vector.
/// @param p   Optional parity integer (`0` or `1`, default `0`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Quadrature mirror filtered vector.
[[nodiscard]] NUMKIT_WAVELET_API Value qmf(const Value &x, const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @brief Reverse a vector or columns of a matrix (`wrev(x)`).
/// @param x   Input numeric, logical, char, or complex array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Reversed array preserving class and orientation.
[[nodiscard]] NUMKIT_WAVELET_API Value wrev(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Daubechies wavelet scaling filter (`dbwavf(wname)`).
/// @param wname  Daubechies wavelet name (`'haar'` or `'db1'..'db10'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Unit-summed scaling filter row vector.
[[nodiscard]] NUMKIT_WAVELET_API Value dbwavf(const Value &wname, keel::Allocator *mr = nullptr);

/// @brief Coiflet wavelet scaling filter (`coifwavf(wname)`).
/// @param wname  Coiflet wavelet name (`'coif1'..'coif5'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Unit-summed scaling filter row vector.
[[nodiscard]] NUMKIT_WAVELET_API Value coifwavf(const Value &wname, keel::Allocator *mr = nullptr);

/// @brief Symlet wavelet scaling filter (`symwavf(wname)`).
/// @param wname  Symlet wavelet name (`'sym2'..'sym10'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Unit-summed scaling filter row vector.
[[nodiscard]] NUMKIT_WAVELET_API Value symwavf(const Value &wname, keel::Allocator *mr = nullptr);

// ── 1-D Single-Level & Multilevel DWT ─────────────────────────────────────────

/// @brief Single-level 1-D discrete wavelet transform (`[cA, cD] = dwt(x, wnameOrLo[, ...])`).
/// @param x          Input signal vector.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` boundary Name-Value pair.
/// @param outs       Output slice `[cA[, cD]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void dwt(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x          Input signal vector.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` boundary Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Approximation coefficient vector `cA`.
[[nodiscard]] inline Value dwt(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; dwt(x, wnameOrLo, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref dwt returning `[cA, cD]`.
/// @tparam N         Output arity (`2`).
/// @param x          Input signal vector.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` boundary Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[cA, cD]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> dwt(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; dwt(x, wnameOrLo, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Single-level inverse 1-D discrete wavelet transform (`idwt(cA, cD, wnameOrLo[, ...])`).
/// @param ca         Approximation coefficients (or empty).
/// @param cd         Detail coefficients (or empty).
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param opts       Optional `Hi_R`, target length `len`, and/or `'mode'` Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed 1-D signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value idwt(const Value &ca, const Value &cd, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Multilevel 1-D wavelet decomposition (`[C, L] = wavedec(x, n, wnameOrLo[, hiD])`).
/// @param x          Input signal vector.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D` when \p wnameOrLo is numeric.
/// @param outs       Output slice `[C[, L]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void wavedec(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x          Input signal vector.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Packed wavelet decomposition vector `C`.
[[nodiscard]] inline Value wavedec(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value out; wavedec(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref wavedec returning `[C, L]`.
/// @tparam N         Output arity (`2`).
/// @param x          Input signal vector.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[C, L]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> wavedec(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; wavedec(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Multilevel 1-D wavelet reconstruction (`waverec(C, L, wnameOrLo[, hiR])`).
/// @param c          Packed coefficient vector from @ref wavedec.
/// @param l          Bookkeeping length vector from @ref wavedec.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param hiR        Optional synthesis high-pass filter `Hi_R`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value waverec(const Value &c, const Value &l, const Value &wnameOrLo, const Value &hiR = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract 1-D approximation coefficients (`appcoef(C, L, wnameOrLo[, ...])`).
/// @param c          Packed coefficient vector.
/// @param l          Bookkeeping length vector.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param opts       Optional `Hi_R`, target level `N`, and/or `'mode'` Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Approximation coefficient vector at the requested level.
[[nodiscard]] NUMKIT_WAVELET_API Value appcoef(const Value &c, const Value &l, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Extract 1-D detail coefficients (`detcoef(C, L[, levels[, flag]])`).
/// @param c       Packed coefficient vector.
/// @param l       Bookkeeping length vector.
/// @param levels  Scalar level, vector of levels, or `'cells'`.
/// @param flag    Optional `'cells'` flag when \p levels is numeric.
/// @param outs    Output slice receiving detail vectors or cell array.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void detcoef(const Value &c, const Value &l, const Value &levels, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param c       Packed coefficient vector.
/// @param l       Bookkeeping length vector.
/// @param levels  Scalar level, vector of levels, or `'cells'`.
/// @param flag    Optional `'cells'` flag.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Detail coefficient vector or cell array of detail vectors.
[[nodiscard]] inline Value detcoef(const Value &c, const Value &l, const Value &levels = Value(), const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value out; detcoef(c, l, levels, flag, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref detcoef returning `[d1, ..., dN]`.
/// @tparam N      Number of detail outputs (`2 <= N <= 16`).
/// @param c       Packed coefficient vector.
/// @param l       Bookkeeping length vector.
/// @param levels  Vector of requested detail levels.
/// @param flag    Optional flag.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple of detail vectors.
template <keel::usize N> requires (N >= 2u && N <= 16u)
[[nodiscard]] inline ValueOut<N> detcoef(const Value &c, const Value &l, const Value &levels = Value(), const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; detcoef(c, l, levels, flag, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Compute energy percentages of a 1-D decomposition (`[Ea, Ed] = wenergy(C, L)`).
/// @param c     Packed coefficient vector.
/// @param l     Bookkeeping length vector.
/// @param outs  Output slice `[Ea[, Ed]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void wenergy(const Value &c, const Value &l, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param c   Packed coefficient vector.
/// @param l   Bookkeeping length vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Approximation energy percentage `Ea`.
[[nodiscard]] inline Value wenergy(const Value &c, const Value &l, keel::Allocator *mr = nullptr) {
    Value out; wenergy(c, l, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref wenergy returning `[Ea, Ed]`.
/// @tparam N  Output arity (`2`).
/// @param c   Packed coefficient vector.
/// @param l   Bookkeeping length vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[Ea, Ed]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> wenergy(const Value &c, const Value &l, keel::Allocator *mr = nullptr) {
    Value buf[N]; wenergy(c, l, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Direct coefficient upsampling and synthesis filtering (`upcoef(O, x, wnameOrLo[, ...])`).
/// @param type       `'a'` for approximation or `'d'` for detail.
/// @param x          Coefficient vector.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param arg4       Optional depth `N` (with wavelet name) or `Hi_R` (with custom filter).
/// @param arg5       Optional crop length `L` or depth `N`.
/// @param arg6       Optional crop length `L` with custom filters.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Upsampled and filtered signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value upcoef(const Value &type, const Value &x, const Value &wnameOrLo, const Value &arg4 = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), keel::Allocator *mr = nullptr);

/// @brief Single-branch 1-D reconstruction (`wrcoef(type, C, L, wnameOrLo[, hiOrN[, nOpt]])`).
/// @param type       `'a'` for approximation or `'d'` for detail.
/// @param c          Packed coefficient vector.
/// @param l          Bookkeeping length vector.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param hiOrN      Level scalar (with wavelet name) or synthesis high-pass filter `Hi_R`.
/// @param nOpt       Level scalar when custom `Lo_R`/`Hi_R` filters are supplied.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed single-branch signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value wrcoef(const Value &type, const Value &c, const Value &l, const Value &wnameOrLo, const Value &hiOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr);

// ── 2-D DWT & Multilevel ──────────────────────────────────────────────────────

/// @brief Single-level 2-D separable DWT (`[cA, cH, cV, cD] = dwt2(X, wnameOrLo[, ...])`).
/// @param x          Input 2-D matrix.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` boundary Name-Value pair.
/// @param outs       Output slice `[cA[, cH[, cV[, cD]]]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void dwt2(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x          Input 2-D matrix.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           2-D approximation matrix `cA`.
[[nodiscard]] inline Value dwt2(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; dwt2(x, wnameOrLo, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref dwt2 returning `[cA, cH[, cV[, cD]]]`.
/// @tparam N         Number of outputs (`2 <= N <= 4`).
/// @param x          Input 2-D matrix.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param opts       Optional `Hi_D` and/or `'mode'` Name-Value pair.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple of 2-D subband matrices.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> dwt2(const Value &x, const Value &wnameOrLo, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; dwt2(x, wnameOrLo, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Single-level inverse 2-D separable DWT (`idwt2(cA, cH, cV, cD, wnameOrLo[, ...])`).
/// @param ca         Approximation subband (or empty `[]`).
/// @param ch         Horizontal detail subband (or empty `[]`).
/// @param cv         Vertical detail subband (or empty `[]`).
/// @param cd         Diagonal detail subband (or empty `[]`).
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param opt1       Optional `Hi_R`, target `siz`, or `'mode'` key.
/// @param opt2       Optional `siz` or `'mode'` key/value.
/// @param opt3       Optional `'mode'` key or value.
/// @param opt4       Optional `'mode'` value.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed 2-D matrix.
[[nodiscard]] NUMKIT_WAVELET_API Value idwt2(const Value &ca, const Value &ch, const Value &cv, const Value &cd, const Value &wnameOrLo, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), const Value &opt4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Multilevel 2-D wavelet decomposition (`[C, S] = wavedec2(X, n, wnameOrLo[, hiD])`).
/// @param x          Input 2-D matrix.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param outs       Output slice `[C[, S]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void wavedec2(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x          Input 2-D matrix.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Packed 2-D decomposition vector `C`.
[[nodiscard]] inline Value wavedec2(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value out; wavedec2(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref wavedec2 returning `[C, S]`.
/// @tparam N         Output arity (`2`).
/// @param x          Input 2-D matrix.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[C, S]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> wavedec2(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; wavedec2(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Multilevel 2-D wavelet reconstruction (`waverec2(C, S, wnameOrLo[, hiR])`).
/// @param c          Packed 2-D coefficient vector.
/// @param s          Bookkeeping size matrix `S`.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param hiR        Optional synthesis high-pass filter `Hi_R`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed 2-D matrix.
[[nodiscard]] NUMKIT_WAVELET_API Value waverec2(const Value &c, const Value &s, const Value &wnameOrLo, const Value &hiR = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract 2-D approximation coefficients (`appcoef2(C, S, wnameOrLo[, ...])`).
/// @param c          Packed 2-D coefficient vector.
/// @param s          Bookkeeping size matrix `S`.
/// @param wnameOrLo  Wavelet name string or synthesis low-pass filter `Lo_R`.
/// @param arg4       Optional target level (with wavelet name) or `Hi_R` filter.
/// @param arg5       Optional target level when custom `Lo_R`/`Hi_R` filters are provided.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           2-D approximation coefficient matrix.
[[nodiscard]] NUMKIT_WAVELET_API Value appcoef2(const Value &c, const Value &s, const Value &wnameOrLo, const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract 2-D detail coefficients (`detcoef2(type, C, S, level)`).
/// @param type   Orientation (`'h'`, `'v'`, `'d'`, or `'all'`).
/// @param c      Packed 2-D coefficient vector.
/// @param s      Bookkeeping size matrix `S`.
/// @param level  1-based decomposition level.
/// @param outs   Output slice (`[D]` or `[H, V, D]` when \p type is `'all'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void detcoef2(const Value &type, const Value &c, const Value &s, const Value &level, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param type   Orientation (`'h'`, `'v'`, or `'d'`).
/// @param c      Packed 2-D coefficient vector.
/// @param s      Bookkeeping size matrix `S`.
/// @param level  1-based decomposition level.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Extracted 2-D detail matrix.
[[nodiscard]] inline Value detcoef2(const Value &type, const Value &c, const Value &s, const Value &level, keel::Allocator *mr = nullptr) {
    Value out; detcoef2(type, c, s, level, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref detcoef2 returning `[H, V[, D]]` for `'all'`.
/// @tparam N     Number of outputs (`2 <= N <= 3`).
/// @param type   `'all'` orientation selector.
/// @param c      Packed 2-D coefficient vector.
/// @param s      Bookkeeping size matrix `S`.
/// @param level  1-based decomposition level.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple of 2-D detail matrices.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> detcoef2(const Value &type, const Value &c, const Value &s, const Value &level, keel::Allocator *mr = nullptr) {
    Value buf[N]; detcoef2(type, c, s, level, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Haar Lifting, Dyadic Resampling & Boundary Helpers ────────────────────────

/// @brief 1-D Haar wavelet transform (`[a, d] = haart(x[, level[, integerflag]])`).
/// @param x            Input vector or column-wise matrix with even length.
/// @param level        Optional decomposition level (`0` or empty for maximum).
/// @param integerFlag  Optional `'noninteger'` (default) or `'integer'` lifting mode.
/// @param outs         Output slice `[a[, d]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void haart(const Value &x, const Value &level, const Value &integerFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input vector or column-wise matrix.
/// @param level        Optional decomposition level.
/// @param integerFlag  Optional `'noninteger'` or `'integer'` mode.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Approximation output matrix `a`.
[[nodiscard]] inline Value haart(const Value &x, const Value &level = Value(), const Value &integerFlag = Value(), keel::Allocator *mr = nullptr) {
    Value out; haart(x, level, integerFlag, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref haart returning `[a, d]`.
/// @tparam N           Output arity (`2`).
/// @param x            Input vector or column-wise matrix.
/// @param level        Optional decomposition level.
/// @param integerFlag  Optional `'noninteger'` or `'integer'` mode.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[a, d]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> haart(const Value &x, const Value &level = Value(), const Value &integerFlag = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; haart(x, level, integerFlag, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief 1-D inverse Haar wavelet transform (`ihaart(a, d[, opt1[, opt2]])`).
/// @param a     Approximation coefficients from @ref haart.
/// @param d     Detail matrix or cell array of detail matrices.
/// @param opt1  Optional zero-detail level or `'integer'`/`'noninteger'` flag.
/// @param opt2  Optional `'integer'`/`'noninteger'` flag or zero-detail level.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Reconstructed signal vector or matrix.
[[nodiscard]] NUMKIT_WAVELET_API Value ihaart(const Value &a, const Value &d, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Dyadic downsampling (`dyaddown(x[, odd][, type])`).
/// @param x     Input vector or matrix.
/// @param opt1  Optional parity flag or `'c'`/`'r'`/`'m'` axis type.
/// @param opt2  Optional `'c'`/`'r'`/`'m'` axis type or parity flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Downsampled array.
[[nodiscard]] NUMKIT_WAVELET_API Value dyaddown(const Value &x, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Dyadic upsampling (`dyadup(x[, odd][, type])`).
/// @param x     Input vector or matrix.
/// @param opt1  Optional edge-zero flag or `'c'`/`'r'`/`'m'` axis type.
/// @param opt2  Optional `'c'`/`'r'`/`'m'` axis type or edge-zero flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Upsampled array with interleaved zeros.
[[nodiscard]] NUMKIT_WAVELET_API Value dyadup(const Value &x, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Maximum useful wavelet decomposition level (`wmaxlev(sz, wname)`).
/// @param sz     Signal length or two-element `[rows, cols]` vector.
/// @param wname  Wavelet name string.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Scalar maximum decomposition level.
[[nodiscard]] NUMKIT_WAVELET_API Value wmaxlev(const Value &sz, const Value &wname, keel::Allocator *mr = nullptr);

/// @brief Extract subvector or submatrix (`wkeep(x, len[, opt])`).
/// @param x    Input vector or 2-D matrix.
/// @param len  Target scalar length or `[rows, cols]` pair.
/// @param opt  Optional alignment (`'c'`, `'l'`, `'r'`) or start index / `[row, col]`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Extracted subarray preserving element class.
[[nodiscard]] NUMKIT_WAVELET_API Value wkeep(const Value &x, const Value &len, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Extend 1-D vector or 2-D matrix boundaries (`wextend(type, mode, x, lf[, loc])`).
/// @param type  Dimension selector (`1`, `'1d'`, `2`, `'2d'`, `'ar'`, `'ac'`).
/// @param mode  Extension mode (`'sym'`, `'symw'`, `'asym'`, `'asymw'`, `'sp0'`, `'sp1'`, `'spd'`, `'per'`, `'zpd'`, `'ppd'`).
/// @param x     Input vector or matrix.
/// @param lf    Extension length scalar or `[rows, cols]` pair.
/// @param loc   Optional side selector (`'b'`, `'l'`, `'r'`, `'u'`, `'d'`, `'n'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Extended array preserving element class.
[[nodiscard]] NUMKIT_WAVELET_API Value wextend(const Value &type, const Value &mode, const Value &x, const Value &lf, const Value &loc = Value(), keel::Allocator *mr = nullptr);

// ── Denoising, Entropy & Wavelet Packets ──────────────────────────────────────

/// @brief Soft or hard thresholding (`wthresh(X, sorh, T)`).
/// @param x     Real or complex floating-point input array.
/// @param sorh  `'s'` for soft thresholding or `'h'` for hard thresholding.
/// @param t     Scalar or elementwise real threshold.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Thresholded array.
[[nodiscard]] NUMKIT_WAVELET_API Value wthresh(const Value &x, const Value &sorh, const Value &t, keel::Allocator *mr = nullptr);

/// @brief Compute wavelet entropy (`wentropy(X[, ...])`).
/// @param x     Numeric input vector or coefficients.
/// @param opts  Optional legacy `[type[, p]]` or modern Name-Value pairs (`'Entropy'`, `'Exponent'`, `'Level'`, `'Wavelet'`, `'Boundary'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar legacy entropy or per-band MODWT entropy vector.
[[nodiscard]] NUMKIT_WAVELET_API Value wentropy(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Default denoising/compression parameters (`[thr, sorh, keepapp[, crit]] = ddencmp(opt, type, x)`).
/// @param opt   `'den'` for denoising or `'cmp'` for compression.
/// @param type  `'wv'` for wavelet or `'wp'` for wavelet packet.
/// @param x     Input 1-D vector or 2-D matrix.
/// @param outs  Output slice `[thr[, sorh[, keepapp[, crit]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void ddencmp(const Value &opt, const Value &type, const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param opt   `'den'` or `'cmp'`.
/// @param type  `'wv'` or `'wp'`.
/// @param x     Input 1-D vector or 2-D matrix.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Default scalar threshold `thr`.
[[nodiscard]] inline Value ddencmp(const Value &opt, const Value &type, const Value &x, keel::Allocator *mr = nullptr) {
    Value out; ddencmp(opt, type, x, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ddencmp returning `[thr, sorh[, keepapp[, crit]]]`.
/// @tparam N    Number of outputs (`2 <= N <= 4`).
/// @param opt   `'den'` or `'cmp'`.
/// @param type  `'wv'` or `'wp'`.
/// @param x     Input 1-D vector or 2-D matrix.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[thr, sorh[, keepapp[, crit]]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ddencmp(const Value &opt, const Value &type, const Value &x, keel::Allocator *mr = nullptr) {
    Value buf[N]; ddencmp(opt, type, x, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Estimate noise standard deviation (`wnoisest(C[, L[, S]])`).
/// @param c   Packed 1-D decomposition vector, cell array of detail vectors, or numeric matrix.
/// @param l   Optional bookkeeping length vector.
/// @param s   Optional vector of 1-based detail levels to estimate.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of MAD noise estimates.
[[nodiscard]] NUMKIT_WAVELET_API Value wnoisest(const Value &c, const Value &l = Value(), const Value &s = Value(), keel::Allocator *mr = nullptr);

/// @brief 1-D wavelet denoising (`wdenoise(x[, ...])`).
/// @param x     Input signal vector or column-wise matrix.
/// @param opts  Optional level and/or Name-Value options (`'Wavelet'`, `'DenoisingMethod'`, `'ThresholdRule'`, `'NoiseEstimate'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Denoised array matching \p x shape.
[[nodiscard]] NUMKIT_WAVELET_API Value wdenoise(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 1-D wavelet packet tree decomposition (`wpdec(x, n, wname[, ent[, p]])`).
/// @param x      Input 1-D signal vector.
/// @param n      Positive integer tree depth.
/// @param wname  Wavelet name string.
/// @param ent    Optional entropy name (default `'shannon'`).
/// @param p      Optional entropy parameter.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Wavelet packet tree structure.
[[nodiscard]] NUMKIT_WAVELET_API Value wpdec(const Value &x, const Value &n, const Value &wname, const Value &ent = Value(), const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract node coefficients from a wavelet packet tree (`wpcoef(t[, node])`).
/// @param t     Wavelet packet tree from @ref wpdec.
/// @param node  Optional scalar node index or `[depth, pos]` pair (default `0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Coefficient vector stored at \p node.
[[nodiscard]] NUMKIT_WAVELET_API Value wpcoef(const Value &t, const Value &node = Value(), keel::Allocator *mr = nullptr);

/// @brief Reconstruct 1-D signal from a wavelet packet tree (`wprec(t)`).
/// @param t   Wavelet packet tree structure.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Reconstructed signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value wprec(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Split a terminal leaf node of a wavelet packet tree (`[t, cA, cD] = wpsplt(t, node)`).
/// @param t     Wavelet packet tree structure.
/// @param node  Terminal leaf scalar index or `[depth, pos]` pair.
/// @param outs  Output slice `[t[, cA[, cD]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void wpsplt(const Value &t, const Value &node, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param t     Wavelet packet tree structure.
/// @param node  Terminal leaf index or `[depth, pos]` pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Updated wavelet packet tree.
[[nodiscard]] inline Value wpsplt(const Value &t, const Value &node, keel::Allocator *mr = nullptr) {
    Value out; wpsplt(t, node, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref wpsplt returning `[t, cA[, cD]]`.
/// @tparam N    Number of outputs (`2 <= N <= 3`).
/// @param t     Wavelet packet tree structure.
/// @param node  Terminal leaf index or `[depth, pos]` pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[t, cA[, cD]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> wpsplt(const Value &t, const Value &node, keel::Allocator *mr = nullptr) {
    Value buf[N]; wpsplt(t, node, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Prune wavelet packet tree to minimum entropy (`[bt, E] = besttree(t)`).
/// @param t     Wavelet packet tree structure.
/// @param outs  Output slice `[bt[, E]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void besttree(const Value &t, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param t   Wavelet packet tree structure.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Optimal pruned wavelet packet tree `bt`.
[[nodiscard]] inline Value besttree(const Value &t, keel::Allocator *mr = nullptr) {
    Value out; besttree(t, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref besttree returning `[bt, E]`.
/// @tparam N  Output arity (`2`).
/// @param t   Wavelet packet tree structure.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[bt, E]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> besttree(const Value &t, keel::Allocator *mr = nullptr) {
    Value buf[N]; besttree(t, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Stationary & Maximal-Overlap Wavelet Transforms ───────────────────────────

/// @brief 1-D stationary wavelet transform (`[swa, swd] = swt(x, n, wnameOrLo[, hiD])`).
/// @param x          Input signal vector of length divisible by `2^n`.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Analysis high-pass filter `Hi_D` when \p wnameOrLo is numeric.
/// @param outs       Output slice (`[SWC]` packed matrix for 1 output, or `[SWA, SWD]` for 2 outputs).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void swt(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x          Input signal vector.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Packed `(n + 1) x N` matrix `SWC`.
[[nodiscard]] inline Value swt(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value out; swt(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref swt returning `[SWA, SWD]`.
/// @tparam N         Output arity (`2`).
/// @param x          Input signal vector.
/// @param n          Positive integer decomposition level.
/// @param wnameOrLo  Wavelet name string or analysis low-pass filter `Lo_D`.
/// @param hiD        Optional analysis high-pass filter `Hi_D`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[SWA, SWD]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> swt(const Value &x, const Value &n, const Value &wnameOrLo, const Value &hiD = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; swt(x, n, wnameOrLo, hiD, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Inverse 1-D stationary wavelet transform (`iswt(swc, wname)` / `iswt(swa, swd, Lo_R, Hi_R)`).
/// @param in1  Packed `SWC` matrix or `SWA` matrix.
/// @param in2  Wavelet name, `Lo_R`, or `SWD` matrix.
/// @param in3  Optional `Hi_R` or wavelet name.
/// @param in4  Optional `Hi_R` when `(SWA, SWD, Lo_R, Hi_R)` form is used.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Reconstructed 1-D vector preserving floating/integer class.
[[nodiscard]] NUMKIT_WAVELET_API Value iswt(const Value &in1, const Value &in2, const Value &in3 = Value(), const Value &in4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Maximal-overlap discrete wavelet transform (`modwt(x[, wnameOrLev[, levOrWname[, boundary]]])`).
/// @param x     Input 1-D signal vector.
/// @param opt1  Optional wavelet name (default `'sym4'`), level, or boundary mode.
/// @param opt2  Optional level, wavelet name, or boundary mode.
/// @param opt3  Optional boundary condition (`'periodic'` default or `'reflection'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      MODWT coefficient matrix of size `(lev + 1) x M`.
[[nodiscard]] NUMKIT_WAVELET_API Value modwt(const Value &x, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse maximal-overlap discrete wavelet transform (`imodwt(W[, wname[, boundary]])`).
/// @param w         MODWT coefficient matrix from @ref modwt.
/// @param wname     Optional wavelet name string (default `'sym4'`).
/// @param boundary  Optional boundary condition (`'periodic'` or `'reflection'`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Reconstructed 1-D signal vector.
[[nodiscard]] NUMKIT_WAVELET_API Value imodwt(const Value &w, const Value &wname = Value(), const Value &boundary = Value(), keel::Allocator *mr = nullptr);

// ── Continuous Wavelet Shapes, Frequency & CWT ────────────────────────────────

/// @brief Mexican hat wavelet samples (`[psi, x] = mexihat(lb, ub, n)`).
/// @param lb    Lower bound of evaluation interval.
/// @param ub    Upper bound of evaluation interval.
/// @param n     Number of grid points.
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void mexihat(const Value &lb, const Value &ub, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Wavelet sample vector `psi`.
[[nodiscard]] inline Value mexihat(const Value &lb, const Value &ub, const Value &n, keel::Allocator *mr = nullptr) {
    Value out; mexihat(lb, ub, n, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref mexihat returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> mexihat(const Value &lb, const Value &ub, const Value &n, keel::Allocator *mr = nullptr) {
    Value buf[N]; mexihat(lb, ub, n, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Morlet wavelet samples (`[psi, x] = morlet(lb, ub, n)`).
/// @param lb    Lower bound of evaluation interval.
/// @param ub    Upper bound of evaluation interval.
/// @param n     Number of grid points.
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void morlet(const Value &lb, const Value &ub, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Wavelet sample vector `psi`.
[[nodiscard]] inline Value morlet(const Value &lb, const Value &ub, const Value &n, keel::Allocator *mr = nullptr) {
    Value out; morlet(lb, ub, n, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref morlet returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> morlet(const Value &lb, const Value &ub, const Value &n, keel::Allocator *mr = nullptr) {
    Value buf[N]; morlet(lb, ub, n, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Meyer wavelet auxiliary polynomial (`meyeraux(x)`).
/// @param x   Real floating-point input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Evaluated auxiliary polynomial values preserving single/double precision.
[[nodiscard]] NUMKIT_WAVELET_API Value meyeraux(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Complex Shannon wavelet samples (`[psi, x] = shanwavf(lb, ub, n, fb, fc)`).
/// @param lb    Lower bound.
/// @param ub    Upper bound.
/// @param n     Number of grid points.
/// @param fb    Time-decay bandwidth parameter.
/// @param fc    Center frequency parameter.
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void shanwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb, const Value &fc, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param fb  Time-decay bandwidth parameter.
/// @param fc  Center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complex wavelet sample vector `psi`.
[[nodiscard]] inline Value shanwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb, const Value &fc, keel::Allocator *mr = nullptr) {
    Value out; shanwavf(lb, ub, n, fb, fc, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref shanwavf returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param fb  Time-decay bandwidth parameter.
/// @param fc  Center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> shanwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb, const Value &fc, keel::Allocator *mr = nullptr) {
    Value buf[N]; shanwavf(lb, ub, n, fb, fc, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Complex Morlet wavelet samples (`[psi, x] = cmorwavf(lb, ub, n[, fb[, fc]])`).
/// @param lb    Lower bound.
/// @param ub    Upper bound.
/// @param n     Number of grid points.
/// @param fb    Optional bandwidth parameter (default `1`).
/// @param fc    Optional center frequency parameter (default `1`).
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void cmorwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb, const Value &fc, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param fb  Optional bandwidth parameter.
/// @param fc  Optional center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complex wavelet sample vector `psi`.
[[nodiscard]] inline Value cmorwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb = Value(), const Value &fc = Value(), keel::Allocator *mr = nullptr) {
    Value out; cmorwavf(lb, ub, n, fb, fc, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref cmorwavf returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param fb  Optional bandwidth parameter.
/// @param fc  Optional center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> cmorwavf(const Value &lb, const Value &ub, const Value &n, const Value &fb = Value(), const Value &fc = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; cmorwavf(lb, ub, n, fb, fc, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Frequency B-spline wavelet samples (`[psi, x] = fbspwavf(lb, ub, n, m, fb, fc)`).
/// @param lb    Lower bound.
/// @param ub    Upper bound.
/// @param n     Number of grid points.
/// @param m     Spline order integer (`>= 1`).
/// @param fb    Bandwidth parameter.
/// @param fc    Center frequency parameter.
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void fbspwavf(const Value &lb, const Value &ub, const Value &n, const Value &m, const Value &fb, const Value &fc, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param m   Spline order integer.
/// @param fb  Bandwidth parameter.
/// @param fc  Center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complex wavelet sample vector `psi`.
[[nodiscard]] inline Value fbspwavf(const Value &lb, const Value &ub, const Value &n, const Value &m, const Value &fb, const Value &fc, keel::Allocator *mr = nullptr) {
    Value out; fbspwavf(lb, ub, n, m, fb, fc, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref fbspwavf returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param m   Spline order integer.
/// @param fb  Bandwidth parameter.
/// @param fc  Center frequency parameter.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> fbspwavf(const Value &lb, const Value &ub, const Value &n, const Value &m, const Value &fb, const Value &fc, keel::Allocator *mr = nullptr) {
    Value buf[N]; fbspwavf(lb, ub, n, m, fb, fc, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Real Gaussian derivative wavelet samples (`[psi, x] = gauswavf(lb, ub, n[, p])`).
/// @param lb    Lower bound.
/// @param ub    Upper bound.
/// @param n     Number of grid points.
/// @param p     Optional derivative order (`1..8`) or `'gausN'` string (default `1`).
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void gauswavf(const Value &lb, const Value &ub, const Value &n, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param p   Optional derivative order or `'gausN'` string.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Real Gaussian derivative sample vector `psi`.
[[nodiscard]] inline Value gauswavf(const Value &lb, const Value &ub, const Value &n, const Value &p = Value(), keel::Allocator *mr = nullptr) {
    Value out; gauswavf(lb, ub, n, p, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref gauswavf returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param p   Optional derivative order or `'gausN'` string.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> gauswavf(const Value &lb, const Value &ub, const Value &n, const Value &p = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; gauswavf(lb, ub, n, p, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Complex Gaussian derivative wavelet samples (`[psi, x] = cgauwavf(lb, ub, n[, p])`).
/// @param lb    Lower bound.
/// @param ub    Upper bound.
/// @param n     Number of grid points.
/// @param p     Optional derivative order (`1..8`) or `'cgauN'` string (default `1`).
/// @param outs  Output slice `[psi[, x]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void cgauwavf(const Value &lb, const Value &ub, const Value &n, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param p   Optional derivative order or `'cgauN'` string.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complex Gaussian derivative sample vector `psi`.
[[nodiscard]] inline Value cgauwavf(const Value &lb, const Value &ub, const Value &n, const Value &p = Value(), keel::Allocator *mr = nullptr) {
    Value out; cgauwavf(lb, ub, n, p, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref cgauwavf returning `[psi, x]`.
/// @tparam N  Output arity (`2`).
/// @param lb  Lower bound.
/// @param ub  Upper bound.
/// @param n   Number of grid points.
/// @param p   Optional derivative order or `'cgauN'` string.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[psi, x]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> cgauwavf(const Value &lb, const Value &ub, const Value &n, const Value &p = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; cgauwavf(lb, ub, n, p, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Wavelet center frequency (`[freq, xval, recfreq] = centfrq(wname[, iter[, flag]])`).
/// @param wname  Wavelet name string.
/// @param iter   Optional refinement iterations (`1..20`, default `8`).
/// @param flag   Optional string flag enabling \p recfreq computation.
/// @param outs   Output slice `[freq[, xval[, recfreq]]]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void centfrq(const Value &wname, const Value &iter, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wname  Wavelet name string.
/// @param iter   Optional refinement iterations (`1..20`, default `8`).
/// @param flag   Optional string flag.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Scalar center frequency in Hz for unit sampling period.
[[nodiscard]] inline Value centfrq(const Value &wname, const Value &iter = Value(), const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value out; centfrq(wname, iter, flag, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref centfrq returning `[freq, xval[, recfreq]]`.
/// @tparam N     Number of outputs (`2 <= N <= 3`).
/// @param wname  Wavelet name string.
/// @param iter   Optional refinement iterations.
/// @param flag   Optional string flag.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `[freq, xval[, recfreq]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> centfrq(const Value &wname, const Value &iter = Value(), const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; centfrq(wname, iter, flag, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Map wavelet scales to pseudo-frequencies (`scal2frq(a, wname[, delta])`).
/// @param a      Vector of positive scales.
/// @param wname  Wavelet name string.
/// @param delta  Optional sampling period scalar (default `1`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Pseudo-frequency vector preserving single/double class of \p a.
[[nodiscard]] NUMKIT_WAVELET_API Value scal2frq(const Value &a, const Value &wname, const Value &delta = Value(), keel::Allocator *mr = nullptr);

/// @brief 1-D analytic Continuous Wavelet Transform (`[cfs, f, coi] = cwt(x[, ...])`).
/// @param x     Finite real input vector with at least 4 samples.
/// @param opts  Optional wavelet family (`'morse'`, `'amor'`, `'bump'`), sample rate `fs`, and Name-Value options.
/// @param outs  Output slice `[cfs[, f[, coi]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_WAVELET_API void cwt(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x     Finite real input vector.
/// @param opts  Optional wavelet family, sample rate, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Complex CWT coefficient matrix `cfs`.
[[nodiscard]] inline Value cwt(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; cwt(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref cwt returning `[cfs, f[, coi]]`.
/// @tparam N    Number of outputs (`2 <= N <= 3`).
/// @param x     Finite real input vector.
/// @param opts  Optional wavelet family, sample rate, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[cfs, f[, coi]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> cwt(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; cwt(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @} group_wavelet

} // namespace numkit::wavelet
