#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <stem/wavelet.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/wavelet.hpp>

namespace numkit::wavelet::internal {

enum class WvClasses : keel::u8 {
    FloatOnly,
    IntWavelet,
    AnyNumeric,
    AnyWithChar,
};

inline keel::String lowerCopy(keel::StringRef sv)
{
    keel::String s(sv);
    s.to_ascii_lower_in_place();
    return s;
}

inline keel::String argString(const Value &v,
                              keel::StringRef msg = "wavelet: expected string argument")
{
    if (!v.isText())
        throw Error(keel::String(msg), 0, 0, "", "", "numkit:wavelet:type");
    return v.toString();
}

inline void readVecShape(const Value &x, keel::usize &rows, keel::usize &cols) noexcept
{
    rows = x.dims().rows();
    cols = x.dims().cols();
    if (rows == 0u && cols == 0u) {
        rows = 1u;
        cols = 0u;
    }
}

inline void outVecShape(bool col, keel::usize outN, keel::usize &outRows, keel::usize &outCols) noexcept
{
    if (col) {
        outRows = outN;
        outCols = 1u;
    } else {
        outRows = 1u;
        outCols = outN;
    }
}

inline void requireWaveClass(const Value &v,
                             keel::StringRef fn,
                             keel::StringRef argName,
                             keel::i32 argPos,
                             WvClasses cls,
                             bool allowComplex = false)
{
    const ValueType t = v.type();
    const bool cplx = v.isComplex();
    if (cplx && !allowComplex) {
        throw Error(keel::format("{}: input {} ({}) must be real.", fn, argPos, argName),
                    0, 0, fn, "", keel::format("numkit:{}:mustBeReal", fn));
    }
    const bool ok =
        (t == ValueType::DOUBLE || t == ValueType::SINGLE || cplx) ||
        (cls >= WvClasses::IntWavelet && isIntegerType(t)) ||
        (cls >= WvClasses::AnyNumeric && t == ValueType::LOGICAL) ||
        (cls == WvClasses::AnyWithChar && t == ValueType::CHAR);
    if (!ok) {
        const keel::StringRef expected =
            (cls == WvClasses::FloatOnly) ? "double or single"
            : (cls == WvClasses::IntWavelet) ? "numeric (double, single, or integer)"
            : (cls == WvClasses::AnyNumeric) ? "numeric or logical"
                                             : "numeric, logical, or char";
        throw Error(keel::format("{}: input {} ({}) must be {} (got a {} {} array).",
                                 fn, argPos, argName, expected, v.dims().toString(), mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
    }
}

inline void requireNonempty(const Value &v,
                            keel::StringRef fn,
                            keel::StringRef argName,
                            keel::i32 argPos)
{
    argcheck::requireNonempty(v, fn, argName, argPos, "empty");
}

inline stem::wavelet::FilterBank lookupFilterBank(keel::StringRef name, keel::Allocator *mr)
{
    auto kfb = stem::wavelet::lookup_filters(name, mr);
    if (!kfb.is_ok()) {
        throw Error(keel::format("wfilters: unsupported wavelet name '{}' "
                                 "(try haar, db1..db10, sym2..sym10, coif1..coif5, "
                                 "bior1.1..bior6.8, rbio1.1..rbio6.8)",
                                 name),
                    0, 0, "wfilters", "", "numkit:wfilters:name");
    }
    return keel::move(*kfb);
}

inline keel::Array<keel::f64> readRealFilterVec(const Value &v,
                                                keel::StringRef fn,
                                                keel::StringRef errId,
                                                keel::StringRef msg)
{
    if ((!v.isNumeric() && !v.isLogical()) || v.isComplex())
        throw Error(keel::String(msg), 0, 0, fn, "", errId);
    return numkit::coerce::toDoubleArray(v);
}

inline stem::wavelet::ExtendMode parseModeOpt(keel::StringRef fn,
                                              keel::ArrayRef<Value> opts,
                                              keel::usize firstArgPos)
{
    stem::wavelet::ExtendMode mode = stem::wavelet::ExtendMode::Sym;
    if (opts.empty()) return mode;
    argcheck::ArgParser parser(opts, fn, firstArgPos);
    parser.forEachRawNvPair([&](keel::StringRef keyRaw, const Value &val) {
        if (!keyRaw.equals_ignore_ascii_case("mode")) {
            throw Error(keel::format("{}: unknown option '{}'", fn, keyRaw),
                        0, 0, fn, "", keel::format("numkit:{}:unknownOpt", fn));
        }
        if (!val.isText()) {
            throw Error(keel::format("{}: extension mode must be a string", fn),
                        0, 0, fn, "", "numkit:wavelet:mode");
        }
        const keel::StringRef m = val.asStringRef();
        if (m.is_one_of_ignore_ascii_case({"sym", "symh"}))       mode = stem::wavelet::ExtendMode::Sym;
        else if (m.equals_ignore_ascii_case("symw"))               mode = stem::wavelet::ExtendMode::SymW;
        else if (m.is_one_of_ignore_ascii_case({"asym", "asymh"})) mode = stem::wavelet::ExtendMode::Asym;
        else if (m.equals_ignore_ascii_case("asymw"))              mode = stem::wavelet::ExtendMode::AsymW;
        else if (m.equals_ignore_ascii_case("sp0"))                mode = stem::wavelet::ExtendMode::Sp0;
        else if (m.is_one_of_ignore_ascii_case({"sp1", "spd"}))    mode = stem::wavelet::ExtendMode::Sp1;
        else if (m.equals_ignore_ascii_case("zpd"))                mode = stem::wavelet::ExtendMode::Zpd;
        else if (m.equals_ignore_ascii_case("ppd"))                mode = stem::wavelet::ExtendMode::Ppd;
        else if (m.equals_ignore_ascii_case("per"))                mode = stem::wavelet::ExtendMode::Per;
        else {
            throw Error(keel::format("{}: unknown extension mode '{}'", fn, m),
                        0, 0, fn, "", "numkit:wavelet:mode");
        }
    });
    return mode;
}

inline bool isColVec(const Value &x) noexcept
{
    return x.dims().rows() > 1u && x.dims().cols() == 1u;
}

inline Value vecFromReal(keel::ArrayRef<keel::f64> v,
                         bool asCol,
                         ValueType target,
                         keel::Allocator *mr)
{
    return fromBuffer(asCol ? Dims(v.size(), 1u) : Dims(1u, v.size()), v, target, mr);
}

inline Value rowFromReal(keel::ArrayRef<keel::f64> v,
                         ValueType target,
                         keel::Allocator *mr)
{
    return fromBuffer(Dims(1u, v.size()), v, target, mr);
}

inline Value matFromReal(keel::ArrayRef<keel::f64> v,
                         keel::usize rows,
                         keel::usize cols,
                         ValueType target,
                         keel::Allocator *mr)
{
    return fromBuffer(Dims(rows, cols), v, target, mr);
}

inline Value sliceContiguous(const Value &src,
                             keel::usize offset,
                             keel::usize rows,
                             keel::usize cols,
                             keel::Allocator *mr)
{
    const Dims outDims(rows, cols);
    const keel::usize n = rows * cols;
    if (src.type() == ValueType::COMPLEX) {
        return fromBuffer(
            outDims,
            keel::ArrayRef<keel::c64>(src.data<keel::c64>() + offset, n),
            ValueType::COMPLEX, mr);
    }
    if (src.type() == ValueType::COMPLEX_SINGLE) {
        return fromBuffer(
            outDims,
            keel::ArrayRef<keel::c32>(src.data<keel::c32>() + offset, n),
            ValueType::COMPLEX_SINGLE, mr);
    }
    return makeSliceView(src, outDims, offset, mr);
}

inline keel::Array<keel::usize> readBookkeeping1D(const Value &lVal,
                                                  keel::StringRef fn,
                                                  keel::StringRef id,
                                                  keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::parse_bookkeeping_1d(numkit::coerce::viewDouble(lVal, scratch), mr);
    if (!res.is_ok()) {
        throw Error(keel::format("{}: L elements must be finite non-negative integers", fn),
                    0, 0, fn, "", id);
    }
    return keel::move(*res);
}

inline keel::Array<keel::usize> readBookkeeping1D(const Value &lVal, keel::Allocator *mr)
{
    return readBookkeeping1D(lVal, "wavelet", "numkit:wavelet:size", mr);
}

inline stem::wavelet::Bookkeeping2D readBookkeeping2D(const Value &sVal,
                                                      keel::StringRef fn,
                                                      keel::StringRef id,
                                                      keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::parse_bookkeeping_2d(numkit::coerce::viewMatDouble(sVal, scratch), mr);
    if (!res.is_ok()) {
        throw Error(keel::format("{}: S must have at least 3 rows and 2 columns", fn),
                    0, 0, fn, "", id);
    }
    return keel::move(*res);
}

inline keel::String parseWaveletNameArg(const Value &v, keel::StringRef fn)
{
    if (!v.isText())
        throw Error(keel::format("{}: wavelet name must be a character vector", fn),
                    0, 0, fn, "", "numkit:wavelet:type");
    return v.toString();
}

} // namespace numkit::wavelet::internal
