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

#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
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
    const bool cplx = (t == ValueType::COMPLEX);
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
        const char *expected =
            (cls == WvClasses::FloatOnly) ? "double or single"
            : (cls == WvClasses::IntWavelet) ? "numeric (double, single, or integer)"
            : (cls == WvClasses::AnyNumeric) ? "numeric or logical"
                                             : "numeric, logical, or char";
        throw Error(keel::format("{}: input {} ({}) must be {} (got a {} {} array).",
                                 fn, argPos, argName, expected, v.shapeString(), mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
    }
}

inline void requireNonempty(const Value &v,
                            keel::StringRef fn,
                            keel::StringRef argName,
                            keel::i32 argPos)
{
    if (v.numel() == 0u) {
        throw Error(keel::format("{}: expected input {}, {}, to be nonempty.", fn, argPos, argName),
                    0, 0, fn, "", keel::format("numkit:{}:empty", fn));
    }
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
    return v.toDoubleArray();
}

inline void validateSymModeOpts(keel::StringRef fn,
                                keel::ArrayRef<Value> opts,
                                keel::usize firstArgPos)
{
    if (opts.empty()) return;
    argcheck::ArgParser parser(opts, fn, firstArgPos);
    parser.forEachRawNvPair([&](keel::StringRef keyRaw, const Value &val) {
        const keel::String key = lowerCopy(keyRaw);
        if (key == "mode") {
            const keel::String m = lowerCopy(val.toString());
            if (m != "sym" && m != "symh") {
                throw Error(keel::format("{}: only 'mode'='sym' is implemented (got '{}')", fn, m),
                            0, 0, fn, "", "numkit:wavelet:mode_nyi");
            }
        }
    });
}

inline Value rowFromReal(keel::ArrayRef<keel::f64> v,
                         ValueType target,
                         keel::Allocator *mr)
{
    return Value::fromBuffer(Dims(1u, v.size()), v, target, mr);
}

inline Value matFromReal(keel::ArrayRef<keel::f64> v,
                         keel::usize rows,
                         keel::usize cols,
                         ValueType target,
                         keel::Allocator *mr)
{
    return Value::fromBuffer(Dims(rows, cols), v, target, mr);
}

inline Value sliceContiguous(const Value &src,
                             keel::usize offset,
                             keel::usize rows,
                             keel::usize cols,
                             keel::Allocator *mr)
{
    const Dims outDims(rows, cols);
    if (src.type() == ValueType::COMPLEX) {
        const keel::usize n = rows * cols;
        Value out = Value::fromBuffer(
            outDims,
            keel::ArrayRef<keel::c64>(src.complexData() + offset, n),
            ValueType::COMPLEX, mr);
        if (src.isSingleComplex()) out.setSingleComplex(true);
        return out;
    }
    return src.makeSliceView(outDims, offset, mr);
}

inline keel::Array<keel::usize> readBookkeeping1D(const Value &lVal,
                                                  keel::StringRef fn,
                                                  keel::StringRef id,
                                                  keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::parse_bookkeeping_1d(lVal.viewDouble(scratch), mr);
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
    const keel::MatRef<keel::f64> sMat(sVal.viewDouble(scratch),
                                       sVal.dims().rows(), sVal.dims().cols());
    auto res = stem::wavelet::parse_bookkeeping_2d(sMat, mr);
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
